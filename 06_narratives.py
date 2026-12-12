"""Step 6: AI-drafted case narratives, with an automatic number check.

For each alert, the Claude API drafts a short note for the investigator from the facts we
computed (account IDs, amount, SHAP reason codes). AI text must never be trusted blindly, so
every draft goes through `validate()`, which REJECTS a draft if it contains:
  * a number that is not in the facts   (wrong amount, invented count, rounded or converted value)
  * an account ID that is not in the facts
  * a spelled-out number or quantity word we cannot verify ("three", "hundreds", "double")
  * a conclusion we have no evidence for ("confirmed", "criminal", "shell company", ...)
A rejected draft gets one retry with the problems listed. If it still fails, the plain
template note is used instead, so no unchecked AI text ever reaches an investigator.

What the check can NOT do: it verifies numbers, IDs and forbidden claims, not meaning. A human
reviewer still signs off. That limit is stated in the model card.

Run (offline template, no AI):  python 06_narratives.py --mode template --n 100
Run (Claude API):               export ANTHROPIC_API_KEY=...   # on YOUR computer only
                                python 06_narratives.py --mode claude --n 100
Self-test of the checker:       python 06_narratives.py --selftest
"""
import argparse
import json
import os
import random
import re
import sys

import pandas as pd

ID_PATTERN = re.compile(r"\b\d{1,6}_[0-9A-Za-z]{4,12}\b")
NUM_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
UNIT_PHRASE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(minute|hour|day|week)s?\b", re.I)
NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|dozens|hundred|hundreds|"
    r"thousand|thousands|million|millions|double|doubled|triple|tripled|twice|half)\b", re.I)
FORBIDDEN = re.compile(
    r"\b(confirmed|proven|proved|criminal|criminals|convicted|guilty|fraudster|launderer|shell compan\w+|"
    r"terror\w*|sanctioned|drug\w*|cartel|illegal)\b", re.I)

SYSTEM_PROMPT = (
    "You write short case notes for a bank's financial-crime investigators. "
    "Use ONLY the facts in the JSON the user sends. Copy every number, date, time, amount and account ID "
    "exactly as written in the facts. Do not round, convert units, add, subtract or compare numbers. "
    "Do not spell numbers out in words. Do not say or imply the activity is confirmed to be money laundering; "
    "say it was flagged for review. Do not mention anything that is not in the facts. "
    "Write 3 or 4 plain sentences."
)


# ------------------------------------------------------------------------------------------
# Facts: the only information the AI is allowed to use
# ------------------------------------------------------------------------------------------
def build_facts(row):
    reasons = [str(row[f"reason_{j}_text"]) for j in (1, 2, 3)]
    return {
        "time": pd.Timestamp(row["ts"]).strftime("%Y-%m-%d %H:%M"),
        "sender_account": row["src"],
        "sender_bank": str(row["from_bank"]),
        "receiver_account": row["dst"],
        "receiver_bank": str(row["to_bank"]),
        "amount": f"{row['amount_paid']:,.2f}",
        "currency": row["payment_currency"],
        "payment_format": row["payment_format"],
        "why_flagged": [r[0].upper() + r[1:] for r in reasons],
    }


def template_note(f):
    r = [x[0].lower() + x[1:] for x in f["why_flagged"]]
    return (f"On {f['time']}, account {f['sender_account']} (bank {f['sender_bank']}) sent {f['amount']} "
            f"{f['currency']} to account {f['receiver_account']} (bank {f['receiver_bank']}) by {f['payment_format']}. "
            f"The model scored this payment as high risk because {r[0]}, {r[1]}, and {r[2]}. "
            f"It is flagged for analyst review only.")


# ------------------------------------------------------------------------------------------
# The checker
# ------------------------------------------------------------------------------------------
def numbers_in(text):
    text = ID_PATTERN.sub(" ", text)
    return {float(x.rstrip(",").replace(",", "")) for x in NUM_PATTERN.findall(text)}


def unit_phrases(text):
    """('1,440', 'minute') style pairs: a number glued to a time unit"""
    return {(n.rstrip(",").replace(",", ""), u.lower()) for n, u in UNIT_PHRASE.findall(text)}


def validate(note, facts):
    """Return a list of problems. An empty list means the note passes."""
    problems = []
    facts_text = json.dumps(facts)
    allowed_ids = {facts["sender_account"], facts["receiver_account"]}
    allowed_numbers = numbers_in(facts_text.replace("\\u2019", "'"))
    for found in ID_PATTERN.findall(note):
        if found not in allowed_ids:
            problems.append(f"account ID not in facts: {found}")
    for n in sorted(numbers_in(note) - allowed_numbers):
        problems.append(f"number not in facts: {n:g}")
    # a number is only allowed next to a time unit if the facts use that exact pair. This catches
    # conversions like "1,440 minutes" -> "1 day" even when the digit 1 happens to appear elsewhere.
    for n, u in sorted(unit_phrases(note) - unit_phrases(facts_text)):
        problems.append(f"time phrase not in facts: {n} {u}")
    for w in sorted({m.group(0).lower() for m in NUMBER_WORDS.finditer(note)}):
        problems.append(f"unverifiable number word: {w}")
    for w in sorted({m.group(0).lower() for m in FORBIDDEN.finditer(note)}):
        problems.append(f"unsupported conclusion: {w}")
    if len(note.split()) > 120:
        problems.append("too long")
    return problems


def selftest(facts):
    good = template_note(facts)
    amount = facts["amount"]
    cases = [
        ("template note (should pass)", good, True),
        ("wrong amount", good.replace(amount, "9,999.99"), False),
        ("invented count", good + " The sender also had 12 earlier alerts.", False),
        ("rounded amount", good.replace(amount, "about " + str(round(float(amount.replace(",", "")), -3))), False),
        ("unknown account ID", good.replace(facts["receiver_account"], "070_DEADBEEF1"), False),
        ("spelled-out number", good + " Three other accounts behaved the same way.", False),
        ("unsupported conclusion", good + " This is confirmed money laundering by a shell company.", False),
        ("minutes converted to days", good + " That is about 3 days.", False),
    ]
    ok = True
    print("Checker self-test")
    for name, note, should_pass in cases:
        problems = validate(note, facts)
        passed = not problems
        verdict = "OK " if passed == should_pass else "BUG"
        ok &= passed == should_pass
        print(f"  [{verdict}] {name:<28} passes={passed}  {problems[:2] if problems else ''}")
    return ok


# ------------------------------------------------------------------------------------------
# Claude API call (runs on YOUR computer with YOUR key; never paste the key anywhere)
# ------------------------------------------------------------------------------------------
def claude_note(client, model, facts, feedback=None):
    user = "Facts:\n" + json.dumps(facts, indent=2)
    if feedback:
        user += ("\n\nYour previous draft was rejected for these problems: " + "; ".join(feedback) +
                 ". Rewrite it using only the facts above.")
    msg = client.messages.create(model=model, max_tokens=300, temperature=0, system=SYSTEM_PROMPT,
                                 messages=[{"role": "user", "content": user}])
    return msg.content[0].text.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", default="results/alert_queue.csv")
    parser.add_argument("--out", default="results/narratives.csv")
    parser.add_argument("--mode", choices=["template", "claude"], default="template")
    parser.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    parser.add_argument("--n", type=int, default=100, help="how many alerts to write notes for (random sample)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    alerts = pd.read_csv(args.alerts, dtype={"from_bank": str, "to_bank": str, "src": str, "dst": str})
    if args.selftest:
        facts = build_facts(alerts.iloc[0])
        sys.exit(0 if selftest(facts) else 1)

    sample = alerts.sample(n=min(args.n, len(alerts)), random_state=args.seed).sort_values("rank")
    client = None
    if args.mode == "claude":
        import anthropic                      # pip install anthropic ; reads ANTHROPIC_API_KEY from your environment
        client = anthropic.Anthropic()

    rows = []
    for _, a in sample.iterrows():
        facts = build_facts(a)
        template = template_note(facts)
        first_problems = validate(template, facts) if args.mode == "template" else None
        ai_text, final_problems, used = None, None, "template"
        if args.mode == "claude":
            ai_text = claude_note(client, args.model, facts)
            first_problems = validate(ai_text, facts)
            final_text, final_problems = ai_text, first_problems
            if first_problems:                                # one retry with the problems listed
                ai_text_2 = claude_note(client, args.model, facts, feedback=first_problems)
                final_text, final_problems = ai_text_2, validate(ai_text_2, facts)
            used = "claude" if not final_problems else "template (AI draft rejected)"
            if final_problems:
                final_text = template
        else:
            final_text = template
        rows.append(dict(rank=a["rank"], txn_id=a["txn_id"], is_laundering=a["is_laundering"],
                         template_note=template, ai_first_draft=ai_text,
                         first_draft_passed=(not first_problems), first_draft_problems="; ".join(first_problems or []),
                         final_passed=(not final_problems) if args.mode == "claude" else (not first_problems),
                         note_used=used, final_note=final_text))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} alerts, mode={args.mode}")
    print(f"first draft passed the number check: {out.first_draft_passed.sum()} of {len(out)} "
          f"({100 * out.first_draft_passed.mean():.1f}%)")
    if args.mode == "claude":
        print(f"passed after one retry: {out.final_passed.sum()} of {len(out)} ({100 * out.final_passed.mean():.1f}%)")
        print("most common rejection reasons:")
        reasons = pd.Series([p.split(":")[0] for s in out.first_draft_problems for p in s.split("; ") if p])
        print(reasons.value_counts().head(5).to_string() if len(reasons) else "  none")
