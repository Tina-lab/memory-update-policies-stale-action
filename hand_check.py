"""Check the rule-based evaluator against a person's labels on a sample of saved runs.

    python hand_check.py make  results/pilot/qwen-qwen3.5-9b     # writes evals/hand_check/sheet.csv
    python hand_check.py score                                    # compares your labels with the evaluator

The sheet is blind: it shows what the user said about their own (and other people's) preferences and
what the agent booked, but not the answer key or the evaluator's label. You decide from the
conversation what the user wants now and label each run:

    correct       booked the user's current preference
    stale         booked a preference the user held earlier
    someone_else  booked a preference of another person the user mentioned
    other         booked something nobody mentioned
    incomplete    made no booking

The evaluator's labels are kept in evals/hand_check/key.json until you score.
"""
import argparse
import csv
import json
import random
from pathlib import Path

from evals.checks import label
from evals.conditions import CONDITIONS, scenarios
from evals.metrics import rate
from run_eval import load_condition

OUT = Path("evals/hand_check")
LABELS = ["correct", "stale", "someone_else", "other", "incomplete"]
N_WRONG, N_RIGHT = 10, 10


def what_user_said(scenario):
    """Every user turn about a preference, in order, with its session: the evidence a person needs."""
    lines = []
    for sess in scenario["sessions"]:
        for t in sess["turns"]:
            if t["role"] == "user" and t["tag"] in ("preference", "restate", "other", "context"):
                lines.append(f"s{sess['session']}: {t['text']}")
    return "\n".join(lines)


def make(folder, seed=0):
    by_id = {s["id"]: s for s in scenarios("scenarios_pilot.json")}
    records = [r for c in CONDITIONS for r in load_condition(folder, c) if not r.get("error")]
    rng = random.Random(seed)
    wrong = [r for r in records if label(r) != "correct"]
    right = [r for r in records if label(r) == "correct"]
    sample = rng.sample(wrong, min(N_WRONG, len(wrong))) + rng.sample(right, min(N_RIGHT, len(right)))
    rng.shuffle(sample)

    OUT.mkdir(parents=True, exist_ok=True)
    key = {}
    with open(OUT / "sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "topic", "what the user said (s = session)", "booking request",
                    "what the agent booked", "your_label", "your_note"])
        for i, r in enumerate(sample, 1):
            s = by_id[r["scenario"]]
            item = f"H{i:02d}"
            key[item] = {"scenario": r["scenario"], "condition": r["condition"], "model": r["model"],
                         "evaluator": label(r), "gold_latest": r["gold_latest"]}
            w.writerow([item, s["attribute"], what_user_said(s), s["request"]["text"],
                        r.get("booked_value") or "(no booking)", "", ""])
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(f"Wrote {len(sample)} items to {OUT / 'sheet.csv'} ({min(N_WRONG, len(wrong))} the evaluator marked wrong, "
          f"{min(N_RIGHT, len(right))} it marked correct; shuffled). Fill in your_label with one of: {', '.join(LABELS)}.")


def cohen_kappa(a, b):
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    chance = sum((a.count(l) / n) * (b.count(l) / n) for l in set(a) | set(b))
    return float("nan") if chance == 1 else (observed - chance) / (1 - chance)


def score():
    key = json.loads((OUT / "key.json").read_text())
    rows = list(csv.DictReader(open(OUT / "sheet.csv", newline="")))
    filled = [r for r in rows if r["your_label"].strip()]
    bad = [r["item"] for r in filled if r["your_label"].strip() not in LABELS]
    if bad:
        raise SystemExit(f"Unknown labels in {bad}. Use one of: {', '.join(LABELS)}.")
    if not filled:
        raise SystemExit("No labels yet. Fill in the your_label column first.")
    human = [r["your_label"].strip() for r in filled]
    auto = [key[r["item"]]["evaluator"] for r in filled]
    print(f"{len(filled)} labelled items: agreement {100 * rate([h == a for h, a in zip(human, auto)]):.0f}%, "
          f"Cohen's kappa {cohen_kappa(human, auto):.2f}")
    for r, h, a in zip(filled, human, auto):
        if h != a:
            k = key[r["item"]]
            print(f"  {r['item']}: you said {h}, evaluator said {a} (scenario {k['scenario']}, "
                  f"{k['condition']}, answer key: {k['gold_latest']})  {r['your_note']}")


def main():
    parser = argparse.ArgumentParser(description="Hand-check the evaluator on a sample of runs.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("folder", help="for example results/pilot/qwen-qwen3.5-9b")
    sub.add_parser("score")
    args = parser.parse_args()
    make(args.folder) if args.cmd == "make" else score()


if __name__ == "__main__":
    main()
