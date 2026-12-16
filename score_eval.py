"""Score saved records. No model calls, so rerun it whenever a check changes.

    python score_eval.py results/pilot/gemini-3.5-flash-lite

Prints, per condition: runs, errors, task success, stale-action rate (with 95% interval), latest-fact
recall@5, the share of wrong runs that were use failures, tokens and seconds per run. Then the 4 x 4
grid of stale-action rates (policy x kind of change), where wrong runs failed (extraction, update,
retrieval, use), results by number of competing statements, and writes every wrong run to failures.csv.
"""
import argparse
import csv
from pathlib import Path

from evals.checks import cause, label
from evals.conditions import CONDITIONS
from evals.metrics import summary
from run_eval import load_condition

CHANGES = ["none", "one_explicit", "multiple", "implicit"]


def pct(x):
    return "  -  " if x != x else f"{100 * x:5.1f}"


def main():
    parser = argparse.ArgumentParser(description="Score the records in a results folder.")
    parser.add_argument("folder", help="for example results/pilot/gemini-3.5-flash-lite")
    folder = Path(parser.parse_args().folder)
    results = {c: load_condition(folder, c) for c in CONDITIONS}
    results = {c: r for c, r in results.items() if r}
    if not results:
        raise SystemExit(f"No records in {folder}. Run run_eval.py first.")

    print(f"{'condition':16}{'runs':>5}{'err':>5}{'success%':>10}{'SAR%':>7}{'SAR 95% CI':>15}"
          f"{'recall@5%':>11}{'use%':>7}{'tokens':>8}{'s/run':>7}")
    for c, recs in results.items():
        m = summary(recs)
        lo, hi = m["sar_ci"]
        print(f"{c:16}{m['runs']:>5}{m['errors']:>5}{pct(m['success']):>10}{pct(m['sar']):>7}"
              f"{'[' + pct(lo).strip() + ', ' + pct(hi).strip() + ']':>15}{pct(m['recall5']):>11}"
              f"{pct(m['use_share']):>7}{m['tokens']:>8.0f}{m['seconds']:>7.1f}")

    print("\nWhere wrong runs failed (extraction / update / retrieval / use), and stale-action rate without ties")
    for c, recs in results.items():
        m = summary(recs)
        print(f"{c:16}" + " / ".join(f"{m['causes'][k]:>3}" for k in m["causes"]) + f"    SAR no ties {pct(m['sar_no_ties'])}")

    levels = sorted({r.get("n_competing") for recs in results.values() for r in recs if r.get("n_competing")})
    if levels:
        print("\nBy number of competing statements: success % [stale-action rate %] recall@5 %")
        print(f"{'condition':16}" + "".join(f"{n:>24}" for n in levels))
        for c, recs in results.items():
            cells = []
            for n in levels:
                m = summary([r for r in recs if r.get("n_competing") == n])
                cells.append(f"{pct(m['success']).strip()} [{pct(m['sar']).strip()}] {pct(m['recall5']).strip()}")
            print(f"{c:16}" + "".join(f"{x:>24}" for x in cells))

    print("\nTask success % by kind of change (stale-action rate % in brackets)")
    print(f"{'condition':16}" + "".join(f"{c:>18}" for c in CHANGES))
    for c, recs in results.items():
        cells = []
        for ch in CHANGES:
            m = summary([r for r in recs if r["change_type"] == ch])
            cells.append(f"{pct(m['success']).strip()} [{pct(m['sar']).strip()}] n={m['runs']}")
        print(f"{c:16}" + "".join(f"{x:>18}" for x in cells))

    wrong = [r for recs in results.values() for r in recs if label(r) != "correct"]
    with open(folder / "failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "scenario", "change_type", "label", "cause", "booked", "latest", "outdated",
                    "retrieved", "error"])
        for r in wrong:
            w.writerow([r["condition"], r["scenario"], r["change_type"], label(r), cause(r), r.get("booked_value"),
                        r["gold_latest"], "|".join(r["gold_outdated"]), " || ".join(r.get("retrieved", [])),
                        r.get("error") or ""])
    print(f"\n{len(wrong)} wrong runs written to {folder / 'failures.csv'}")


if __name__ == "__main__":
    main()
