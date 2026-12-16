"""Every table, test and figure in the paper, computed from saved records. No model calls.

    python analysis.py results/main          # writes analysis/main/
    python analysis.py results/pilot         # same, for the pilot

Outputs (one set per agent model, plus combined figures):
    summary.csv        per condition: runs, errors, success, SAR [95% CI], SAR without ties, recall@5,
                       failure stages, tokens, seconds
    by_change.csv      SAR and success per condition x kind of change
    by_competing.csv   SAR, success, recall@5 and failure stages per condition x competing level
    by_type.csv        success and SAR per condition x preference type
    tests.csv          the pre-specified paired comparisons (exact McNemar, Holm-corrected), with the
                       SAR difference and its 95% bootstrap interval
    main_table.tex     Table: success, SAR [CI], recall@5 for both models
    fig_change.pdf, fig_competing.pdf, fig_stages.pdf
"""
import argparse
import csv
import random
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evals.checks import CAUSES, cause, label, tie
from evals.conditions import CONDITIONS
from evals.metrics import bootstrap_ci, rate
from run_eval import load_condition

POLICIES = ["append_all", "overwrite", "recency", "conflict_aware"]
NAMES = {"append_all": "Append-all", "overwrite": "Overwrite", "recency": "Recency-weighted",
         "conflict_aware": "Conflict-aware", "full_context": "Full-context"}
CHANGES = ["none", "one_explicit", "multiple", "implicit"]
CHANGE_NAMES = {"none": "None", "one_explicit": "One explicit", "multiple": "Multiple", "implicit": "Implicit"}
TYPES = ["dietary", "seating", "time", "budget", "communication"]
LEVELS = [5, 15, 30]
COLORS = {"append_all": "#4C72B0", "overwrite": "#DD8452", "recency": "#55A868",
          "conflict_aware": "#C44E52", "full_context": "#8C8C8C"}
STAGE_COLORS = {"extraction": "#8172B3", "update": "#937860", "retrieval": "#DA8BC3", "use": "#8C8C8C"}


def pct(x):
    return "" if x != x else f"{100 * x:.1f}"


def stats(recs):
    valid = [r for r in recs if not r.get("error")]
    changed = [r for r in valid if r["change_type"] != "none"]
    wrong = [r for r in valid if label(r) != "correct"]
    stale = [float(label(r) == "stale") for r in changed]
    lo, hi = bootstrap_ci(stale)
    return {
        "runs": len(recs), "errors": len(recs) - len(valid),
        "incomplete": sum(1 for r in valid if label(r) == "incomplete"),
        "success": rate([label(r) == "correct" for r in valid]),
        "sar": rate(stale), "sar_lo": lo, "sar_hi": hi, "n_changed": len(changed),
        "sar_no_ties": rate([label(r) == "stale" for r in changed if not tie(r)]),
        "recall5": rate([bool(r.get("latest_in_prompt")) for r in valid]),
        "wrong": len(wrong),
        **{f"lab_{k}": sum(1 for r in valid if label(r) == k)
           for k in ("stale", "someone_else", "wrong_context", "other", "incomplete")},
        **{f"stage_{c}": sum(1 for r in wrong if cause(r) == c) for c in CAUSES},
        "tokens_write": rate([r.get("tokens_write", 0) for r in valid]),
        "tokens_act": rate([r.get("tokens_act", 0) for r in valid]),
        "seconds": rate([r["seconds"] for r in recs]),
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired 0/1 outcomes."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n10, n01, min(1.0, p)


def paired_diff_ci(a, b, n=5000, seed=0):
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = sorted(sum(a[i] - b[i] for i in s) / len(a) for s in (rng.choices(idx, k=len(a)) for _ in range(n)))
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def stale_by_scenario(recs, change):
    return {r["scenario"]: int(label(r) == "stale") for r in recs if r["change_type"] == change and not r.get("error")}


def tests(results):
    """H1a: conflict-aware vs append-all within each kind of change.
    H1b: overwrite vs conflict-aware (one explicit); overwrite vs each other policy (implicit)."""
    plan = [("H1a", "conflict_aware", "append_all", ch) for ch in ("one_explicit", "multiple", "implicit")]
    plan += [("H1b", "overwrite", "conflict_aware", "one_explicit")]
    plan += [("H1b", "overwrite", p, "implicit") for p in ("append_all", "recency", "conflict_aware")]
    rows = []
    for h, x, y, ch in plan:
        if x not in results or y not in results:
            continue
        sx, sy = stale_by_scenario(results[x], ch), stale_by_scenario(results[y], ch)
        ids = sorted(set(sx) & set(sy))
        a, b = [sx[i] for i in ids], [sy[i] for i in ids]
        n10, n01, p = mcnemar(a, b)
        lo, hi = paired_diff_ci(a, b) if ids else (float("nan"), float("nan"))
        rows.append({"hypothesis": h, "a": x, "b": y, "change": ch, "n": len(ids),
                     "sar_a": rate(a), "sar_b": rate(b), "diff": rate(a) - rate(b) if ids else float("nan"),
                     "diff_lo": lo, "diff_hi": hi, "a_only_stale": n10, "b_only_stale": n01, "p": p})
    # Holm correction across this model's tests
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    return rows


def analyse_model(folder, out):
    results = {c: load_condition(folder, c) for c in CONDITIONS}
    results = {c: r for c, r in results.items() if r}
    out.mkdir(parents=True, exist_ok=True)
    summary = [{"condition": c, **stats(r)} for c, r in results.items()]
    write_csv(out / "summary.csv", summary)
    write_csv(out / "by_change.csv", [{"condition": c, "change": ch, **stats([r for r in recs if r["change_type"] == ch])}
                                      for c, recs in results.items() for ch in CHANGES])
    write_csv(out / "by_competing.csv", [{"condition": c, "competing": n, **stats([r for r in recs if r.get("n_competing") == n])}
                                         for c, recs in results.items() for n in LEVELS])
    write_csv(out / "by_type.csv", [{"condition": c, "type": t, **stats([r for r in recs if r["attribute"] == t])}
                                    for c, recs in results.items() for t in TYPES])
    write_csv(out / "tests.csv", tests(results))
    return results, {row["condition"]: row for row in summary}


def main_table(models, out):
    lines = []
    for c in CONDITIONS:
        cells = [NAMES[c]]
        for _, summ in models:
            s = summ.get(c)
            if s is None:
                cells += ["--", "--", "--"]
                continue
            cells += [pct(s["success"]), f"{pct(s['sar'])} [{pct(s['sar_lo'])}, {pct(s['sar_hi'])}]",
                      "--" if c == "full_context" else pct(s["recall5"])]
        lines.append(" & ".join(cells) + r" \\")
    (out / "main_table.tex").write_text("\n".join(lines) + "\n")


def fig_change(models, out):
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 2.5), sharey=True, squeeze=False)
    for ax, (name, results) in zip(axes[0], models):
        conds = [c for c in CONDITIONS if c in results]
        width = 0.8 / len(conds)
        for j, c in enumerate(conds):
            vals = [100 * stats([r for r in results[c] if r["change_type"] == ch])["sar"] for ch in CHANGES[1:]]
            ax.bar([i + j * width for i in range(3)], vals, width, label=NAMES[c], color=COLORS[c])
        ax.set_xticks([i + width * (len(conds) - 1) / 2 for i in range(3)], [CHANGE_NAMES[ch] for ch in CHANGES[1:]])
        ax.set_title(name)
        ax.set_ylabel("Stale-action rate (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_change.pdf")
    plt.close(fig)


def fig_competing(models, out):
    fig, axes = plt.subplots(2, len(models), figsize=(6.5 * len(models), 4.2), sharex=True, squeeze=False)
    for col, (name, results) in enumerate(models):
        for c in [c for c in CONDITIONS if c in results]:
            by = [stats([r for r in results[c] if r.get("n_competing") == n]) for n in LEVELS]
            axes[0][col].plot(LEVELS, [100 * s["sar"] for s in by], marker="o", label=NAMES[c], color=COLORS[c])
            if c != "full_context":
                axes[1][col].plot(LEVELS, [100 * s["recall5"] for s in by], marker="o", color=COLORS[c])
        axes[0][col].set_title(name)
        axes[0][col].set_ylabel("Stale-action rate (%)")
        axes[1][col].set_ylabel("Latest-fact recall@5 (%)")
        axes[1][col].set_xlabel("Competing memories")
        axes[1][col].set_xticks(LEVELS)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_competing.pdf")
    plt.close(fig)


def fig_stages(models, out):
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, (name, results) in zip(axes[0], models):
        conds = [c for c in CONDITIONS if c in results]
        bottom = [0] * len(conds)
        for stage in CAUSES:
            vals = [stats(results[c])[f"stage_{stage}"] for c in conds]
            ax.bar(range(len(conds)), vals, bottom=bottom, label=stage, color=STAGE_COLORS[stage])
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(range(len(conds)), [NAMES[c] for c in conds], rotation=20, fontsize=8)
        ax.set_title(name)
        ax.set_ylabel("Wrong bookings")
    axes[0][0].legend(fontsize=8, frameon=False, title="Latest preference lost at")
    fig.tight_layout()
    fig.savefig(out / "fig_stages.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tables, tests and figures from saved records.")
    parser.add_argument("folder", help="results/main or results/pilot")
    folder = Path(parser.parse_args().folder)
    out = Path("analysis") / folder.name
    models = []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        results, summ = analyse_model(sub, out / sub.name)
        pretty = "Gemini 3.5 Flash-Lite" if "gemini" in sub.name else "Qwen3.5-9B" if "qwen" in sub.name else sub.name
        models.append((pretty, results, summ))
        print(f"{sub.name}: " + ", ".join(f"{c} success {pct(s['success'])} SAR {pct(s['sar'])}" for c, s in summ.items()))
    main_table([(n, s) for n, _, s in models], out)
    fig_change([(n, r) for n, r, _ in models], out)
    fig_competing([(n, r) for n, r, _ in models], out)
    fig_stages([(n, r) for n, r, _ in models], out)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
