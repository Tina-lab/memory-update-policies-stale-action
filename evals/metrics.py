"""Metrics from saved records (FP2 section 4.5). No model calls."""
import random

from evals.checks import CAUSES, cause, label, tie


def rate(flags):
    return sum(flags) / len(flags) if flags else float("nan")


def bootstrap_ci(values, n=5000, seed=0):
    """95% interval for a mean, resampling the per-scenario values with replacement."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def summary(records):
    """The FP2 metrics for one set of records (one condition, or one cell)."""
    valid = [r for r in records if not r.get("error")]
    changed = [r for r in valid if r["change_type"] != "none"]
    wrong = [r for r in valid if label(r) != "correct"]
    stale_flags = [label(r) == "stale" for r in changed]
    untied = [r for r in changed if not tie(r)]
    return {
        "runs": len(records),
        "errors": len(records) - len(valid),
        "success": rate([label(r) == "correct" for r in valid]),
        "sar": rate(stale_flags),
        "sar_ci": bootstrap_ci([float(x) for x in stale_flags]),
        "sar_no_ties": rate([label(r) == "stale" for r in untied]),
        "stored": rate([bool(r.get("latest_stored")) for r in valid if r.get("latest_stored") is not None]),
        "recall5": rate([bool(r.get("latest_in_prompt")) for r in valid]),
        "use_share": rate([cause(r) == "use" for r in wrong]),
        "causes": {c: sum(1 for r in wrong if cause(r) == c) for c in CAUSES},
        "wrong": len(wrong),
        "tokens": rate([r.get("tokens_write", 0) + r.get("tokens_act", 0) for r in valid]),
        "seconds": rate([r["seconds"] for r in records]),
    }
