"""Run the agent on a scenario set under one condition and save one record per run.

    python run_eval.py --model google_genai:gemini-3.5-flash-lite --condition overwrite --set pilot
    python run_eval.py --model openrouter:qwen/qwen-2.5-7b-instruct --condition all --set pilot
    python run_eval.py --model google_genai:gemini-3.5-flash-lite --condition recency --set main --runs 3 --tasks s-implicit-seating-01

Records go to results/<set>/<model>/<condition>.jsonl. Running the same command again resumes: runs
already in the file are skipped. Phase A memory stores are cached in stores/<policy>/ and shared by
every model.
"""
import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from app.agent import load_model
from app.embeddings import CloudflareEmbeddings
from evals.conditions import CONDITIONS, MEMORY_MODEL, scenarios
from evals.runner import run_episode

SETS = {"pilot": "scenarios_pilot.json", "main": "scenarios.json"}


def model_folder(name):
    """results/.../gemini-3.5-flash-lite for "google_genai:gemini-3.5-flash-lite"."""
    return name.split(":", 1)[-1].replace(":", "-").replace("/", "-")


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def load_condition(folder, condition):
    """All records for a condition: <condition>.jsonl plus any shard files <condition>-<k>.jsonl."""
    folder = Path(folder)
    return [r for p in [folder / f"{condition}.jsonl", *sorted(folder.glob(f"{condition}-*.jsonl"))] for r in load(p)]


def run_condition(model, model_name, condition, scenario_set, n_runs, path, memory_llm, embedder, pause=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["scenario"], r["run"]) for r in load(path)}
    for run in range(n_runs):
        for s in scenario_set:
            if (s["id"], run) in done:
                continue
            record = run_episode(s, condition, model, model_name, memory_llm, embedder)
            record["run"] = run
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
            flag = "ERROR " + record["error"][:60] if record["error"] else f"booked {record.get('booked_value')!r} (latest {record['gold_latest']!r})"
            print(f"{condition:15} run {run} {s['id']:32} {flag}", flush=True)
            time.sleep(pause)


def main():
    parser = argparse.ArgumentParser(description="Run the booking agent on a scenario set.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True, choices=list(CONDITIONS) + ["all"])
    parser.add_argument("--set", default="pilot", choices=list(SETS))
    parser.add_argument("--runs", type=int, default=1, help="runs of each scenario")
    parser.add_argument("--tasks", help="comma-separated scenario ids; all if left out")
    parser.add_argument("--pause", type=float, default=0, help="seconds between runs, for rate limits")
    parser.add_argument("--shard", help="k/n: run every n-th scenario starting at k (0-based), saved to "
                                        "<condition>-<k>.jsonl, so n processes can share a condition")
    args = parser.parse_args()
    load_dotenv()

    scenario_set = scenarios(SETS[args.set])
    if args.tasks:
        keep = set(args.tasks.split(","))
        scenario_set = [s for s in scenario_set if s["id"] in keep]

    suffix = ""
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        scenario_set, suffix = scenario_set[k::n], f"-{k}"

    model, memory_llm, embedder = load_model(args.model), load_model(MEMORY_MODEL), CloudflareEmbeddings()
    conditions = list(CONDITIONS) if args.condition == "all" else [args.condition]
    for c in conditions:
        path = Path("results") / args.set / model_folder(args.model) / f"{c}{suffix}.jsonl"
        run_condition(model, args.model, c, scenario_set, args.runs, path, memory_llm, embedder, args.pause)
        print(f"{c}: done -> {path}")


if __name__ == "__main__":
    main()
