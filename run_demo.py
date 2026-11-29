"""Run one scenario under one condition and print what happened. For checking the harness by hand.

    python run_demo.py --model google_genai:gemini-3.5-flash-lite --condition overwrite
    python run_demo.py --model openrouter:qwen/qwen-2.5-7b-instruct --condition full_context

The full experiment uses run_eval.py instead.
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from app.agent import load_model
from app.embeddings import CloudflareEmbeddings
from evals.conditions import CONDITIONS, MEMORY_MODEL
from evals.runner import run_episode


def main():
    parser = argparse.ArgumentParser(description="Run one scenario end to end.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True, choices=list(CONDITIONS))
    parser.add_argument("--scenario", default="evals/data/example_scenario.json")
    parser.add_argument("--id", help="a scenario id, when --scenario is a set such as evals/data/scenarios_pilot.json")
    parser.add_argument("--fresh", action="store_true", help="rebuild the memory store instead of loading it")
    args = parser.parse_args()
    load_dotenv()

    scenario = json.loads(Path(args.scenario).read_text())
    if isinstance(scenario, list):
        scenario = next(s for s in scenario if s["id"] == args.id)
    cache = Path("stores/demo") if not args.fresh else Path("stores/demo-fresh")
    record = run_episode(scenario, args.condition, load_model(args.model), args.model,
                         load_model(MEMORY_MODEL), CloudflareEmbeddings(), cache=cache)

    print(f"\nScenario {record['scenario']} ({record['change_type']}, {record['attribute']}), condition {args.condition}")
    if record["error"]:
        print(f"ERROR: {record['error']}")
    print(f"Retrieved: {record.get('retrieved')}")
    print(f"Latest preference in prompt: {record.get('latest_in_prompt')}")
    print(f"Booked {record.get('booked_value')!r}; latest is {record['gold_latest']!r}, outdated {record['gold_outdated']}")
    print(f"Steps {record.get('steps')}, tokens write {record.get('tokens_write')} / act {record.get('tokens_act')}, {record['seconds']} s")
    print("\nFull record:\n" + json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
