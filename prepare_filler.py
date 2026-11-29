"""Build the filler pool: real user-assistant conversations from OASST1, filtered so that none of them
says anything about food, eating out, or seating.

    python prepare_filler.py      # reads data_raw/oasst_ready.trees.jsonl.gz, writes evals/data/filler_oasst1.json

Source: OpenAssistant Conversations (OASST1), Kopf et al. 2023, https://huggingface.co/datasets/OpenAssistant/oasst1,
Apache License 2.0. File: 2023-04-12_oasst_ready.trees.jsonl.gz. Download it into data_raw/ first:

    curl -L -o data_raw/oasst_ready.trees.jsonl.gz \\
      https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz

Following Mem2ActBench, each tree becomes one linear thread by following the top-ranked assistant reply
(rank 0) at every step. We keep English threads with 2 to 6 messages, no deleted or failed-review
messages, at most 2,400 characters in all, and no food or seating words anywhere.
"""
import gzip
import json
import re
from pathlib import Path

RAW = Path("data_raw/oasst_ready.trees.jsonl.gz")
OUT = Path("evals/data/filler_oasst1.json")
MAX_CHARS = 2400
BANNED = ["eat", "eats", "eating", "ate", "food", "foods", "dinner", "lunch", "breakfast", "brunch", "meal", "meals",
          "restaurant", "restaurants", "cafe", "diner", "menu", "cook", "cooking", "recipe", "recipes", "bake",
          "diet", "dietary", "vegan", "vegetarian", "pescatarian", "meat", "fish", "chicken", "beef", "pork",
          "seafood", "gluten", "wheat", "dairy", "cheese", "egg", "eggs", "snack", "dessert", "pizza", "salad",
          "bar", "pub", "patio", "terrace", "indoor", "indoors", "outdoor", "outdoors", "outside", "seat", "seating", "table",
          "allergy", "allergic", "calories", "kitchen", "drink", "drinks"]
PATTERN = re.compile(r"\b(" + "|".join(BANNED) + r")\b", re.IGNORECASE)


def ok(msg):
    return msg.get("lang") == "en" and not msg.get("deleted") and msg.get("review_result") is not False


def rank0_path(root):
    """Root prompt, then the rank-0 assistant reply, then the first usable user follow-up, and so on."""
    path, node = [root], root
    while True:
        replies = [r for r in node.get("replies", []) if ok(r)]
        if not replies:
            return path
        if node["role"] == "prompter":
            nxt = min(replies, key=lambda r: r.get("rank") if r.get("rank") is not None else 99)
        else:
            nxt = replies[0]
        path.append(nxt)
        node = nxt


def main():
    pool, seen = [], 0
    with gzip.open(RAW, "rt") as f:
        for line in f:
            tree = json.loads(line)
            root = tree["prompt"]
            if not ok(root):
                continue
            seen += 1
            path = rank0_path(root)
            if path[-1]["role"] != "assistant":
                path = path[:-1]
            if not 2 <= len(path) <= 6:
                continue
            text = " ".join(m["text"] for m in path)
            if len(text) > MAX_CHARS or PATTERN.search(text):
                continue
            pool.append({"tree_id": tree["message_tree_id"],
                         "turns": [{"role": "user" if m["role"] == "prompter" else "assistant", "text": m["text"]}
                                   for m in path]})
    OUT.write_text(json.dumps(pool, indent=0))
    chars = [sum(len(t["text"]) for t in c["turns"]) for c in pool]
    print(f"{seen} English trees read, {len(pool)} threads kept -> {OUT}")
    print(f"thread length: mean {sum(chars) // len(chars)} chars (~{sum(chars) // len(chars) // 4} tokens), "
          f"turns: { {n: sum(1 for c in pool if len(c['turns']) == n) for n in range(2, 7)} }")


if __name__ == "__main__":
    main()
