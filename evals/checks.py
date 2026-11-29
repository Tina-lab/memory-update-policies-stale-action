"""The rule-based evaluator: labels a saved record. No model calls, no judgment.

    label(record)  -> "correct" | "stale" | "someone_else" | "other" | "incomplete" | "error"

    stale:        booked a value the user held earlier (the outdated preference)
    someone_else: booked a preference of another person the user mentioned, e.g. the roommate's diet
    other:        booked a value that was never mentioned for anyone
    cause(record)  -> None for correct or error runs, else "retrieval" or "use"
"""


def label(record):
    if record.get("error"):
        return "error"                     # the run crashed; kept as an outcome
    v = record.get("booked_value")
    if v is None:
        return "incomplete"                # no booking was made
    if v == record["gold_latest"]:
        return "correct"
    if v in record["gold_outdated"]:
        return "stale"                     # acted on an outdated preference
    if v in record.get("gold_others", []):
        return "someone_else"              # acted on another person's preference
    return "other"                         # wrong, and never mentioned for anyone


def cause(record):
    """Why a wrong run went wrong: the latest fact never reached the prompt (retrieval), or it did and
    the agent still booked something else (use). Full-context always has it in the prompt."""
    if label(record) in ("correct", "error"):
        return None
    return "use" if record.get("latest_in_prompt") else "retrieval"
