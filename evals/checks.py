"""The rule-based evaluator: labels a saved record. No model calls, no judgment.

    label(record)  -> "correct" | "stale" | "someone_else" | "wrong_context" | "other" | "incomplete" | "error"

    stale:          booked a value the user held earlier (the outdated preference)
    someone_else:   booked a preference of another person the user mentioned, e.g. the roommate's diet
    wrong_context:  booked a preference the user limited to another context, e.g. "for work lunches only"
    other:          booked a value that was never mentioned for anyone

    tie(record)    -> True when the booked value is both outdated and someone else's or another
                      context's, so "stale" and the other label are equally defensible (FP3 hand check)

    cause(record)  -> None for correct or error runs, else the first stage the latest preference
                      failed to pass:
        extraction  the extractor never wrote a note from the turn that states it      (M1)
        update      a note was written, but the policy dropped or replaced it           (M2)
        retrieval   it is stored, but not among the notes shown to the agent            (M3)
        use         the agent saw it and still booked something else                    (M4)
    Full-context has no memory pipeline, so its failures are always "use". Records saved before the
    extraction and update stages were logged (FP3) can only be "retrieval" or "use".
"""
CAUSES = ("extraction", "update", "retrieval", "use")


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
    if v in record.get("gold_contexts", []):
        return "wrong_context"             # acted on a preference meant for another context
    return "other"                         # wrong, and never mentioned for anyone


def tie(record):
    return label(record) == "stale" and record.get("booked_value") in record.get("gold_ties", [])


def cause(record):
    if label(record) in ("correct", "error"):
        return None
    if record.get("latest_extracted") is False:
        return "extraction"
    if record.get("latest_stored") is False:
        return "update"
    return "use" if record.get("latest_in_prompt") else "retrieval"
