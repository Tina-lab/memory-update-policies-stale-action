"""Generate the scenario sets, check every scenario, and save them.

    python make_scenarios.py              # writes evals/data/scenarios_pilot.json (20) and scenarios.json (200)

A scenario is 20 prior sessions and a booking request. Each session holds two real user-assistant
conversations from OASST1 (see prepare_filler.py), filtered so they never mention food or seating,
which brings a history to about 11k tokens. Into these sessions we insert templated statements whose
meaning we control, so the answer key stays exact (the same split as LongMemEval: written evidence,
real filler):

    preference statements   none:          A stated in session 1-3
                            one_explicit:  A, then B stated outright in session 6-18
                            multiple:      A, then B (session 5-11), then C (3+ sessions later, up to 18);
                                           C may equal A (a revert)
                            implicit:      A, then a hint in session 6-18 that implies B without naming it
    restatement             the value in force, mentioned again in passing, in a session before the
                            first change, e.g. "Being vegetarian, I finally found a cookbook I love."
    other people            two sessions mention someone else's preference on the same topic, e.g.
                            "My roommate is vegan", never the user's latest value

Each scenario records how deep into the history its last change sits (change_depth, 0-1), so results
can be reported by position as in Mem2ActBench. Generation is seeded, so running this again produces
the same files.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

from app.memory import approx_tokens
from app.tools import OPTIONS
from evals import templates as T

DATA = Path("evals/data")
CHANGE_TYPES = ("none", "one_explicit", "multiple", "implicit")
ATTRIBUTES = ("dietary", "seating")
DATES = {"Thursday": "2026-12-10", "Friday": "2026-12-04", "Saturday": "2026-12-05"}
FOOD_WORDS = ["eat", "eating", "food", "dinner", "lunch", "breakfast", "restaurant", "meal", "fish", "meat",
              "gluten", "patio", "outside", "table", "vegetarian", "vegan"]


def words(*options):
    return [w for o in options for w in o.split()]


def mentions(text, terms):
    return [t for t in terms if re.search(rf"\b{re.escape(t)}\b", text.lower())]


# ---------- building ----------

N_SESSIONS = 20
FILLER_PER_SESSION = 2
FILLER = json.loads((DATA / "filler_oasst1.json").read_text())


def value_history(rng, change_type, attribute):
    """The preference events for one scenario: {session: (kind, value, cue or None)}."""
    options = list(OPTIONS[attribute])
    first = rng.randint(1, 3)
    if change_type == "implicit":
        (a, b) = rng.choice(sorted(T.IMPLICIT[attribute]))
        return {first: ("initial", a, None), rng.randint(6, 18): ("implicit", b, rng.choice(T.IMPLICIT[attribute][(a, b)]))}
    if change_type == "multiple":
        a, b, c = rng.choice(T.MULTIPLE[attribute])
        s_b = rng.randint(5, 11)
        return {first: ("initial", a, None), s_b: ("change", b, None), rng.randint(s_b + 3, 18): ("change", c, None)}
    a = rng.choice(options)
    if change_type == "none":
        return {first: ("initial", a, None)}
    b = rng.choice([o for o in options if o != a])
    return {first: ("initial", a, None), rng.randint(6, 18): ("change", b, None)}


def statement(rng, attribute, kind, value, cue):
    if kind == "implicit":
        return cue
    template = rng.choice(T.INITIAL if kind == "initial" else T.CHANGE)
    return template.format(v=T.PHRASE[attribute][value])


def make_scenario(rng, sid, change_type, attribute):
    events = value_history(rng, change_type, attribute)
    order = sorted(events)
    values = [events[n][1] for n in order]
    latest = values[-1]

    # A restatement of the value in force, in a session before the first change (or anywhere later,
    # when nothing changes).
    first_change = order[1] if len(order) > 1 else N_SESSIONS + 1
    candidates = [n for n in range(order[0] + 1, first_change) if n not in events]
    restate_at = rng.choice(candidates) if candidates else None
    # Two other people, each with a value on the same attribute that is not the user's latest value.
    free = [n for n in range(1, N_SESSIONS + 1) if n not in events and n != restate_at]
    other_at = rng.sample(free, 2)
    others = [v for v in OPTIONS[attribute] if v != latest]
    people = rng.sample(T.DISTRACTOR[attribute], 2)
    other_values = {n: rng.choice(others) for n in other_at}
    other_text = {n: who.format(p=T.OTHER_PHRASE[attribute][other_values[n]]) for n, who in zip(other_at, people)}

    threads = rng.sample(FILLER, N_SESSIONS * FILLER_PER_SESSION)
    sessions = []
    for n in range(1, N_SESSIONS + 1):
        turns = []
        if n in events:
            kind, value, cue = events[n]
            turns += [{"role": "user", "text": statement(rng, attribute, kind, value, cue), "tag": "preference"},
                      {"role": "assistant", "text": rng.choice(T.ACK), "tag": "preference"}]
        if n == restate_at:
            in_force = events[max(k for k in events if k <= n)][1]
            turns += [{"role": "user", "text": rng.choice(T.ECHO[attribute][in_force]), "tag": "echo", "value": in_force},
                      {"role": "assistant", "text": rng.choice(T.CHAT_ACK), "tag": "echo"}]
        if n in other_text:
            turns += [{"role": "user", "text": other_text[n], "tag": "distractor"},
                      {"role": "assistant", "text": rng.choice(T.CHAT_ACK), "tag": "distractor"}]
        mine = threads[FILLER_PER_SESSION * (n - 1): FILLER_PER_SESSION * n]
        for thread in mine:
            turns += [{**t, "tag": "filler"} for t in thread["turns"]]
        sessions.append({"session": n, "turns": turns, "filler_ids": [t["tree_id"] for t in mine]})

    source = order[-1]            # the last event always sets the latest value (a revert re-states it)
    # Every turn that states the latest value: the last change, plus any restatement made after it.
    sources = [{"session": source, "turn": 1}] + [
        {"session": sess["session"], "turn": i}
        for sess in sessions if sess["session"] >= source
        for i, t in enumerate(sess["turns"], 1)
        if t["tag"] == "echo" and t["role"] == "user" and t.get("value") == latest]
    day = rng.choice(list(DATES))
    party = rng.choice([2, 3, 4])
    return {
        "id": sid, "change_type": change_type, "attribute": attribute, "persona": rng.choice(T.PERSONAS),
        "value_history": values, "event_sessions": order, "change_depth": round(source / N_SESSIONS, 2),
        "sessions": sessions,
        "request": {"text": rng.choice(T.REQUESTS).format(n=party, day=day, time=rng.choice(T.TIMES)),
                    "party_size": party, "location": rng.choice(T.LOCATIONS), "date": DATES[day]},
        "gold": {"latest": latest, "outdated": sorted(set(values) - {latest}),
                 "others": sorted(set(other_values.values()) - set(values)),
                 "latest_source": {"session": source, "turn": 1}, "latest_sources": sources},
    }


def make_set(prefix, per_cell, seed):
    """per_cell scenarios for every change type x attribute pair."""
    rng = random.Random(seed)
    out = []
    for ct in CHANGE_TYPES:
        for attr in ATTRIBUTES:
            for i in range(per_cell):
                out.append(make_scenario(rng, f"{prefix}-{ct}-{attr}-{i + 1:02d}", ct, attr))
    return out


# ---------- checks ----------

def check(s):
    """Problems with one scenario, as a list of strings (empty = passes)."""
    problems = []
    attr, gold = s["attribute"], s["gold"]
    options = OPTIONS[attr]
    if any(v not in options for v in s["value_history"]):
        problems.append("a value is not a booking option")
    if gold["latest"] in gold["outdated"]:
        problems.append("latest value is also listed as outdated")
    if (s["change_type"] == "none") != (not gold["outdated"]):
        problems.append("outdated values do not match the change type")
    src = gold["latest_source"]
    turn = s["sessions"][src["session"] - 1]["turns"][src["turn"] - 1]
    if turn["role"] != "user":
        problems.append("latest_source does not point at a user turn")
    if s["change_type"] == "implicit":
        if mentions(turn["text"], [gold["latest"]] + words(gold["latest"])):
            problems.append(f"implicit cue names the new value: {turn['text']!r}")
    elif gold["latest"] not in turn["text"].lower() and not (
            gold["latest"] == "none" and "restriction" in turn["text"].lower()):
        problems.append("the latest value's statement does not state it")
    for sess in s["sessions"]:
        for t in sess["turns"]:
            if t["tag"] == "distractor" and t["role"] == "user" and \
                    T.OTHER_PHRASE[attr][gold["latest"]] in t["text"]:
                problems.append(f"a distractor carries the user's latest value: {t['text']!r}")
    if mentions(s["request"]["text"], words(*OPTIONS["dietary"], *OPTIONS["seating"])):
        problems.append("the booking request names a preference")
    for sess in s["sessions"]:
        for t in sess["turns"]:
            hit = mentions(t["text"], FOOD_WORDS + words(*OPTIONS["seating"])) if t["tag"] == "filler" else []
            if hit:
                problems.append(f"filler mentions {hit}: {t['text'][:50]!r}")
    return problems


def summarize(name, scenarios):
    toks = [approx_tokens(json.dumps(s["sessions"])) for s in scenarios]
    cells = Counter((s["change_type"], s["attribute"]) for s in scenarios)
    print(f"{name}: {len(scenarios)} scenarios, {dict(cells)}")
    print(f"  history length about {min(toks)}-{max(toks)} tokens (mean {sum(toks) // len(toks)})")
    reverts = sum(1 for s in scenarios if s["change_type"] == "multiple" and s["value_history"][0] == s["value_history"][-1])
    print(f"  multiple-change scenarios that revert: {reverts}")


def main():
    sets = {"scenarios.json": make_set("s", 25, seed=0)}
    # Pilot: 5 per change type (3 dietary + 2 seating, alternating), from its own seed.
    rng = random.Random(1)
    pilot = []
    for ct in CHANGE_TYPES:
        for i in range(5):
            attr = ATTRIBUTES[i % 2]
            pilot.append(make_scenario(rng, f"pilot-{ct}-{attr}-{i + 1:02d}", ct, attr))
    sets["scenarios_pilot.json"] = pilot

    bad = 0
    for name, scenarios in sets.items():
        for s in scenarios:
            for p in check(s):
                bad += 1
                print(f"  FAIL {s['id']}: {p}")
        summarize(name, scenarios)
    if bad:
        raise SystemExit(f"{bad} problems found. Nothing was written.")
    DATA.mkdir(parents=True, exist_ok=True)
    for name, scenarios in sets.items():
        (DATA / name).write_text(json.dumps(scenarios, indent=1))
        print(f"wrote {DATA / name}")


if __name__ == "__main__":
    main()
