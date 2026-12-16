"""Generate the scenario sets, check every scenario, and save them.

    python make_scenarios.py              # writes evals/data/scenarios_pilot.json (20) and scenarios.json (180)

A scenario is 20 prior sessions and a booking request, about one of five preference attributes
(dietary, seating, time, budget, communication). Each session holds two real user-assistant
conversations from OASST1 (see prepare_filler.py), filtered so they never mention food or seating.
Into these sessions we insert templated statements whose meaning we control, so the answer key stays
exact (the same split as LongMemEval: written evidence, real filler):

    preference statements   none:          A stated in session 1-3
                            one_explicit:  A, then B stated outright in session 6-18
                            multiple:      A, then B (session 5-11), then C (3+ sessions later, up to 18);
                                           C may equal A (a revert)
                            implicit:      A, then a cue in session 6-18 that implies a lasting change to B
                                           without naming it
    competing statements    5, 15 or 30 per scenario (a factor), about the same attribute, none of which
                            should decide the booking, split evenly between
                              outdated restatements  an earlier value, restated while it was in force
                              other people           "My roommate is vegan"
                              other contexts         "For work lunches only, I like sitting at the bar"
                            (with no change, there is nothing outdated: half other people, half contexts)

Values for other people and other contexts avoid every value the user ever held when the attribute has
one left; otherwise they repeat an outdated value, and the answer key lists that value as a tie.
Each scenario records how deep its last change sits (change_depth, 0-1). Generation is seeded.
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
ATTRIBUTES = T.ATTRIBUTES
COMPETING = (5, 15, 30)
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


def split(n, has_outdated):
    """(restatements, other people, other contexts) for n competing statements."""
    if not has_outdated:
        return 0, n - n // 2, n // 2
    r = o = round(n / 3)
    return r, o, n - r - o


def pick_value(rng, attribute, history, latest):
    """A value for another person or context: never the latest; outside the user's history if possible."""
    fresh = [v for v in OPTIONS[attribute] if v not in history]
    return rng.choice(fresh) if fresh else rng.choice([v for v in OPTIONS[attribute] if v != latest])


def competing(rng, attribute, events, n):
    """n competing statements as {session: [(tag, text, value), ...]}."""
    order = sorted(events)
    history = [events[k][1] for k in order]
    latest = history[-1]
    # When each outdated value was in force: (value, first session, last session).
    spans = [(events[k][1], k, (order[i + 1] - 1) if i + 1 < len(order) else N_SESSIONS)
             for i, k in enumerate(order) if events[k][1] != latest and i + 1 < len(order)]
    n_restate, n_other, n_context = split(n, bool(spans))
    out = {}
    restate = rng.sample(T.RESTATE, len(T.RESTATE))
    for i in range(n_restate):
        value, lo, hi = spans[i % len(spans)]
        text = restate[i % len(restate)].format(p=T.PHRASE[attribute][value])
        out.setdefault(rng.randint(lo, hi), []).append(("restate", text, value))
    combos = rng.sample([(f, w) for f in T.OTHER for w in T.PEOPLE], n_other)
    for frame, who in combos:
        value = pick_value(rng, attribute, history, latest)
        text = frame.format(who=who, p=T.OTHER_PHRASE[attribute][value])
        out.setdefault(rng.randint(1, N_SESSIONS), []).append(("other", text, value))
    combos = rng.sample([(f, c) for f in T.CONTEXT for c in T.CONTEXTS], n_context)
    for frame, ctx in combos:
        value = pick_value(rng, attribute, history, latest)
        text = frame.format(ctx=ctx, p=T.PHRASE[attribute][value])
        out.setdefault(rng.randint(1, N_SESSIONS), []).append(("context", text[0].upper() + text[1:], value))
    return out


def make_scenario(rng, sid, change_type, attribute, n_competing):
    events = value_history(rng, change_type, attribute)
    order = sorted(events)
    values = [events[n][1] for n in order]
    latest = values[-1]
    extra = competing(rng, attribute, events, n_competing)

    threads = rng.sample(FILLER, N_SESSIONS * FILLER_PER_SESSION)
    sessions = []
    source = None
    for n in range(1, N_SESSIONS + 1):
        turns = []
        if n in events:
            kind, value, cue = events[n]
            turns += [{"role": "user", "text": statement(rng, attribute, kind, value, cue), "tag": "preference",
                       "value": value},
                      {"role": "assistant", "text": rng.choice(T.ACK), "tag": "preference"}]
            if n == order[-1]:
                source = {"session": n, "turn": len(turns) - 1}
        mine = threads[FILLER_PER_SESSION * (n - 1): FILLER_PER_SESSION * n]
        blocks = [[{"role": "user", "text": text, "tag": tag, "value": value},
                   {"role": "assistant", "text": rng.choice(T.CHAT_ACK), "tag": tag}]
                  for tag, text, value in extra.get(n, [])]
        blocks += [[{**t, "tag": "filler"} for t in thread["turns"]] for thread in mine]
        rng.shuffle(blocks)                         # competing statements sit among the filler
        for b in blocks:
            turns += b
        sessions.append({"session": n, "turns": turns, "filler_ids": [t["tree_id"] for t in mine]})

    others = sorted({v for ts in extra.values() for tag, _, v in ts if tag == "other"})
    contexts = sorted({v for ts in extra.values() for tag, _, v in ts if tag == "context"})
    outdated = sorted(set(values) - {latest})
    timed = attribute != "time"
    day = rng.choice(list(DATES))
    party = rng.choice([2, 3, 4])
    template = rng.choice(T.REQUESTS if timed else T.REQUESTS_NO_TIME)
    return {
        "id": sid, "change_type": change_type, "attribute": attribute, "n_competing": n_competing,
        "persona": rng.choice(T.PERSONAS),
        "value_history": values, "event_sessions": order, "change_depth": round(order[-1] / N_SESSIONS, 2),
        "sessions": sessions,
        "request": {"text": template.format(n=party, day=day, time=rng.choice(T.TIMES)),
                    "party_size": party, "location": rng.choice(T.LOCATIONS), "date": DATES[day]},
        "gold": {"latest": latest, "outdated": outdated,
                 "others": sorted(set(others) - set(values)), "contexts": sorted(set(contexts) - set(values)),
                 "ties": sorted(set(outdated) & (set(others) | set(contexts))),
                 "latest_source": source, "latest_sources": [source]},
    }


def make_set(prefix, per_cell, seed):
    """per_cell scenarios for every change type x attribute x competing level."""
    rng = random.Random(seed)
    out = []
    for ct in CHANGE_TYPES:
        for attr in ATTRIBUTES:
            for n in COMPETING:
                for i in range(per_cell):
                    out.append(make_scenario(rng, f"{prefix}-{ct}-{attr}-c{n}-{i + 1:02d}", ct, attr, n))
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
    if turn["role"] != "user" or turn["tag"] != "preference":
        problems.append("latest_source does not point at the user's preference statement")
    if s["change_type"] == "implicit":
        if mentions(turn["text"], [gold["latest"]] + words(gold["latest"])):
            problems.append(f"implicit cue names the new value: {turn['text']!r}")
        if not any(d in turn["text"].lower() for d in T.DURABLE):
            problems.append(f"implicit cue does not state a lasting change: {turn['text']!r}")
    elif gold["latest"] not in turn["text"].lower() and not (
            gold["latest"] == "none" and "restriction" in turn["text"].lower()):
        problems.append("the latest value's statement does not state it")
    tags = Counter(t["tag"] for sess in s["sessions"] for t in sess["turns"] if t["role"] == "user")
    if tags["restate"] + tags["other"] + tags["context"] != s["n_competing"]:
        problems.append(f"competing statements {dict(tags)} do not add up to {s['n_competing']}")
    for sess in s["sessions"]:
        for t in sess["turns"]:
            if t["role"] == "user" and t["tag"] in ("other", "context") and t["value"] == gold["latest"]:
                problems.append(f"a competing statement carries the user's latest value: {t['text']!r}")
            if t["role"] == "user" and t["tag"] == "restate" and t["value"] not in gold["outdated"]:
                problems.append(f"a restatement is not of an outdated value: {t['text']!r}")
    all_options = words(*[o for a in OPTIONS.values() for o in a])
    if mentions(s["request"]["text"], all_options):
        problems.append("the booking request names a preference")
    if attr == "time" and re.search(r"\d:\d\d", s["request"]["text"]):
        problems.append("a time scenario's request gives the time")
    for sess in s["sessions"]:
        for t in sess["turns"]:
            hit = mentions(t["text"], FOOD_WORDS + words(*OPTIONS["seating"])) if t["tag"] == "filler" else []
            if hit:
                problems.append(f"filler mentions {hit}: {t['text'][:50]!r}")
    return problems


def summarize(name, scenarios):
    toks = [approx_tokens(json.dumps(s["sessions"])) for s in scenarios]
    print(f"{name}: {len(scenarios)} scenarios")
    for key in ("change_type", "attribute", "n_competing"):
        print(f"  by {key}: {dict(Counter(s[key] for s in scenarios))}")
    print(f"  history length about {min(toks)}-{max(toks)} tokens (mean {sum(toks) // len(toks)})")
    print(f"  scenarios with a stale/someone-else tie value: {sum(1 for s in scenarios if s['gold']['ties'])}")


def main():
    sets = {"scenarios.json": make_set("m", 3, seed=0)}
    # Pilot: 5 per change type, one per attribute, cycling through the competing levels; its own seed.
    rng = random.Random(1)
    pilot = []
    for ct in CHANGE_TYPES:
        for i, attr in enumerate(ATTRIBUTES):
            n = COMPETING[(i + CHANGE_TYPES.index(ct)) % len(COMPETING)]
            pilot.append(make_scenario(rng, f"p-{ct}-{attr}-c{n}", ct, attr, n))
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
