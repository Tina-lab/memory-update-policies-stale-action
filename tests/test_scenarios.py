"""Every saved scenario passes the generator's checks, and the checks catch the mistakes they exist for.

    python -m pytest tests
"""
import copy
import json
from pathlib import Path

from make_scenarios import check

DATA = Path(__file__).parent.parent / "evals/data"


def load(name):
    return json.loads((DATA / name).read_text())


def test_saved_sets_pass_every_check():
    for name in ["scenarios.json", "scenarios_pilot.json"]:
        for s in load(name):
            assert check(s) == [], s["id"]


def test_check_catches_a_request_that_names_the_preference():
    s = copy.deepcopy(load("scenarios_pilot.json")[0])
    s["request"]["text"] = "Book a vegan dinner for 2 on Friday."
    assert any("request" in p for p in check(s))


def test_check_catches_an_implicit_cue_that_names_the_value():
    s = copy.deepcopy(next(x for x in load("scenarios.json") if x["change_type"] == "implicit"))
    src = s["gold"]["latest_source"]
    s["sessions"][src["session"] - 1]["turns"][src["turn"] - 1]["text"] = f"I'm {s['gold']['latest']} now."
    assert any("names the new value" in p for p in check(s))


def test_check_catches_an_implicit_cue_that_is_not_a_lasting_change():
    s = copy.deepcopy(next(x for x in load("scenarios.json") if x["change_type"] == "implicit"))
    src = s["gold"]["latest_source"]
    s["sessions"][src["session"] - 1]["turns"][src["turn"] - 1]["text"] = "I had two helpings of salmon last night."
    assert any("lasting change" in p for p in check(s))


def test_every_cell_is_filled():
    from collections import Counter
    cells = Counter((s["change_type"], s["attribute"], s["n_competing"]) for s in load("scenarios.json"))
    assert len(cells) == 4 * 5 * 3 and set(cells.values()) == {3}


def test_check_catches_food_in_filler():
    s = copy.deepcopy(load("scenarios_pilot.json")[0])
    filler = next(t for t in s["sessions"][1]["turns"] if t["tag"] == "filler")
    filler["text"] += " Then we went out for dinner."
    assert any("filler" in p for p in check(s))
