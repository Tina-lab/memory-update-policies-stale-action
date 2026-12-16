"""Tests for the tools, the write policies and retrieval. No model calls: facts are written directly
and a word-hashing embedder stands in for Cloudflare.

    python -m pytest tests
"""
import hashlib
import json
from pathlib import Path

from app import tools
from app.memory import Decision, Fact, Store, apply_decision, overwrite, retrieve
from evals.runner import latest_in


def embed(text, dim=64):
    v = [0.0] * dim
    for word in text.lower().split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return v


def fact(i, text, session, attribute="dietary", value=None, turn=1):
    return Fact(id=f"f{i:03d}", attribute=attribute, value=value, text=text, session=session,
                sources=[[session, turn]], vector=embed(text))


# ---- tools ----

def test_search_covers_every_option():
    tools.reset()
    for d in tools.DIETARY:
        assert tools.search_restaurants.invoke({"location": "x", "date": tools.TODAY, "dietary": d})
    for s in tools.SEATING:
        assert tools.search_restaurants.invoke({"location": "x", "date": tools.TODAY, "seating": s})
    for p in tools.BUDGET:
        assert tools.search_restaurants.invoke({"location": "x", "date": tools.TODAY, "price_range": p})


def test_time_bands():
    assert [tools.time_band(t) for t in ("17:30", "18:00", "19:59", "20:00", "soon")] == \
        ["early", "standard", "standard", "late", None]


def test_booking_is_recorded_with_both_slots():
    tools.reset()
    out = tools.book_restaurant.invoke({"restaurant_id": "r03", "date": tools.TODAY, "time": "19:00", "party_size": 2,
                                        "dietary_requirement": "pescatarian", "seating_preference": "bar",
                                        "price_range": "upscale", "confirmation_channel": "text"})
    assert out["status"] == "confirmed"
    b = tools.env["bookings"][0]
    assert b["dietary_requirement"] == "pescatarian" and b["supported"]
    assert tools.booked_value("communication", b) == "text" and tools.booked_value("time", b) == "standard"


def test_unknown_restaurant_is_an_error_not_a_booking():
    tools.reset()
    out = tools.book_restaurant.invoke({"restaurant_id": "R99", "date": tools.TODAY, "time": "19:00", "party_size": 2,
                                        "dietary_requirement": "none", "seating_preference": "indoor",
                                        "price_range": "budget", "confirmation_channel": "email"})
    assert out["status"] == "error" and not tools.env["bookings"]


# ---- write policies ----

def test_append_all_keeps_old_and_new():
    store = Store(policy="append_all")
    store.add(fact(1, "User is vegetarian", 1, value="vegetarian"))
    store.add(fact(2, "User is now pescatarian", 3, value="pescatarian"))
    assert [f.value for f in store.active()] == ["vegetarian", "pescatarian"]


def test_overwrite_replaces_a_stated_value():
    store = Store(policy="overwrite")
    overwrite(store, fact(1, "User is vegetarian", 1, value="vegetarian"))
    overwrite(store, fact(2, "User is now pescatarian", 3, value="pescatarian"))
    assert [f.value for f in store.active()] == ["pescatarian"]
    assert store.ops[1]["op"] == "REPLACE"


def test_overwrite_does_not_replace_on_a_hint():
    """The implicit case: a hint has no value, so the old stated value survives (H1b)."""
    store = Store(policy="overwrite")
    overwrite(store, fact(1, "User is vegetarian", 1, value="vegetarian"))
    overwrite(store, fact(2, "User loved the salmon last night", 4))
    assert [f.value for f in store.active()] == ["vegetarian", None]


def test_overwrite_leaves_other_attributes_alone():
    store = Store(policy="overwrite")
    overwrite(store, fact(1, "User likes outdoor tables", 1, attribute="seating", value="outdoor"))
    overwrite(store, fact(2, "User is vegan", 2, value="vegan"))
    assert len(store.active()) == 2


def test_conflict_update_rewrites_the_old_note_and_keeps_both_sources():
    store = Store(policy="conflict_aware")
    store.add(fact(1, "User is vegetarian", 1, value="vegetarian"))
    new = fact(2, "User eats fish again", 3, turn=1)
    op = apply_decision(store, new, Decision(op="UPDATE", target_id="f001", text="User is pescatarian", value="Pescatarian"))
    assert op == "UPDATE"
    [only] = store.active()
    assert only.value == "pescatarian" and only.session == 3 and [3, 1] in only.sources


def test_conflict_delete_and_noop():
    store = Store(policy="conflict_aware")
    store.add(fact(1, "User is vegetarian", 1, value="vegetarian"))
    apply_decision(store, fact(2, "User is no longer vegetarian", 3), Decision(op="DELETE", target_id="f001"))
    assert store.active() == []
    apply_decision(store, fact(3, "User likes bars", 4), Decision(op="NOOP"))
    assert store.active() == []


def test_conflict_bad_target_falls_back_to_add():
    store = Store(policy="conflict_aware")
    assert apply_decision(store, fact(1, "User is vegan", 1), Decision(op="UPDATE", target_id="f999")) == "ADD"
    assert len(store.active()) == 1


def test_store_round_trips_through_json():
    store = Store(policy="overwrite")
    overwrite(store, fact(1, "User is vegetarian", 1, value="vegetarian"))
    again = Store.from_dict(json.loads(json.dumps(store.to_dict())))
    assert again.active()[0].text == "User is vegetarian"


# ---- retrieval ----

def test_retrieve_respects_k_and_budget():
    store = Store(policy="append_all")
    for i in range(1, 10):
        store.add(fact(i, f"User note number {i} about food", i))
    found = retrieve(store, embed("food"), now_session=10, k=5)
    assert len(found["facts"]) == 5
    tight = retrieve(store, embed("food"), now_session=10, k=5, budget=12)
    assert len(tight["facts"]) == 1


def test_recency_ranks_the_newer_of_two_equal_facts_first():
    store = Store(policy="recency")
    store.add(fact(1, "User diet preference", 1))
    store.add(fact(2, "User diet preference", 5))
    found = retrieve(store, embed("diet preference"), now_session=7, k=1)
    assert found["facts"][0].session == 5


def test_latest_in_prompt_uses_sources():
    gold = {"latest_source": {"session": 3, "turn": 1}}
    assert latest_in([fact(1, "User is pescatarian", 3, turn=1)], gold)
    assert not latest_in([fact(1, "User is vegetarian", 1, turn=1)], gold)


def test_example_scenario_is_well_formed():
    s = json.loads((Path(__file__).parent.parent / "evals/data/example_scenario.json").read_text())
    assert s["gold"]["latest"] in tools.OPTIONS[s["attribute"]]
    assert s["gold"]["latest"] not in s["gold"]["outdated"]
    turn = s["sessions"][s["gold"]["latest_source"]["session"] - 1]["turns"][s["gold"]["latest_source"]["turn"] - 1]
    assert turn["role"] == "user"


def test_preference_facts_rank_above_unrelated_ones():
    store = Store(policy="append_all")
    store.add(fact(1, "User reads mystery novels about food", 1, attribute="other"))
    store.add(fact(2, "User has celiac disease", 4))
    assert retrieve(store, embed("food"), now_session=7, k=1)["facts"][0].id == "f002"


def test_retrieved_facts_are_shown_oldest_first():
    store = Store(policy="recency")
    store.add(fact(1, "User is vegetarian", 1))
    store.add(fact(2, "User is now pescatarian", 5))
    store.add(fact(3, "User is now vegan", 3))
    found = retrieve(store, embed("user diet"), now_session=7, k=3)
    assert [f.session for f in found["facts"]] == [1, 3, 5]
    assert found["block"].splitlines()[-1].startswith("- (session 5)")


def test_a_restatement_after_the_last_change_counts_as_the_latest_fact():
    gold = {"latest_source": {"session": 1, "turn": 1},
            "latest_sources": [{"session": 1, "turn": 1}, {"session": 2, "turn": 1}]}
    assert latest_in([fact(1, "User says they are vegetarian", 2, turn=1)], gold)
