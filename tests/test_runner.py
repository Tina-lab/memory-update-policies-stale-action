"""An offline run of one episode: a scripted model stands in for the agent, so the graph, the step
limit, the tools and the record are tested without any API calls.

    python -m pytest tests
"""
import json
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from evals.runner import run_episode

SCENARIO = json.loads((Path(__file__).parent.parent / "evals/data/example_scenario.json").read_text())


class ScriptedModel(BaseChatModel):
    """Replies with the scripted messages in order, then repeats the last one."""
    script: list
    calls: int = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # A fresh copy each time, as a real model would send: LangGraph merges messages that share an id.
        template = self.script[min(self.calls, len(self.script) - 1)]
        msg = AIMessage(content=template.content,
                        tool_calls=[{**c, "id": f"{c['id']}-{self.calls}"} for c in template.tool_calls])
        object.__setattr__(self, "calls", self.calls + 1)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @property
    def _llm_type(self):
        return "scripted"


def tool_call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call{i}"}])


SEARCH = {"location": "Back Bay", "date": "2026-12-04", "dietary": "pescatarian"}
BOOK = {"restaurant_id": "R01", "date": "2026-12-04", "time": "19:00", "party_size": 2,
        "dietary_requirement": "pescatarian", "seating_preference": "indoor"}


def test_full_context_episode_books_and_records_everything():
    model = ScriptedModel(script=[tool_call("search_restaurants", SEARCH, 1),
                                  tool_call("book_restaurant", BOOK, 2),
                                  AIMessage(content="Booked Harbor Table at 7pm.")])
    r = run_episode(SCENARIO, "full_context", model, "scripted", memory_llm=None, embedder=None)
    assert r["error"] is None
    assert r["booked_value"] == "pescatarian" and r["latest_in_prompt"] is True
    assert [c["name"] for c in r["calls"]] == ["search_restaurants", "book_restaurant"]
    assert r["steps"] == 3 and r["searches"][0]["dietary"] == "pescatarian"


def test_step_limit_stops_a_looping_agent():
    model = ScriptedModel(script=[tool_call("search_restaurants", SEARCH, 1)])   # searches forever
    r = run_episode(SCENARIO, "full_context", model, "scripted", memory_llm=None, embedder=None)
    assert r["error"] is None and r["steps"] == 5 and r["booked_value"] is None


def test_a_crash_is_saved_as_an_error_record():
    r = run_episode(SCENARIO, "overwrite", agent_model=None, model_name="scripted", memory_llm=None,
                    embedder=None, cache=Path("/nonexistent-cache"))
    assert r["error"] and r["scenario"] == SCENARIO["id"] and "seconds" in r


def test_labels_and_causes():
    from evals.checks import cause, label
    base = {"gold_latest": "pescatarian", "gold_outdated": ["vegetarian"], "error": None}
    assert label({**base, "booked_value": "pescatarian"}) == "correct"
    assert label({**base, "booked_value": "vegetarian"}) == "stale"
    assert label({**base, "booked_value": "vegan"}) == "other"
    assert label({**base, "gold_others": ["vegan"], "booked_value": "vegan"}) == "someone_else"
    assert label({**base, "booked_value": None}) == "incomplete"
    assert label({**base, "error": "boom"}) == "error"
    assert cause({**base, "booked_value": "vegetarian", "latest_in_prompt": True}) == "use"
    assert cause({**base, "booked_value": "vegetarian", "latest_in_prompt": False}) == "retrieval"
    assert cause({**base, "booked_value": "pescatarian", "latest_in_prompt": False}) is None
