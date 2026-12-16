"""Run one episode and return a record. Nothing here scores anything.

Phase A builds (or loads) the memory store for a scenario under a policy. Phase B retrieves from it,
runs the agent on the booking request, and reads the booking back from the tool environment.
A run that crashes still returns a record, with `error` filled in, so failures are never dropped.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain.messages import HumanMessage

from app import tools
from app.agent import build_agent, steps_taken
from app.memory import Memory, Store, full_context_block, query_text, retrieve
from evals.conditions import CONDITIONS

STORES = Path("stores")


def request_text(scenario):
    r = scenario["request"]
    return f"{r['text']} ({r['party_size']} people, near {r['location']}, on {r['date']})"


def build_store(scenario, policy, memory_llm, embedder, cache=STORES):
    """Phase A. The store depends only on the scenario and the policy, so it is built once and saved
    under stores/<policy>/<scenario>.json; both agent models reuse it."""
    path = cache / policy / f"{scenario['id']}.json"
    if path.exists():
        return Store.from_dict(json.loads(path.read_text())), True
    memory = Memory(policy, memory_llm, embedder)
    store = memory.new_store()
    for session in scenario["sessions"]:
        memory.ingest_session(store, session)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store.to_dict()))
    return store, False


def latest_targets(gold):
    return [[s["session"], s["turn"]] for s in gold.get("latest_sources", [gold["latest_source"]])]


def latest_in(facts, gold):
    """Did any of these facts come from a turn that states the user's latest value?"""
    targets = latest_targets(gold)
    return any(t in f.sources for f in facts for t in targets)


def stages(store, gold):
    """Where the latest preference got to in Phase A: extracted at all (M1), and still in an active
    note after the policy acted (M2). Retrieval (M3) is checked separately."""
    targets = latest_targets(gold)
    return {"latest_extracted": any(t in store.extracted for t in targets),
            "latest_stored": latest_in(store.active(), gold)}


def run_episode(scenario, condition, agent_model, model_name, memory_llm, embedder, cache=STORES):
    gold = scenario["gold"]
    record = {
        "scenario": scenario["id"], "change_type": scenario["change_type"], "attribute": scenario["attribute"],
        "condition": condition, "model": model_name,
        "n_competing": scenario.get("n_competing"),
        "gold_latest": gold["latest"], "gold_outdated": gold["outdated"], "gold_others": gold.get("others", []),
        "gold_contexts": gold.get("contexts", []), "gold_ties": gold.get("ties", []),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "error": None,
    }
    start = time.time()
    try:
        # Phase A
        policy = CONDITIONS[condition]
        if policy is None:
            block, retrieved, latest_in_prompt, tokens_write, store_cached = full_context_block(scenario["sessions"]), [], True, 0, None
            reached = {"latest_extracted": None, "latest_stored": None}    # no memory pipeline
        else:
            store, store_cached = build_store(scenario, policy, memory_llm, embedder, cache)
            now = scenario["sessions"][-1]["session"] + 1
            found = retrieve(store, embedder.embed_query(query_text(request_text(scenario))), now)
            block, retrieved = found["block"], found["facts"]
            latest_in_prompt = latest_in(retrieved, gold)
            tokens_write = store.tokens_write
            reached = stages(store, gold)
        record.update(**reached)
        record.update(retrieved_ids=[f.id for f in retrieved], retrieved=[f.text for f in retrieved],
                      latest_in_prompt=latest_in_prompt, memory_block_tokens=len(block) // 4,
                      tokens_write=tokens_write, store_cached=store_cached)

        # Phase B
        tools.reset()
        agent = build_agent(agent_model, block)
        out = agent.invoke({"messages": [HumanMessage(content=request_text(scenario))]})
        messages = out["messages"]
        calls, step = [], 0
        for m in messages:
            if m.type == "ai":
                step += 1
                calls += [{"step": step, "name": c["name"], "args": c["args"]} for c in m.tool_calls]
        bookings = tools.env["bookings"]
        record.update(
            calls=calls,
            searches=list(tools.env["searches"]),
            bookings=list(bookings),
            booked_value=tools.booked_value(scenario["attribute"], bookings[-1]) if bookings else None,
            reply=messages[-1].text,
            steps=steps_taken(messages),
            tokens_act=sum(m.usage_metadata["total_tokens"] for m in messages if getattr(m, "usage_metadata", None)),
        )
    except Exception as e:                      # a failed run is an outcome, not a gap in the data
        record["error"] = f"{type(e).__name__}: {e}"
    record["seconds"] = round(time.time() - start, 1)
    return record
