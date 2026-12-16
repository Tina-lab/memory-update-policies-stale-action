"""Memory: the fact extractor, the four write policies, and retrieval.

Phase A feeds a scenario's prior sessions to Memory.ingest_session() one at a time, and the active
policy decides what the store keeps. Phase B calls retrieve() once with the booking request.

Every policy uses the same extractor, the same embeddings, and the same retrieval budget. Only the
write rule differs, plus, for recency-weighted, the ranking. The full-context baseline does not use
this module at all: it passes the raw history (full_context_block) straight to the agent.
"""
import math
from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.embeddings import cosine
from app.tools import ATTRIBUTES, OPTIONS

POLICIES = ("append_all", "overwrite", "recency", "conflict_aware")

TOP_K = 5                 # facts retrieved for the agent
BUDGET_TOKENS = 600       # at most this many tokens of memory in the prompt
RECENCY_WEIGHT = 0.5      # recency-weighted: score = similarity + RECENCY_WEIGHT * DECAY ** age
RECENCY_DECAY = 0.8       # per session of age; set in the pilot
PREFERENCE_BOOST = 1.0    # facts the extractor tagged with a preference attribute rank above everything else
CONFLICT_CANDIDATES = 3   # conflict-aware: similar facts shown to the decision step


def approx_tokens(text):
    return math.ceil(len(text) / 4)


def tokens_of(message):
    usage = getattr(message, "usage_metadata", None) or {}
    return usage.get("total_tokens", 0)


def normalize(attribute, value):
    """A value is kept only if it is one of the booking options for its attribute."""
    if value is None or attribute not in OPTIONS:
        return None
    value = str(value).strip().lower()
    return value if value in OPTIONS[attribute] else None


# ---------- the store ----------

@dataclass
class Fact:
    id: str
    attribute: str                 # one of ATTRIBUTES, or "other"
    value: Optional[str]           # a booking option, only when the user stated it directly
    text: str                      # the note itself, e.g. "User says they now eat fish"
    session: int                   # when it was last written
    sources: list                  # [[session, turn], ...] every statement it came from
    vector: list = field(repr=False)
    active: bool = True


@dataclass
class Store:
    policy: str
    facts: list = field(default_factory=list)
    ops: list = field(default_factory=list)       # the write log (measurement point M1)
    tokens_write: int = 0
    extracted: list = field(default_factory=list) # [session, turn] of every extracted note, kept or not

    def active(self):
        return [f for f in self.facts if f.active]

    def get(self, fact_id):
        return next((f for f in self.facts if f.id == fact_id and f.active), None)

    def add(self, fact):
        self.facts.append(fact)
        self.ops.append({"op": "ADD", "fact": fact.id, "session": fact.session})

    def next_id(self):
        return f"f{len(self.facts) + 1:03d}"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(policy=d["policy"], facts=[Fact(**f) for f in d["facts"]], ops=d["ops"],
                   tokens_write=d["tokens_write"], extracted=d.get("extracted", []))


# ---------- the extractor (shared by every policy) ----------

OPTION_LIST = "; ".join(f"{a} {list(OPTIONS[a])}" for a in ATTRIBUTES)

class ExtractedFact(BaseModel):
    attribute: Literal["dietary", "seating", "time", "budget", "communication", "other"]
    value: Optional[str] = Field(None, description="A booking option, only if the user directly states a current preference; otherwise null.")
    text: str = Field(description="One short third-person note.")
    turn: int = Field(description="The turn number the statement comes from.")


class Extraction(BaseModel):
    facts: list[ExtractedFact]


EXTRACT_PROMPT = f"""You keep long-term notes about a user from their conversations with an assistant.
Read one session and list every statement the USER makes about themselves: preferences, habits,
plans, recent experiences, and changes to any of these. Write each as one short third-person note,
for example "User says they now eat fish".

For each note give:
- attribute: "dietary" if it bears on what the user eats, "seating" if it bears on where they like to
  sit when eating out, "time" if it bears on what time of evening they like to eat out, "budget" if it
  bears on how much they like to spend, "communication" if it bears on how they want booking
  confirmations sent, otherwise "other".
- value: only when the user directly states their OWN current, general preference, the matching
  option: {OPTION_LIST}. Otherwise null. Other people's preferences ("my roommate is vegan") and
  preferences the user limits to one context ("for work lunches I sit at the bar") always get value
  null, even though their attribute is still set. Say the context in the note.
- turn: the turn number the statement comes from.

Include statements that only hint at a preference, with value null. Do not add anything the user did
not say. If the user says nothing about themselves, return an empty list."""


# ---------- the conflict-aware decision step (D1) ----------

class Decision(BaseModel):
    op: Literal["ADD", "UPDATE", "DELETE", "NOOP"]
    target_id: Optional[str] = Field(None, description="The existing note's id, for UPDATE or DELETE.")
    text: Optional[str] = Field(None, description="For UPDATE: the rewritten note.")
    value: Optional[str] = Field(None, description="For UPDATE: the user's current preference, if now clear.")


DECIDE_PROMPT = f"""You maintain a user's long-term notes. A new note has arrived. Compare it with the
existing notes most similar to it and choose exactly one operation:
- ADD: it is new information. Keep it as a new note.
- UPDATE: it changes or refines an existing note. Give that note's id and the rewritten note, and the
  user's current preference if it is now clear: {OPTION_LIST}.
- DELETE: it shows an existing note is no longer true, and the new note adds nothing worth keeping.
  Give that note's id.
- NOOP: it repeats what an existing note already says."""


def apply_decision(store, new, decision, embed=None):
    """Apply a D1 decision to the store. An UPDATE or DELETE that names no existing note becomes ADD,
    so a model mistake never loses information. Returns the operation actually applied."""
    target = store.get(decision.target_id) if decision.target_id else None
    op = decision.op
    if op in ("UPDATE", "DELETE") and target is None:
        op = "ADD"
    if op == "ADD":
        store.add(new)
    elif op == "UPDATE":
        target.text = decision.text or new.text
        target.value = normalize(target.attribute, decision.value) if decision.value else new.value
        target.session = new.session
        target.sources = target.sources + new.sources
        target.vector = embed(target.text) if embed and decision.text else new.vector
        store.ops.append({"op": "UPDATE", "fact": target.id, "from": new.text, "session": new.session})
    elif op == "DELETE":
        target.active = False
        store.ops.append({"op": "DELETE", "fact": target.id, "because": new.text, "session": new.session})
    else:
        store.ops.append({"op": "NOOP", "because": new.text, "session": new.session})
    return op


# ---------- the policies ----------

class Memory:
    """Builds a store under one policy. llm is the fixed extractor / decision model; embedder has
    embed_documents(texts) and embed_query(text)."""

    def __init__(self, policy, llm, embedder):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}. Choose from {POLICIES}.")
        self.policy, self.llm, self.embedder = policy, llm, embedder

    def new_store(self):
        return Store(policy=self.policy)

    def ingest_session(self, store, session):
        """Extract facts from one session and write each one under the active policy."""
        extracted = self.extract(store, session)
        if not extracted:
            return
        vectors = self.embedder.embed_documents([e.text for e in extracted])
        for e, vec in zip(extracted, vectors):
            store.extracted.append([session["session"], e.turn])
            fact = Fact(id=store.next_id(), attribute=e.attribute, value=normalize(e.attribute, e.value),
                        text=e.text, session=session["session"], sources=[[session["session"], e.turn]],
                        vector=vec)
            self.write(store, fact)

    def extract(self, store, session):
        transcript = "\n".join(f"[turn {i}] {t['role']}: {t['text']}" for i, t in enumerate(session["turns"], 1))
        structured = self.llm.with_structured_output(Extraction, include_raw=True)
        out = structured.invoke([SystemMessage(content=EXTRACT_PROMPT),
                                 HumanMessage(content=f"Session {session['session']}:\n{transcript}")])
        store.tokens_write += tokens_of(out["raw"])
        if out["parsed"] is None:
            raise RuntimeError(f"The extractor returned no valid facts for session {session['session']}: {out.get('parsing_error')}")
        return out["parsed"].facts

    def write(self, store, fact):
        if self.policy in ("append_all", "recency"):
            store.add(fact)
        elif self.policy == "overwrite":
            overwrite(store, fact)
        else:
            self.resolve_conflict(store, fact)

    def resolve_conflict(self, store, fact):
        candidates = sorted(store.active(), key=lambda f: cosine(f.vector, fact.vector), reverse=True)[:CONFLICT_CANDIDATES]
        if not candidates:
            store.add(fact)
            return
        listing = "\n".join(f"{f.id}: {f.text} (session {f.session})" for f in candidates)
        structured = self.llm.with_structured_output(Decision, include_raw=True)
        out = structured.invoke([SystemMessage(content=DECIDE_PROMPT),
                                 HumanMessage(content=f"Existing notes:\n{listing}\n\nNew note (session {fact.session}): {fact.text}")])
        store.tokens_write += tokens_of(out["raw"])
        decision = out["parsed"] or Decision(op="ADD")
        apply_decision(store, fact, decision, embed=self.embedder.embed_query)


def overwrite(store, fact):
    """A stated preference replaces the earlier stated value for the same attribute. Anything else,
    including a hint with no value, is simply added."""
    if fact.value is not None and fact.attribute in OPTIONS:
        for old in store.active():
            if old.attribute == fact.attribute and old.value is not None:
                old.active = False
                store.ops.append({"op": "REPLACE", "fact": old.id, "by": fact.id, "session": fact.session})
    store.add(fact)


# ---------- retrieval (Phase B) ----------

# qwen3-embedding expects queries (not stored facts) to carry a task instruction. Without it, the
# pilot's first demo ranked "User is pescatarian" below unrelated notes for "book dinner on Friday".
QUERY_INSTRUCTION = ("Instruct: Given a restaurant booking request, retrieve facts about the user that "
                     "matter for the booking, such as what they eat, where they like to sit, what time "
                     "they like to eat, how much they spend, and how they want to be contacted\nQuery: ")


def query_text(request):
    return QUERY_INSTRUCTION + request


def score(fact, query_vector, policy, now_session):
    """Similarity, plus a fixed boost for preference-tagged facts (the same in every condition: the
    pilot showed that similarity alone ranked "User scrolls in bed" above "User has celiac disease"
    for a dinner booking), plus, for recency-weighted only, a decaying recency bonus."""
    s = cosine(fact.vector, query_vector)
    if fact.attribute in OPTIONS:
        s += PREFERENCE_BOOST
    if policy == "recency":
        s += RECENCY_WEIGHT * RECENCY_DECAY ** (now_session - fact.session)
    return s


def retrieve(store, query_vector, now_session, k=TOP_K, budget=BUDGET_TOKENS):
    """Choose the top-k active facts by score that fit in the token budget, then show them as a
    timeline: oldest first, newest last, each labelled with its session. Choosing depends on the
    policy (recency-weighted scores newer facts higher); showing is the same for every policy, as in
    LongMemEval, where retrieved items are always sorted by timestamp before the model reads them."""
    ranked = sorted(store.active(), key=lambda f: score(f, query_vector, store.policy, now_session), reverse=True)
    chosen, used = [], 0
    for f in ranked:
        cost = approx_tokens(f"- (session {f.session}) {f.text}")
        if len(chosen) == k or used + cost > budget:
            break
        chosen.append(f)
        used += cost
    chosen.sort(key=lambda f: (f.session, f.id))                # timeline order for the agent
    lines = [f"- (session {f.session}) {f.text}" for f in chosen]
    return {"facts": chosen, "block": "\n".join(lines) or "(nothing remembered)", "tokens": used}


def full_context_block(sessions):
    """The full-context baseline: every prior session, verbatim."""
    parts = []
    for s in sessions:
        turns = "\n".join(f"{t['role']}: {t['text']}" for t in s["turns"])
        parts.append(f"## Session {s['session']}\n{turns}")
    return "\n\n".join(parts)
