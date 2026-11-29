"""The experiment's conditions and data. Adding a condition is one line here.

The manipulated variable is the memory condition. The agent model is the second factor and comes
from --model. Everything else is held fixed: the extractor and D1 model, the embeddings, top-k and
the token budget, the agent prompt, the tools, temperature 0, and the step limit.
"""
import json
from pathlib import Path

# condition name -> memory policy (None = full-context baseline, which skips Phase A)
CONDITIONS = {
    "append_all": "append_all",
    "overwrite": "overwrite",
    "recency": "recency",
    "conflict_aware": "conflict_aware",
    "full_context": None,
}

# Fixed across every condition and both agent models.
MEMORY_MODEL = "google_genai:gemini-3.5-flash-lite"   # fact extractor and the conflict-aware decision step

DATA = Path(__file__).parent / "data"


def scenarios(name="scenarios.json"):
    """A scenario set: each scenario has prior sessions, a booking request, and its answer key."""
    return json.loads((DATA / name).read_text())
