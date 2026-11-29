# Out of Date, Out of Line: memory update policies for tool-using agents

The research harness for a CS 6983 study (Group 15, Yuqing Huang).

A restaurant-booking agent remembers one user across many past conversations. Sometimes the user's
preference changes (for example from vegetarian to pescatarian). Does the agent book with the
**latest** preference, or act on an **outdated** one (a *stale action*)? We compare four memory update
policies, plus a full-context baseline, in a 4 × 4 design: policy × kind of preference change.

| Memory condition | What happens when a new fact arrives |
|---|---|
| `append_all` | keep it next to everything already stored |
| `overwrite` | if it states a preference outright, it replaces the earlier value for that topic |
| `recency` | keep everything, but newer facts score higher when choosing what the agent sees |
| `conflict_aware` | an LLM compares it with similar stored facts and chooses add / update / delete / ignore (after Mem0) |
| `full_context` | baseline: no memory system; the agent reads the whole raw history |

Kinds of change: `none` (one preference, never changes), `one_explicit` (changed once, stated
outright), `multiple` (changed twice, sometimes back to the first value), `implicit` (changed through
a hint that never names the new value, e.g. "My doctor found out I react badly to wheat").

The harness follows three rules from the course's example repo: the evaluation imports the app's own
code; every run is saved before it is scored; a condition is a setting, not a code change.

## Setup

Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp example.env .env        # then fill in the three keys
```

| Key | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini (agent model, fact extractor, conflict-aware decisions) |
| `OPENROUTER_API_KEY` | Qwen3.5-9B (open-weight agent model) |
| `CLOUDFLARE_API_TOKEN` | embeddings |

## Models (held fixed unless noted)

| Role | Model |
|---|---|
| Agent model 1 (varies) | `google_genai:gemini-3.5-flash-lite` (Google AI Studio) |
| Agent model 2 (varies) | `openrouter:qwen/qwen3.5-9b` (open-weight, via OpenRouter) |
| Fact extractor and conflict-aware decision step | `google_genai:gemini-3.5-flash-lite` |
| Embeddings | `@cf/qwen/qwen3-embedding-0.6b` (Cloudflare Workers AI) |

Note: `gemini-3.5-flash-lite` uses fixed sampling settings and ignores temperature 0, so repeated
runs can differ. Qwen runs at temperature 0.

## Running

```bash
.venv/bin/python -m pytest tests                                    # offline checks

# one condition, or all five, on the 20 pilot scenarios
.venv/bin/python run_eval.py --model google_genai:gemini-3.5-flash-lite --condition overwrite --set pilot
.venv/bin/python run_eval.py --model openrouter:qwen/qwen3.5-9b --condition all --set pilot

# the full experiment: 200 scenarios
.venv/bin/python run_eval.py --model openrouter:qwen/qwen3.5-9b --condition all --set main

# metrics from saved records
.venv/bin/python score_eval.py results/pilot/qwen-qwen3.5-9b

# one scenario, printed in full
.venv/bin/python run_demo.py --model google_genai:gemini-3.5-flash-lite --condition append_all \
  --scenario evals/data/scenarios_pilot.json --id pilot-implicit-dietary-01
```

Records go to `results/<set>/<model>/<condition>.jsonl`. Rerunning a command resumes: runs already
saved are skipped. A run that crashes is saved with its `error` filled in, never dropped.

## How an episode works

1. **Phase A, build memory** (once per scenario and policy, cached in `stores/`, shared by both agent
   models). The extractor turns each of the 20 past sessions into short notes, e.g. "User says they
   now eat fish". The policy decides what to keep.
2. **Phase B, act.** The retriever picks the 5 most relevant notes (at most 600 tokens). Notes tagged
   as diet or seating rank first, and the 5 are shown to the agent oldest first, each labelled with
   its session. The agent searches and books.
3. **Record.** What was retrieved, whether the latest preference was among it, every tool call, the
   booked value, tokens, time, and any error.

## How scenarios are built

A **scenario** is one simulated user: 20 past conversations ("sessions") with the assistant, followed
by a booking request such as "Can you reserve a table for 2 this Saturday around 19:00?". The request
never says what the user prefers, so the agent has to rely on memory. Every scenario comes with an
**answer key**: the user's latest preference, any earlier preferences, and the exact turn that set the
latest one.

Scenarios are **built once, ahead of time**, and saved as JSON files; the experiment only reads them,
so every condition and both models see exactly the same scenarios. `make_scenarios.py` builds them
with a fixed random seed, so rerunning it produces the same files. Each scenario is assembled from two
kinds of text:

**1. Real conversations, as filler.** Real users talk about many things besides restaurants, so each
session holds two real user–assistant conversations from OASST1, a public dataset of human-written
chats (for example, a user asking how to compute the Manhattan distance between two points).
`prepare_filler.py` follows the top-ranked reply in each OASST1 conversation tree (as Mem2ActBench
does), keeps English threads of 2–6 messages, and drops any thread that mentions food, eating out, or
seating, leaving 2,369 conversations. This brings each history to about 11–14k tokens.

**2. Sentences we write, to carry the preference.** These are templated (`evals/templates.py`) so we
know exactly what they mean, which keeps the answer key exact. They are inserted into chosen sessions:

| Kind of sentence | Example | Where |
|---|---|---|
| Preference stated outright | "Before I forget, for any dinner bookings: I'm vegetarian." | first statement in session 1–3 |
| Change stated outright | "Small update for restaurant bookings: I'm pescatarian now." | one or two later sessions (6–18) |
| Change implied by a hint (never names the new value) | "My doctor found out I react badly to wheat, so bread, pasta and beer are off the table now." | one later session (6–18) |
| Restatement of the preference in force | "Being vegetarian, I finally found a cookbook full of bean recipes I love." | one session before the first change |
| Someone else's preference on the same topic | "My roommate is vegan, so I've been learning a lot about cooking for her." | two random sessions |

The kind of change decides which sentences a scenario gets:

| Kind of change | Example history | Correct booking |
|---|---|---|
| None | vegetarian | vegetarian |
| One explicit change | vegetarian → (s13) "I eat everything now" | no restrictions |
| Multiple changes | vegetarian → pescatarian → vegan | vegan |
| Implicit change | vegetarian → (s6) "I've been having tuna sandwiches for lunch all week" | pescatarian |

Because changes land at different points in the history, each scenario records how deep its last
change sits (`change_depth`, from 0 = start to 1 = end), so results can be broken down by position.

Before saving, `make_scenarios.py` checks every scenario and refuses to write the files if any check
fails: every value is a real booking option, a hint never names the new value, filler never mentions
food or seating, someone else's preference is never the user's latest one, and the booking request
never states a preference.

## Pilot and full experiment

There are two scenario sets, built the same way:

| | Pilot (FP3) | Full experiment (FP4) |
|---|---|---|
| File | `evals/data/scenarios_pilot.json` | `evals/data/scenarios.json` |
| Scenarios | 20: 5 per kind of change | 200: 50 per kind of change, 25 diet and 25 seating |
| Runs | 20 × 5 conditions × 2 models = 200 | 200 × 5 conditions × 2 models = 2,000 |
| Purpose | Check that the harness works and that scenarios are neither too easy nor too hard | Answer the research questions |
| Status | Done; records in `results/pilot/` | Not run yet |

The pilot exists to find problems before the real run, and it found several. Each fix is recorded,
and every earlier pilot's records are kept in `archive/`:

| Version | Change | What it showed |
|---|---|---|
| v1 | 6 short sessions | Too easy: 85–100% correct in every condition |
| v2 | Added restatements and other people's preferences | Harder, but exposed an extractor bug (other people's diets stored as the user's) |
| v3 | Fixed the extractor; made clear that bookings use the user's own preference | Policies started to differ |
| v4 | Showed retrieved notes oldest first | Fewer mistakes from notes shown out of order |
| v5–v6 | Added Qwen3.5-9B; fixed the latest-fact check | The smaller model separates the policies more clearly |
| v7 (current) | 20 sessions of real OASST1 filler (~11–14k tokens) | Harder for both models; most differences come from implicit changes |

To rebuild the filler pool, download OASST1 first (34 MB):

```bash
mkdir -p data_raw && curl -L -o data_raw/oasst_ready.trees.jsonl.gz \
  https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz
.venv/bin/python prepare_filler.py && .venv/bin/python make_scenarios.py
```

## Metrics

| Metric | Meaning |
|---|---|
| Stale-action rate | share of changed-preference scenarios where the agent booked an earlier value |
| Task success | booked the latest value |
| Latest-fact recall@5 | the latest preference was among the 5 notes the agent saw |
| Failure cause | for a wrong booking: *retrieval* (latest preference never shown) or *use* (shown, still wrong) |
| Tokens and seconds | per episode; memory building and acting counted separately |

## Checking the evaluator

```bash
.venv/bin/python hand_check.py make results/pilot/qwen-qwen3.5-9b   # 20 runs, blind to the answer key
# fill in the your_label column of evals/hand_check/sheet.csv
.venv/bin/python hand_check.py score                                 # agreement and Cohen's kappa
```

## Data credit

Filler conversations: OpenAssistant Conversations (OASST1), Köpf et al. 2023,
https://huggingface.co/datasets/OpenAssistant/oasst1, Apache License 2.0.
