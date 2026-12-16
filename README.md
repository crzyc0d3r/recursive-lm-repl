# Recursive language models in a REPL

Explore the **recursive language model** pattern without external dependencies. The environment keeps the full input in a variable. The model inspects slices, searches for patterns and delegates smaller chunks to recursive calls.

The demo answers a query over 5,000 synthetic support tickets:

> Among users 12345, 67890, and 11111, how many questions are about billing?

Trajectory: `stats` (learn the shape) → `peek` (learn the line format) →
`grep` (5,000 lines → ~100 relevant ones) → `recurse` (classify each small
chunk in an isolated leaf call) → aggregate the counts → answer. The result is
verified against ground truth computed from the generated data.

A deterministic `MockBackend` drives both the root policy and the leaf
classification, so everything runs offline and is testable. An optional
`OpenAIBackend` swaps real model calls into the leaves (root policy stays
scripted), using the `OPENAI_API_KEY` environment variable — no key is stored
anywhere in this repo.

Based on the recursive language model work by Alex Zhang et al. — see the
upstream implementation at [alexzhang13/rlm](https://github.com/alexzhang13/rlm)
and the minimal variant at [alexzhang13/rlm-minimal](https://github.com/alexzhang13/rlm-minimal).

## Code map

| File | Responsibility |
|---|---|
| [`rlm/environment.py`](rlm/environment.py) | `ContextEnvironment`: holds the offloaded context; exposes `stats`, `peek`, `grep`, `partition` and logs every operation. |
| [`rlm/backends.py`](rlm/backends.py) | `MockBackend` (deterministic root policy + keyword leaf classifier) and optional `OpenAIBackend` (real leaf calls, env-var API key). |
| [`rlm/orchestrator.py`](rlm/orchestrator.py) | `RecursiveLM`: the plan → execute → observe loop; spawns one leaf sub-call per chunk during `recurse`; aggregates into the final answer. |
| [`demo.py`](demo.py) | Generates the 5,000-ticket log, runs the full trajectory, verifies the answer against ground truth. |
| [`test_rlm.py`](test_rlm.py) | Unit test for the environment primitives + end-to-end count check. |

## Architecture

![Recursive language models in a REPL workflow from query to answer](docs/architecture.svg)

## Run it

```bash
python demo.py            # offline, deterministic — no dependencies
python test_rlm.py        # tests

# optional: real model in the leaf calls
export OPENAI_API_KEY=sk-...   # placeholder — use your own key
pip install -r requirements.txt
python demo.py --backend openai
```

## Why this beats long-context prompting

Filtering happens with cheap string operations, classification happens on
few-hundred-character chunks, and the aggregate is exact arithmetic. Cost
scales with the *relevant* portion of the context, and quality does not
degrade as the offloaded context grows — the same argument that lets small
recursive models outperform much larger models fed the raw long context.
