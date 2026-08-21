"""LLM backends for the recursive orchestrator.

Two implementations of the same tiny interface:

- MockBackend: deterministic and dependency-free. It emulates the *policy*
  a root model follows in a recursive-LM trajectory (inspect structure,
  filter, partition, recurse, aggregate) and answers leaf classification
  calls with simple keyword rules. It exists so the whole recursive loop
  can run and be tested offline.
- OpenAIBackend: optional. Sends leaf prompts to a real model. Requires
  the OPENAI_API_KEY environment variable (placeholder only — no key is
  shipped or read from any file here).
"""

from __future__ import annotations

import json
import os

BILLING_KEYWORDS = (
    "billing", "invoice", "charge", "charged", "refund", "payment",
    "subscription fee", "credit card", "price", "overcharged",
)


class MockBackend:
    """Deterministic stand-in for an LLM.

    plan() drives the ROOT model's next action given the transcript so far.
    complete() answers LEAF sub-calls (small prompts with small contexts).
    """

    name = "mock"

    def plan(self, query: str, transcript: list[dict]) -> dict:
        done = {step["action"] for step in transcript}
        if "stats" not in done:
            return {"action": "stats"}
        if "peek" not in done:
            return {"action": "peek", "args": {"n_chars": 300}}
        if "grep" not in done:
            ids = _extract_ids(query)
            pattern = "|".join(f"user_id={i}\\b" for i in ids) or "."
            return {"action": "grep", "args": {"pattern": pattern}}
        if "recurse" not in done:
            return {"action": "recurse",
                    "args": {"prompt": "Classify each line as 'billing' or 'other'. "
                                       "Reply with one label per line."}}
        return {"action": "answer"}

    def complete(self, prompt: str, context: str) -> str:
        """Leaf call: classify each line by keyword — one label per line."""
        labels = []
        for line in context.splitlines():
            text = line.lower()
            labels.append("billing" if any(k in text for k in BILLING_KEYWORDS) else "other")
        return "\n".join(labels)


class OpenAIBackend:
    """Optional real-model backend for leaf calls (root policy stays scripted).

    Uses OPENAI_API_KEY from the environment; never hard-code keys.
    """

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set the OPENAI_API_KEY environment variable to use OpenAIBackend")
        from openai import OpenAI  # imported lazily; optional dependency

        self._client = OpenAI()
        self._model = model
        self._mock = MockBackend()

    def plan(self, query: str, transcript: list[dict]) -> dict:
        # Keep the root policy deterministic; delegate leaves to the real model.
        return self._mock.plan(query, transcript)

    def complete(self, prompt: str, context: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": context},
            ],
        )
        return resp.choices[0].message.content or ""


def _extract_ids(query: str) -> list[str]:
    import re

    return re.findall(r"\b(\d{4,})\b", query)


def render_action(step: dict) -> str:
    return json.dumps(step, ensure_ascii=False)
