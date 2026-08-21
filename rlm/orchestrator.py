"""Recursive orchestration loop.

The RecursiveLM never feeds the long context to the backend. Instead it:

1. asks the backend to *plan* the next action given the query and the
   transcript of previous actions/observations,
2. executes that action against the ContextEnvironment (stats/peek/grep/
   partition) or spawns recursive leaf calls (recurse),
3. records a truncated observation in the transcript,
4. repeats until the backend says "answer", then aggregates.

Recursion depth 1 is enough for the classification-and-count pattern; the
structure generalizes: a leaf call could itself be another RecursiveLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .backends import BILLING_KEYWORDS  # noqa: F401  (re-export for tests)
from .environment import ContextEnvironment

MAX_STEPS = 12
OBS_PREVIEW = 200


@dataclass
class RecursiveLM:
    backend: object
    chunk_lines: int = 20
    verbose: bool = True
    transcript: list[dict] = field(default_factory=list)

    def completion(self, query: str, context: str) -> dict:
        env = ContextEnvironment(context)
        filtered: list[str] = []
        labels: list[str] = []

        for _ in range(MAX_STEPS):
            step = self.backend.plan(query, self.transcript)
            action, args = step["action"], step.get("args", {})

            if action == "stats":
                obs = env.stats()
            elif action == "peek":
                obs = env.peek(**args)
            elif action == "grep":
                filtered = env.grep(**args)
                obs = f"{len(filtered)} matching lines"
            elif action == "recurse":
                labels = self._recurse(env, filtered, args["prompt"])
                obs = f"{len(labels)} labels from recursive calls"
            elif action == "answer":
                answer = self._aggregate(query, filtered, labels)
                self._log("answer", answer)
                return {
                    "response": answer,
                    "transcript": self.transcript,
                    "ops_log": env.ops_log,
                }
            else:
                raise ValueError(f"unknown action: {action}")

            self.transcript.append({"action": action, "observation": obs[:OBS_PREVIEW]})
            self._log(action, obs)

        raise RuntimeError("exceeded MAX_STEPS without an answer")

    def _recurse(self, env: ContextEnvironment, filtered: list[str], prompt: str) -> list[str]:
        """Spawn one leaf sub-call per chunk of the filtered lines.

        Each sub-call sees ONLY its chunk — a few hundred characters — which
        is the whole trick: no single model invocation ever faces the full
        context.
        """
        chunks = env.partition("\n".join(filtered), chunk_lines=self.chunk_lines)
        labels: list[str] = []
        for i, chunk in enumerate(chunks):
            out = self.backend.complete(prompt, chunk)
            got = [l.strip().lower() for l in out.splitlines() if l.strip()]
            labels.extend(got)
            self._log("recurse", f"chunk {i + 1}/{len(chunks)}: {len(got)} labels")
        return labels

    @staticmethod
    def _aggregate(query: str, filtered: list[str], labels: list[str]) -> str:
        n_billing = sum(1 for l in labels if "billing" in l)
        return (
            f"Filtered {len(filtered)} relevant lines from the offloaded context; "
            f"{n_billing} of them are billing-related."
        )

    def _log(self, action: str, detail: str) -> None:
        if self.verbose:
            preview = detail if len(detail) <= 120 else detail[:117] + "..."
            print(f"  [{action:>8}] {preview}")
