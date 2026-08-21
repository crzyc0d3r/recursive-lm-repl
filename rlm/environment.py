"""REPL-style context environment.

The core idea of a recursive language model is that the long context is
NEVER placed in the model's prompt. It lives here, as a variable in an
environment, and the model interacts with it through a handful of cheap,
programmatic operations: peek at a slice, grep for patterns, partition
into chunks. Each operation returns a small string the model can afford
to read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ContextEnvironment:
    """Holds the offloaded context and exposes REPL-like operations."""

    context: str
    ops_log: list[str] = field(default_factory=list)

    def stats(self) -> str:
        """Cheap structural summary: size and line count."""
        lines = self.context.count("\n") + 1
        self.ops_log.append(f"stats() -> {len(self.context)} chars, {lines} lines")
        return f"{len(self.context)} chars, {lines} lines"

    def peek(self, start: int = 0, n_chars: int = 2000) -> str:
        """Look at a small window of the raw context."""
        out = self.context[start : start + n_chars]
        self.ops_log.append(f"peek(start={start}, n_chars={n_chars}) -> {len(out)} chars")
        return out

    def grep(self, pattern: str, max_hits: int | None = None) -> list[str]:
        """Return the lines matching a regex — the model's filter primitive."""
        rx = re.compile(pattern)
        hits = [line for line in self.context.splitlines() if rx.search(line)]
        if max_hits is not None:
            hits = hits[:max_hits]
        self.ops_log.append(f"grep({pattern!r}) -> {len(hits)} lines")
        return hits

    def partition(self, text: str | None = None, chunk_lines: int = 20) -> list[str]:
        """Split text (default: full context) into line-based chunks small
        enough for a recursive sub-call to consume directly."""
        source = self.context if text is None else text
        lines = source.splitlines()
        chunks = [
            "\n".join(lines[i : i + chunk_lines])
            for i in range(0, len(lines), chunk_lines)
        ]
        self.ops_log.append(
            f"partition(chunk_lines={chunk_lines}) -> {len(chunks)} chunks"
        )
        return chunks
