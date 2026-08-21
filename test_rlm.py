"""Minimal tests for the environment primitives and the full loop."""

import re

from demo import generate_tickets
from rlm import ContextEnvironment, MockBackend, RecursiveLM


def test_environment_primitives():
    env = ContextEnvironment("a 1\nb 2\nc 1\nd 3")
    assert "4 lines" in env.stats()
    assert env.peek(0, 3) == "a 1"
    assert env.grep(r"1$") == ["a 1", "c 1"]
    assert env.partition(chunk_lines=2) == ["a 1\nb 2", "c 1\nd 3"]


def test_end_to_end_count_matches_ground_truth():
    context, truth = generate_tickets(1000, seed=3)
    query = "Among users 12345, 67890, and 11111, how many questions are about billing?"
    result = RecursiveLM(backend=MockBackend(), verbose=False).completion(query, context)
    reported = int(re.search(r"(\d+) of them", result["response"]).group(1))
    assert reported == truth
    actions = [t["action"] for t in result["transcript"]]
    assert actions[:4] == ["stats", "peek", "grep", "recurse"]


if __name__ == "__main__":
    test_environment_primitives()
    test_end_to_end_count_matches_ground_truth()
    print("All tests passed.")
