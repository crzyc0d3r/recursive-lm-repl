"""End-to-end demo: answer a query over 5,000 support tickets that are
never shown to the model.

Generates a synthetic ticket log, offloads it into the REPL environment,
and runs the recursive loop:

    stats -> peek -> grep (filter 5,000 lines down to the 3 target users)
          -> recurse (classify each small chunk in a leaf sub-call)
          -> aggregate and answer

The final count is verified against ground truth computed directly from
the generated data.

Usage:
    python demo.py                # offline, deterministic MockBackend
    python demo.py --backend openai   # leaf calls via OpenAI (needs OPENAI_API_KEY)
"""

from __future__ import annotations

import argparse
import random

from rlm import MockBackend, RecursiveLM

TARGET_USERS = ["12345", "67890", "11111"]

BILLING_TEMPLATES = [
    "I was charged twice on my invoice this month",
    "Need a refund for a duplicate payment",
    "Why did my subscription fee increase?",
    "My credit card was overcharged",
    "Question about the price on my latest invoice",
]
OTHER_TEMPLATES = [
    "The app crashes when I open settings",
    "How do I export my data to CSV?",
    "Feature request: dark mode please",
    "Login fails with a 500 error",
    "Where can I find the API documentation?",
]


def generate_tickets(n: int = 5000, seed: int = 7) -> tuple[str, int]:
    """Build the ticket log and return (log_text, ground_truth_count)."""
    rng = random.Random(seed)
    other_users = [str(rng.randint(20000, 99999)) for _ in range(200)]
    lines, truth = [], 0
    for i in range(n):
        target = rng.random() < 0.02  # ~2% of tickets from the 3 target users
        user = rng.choice(TARGET_USERS) if target else rng.choice(other_users)
        billing = rng.random() < 0.4
        text = rng.choice(BILLING_TEMPLATES if billing else OTHER_TEMPLATES)
        if target and billing:
            truth += 1
        lines.append(f"ticket_id={i:05d} user_id={user} question=\"{text}\"")
    return "\n".join(lines), truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--tickets", type=int, default=5000)
    args = parser.parse_args()

    if args.backend == "openai":
        from rlm import OpenAIBackend

        backend = OpenAIBackend()
    else:
        backend = MockBackend()

    context, truth = generate_tickets(args.tickets)
    query = (
        f"Among users {', '.join(TARGET_USERS)}, how many questions are about billing?"
    )

    print(f"Context: {args.tickets} tickets ({len(context):,} chars) — offloaded, "
          f"never placed in a prompt")
    print(f"Query:   {query}\n")

    result = RecursiveLM(backend=backend).completion(query, context)

    print(f"\nAnswer:       {result['response']}")
    print(f"Ground truth: {truth} billing questions from target users")

    import re

    reported = int(re.search(r"(\d+) of them", result["response"]).group(1))
    assert reported == truth, f"mismatch: model said {reported}, truth is {truth}"
    print("Verification passed: recursive answer matches ground truth.")


if __name__ == "__main__":
    main()
