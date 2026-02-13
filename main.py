#!/usr/bin/env python3
"""
main.py
───────
Entry point for the YouTube Training Video Finder agent.

Usage:
    python main.py                          # interactive prompt
    python main.py "kubernetes networking"  # direct topic
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv

from agent import run_agent


def main() -> None:
    # Load .env file (if present) for API keys
    load_dotenv()

    # Get topic from CLI args or interactive prompt
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        print("╔════════════════════════════════════════════════════════════╗")
        print("║   YouTube Training Video Finder – Agentic Workflow        ║")
        print("╚════════════════════════════════════════════════════════════╝")
        print()
        topic = input("Enter a training topic: ").strip()
        if not topic:
            print("No topic provided. Exiting.")
            sys.exit(1)

    print(f"\n▶ Starting agent for topic: \"{topic}\"\n")

    # Run the agentic workflow
    query = (
        f"Find the best short-form YouTube training video on the topic: \"{topic}\". "
        f"Follow your full workflow: search → enrich & filter → score & rank → "
        f"get transcript → summarize."
    )

    result = run_agent(query)

    # Print the final summary
    print("\n" + "=" * 70)
    print("  FINAL RESULT")
    print("=" * 70 + "\n")
    print(result)
    print()


if __name__ == "__main__":
    main()
