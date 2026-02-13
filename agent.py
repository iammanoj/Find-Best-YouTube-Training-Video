"""
agent.py
────────
Agentic orchestration layer.

This module implements a **tool-calling agent loop** using the OpenAI Chat
Completions API.  The LLM (GPT-4o by default) acts as the orchestrator:
it receives a user query, decides which tools to invoke, interprets the
results, and continues until it has a final answer.

Architecture
~~~~~~~~~~~~
    User query
        │
        ▼
    ┌──────────────────┐
    │  Orchestrator LLM │ ◄──── system prompt (persona + instructions)
    └────────┬─────────┘
             │  decides which tool to call
             ▼
    ┌──────────────────┐
    │  Tool Dispatcher  │ ──► search_videos / enrich_and_filter /
    └────────┬─────────┘      score_and_rank / get_transcript
             │  returns tool output as a message
             ▼
    ┌──────────────────┐
    │  Orchestrator LLM │  ◄── reasons over results, may call another tool
    └────────┬─────────┘
             │  ... loop until done ...
             ▼
        Final answer (best video + summary)

Data passing: Tools that produce large datasets (search, enrich, score)
store their output in `_agent_state`.  Downstream tools read from state
automatically, so the LLM never needs to relay large JSON payloads.
"""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from youtube_tools import (
    search_youtube_videos,
    search_youtube_videos_extended,
    filter_and_enrich_videos,
    get_video_transcript,
)
from scoring import score_videos, format_ranking_table

# ── OpenAI client ────────────────────────────────────────────────────────
_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


# ── System prompt ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a **YouTube Training Video Curator** – an AI agent whose job is to
find the single best short-form, easy-to-understand training video on a topic
provided by the user.

## Your workflow (follow these steps in order)

1. **Search** – call `search_videos` with the user's topic.
2. **Enrich & Filter** – call `enrich_and_filter` (no arguments needed, it
   automatically uses the search results from step 1).
3. **Score & Rank** – call `score_and_rank` (no arguments needed, it
   automatically uses the enriched data from step 2). Review the ranking table.
4. **Get Transcript** – call `get_transcript` with the video_id of the #1 pick.
5. **Summarize** – Using the transcript, compose a summary of ≤ 1000 words that:
   • Opens with one sentence saying which video you picked and why.
   • Lists the **key ideas** as bullet points.
   • Closes with a brief "who should watch this" recommendation.

## Selection criteria (already embedded in the scoring, but verify)
- Channel should have a reasonably good subscriber base.
- Video should have high views relative to its peers in this search.
- Duration: 5–25 minutes.
- Published within the last 18 months.
- High like-to-view ratio (proxy for low negative reception).
- English language content.

## Rules
- You MUST call the tools in order; do not skip steps.
- If the transcript is unavailable, pick the next-best video and try again
  (call `get_transcript` with a different video_id).
- Always include the YouTube link (https://www.youtube.com/watch?v=VIDEO_ID).
- Be concise and factual in the summary.
"""


# ── Tool definitions (OpenAI function-calling schema) ────────────────────
# enrich_and_filter and score_and_rank take NO arguments —
# they use internal state from previous steps.  This avoids the LLM
# having to relay huge JSON blobs through its function arguments.

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_videos",
            "description": (
                "Search YouTube for training videos on a given topic. "
                "Returns a list of candidate videos (id, title, channel, date). "
                "Searches both medium-length and long videos to cover the 5-25 min range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The training topic to search for.",
                    },
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enrich_and_filter",
            "description": (
                "Fetch full video + channel metadata for the search results from "
                "the previous step, then apply hard filters (duration 5-25 min, "
                "age ≤ 18 months). No arguments needed — uses stored search results. "
                "Returns a count of videos that passed filtering."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_and_rank",
            "description": (
                "Score and rank the filtered videos using a weighted composite score. "
                "No arguments needed — uses stored enriched data. "
                "Returns a formatted ranking table with the top 10 videos."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_transcript",
            "description": (
                "Fetch the English transcript of a YouTube video. "
                "Input: a single video_id string. "
                "Output: the full transcript text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The YouTube video ID.",
                    },
                },
                "required": ["video_id"],
            },
        },
    },
]


# ── Tool dispatcher ──────────────────────────────────────────────────────

# Shared state between tool calls within a single agent run.
_agent_state: dict[str, Any] = {}


def _dispatch_tool(name: str, arguments: dict[str, Any]) -> str:
    """
    Execute a tool by name and return the result as a string.
    Large data is stored in _agent_state rather than returned verbatim.
    """
    if name == "search_videos":
        topic = arguments["topic"]
        print(f"\n🔍  Searching YouTube for: \"{topic}\" ...")
        results_medium = search_youtube_videos(topic, max_results=25)
        results_long   = search_youtube_videos_extended(topic, max_results=15)
        # Deduplicate by video_id
        seen = set()
        combined = []
        for v in results_medium + results_long:
            if v["video_id"] not in seen:
                seen.add(v["video_id"])
                combined.append(v)
        _agent_state["search_results"] = combined
        print(f"    ✓ Found {len(combined)} candidate videos.")
        # Return a concise summary for the LLM (not the full JSON)
        summary_lines = [f"Found {len(combined)} candidate videos:"]
        for i, v in enumerate(combined[:10], 1):
            summary_lines.append(
                f"  {i}. \"{v['title']}\" by {v['channel_title']} "
                f"(published {v['published_at'][:10]})"
            )
        if len(combined) > 10:
            summary_lines.append(f"  ... and {len(combined) - 10} more.")
        return "\n".join(summary_lines)

    elif name == "enrich_and_filter":
        search_results = _agent_state.get("search_results", [])
        if not search_results:
            return "ERROR: No search results found. Call search_videos first."
        print(f"\n📊  Enriching {len(search_results)} videos with metadata ...")
        enriched = filter_and_enrich_videos(search_results)
        _agent_state["enriched"] = enriched
        print(f"    ✓ {len(enriched)} videos passed hard filters (duration, age).")
        return (
            f"{len(enriched)} videos passed the hard filters "
            f"(duration 5-25 min, age ≤ 18 months) out of {len(search_results)} candidates. "
            f"Call score_and_rank next to see the ranking."
        )

    elif name == "score_and_rank":
        enriched = _agent_state.get("enriched", [])
        if not enriched:
            return "ERROR: No enriched data found. Call enrich_and_filter first."
        print("\n🏆  Scoring and ranking videos ...")
        scored = score_videos(enriched)
        _agent_state["scored"] = scored
        table = format_ranking_table(scored, top_n=10)
        print(f"\n{table}\n")

        # Build a detailed summary for the LLM to reason over
        result_parts = [table, "", "Top 3 details:"]
        for i, v in enumerate(scored[:3], 1):
            result_parts.append(
                f"\n#{i}: \"{v['title']}\"\n"
                f"  video_id: {v['video_id']}\n"
                f"  Score: {v['total_score']}/100\n"
                f"  Views: {v['view_count']:,} | Likes: {v['like_count']:,} | "
                f"Subscribers: {v['subscriber_count']:,}\n"
                f"  Duration: {v['duration_seconds'] // 60}m {v['duration_seconds'] % 60}s\n"
                f"  Published: {v['published_at'][:10]}\n"
                f"  URL: https://www.youtube.com/watch?v={v['video_id']}"
            )
        return "\n".join(result_parts)

    elif name == "get_transcript":
        video_id = arguments["video_id"]
        print(f"\n📝  Fetching transcript for video {video_id} ...")
        transcript = get_video_transcript(video_id)
        if transcript.startswith("[ERROR]"):
            print(f"    ⚠ {transcript}")
        else:
            word_count = len(transcript.split())
            print(f"    ✓ Transcript retrieved ({word_count:,} words).")
        return transcript

    else:
        return json.dumps({"error": f"Unknown tool: {name}"})


# ── Agent loop ───────────────────────────────────────────────────────────

def run_agent(user_query: str, model: str | None = None) -> str:
    """
    Run the full agentic loop:
      user_query → LLM decides tools → tools execute → LLM reasons → repeat
      → final answer

    Returns the agent's final text response (the summary).
    """
    global _agent_state
    _agent_state = {}

    client = _get_openai_client()
    model  = model or os.environ.get("OPENAI_MODEL", "gpt-4o")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query},
    ]

    max_iterations = 12  # safety limit
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        print(f"\n{'━' * 60}")
        print(f"  Agent iteration {iteration}")
        print(f"{'━' * 60}")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3,
        )

        choice = response.choices[0]

        # If the model wants to call tool(s)
        if choice.finish_reason == "tool_calls" or choice.message.tool_calls:
            # Add the assistant message (with tool_calls) to history
            messages.append(choice.message.model_dump())

            for tool_call in choice.message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                print(f"\n  → Calling tool: {fn_name}")
                result = _dispatch_tool(fn_name, fn_args)

                # Truncate very long results to stay within context limits
                if len(result) > 60_000:
                    result = result[:60_000] + "\n\n... [transcript truncated for length]"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        # If the model is done (no more tool calls)
        elif choice.finish_reason == "stop":
            final_text = choice.message.content or ""
            print(f"\n{'━' * 60}")
            print("  Agent finished.")
            print(f"{'━' * 60}\n")
            return final_text

        else:
            # Unexpected finish reason
            print(f"  ⚠ Unexpected finish_reason: {choice.finish_reason}")
            return choice.message.content or "[Agent ended unexpectedly]"

    return "[Agent reached maximum iterations without finishing]"
