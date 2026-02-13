# YouTube Training Video Finder – Agentic Workflow

An **AI agent** that finds the best short-form YouTube training video for any
topic you provide, then summarizes its content in ≤ 1000 words.

## How It Works

```
User provides a topic
        │
        ▼
┌───────────────────────┐
│  1. SEARCH            │  YouTube Data API – find candidate videos
│     (search_videos)   │  Searches both medium & long buckets
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  2. ENRICH & FILTER   │  Fetch video stats + channel subscriber counts
│     (enrich_and_filter)│  Hard-filter: 5-25 min, ≤ 18 months, English
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  3. SCORE & RANK      │  Weighted composite score:
│     (score_and_rank)  │    • 30% views  • 25% like ratio  • 20% subscribers
│                       │    • 15% recency  • 10% ideal duration
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  4. GET TRANSCRIPT    │  Fetch English transcript (manual or auto-generated)
│     (get_transcript)  │
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  5. SUMMARIZE         │  LLM generates a ≤ 1000-word summary with
│     (GPT-4o)          │  key ideas as bullet points
└───────────────────────┘
```

The **orchestrator LLM** (GPT-4o) drives the entire workflow using
OpenAI's tool-calling (function calling) API. At each step it decides which
tool to invoke, interprets the results, and proceeds to the next step.

## Prerequisites

| Requirement | How to get it |
|---|---|
| **Python 3.10+** | [python.org](https://www.python.org/downloads/) |
| **YouTube Data API v3 key** | [Google Cloud Console](https://console.cloud.google.com/apis/credentials) – enable "YouTube Data API v3" |
| **OpenAI API key** | [platform.openai.com](https://platform.openai.com/api-keys) |

## Setup

```bash
# 1. Clone / navigate to the project
cd Find-Best-YouTube-Training-Video

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Edit .env and paste your real keys
```

## Usage

```bash
# Interactive mode
python main.py

# Direct mode
python main.py "kubernetes networking"
python main.py "React hooks for beginners"
python main.py "machine learning with scikit-learn"
```

## Project Structure

```
├── main.py              # Entry point (CLI)
├── agent.py             # Agentic loop (OpenAI tool-calling orchestration)
├── youtube_tools.py     # YouTube Data API wrappers (search, details, transcript)
├── scoring.py           # Video scoring & ranking logic
├── requirements.txt     # Python dependencies
├── .env.example         # Template for API keys
└── README.md            # This file
```

## Selection Criteria

| Criterion | How it's evaluated |
|---|---|
| Good subscriber base | Channel subscriber count (log-scaled, 20% weight) |
| High views in group | Views relative to max in search results (30% weight) |
| Duration 5–25 min | Hard filter + ideal 8-18 min sweet spot (10% weight) |
| Published ≤ 18 months | Hard filter + linear recency bonus (15% weight) |
| Low negative reception | Like-to-view ratio as proxy (25% weight) |
| English language | `relevanceLanguage=en` + English transcript check |

## Customisation

- **Scoring weights**: edit `WEIGHTS` in `scoring.py`
- **Duration range**: edit `MIN_DURATION_SECONDS` / `MAX_DURATION_SECONDS` in `youtube_tools.py`
- **Age limit**: edit `MAX_AGE_MONTHS` in `youtube_tools.py`
- **LLM model**: set `OPENAI_MODEL` in `.env` (default: `gpt-4o`)
- **Search depth**: adjust `max_results` in the search functions

## Cost Notes

- **YouTube Data API**: free tier allows 10,000 quota units/day. Each run uses ~200-400 units.
- **OpenAI**: a typical run uses ~5,000-15,000 tokens (~$0.02-$0.08 with GPT-4o).
