"""
youtube_tools.py
────────────────
Thin wrappers around the YouTube Data API v3 and the
youtube-transcript-api library.  Each public function is designed to be
called as an *agent tool* (JSON-in → JSON-out).
"""

from __future__ import annotations

import os
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import isodate
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi

# ── Constants ────────────────────────────────────────────────────────────
MIN_DURATION_SECONDS = 5 * 60   # 5 minutes
MAX_DURATION_SECONDS = 25 * 60  # 25 minutes
MAX_AGE_MONTHS = 18

_youtube_client = None


def _get_youtube_client():
    """Lazy-initialise the YouTube Data API client."""
    global _youtube_client
    if _youtube_client is None:
        api_key = os.environ.get("YOUTUBE_API_KEY")
        if not api_key:
            raise RuntimeError("YOUTUBE_API_KEY environment variable is not set.")
        _youtube_client = build("youtube", "v3", developerKey=api_key)
    return _youtube_client


# ── Tool 1: Search ───────────────────────────────────────────────────────

def search_youtube_videos(topic: str, max_results: int = 25) -> list[dict[str, Any]]:
    """
    Search YouTube for videos matching *topic*.

    Returns a list of lightweight dicts:
        [{ "video_id", "title", "channel_id", "channel_title",
           "published_at", "description" }, ...]

    Applies server-side filters:
      • relevanceLanguage = "en"
      • publishedAfter     = 18 months ago
      • videoDuration      = "medium" (4–20 min per YouTube API)
      • type               = "video"
      • order              = "relevance"
    """
    yt = _get_youtube_client()
    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_MONTHS * 30)

    request = yt.search().list(
        part="snippet",
        q=topic,
        type="video",
        videoDuration="medium",          # 4-20 min bucket
        publishedAfter=cutoff.isoformat(),
        relevanceLanguage="en",
        maxResults=max_results,
        order="relevance",
    )
    response = request.execute()

    results = []
    for item in response.get("items", []):
        snippet = item["snippet"]
        results.append({
            "video_id":      item["id"]["videoId"],
            "title":         snippet["title"],
            "channel_id":    snippet["channelId"],
            "channel_title": snippet["channelTitle"],
            "published_at":  snippet["publishedAt"],
            "description":   snippet.get("description", ""),
        })
    return results


# ── Tool 1b: Extended search (includes "long" bucket) ───────────────────

def search_youtube_videos_extended(topic: str, max_results: int = 15) -> list[dict[str, Any]]:
    """
    A second search pass using videoDuration='long' (>20 min) to catch
    videos in the 20-25 minute sweet-spot that the 'medium' bucket misses.
    """
    yt = _get_youtube_client()
    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_MONTHS * 30)

    request = yt.search().list(
        part="snippet",
        q=topic,
        type="video",
        videoDuration="long",
        publishedAfter=cutoff.isoformat(),
        relevanceLanguage="en",
        maxResults=max_results,
        order="relevance",
    )
    response = request.execute()

    results = []
    for item in response.get("items", []):
        snippet = item["snippet"]
        results.append({
            "video_id":      item["id"]["videoId"],
            "title":         snippet["title"],
            "channel_id":    snippet["channelId"],
            "channel_title": snippet["channelTitle"],
            "published_at":  snippet["publishedAt"],
            "description":   snippet.get("description", ""),
        })
    return results


# ── Tool 2: Video details (batch) ───────────────────────────────────────

def get_video_details(video_ids: list[str]) -> list[dict[str, Any]]:
    """
    Fetch full metadata + statistics for up to 50 video IDs in one call.

    Returns a list of dicts:
        [{ "video_id", "title", "channel_id", "duration_seconds",
           "view_count", "like_count", "comment_count",
           "published_at", "default_audio_language", "tags" }, ...]
    """
    if not video_ids:
        return []

    yt = _get_youtube_client()

    # The API allows max 50 IDs per request
    all_details = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        request = yt.videos().list(
            part="snippet,contentDetails,statistics",
            id=",".join(batch),
        )
        response = request.execute()

        for item in response.get("items", []):
            snippet = item["snippet"]
            stats   = item.get("statistics", {})
            content = item["contentDetails"]

            duration_iso = content.get("duration", "PT0S")
            try:
                duration_seconds = int(isodate.parse_duration(duration_iso).total_seconds())
            except Exception:
                duration_seconds = 0

            all_details.append({
                "video_id":               item["id"],
                "title":                  snippet["title"],
                "channel_id":             snippet["channelId"],
                "duration_seconds":       duration_seconds,
                "view_count":             int(stats.get("viewCount", 0)),
                "like_count":             int(stats.get("likeCount", 0)),
                "comment_count":          int(stats.get("commentCount", 0)),
                "published_at":           snippet["publishedAt"],
                "default_audio_language": snippet.get("defaultAudioLanguage", ""),
                "tags":                   snippet.get("tags", []),
            })

    return all_details


# ── Tool 3: Channel details (batch) ─────────────────────────────────────

def get_channel_details(channel_ids: list[str]) -> dict[str, dict[str, Any]]:
    """
    Fetch subscriber count and metadata for a list of channel IDs.

    Returns a dict keyed by channel_id:
        { channel_id: { "title", "subscriber_count", "video_count" } }
    """
    if not channel_ids:
        return {}

    yt = _get_youtube_client()
    unique_ids = list(set(channel_ids))
    channel_map: dict[str, dict[str, Any]] = {}

    for i in range(0, len(unique_ids), 50):
        batch = unique_ids[i : i + 50]
        request = yt.channels().list(
            part="snippet,statistics",
            id=",".join(batch),
        )
        response = request.execute()

        for item in response.get("items", []):
            stats = item.get("statistics", {})
            channel_map[item["id"]] = {
                "title":            item["snippet"]["title"],
                "subscriber_count": int(stats.get("subscriberCount", 0)),
                "video_count":      int(stats.get("videoCount", 0)),
            }

    return channel_map


# ── Tool 4: Transcript fetcher ──────────────────────────────────────────

def get_video_transcript(video_id: str) -> str:
    """
    Fetch the English transcript of a YouTube video.

    Returns the full transcript as a single string.
    Falls back to auto-generated English if manual captions are absent.
    Returns an error message string if no transcript is available.
    """
    try:
        ytt = YouTubeTranscriptApi()

        # .fetch() is the simplest path — it tries to find an English
        # transcript (manual first, then auto-generated).
        fetched = ytt.fetch(video_id, languages=["en"])

        text_parts = [snippet.text for snippet in fetched]
        return " ".join(text_parts)

    except Exception as exc:
        return f"[ERROR] Could not retrieve transcript: {exc}"


# ── Tool 5: Filter & enrich ─────────────────────────────────────────────

def filter_and_enrich_videos(
    search_results: list[dict],
) -> list[dict[str, Any]]:
    """
    Given raw search results, fetch video + channel details, then apply
    hard filters (duration, age, language).  Returns enriched dicts that
    are ready for scoring.
    """
    if not search_results:
        return []

    video_ids   = [v["video_id"] for v in search_results]
    channel_ids = [v["channel_id"] for v in search_results]

    video_details   = get_video_details(video_ids)
    channel_details = get_channel_details(channel_ids)

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_MONTHS * 30)
    enriched = []

    for vd in video_details:
        # ── Hard filters ──
        # Duration
        if not (MIN_DURATION_SECONDS <= vd["duration_seconds"] <= MAX_DURATION_SECONDS):
            continue

        # Age
        try:
            pub = datetime.fromisoformat(vd["published_at"].replace("Z", "+00:00"))
            if pub < cutoff_date:
                continue
        except Exception:
            continue

        # Channel info
        ch = channel_details.get(vd["channel_id"], {})

        enriched.append({
            **vd,
            "channel_title":    ch.get("title", "Unknown"),
            "subscriber_count": ch.get("subscriber_count", 0),
            "channel_video_count": ch.get("video_count", 0),
            "days_since_published": (datetime.now(timezone.utc) - pub).days,
        })

    return enriched
