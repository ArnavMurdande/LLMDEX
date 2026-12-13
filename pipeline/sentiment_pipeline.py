"""
sentiment_pipeline.py — Community sentiment analysis module.

PART 6 UPGRADED: Now uses Gemini-based semantic classification with
VADER as fallback. Scrapes community mentions from free public sources,
performs sentiment scoring, and produces per-model sentiment metrics.

SOURCES:
    - Reddit public search RSS
    - Hacker News via the Algolia public API
    - X recent search when X_BEARER_TOKEN is configured

GEMINI INTEGRATION:
    - Batch classification of posts per model (12 per batch)
    - Validates relevance, scores sentiment, detects praise/criticism
    - Falls back to VADER on Gemini failure
    - Caches Gemini results for 24 hours

CONCURRENCY ARCHITECTURE:
    - Phase 1 (parallel): Scrape + clean + sample ALL models concurrently
    - Phase 2 (controlled): Gemini classification gated by GeminiSemaphore
    - GeminiSemaphore limits concurrent Gemini calls to available key count
    - Backpressure retry: quota failures retry once before VADER fallback
    - Dynamic key-aware concurrency via get_pool_stats()

OUTPUT:
    data/sentiment/latest.json

    Per-model fields:
    - community_sentiment: weighted average sentiment (-1 to 1)
    - mention_count: total mentions across all sources
    - controversy_index: ratio of polarized mentions
    - sentiment_trend: direction (positive, negative, stable)
    - confidence_score: min(1, valid_posts / 30)
    - sentiment_method: "gemini" or "vader_fallback"

SAFETY:
    - Sentiment is EXPERIMENTAL and NEVER influences ranking.
    - All data is labeled as experimental in the frontend.
    - Failures are logged but don't crash the pipeline.
    - _experimental: true is ALWAYS set
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import html
import json
import logging
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Try importing VADER — graceful fallback
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logger.warning("vaderSentiment not installed. Run: pip install vaderSentiment")

# Try importing requests
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


_reddit_request_lock = threading.Lock()
_reddit_last_request_at = 0.0


# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

MAX_MENTIONS_PER_MODEL = 80    # Balanced sample cap for the ten current leaders
BATCH_SIZE = 12                # Mentions per Gemini call — safer for Gemini latency
GEMINI_CALL_TIMEOUT = 90       # Seconds before a Gemini call is timed out
MAX_SCRAPE_WORKERS = 4         # Parallel workers for Phase 1 (scraping only)
SENTIMENT_CACHE_TTL = 86400    # 24 hours (in-memory + disk cache TTL)
QUOTA_RETRY_DELAY = 5          # Seconds to wait before retrying a quota-failed call
COOLDOWN_SECONDS = 300         # Must match utils.gemini_client.COOLDOWN_SECONDS
COMMUNITY_SOURCES = {"Reddit", "HackerNews", "X"}
SOURCE_PRIORITY = {"Reddit": 0, "X": 1, "HackerNews": 2}


# ──────────────────────────────────────────────────────────────
# GeminiSemaphore — dynamic key-aware concurrency control
# ──────────────────────────────────────────────────────────────

_gemini_semaphore: Optional[threading.Semaphore] = None
_gemini_semaphore_lock = threading.Lock()
_gemini_concurrency_limit: int = 1


def _count_active_keys() -> Tuple[int, float]:
    """
    Query the KeyPool stats to count currently active (non-cooling) keys.

    Returns:
        (active_key_count, earliest_cooldown_expiry_timestamp)
        The expiry timestamp is 0 if no keys are in cooldown.
    """
    try:
        from utils.gemini_client import get_pool_stats
        stats = get_pool_stats()
        sentiment_stats = stats.get("sentiment", {})
    except Exception:
        return 1, 0.0

    active = 0
    earliest_expiry = 0.0
    now = time.time()

    for _key_id, info in sentiment_stats.items():
        status = info.get("status", "active")
        if status == "active":
            active += 1
        # Approximate expiry: cooldown started at some past time, expires after COOLDOWN_SECONDS
        # We can't get the exact start time from stats but we can still detect
        # all-cooled-down state and sleep conservatively.

    return active, earliest_expiry


def _sentiment_keys_configured() -> bool:
    """Check key presence without exposing or logging any key value."""
    return bool(
        os.environ.get("GEMINI_API_KEY", "").strip()
        or any(
            os.environ.get(f"GEMINI_SENTIMENT_KEY_{index}", "").strip()
            for index in range(1, 11)
        )
    )


def _build_gemini_semaphore() -> threading.Semaphore:
    """
    Build (or rebuild) the global GeminiSemaphore based on current active key count.

    Concurrency = max(1, active_keys), capped at 2 for safety.
    Logs the chosen limit.
    """
    global _gemini_semaphore, _gemini_concurrency_limit

    active_keys, _ = _count_active_keys()

    # If no active keys, try waiting for cooldown recovery
    if active_keys == 0:
        logger.warning(
            f"All Gemini keys cooling down — sleeping {COOLDOWN_SECONDS}s for recovery..."
        )
        time.sleep(COOLDOWN_SECONDS)
        active_keys, _ = _count_active_keys()
        if active_keys == 0:
            logger.warning("Still no active keys after cooldown wait. Forcing concurrency=1.")
            active_keys = 1

    limit = max(1, min(active_keys, 2))
    _gemini_concurrency_limit = limit
    sem = threading.Semaphore(limit)
    logger.info(f"Gemini concurrency limit set to {limit} (active keys: {active_keys})")
    return sem


def _get_gemini_semaphore() -> threading.Semaphore:
    """
    Lazy-initialize the global GeminiSemaphore (thread-safe).
    """
    global _gemini_semaphore
    with _gemini_semaphore_lock:
        if _gemini_semaphore is None:
            _gemini_semaphore = _build_gemini_semaphore()
    return _gemini_semaphore


def _reset_gemini_semaphore() -> None:
    """
    Force-rebuild the semaphore (called after key exhaustion is detected).
    """
    global _gemini_semaphore
    with _gemini_semaphore_lock:
        _gemini_semaphore = _build_gemini_semaphore()


# ──────────────────────────────────────────────────────────────
# Model names — dynamically read from the index (not hardcoded)
# ──────────────────────────────────────────────────────────────

_FAMILY_PREFIXES = [
    "GPT", "Claude", "Gemini", "DeepSeek", "Qwen",
    "Llama", "Grok", "GLM", "Kimi", "MiniMax",
    "Devstral", "Trinity",
]

_FALLBACK_MODELS = [
    "Claude Fable 5", "GPT-5.6 Sol", "Kimi K3", "Claude Opus 4.8",
    "Claude Sonnet 5", "Gemini 3.1 Pro", "DeepSeek V4", "Qwen 3.5",
    "Grok 4", "Llama 4",
]


def _detect_family(name: str) -> Optional[str]:
    """Detect model family from name using prefix matching."""
    if not name:
        return None
    normalized = name.strip()
    for fam in _FAMILY_PREFIXES:
        if normalized.startswith(fam):
            return fam
    return None


def get_models_for_sentiment(
    index_path: Optional[str] = None,
    limit: int = 10,
) -> List[str]:
    """
    Dynamically determine which models to scrape sentiment for.

    Reads the ranked index and selects the top ten distinct public releases.
    Effort variants such as ``(max)`` and ``(xhigh)`` count as one model.

    Falls back to _FALLBACK_MODELS if the index cannot be read.
    """
    if index_path is None:
        index_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "index", "latest.json"
        )

    try:
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, IOError) as e:
        logger.warning(f"Cannot read index data at {index_path}: {e}. Using fallback model list.")
        return _FALLBACK_MODELS

    if not index_data:
        return _FALLBACK_MODELS

    from utils.model_families import normalize_release_name

    ranked = sorted(
        (
            item
            for item in index_data
            if isinstance(item.get("performance_rank"), (int, float))
        ),
        key=lambda item: item["performance_rank"],
    )
    selected: List[str] = []
    seen: set[str] = set()
    for item in ranked:
        raw_name = item.get("canonical_name") or item.get("model_name") or ""
        name = normalize_release_name(raw_name)
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        selected.append(name)
        if len(selected) == limit:
            break

    return selected if selected else _FALLBACK_MODELS[:limit]


# ──────────────────────────────────────────────────────────────
# Mention cache (per model, persisted to disk)
# ──────────────────────────────────────────────────────────────

def _get_mention_cache_path(model_name: str, base_dir: Optional[str] = None) -> str:
    """Return the path to the cached mentions file for a model."""
    if base_dir is None:
        base_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "sentiment_cache"
        )
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", model_name)
    return os.path.abspath(os.path.join(base_dir, f"{safe_name}.json"))


def _load_mention_cache(model_name: str, base_dir: Optional[str] = None) -> Optional[List[dict]]:
    """Load cached mentions from disk if fresh (within SENTIMENT_CACHE_TTL)."""
    path = _get_mention_cache_path(model_name, base_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            entry = json.load(f)
        if time.time() - entry.get("timestamp", 0) < SENTIMENT_CACHE_TTL:
            logger.info(f"[{model_name}] Loaded {len(entry['mentions'])} mentions from disk cache")
            mentions = entry["mentions"]
            # Do not cache a temporary all-sources network outage.
            return mentions if mentions else None
    except (json.JSONDecodeError, IOError, KeyError):
        pass
    return None


def _save_mention_cache(model_name: str, mentions: List[dict], base_dir: Optional[str] = None) -> None:
    """Persist mentions to disk cache."""
    path = _get_mention_cache_path(model_name, base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"timestamp": time.time(), "mentions": mentions}, f)
    except IOError as e:
        logger.warning(f"[{model_name}] Failed to write mention cache: {e}")


# ──────────────────────────────────────────────────────────────
# Source scrapers
# ──────────────────────────────────────────────────────────────

def _build_search_query(model_name: str) -> str:
    """Build a disambiguation-aware search query globally."""
    name_lower = model_name.lower()
    
    # Specific provider-based disambiguation
    if "gemini" in name_lower:
        return f'"{model_name}" AND (Google OR AI OR LLM)'
    if "claude" in name_lower:
        return f'"{model_name}" AND (Anthropic OR AI OR LLM)'
    if "grok" in name_lower:
        return f'"{model_name}" AND (xAI OR Elon OR AI OR LLM)'
    if "llama" in name_lower:
        return f'"{model_name}" AND (Meta OR AI OR LLM)'
        
    # Universal disambiguation for everything else (avoids issues with "Kimi" or "MiMo")
    return f'"{model_name}" AND (AI OR LLM OR model OR "language model")'


def _xml_text(element: Optional[ET.Element]) -> str:
    """Convert escaped syndication content to plain text."""
    if element is None or not element.text:
        return ""
    value = html.unescape(element.text)
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def scrape_reddit_mentions(model_name: str, limit: int = 40) -> List[dict]:
    """Read recent model-specific Reddit discussions from public search RSS."""
    if not REQUESTS_AVAILABLE:
        return []
    mentions = []
    try:
        search_term = f'"{model_name}" AI model'
        query = requests.utils.quote(search_term)
        url = f"https://www.reddit.com/search.rss?q={query}&sort=new&t=month"
        headers = {
            "User-Agent": (
                "LLMDEX/2.0 public-model-sentiment "
                "(+https://github.com/ArnavMurdande/LLMDEX)"
            ),
            "Accept": "application/atom+xml,application/rss+xml;q=0.9",
        }
        global _reddit_last_request_at
        with _reddit_request_lock:
            delay = max(0.0, 2.5 - (time.monotonic() - _reddit_last_request_at))
            if delay:
                time.sleep(delay)
            resp = requests.get(url, headers=headers, timeout=15)
            _reddit_last_request_at = time.monotonic()
            if resp.status_code == 429:
                time.sleep(5)
                resp = requests.get(url, headers=headers, timeout=15)
                _reddit_last_request_at = time.monotonic()
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            namespace = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", namespace)[:limit]:
                title = _xml_text(entry.find("atom:title", namespace))
                content = _xml_text(entry.find("atom:content", namespace))
                link_node = entry.find("atom:link", namespace)
                text = f"{title} {content}".strip()
                mentions.append({
                    "source": "Reddit",
                    "text": text[:500],
                    "score": 1,
                    "created": _xml_text(entry.find("atom:updated", namespace)),
                    "url": link_node.get("href", "") if link_node is not None else "",
                })
        else:
            logger.warning(f"Reddit RSS returned {resp.status_code} for '{model_name}'")
        time.sleep(0.75)
    except Exception as e:
        logger.warning(f"Reddit scrape failed for '{model_name}': {e}")
    return mentions


def scrape_hackernews_mentions(model_name: str, limit: int = 75) -> List[dict]:
    """Scrape Hacker News stories and comments via Algolia public search API. No authentication required."""
    if not REQUESTS_AVAILABLE:
        return []
    mentions = []
    seen_ids = set()
    per_tag_limit = max(15, min(limit, 40))

    def _clean_hn_html(raw_html: str) -> str:
        text = html.unescape(raw_html or "")
        text = re.sub(r"</?(?:p|br|div|li)[^>]*>", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    try:
        for tag in ("comment", "story"):
            resp = requests.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={"query": model_name, "tags": tag, "hitsPerPage": per_tag_limit},
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                for hit in data.get("hits", []):
                    object_id = str(hit.get("objectID", "") or "")
                    if object_id and object_id in seen_ids:
                        continue
                    if object_id:
                        seen_ids.add(object_id)
                    if tag == "comment":
                        text = _clean_hn_html(hit.get("comment_text") or "")
                    else:
                        text = _clean_hn_html(f"{hit.get('title', '')} {hit.get('story_text') or ''}")
                    if not text:
                        continue
                    if len(model_name) < 6 and "AI" not in text and "LLM" not in text and "model" not in text:
                        continue
                    mentions.append({
                        "source": "HackerNews",
                        "text": text[:500],
                        "score": int(hit.get("points") or 0),
                        "created": hit.get("created_at"),
                        "url": f"https://news.ycombinator.com/item?id={object_id}",
                    })
            else:
                logger.warning(f"HN API ({tag}) returned {resp.status_code} for '{model_name}'")
            time.sleep(0.25)
    except Exception as e:
        logger.warning(f"HN scrape failed for '{model_name}': {e}")
    return mentions


def scrape_github_mentions(model_name: str, limit: int = 40) -> List[dict]:
    """Scrape GitHub issue mentions via public search API. No authentication required."""
    if not REQUESTS_AVAILABLE:
        return []
    mentions = []
    try:
        query = f'"{model_name}"'
        url = f"https://api.github.com/search/issues?q={query}+in:title&sort=created&order=desc&per_page={limit}"
        headers = {"Accept": "application/vnd.github.v3+json"}
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            for item in data.get("items", []):
                text = f"{item.get('title', '')} {item.get('body', '') or ''}"
                mentions.append({
                    "source": "GitHub",
                    "text": text[:500],
                    "score": item.get("comments", 0),
                    "created": item.get("created_at"),
                    "url": item.get("html_url", ""),
                })
        else:
            logger.warning(f"GitHub API returned {resp.status_code} for '{model_name}'")
        time.sleep(2)
    except Exception as e:
        logger.warning(f"GitHub scrape failed for '{model_name}': {e}")
    return mentions


def scrape_web_mentions(model_name: str, limit: int = 40) -> List[dict]:
    """Collect recent web/news reactions from Google News RSS."""
    if not REQUESTS_AVAILABLE:
        return []
    mentions: List[dict] = []
    try:
        query = requests.utils.quote(f'"{model_name}" AI model')
        url = (
            "https://news.google.com/rss/search"
            f"?q={query}&hl=en-US&gl=US&ceid=US:en"
        )
        response = requests.get(
            url,
            headers={"User-Agent": "LLMDEX/2.0 model-sentiment research"},
            timeout=15,
        )
        if response.status_code == 200:
            root = ET.fromstring(response.content)
            for item in root.findall("./channel/item")[:limit]:
                title = _xml_text(item.find("title"))
                description = _xml_text(item.find("description"))
                mentions.append(
                    {
                        "source": "Web",
                        "text": f"{title} {description}".strip()[:500],
                        "score": 1,
                        "created": _xml_text(item.find("pubDate")),
                        "url": _xml_text(item.find("link")),
                    }
                )
        else:
            logger.warning(
                f"Web RSS returned {response.status_code} for '{model_name}'"
            )
    except Exception as exc:
        logger.warning(f"Web scrape failed for '{model_name}': {exc}")
    return mentions


def scrape_x_mentions(model_name: str, limit: int = 40) -> List[dict]:
    """Use X's official recent-search API when a bearer token is configured."""
    if not REQUESTS_AVAILABLE:
        return []
    bearer_token = os.environ.get("X_BEARER_TOKEN", "").strip()
    if not bearer_token:
        return []
    try:
        response = requests.get(
            "https://api.x.com/2/tweets/search/recent",
            headers={"Authorization": f"Bearer {bearer_token}"},
            params={
                "query": f'"{model_name}" (AI OR LLM) -is:retweet lang:en',
                "max_results": max(10, min(limit, 100)),
                "tweet.fields": "created_at,public_metrics",
            },
            timeout=20,
        )
        if response.status_code != 200:
            logger.warning(f"X API returned {response.status_code} for '{model_name}'")
            return []
        mentions: List[dict] = []
        for post in response.json().get("data", []):
            metrics = post.get("public_metrics") or {}
            engagement = sum(
                int(metrics.get(field, 0) or 0)
                for field in (
                    "like_count",
                    "reply_count",
                    "retweet_count",
                    "quote_count",
                )
            )
            mentions.append(
                {
                    "source": "X",
                    "text": (post.get("text") or "")[:500],
                    "score": engagement,
                    "created": post.get("created_at"),
                    "url": f"https://x.com/i/web/status/{post.get('id', '')}",
                }
            )
        return mentions
    except Exception as exc:
        logger.warning(f"X scrape failed for '{model_name}': {exc}")
        return []


# ──────────────────────────────────────────────────────────────
# Deduplication & Spam Filtering
# ──────────────────────────────────────────────────────────────

def _deduplicate_mentions(mentions: List[dict]) -> List[dict]:
    """Remove duplicate posts based on text similarity."""
    seen_hashes = set()
    unique = []
    for m in mentions:
        text = (m.get("text") or "").strip().lower()[:100]
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            unique.append(m)
    return unique


def _filter_spam(mentions: List[dict]) -> List[dict]:
    """Filter obvious spam and low-quality posts."""
    spam_patterns = [
        r"buy\s+now", r"click\s+here", r"free\s+money",
        r"subscribe\s+to", r"follow\s+me", r"upvote\s+this",
        r"giveaway", r"promo\s+code",
    ]
    spam_regex = re.compile("|".join(spam_patterns), re.IGNORECASE)
    filtered = []
    for m in mentions:
        text = m.get("text", "")
        if len(text.strip()) < 15:
            continue
        if spam_regex.search(text):
            continue
        filtered.append(m)
    return filtered


def _filter_model_relevance(model_name: str, mentions: List[dict]) -> List[dict]:
    """Require the actual release name, not only its company or broad family."""
    def normalize(value: str) -> str:
        return re.sub(
            r"\s+",
            " ",
            re.sub(r"[^a-z0-9]+", " ", html.unescape(value or "").lower()),
        ).strip()

    full_name = normalize(model_name)
    parts = full_name.split()
    aliases = {full_name}
    if parts and parts[0] in {"claude", "gpt", "gemini"} and len(parts) > 2:
        # Allow dropping brand prefix for sub-brands (e.g. "Sonnet 5", "6.3 Astra"),
        # but never turn "Gemini 4 Neon" into bare "4 neon" which matches non-AI text.
        if not (parts[0] == "gemini" and parts[1].isdigit()):
            aliases.add(" ".join(parts[1:]))

    return [
        mention
        for mention in mentions
        if any(
            alias and re.search(rf"\b{re.escape(alias)}\b", normalize(mention.get("text", "")))
            for alias in aliases
        )
    ]


# ──────────────────────────────────────────────────────────────
# Mention Sampling
# ──────────────────────────────────────────────────────────────

def _sample_mentions(model_name: str, mentions: List[dict], max_count: int = MAX_MENTIONS_PER_MODEL) -> List[dict]:
    """
    Build a deterministic, source-balanced community sample.

    Round-robin selection prevents one large Hacker News result set from
    drowning out first-person Reddit or X reactions.
    """
    buckets: Dict[str, List[dict]] = {}
    for mention in mentions:
        source = mention.get("source", "")
        if source not in COMMUNITY_SOURCES:
            continue
        buckets.setdefault(source, []).append(mention)

    for source, items in buckets.items():
        buckets[source] = sorted(
            items,
            key=lambda item: (
                -(int(item.get("score", 0) or 0)),
                str(item.get("created", "")),
                str(item.get("text", "")),
            ),
        )

    ordered_sources = sorted(
        buckets,
        key=lambda source: SOURCE_PRIORITY.get(source, 99),
    )
    sampled: List[dict] = []
    cursor = 0
    while ordered_sources and len(sampled) < max_count:
        source = ordered_sources[cursor % len(ordered_sources)]
        if buckets[source]:
            sampled.append(buckets[source].pop(0))
        if not buckets[source]:
            ordered_sources.remove(source)
            cursor = 0
        elif ordered_sources:
            cursor += 1

    if len(mentions) > len(sampled):
        logger.info(
            f"[{model_name}] Kept {len(sampled)} community reactions from "
            f"{len(mentions)} collected items"
        )
    return sampled


# ──────────────────────────────────────────────────────────────
# Batching helper
# ──────────────────────────────────────────────────────────────

def batch_mentions(mentions: List[dict], batch_size: int = BATCH_SIZE) -> List[List[dict]]:
    """
    Split a flat list of mentions into chunks of at most batch_size.

    Returns:
        List of mention sub-lists (batches).
    """
    return [mentions[i:i + batch_size] for i in range(0, len(mentions), batch_size)]


# ──────────────────────────────────────────────────────────────
# Gemini Sentiment Classification
# ──────────────────────────────────────────────────────────────

SENTIMENT_SYSTEM_PROMPT = """You are analyzing public discussions about AI models.

STRICT RELEVANCE RULES:

Mark is_relevant = true ONLY if the post contains a clear opinion,
evaluation, experience, praise, criticism, or performance discussion
about the AI model itself.

Mark is_relevant = false if the post merely:

- mentions the model name without judging it
- asks procedural/setup questions
- discusses business or monetization
- discusses prompt usage without evaluation
- is meta chatter
- is only a bug report without sentiment
- is a repository issue, changelog, patch summary, or code-generation artifact
- is a news headline, launch announcement, or benchmark link without a user opinion

Prefer first-person usage reports and direct comparisons that explain what was
good, bad, faster, slower, more accurate, or less reliable. We only want posts
that help a person assess model quality.

For each item determine:

1) is_relevant (boolean)
2) sentiment_score (-1.0 to +1.0)
3) is_strong_praise (boolean)
4) is_strong_criticism (boolean)

Be conservative and strict.
Return a JSON array with one object per input item.
"""


# In-memory cache for Gemini sentiment results (24h TTL)
_sentiment_cache: Dict[str, Dict[str, Any]] = {}
_sentiment_cache_lock = threading.Lock()


def _is_quota_error(exc: Exception) -> bool:
    """Check if an exception looks like a quota / rate-limit error."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ["429", "quota", "rate limit", "resource_exhausted", "too many requests"])


def _normalize_gemini_response(raw: Any) -> Optional[List[dict]]:
    """Normalize a Gemini response to a plain list of classification dicts."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ["results", "items", "classifications", "data"]:
            if key in raw and isinstance(raw[key], list):
                return raw[key]
        return [raw]
    return None


def _call_gemini_with_timeout(
    prompt: str,
    timeout: float = GEMINI_CALL_TIMEOUT,
) -> Tuple[Optional[Any], Optional[Exception]]:
    """
    Execute a call_gemini() in a daemon thread, enforcing a wall-clock timeout.

    Returns:
        (result, exception) — exactly one will be non-None.
    """
    try:
        from utils.gemini_client import call_gemini
    except ImportError:
        return None, ImportError("gemini_client not available")

    result_holder: Dict[str, Any] = {}
    error_holder: Dict[str, Any] = {}

    def _run() -> None:
        try:
            result_holder["value"] = call_gemini(
                prompt=prompt,
                system_instruction=SENTIMENT_SYSTEM_PROMPT,
                pool_type="sentiment",
                temperature=0.1,
            )
        except Exception as exc:
            error_holder["exc"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        return None, TimeoutError(f"Gemini call timed out after {timeout}s")

    if "exc" in error_holder:
        return None, error_holder["exc"]

    return result_holder.get("value"), None


def analyze_batch_with_gemini(
    model_name: str,
    batch: List[dict],
    batch_index: int,
    total_batches: int,
) -> Optional[List[dict]]:
    """
    Send a single batch of mentions to Gemini for sentiment classification.

    Architecture:
    - Acquires GeminiSemaphore before calling (prevents key exhaustion)
    - Includes wall-clock timeout guard
    - Backpressure retry: on quota error waits QUOTA_RETRY_DELAY then retries once
    - Only falls back to None after retry failure

    Args:
        model_name: The AI model being analyzed
        batch: List of mention dicts for this batch
        batch_index: 1-based index of this batch (for logging)
        total_batches: Total number of batches (for logging)

    Returns:
        List of classification dicts, or None on unrecoverable failure.
    """
    batch_data = [
        {
            "index": i,
            "text": (m.get("text") or "")[:180],
            "source": m.get("source", "unknown"),
        }
        for i, m in enumerate(batch)
    ]

    prompt = (
    f"AI MODEL: {model_name}\n\n"
    f"Classify these posts:\n\n"
    f"{json.dumps(batch_data, separators=(',', ':'))}"
    )


    semaphore = _get_gemini_semaphore()

    for attempt in range(1):  # single attempt — retries burn quota, failures fall back to VADER
        if attempt == 1:
            logger.info(f"[{model_name}] Retrying Gemini call after quota error... (batch {batch_index}/{total_batches})")
            time.sleep(QUOTA_RETRY_DELAY)

        logger.info(
            f"[{model_name}] Waiting for available Gemini slot... "
            f"(batch {batch_index}/{total_batches}, attempt {attempt + 1})"
        )

        with semaphore:
            logger.info(
                f"[{model_name}] Processing batch {batch_index}/{total_batches} "
                f"({len(batch)} mentions, attempt {attempt + 1})"
            )
            raw, exc = _call_gemini_with_timeout(prompt, timeout=GEMINI_CALL_TIMEOUT)

        # Handle errors
        if exc is not None:
            if isinstance(exc, TimeoutError):
                logger.warning(
                    f"[{model_name}] Gemini timed out after {GEMINI_CALL_TIMEOUT}s "
                    f"on batch {batch_index}/{total_batches}"
                )
                return None  # Timeouts don't benefit from retry

            if _is_quota_error(exc):
                logger.warning(
                    f"[{model_name}] Quota error on batch {batch_index}/{total_batches}: {exc}"
                )
                if attempt == 0:
                    # Rebuild semaphore to reflect new key state before retry
                    _reset_gemini_semaphore()
                    continue  # → retry
                # Second attempt also quota-failed
                logger.error(
                    f"[{model_name}] Quota error persisted after retry on batch "
                    f"{batch_index}/{total_batches}. Falling back."
                )
                return None

            # Non-quota error — log and give up
            logger.warning(
                f"[{model_name}] Gemini error on batch {batch_index}/{total_batches}: "
                f"{type(exc).__name__}: {exc}"
            )
            return None

        # raw is valid
        if raw is None:
            logger.warning(
                f"[{model_name}] Gemini returned empty response for batch {batch_index}/{total_batches}"
            )
            return None

        result = _normalize_gemini_response(raw)
        if result is None:
            logger.warning(
                f"[{model_name}] Unexpected Gemini response type {type(raw)} "
                f"for batch {batch_index}/{total_batches}"
            )
            return None

        return result

    return None  # Should never reach here, but satisfies type checker


# ──────────────────────────────────────────────────────────────
# In-memory Gemini result caching & classification orchestration
# ──────────────────────────────────────────────────────────────

def _make_cache_key(model_name: str, mentions: List[dict]) -> str:
    fingerprint = f"{model_name}:{len(mentions)}:{mentions[0].get('text', '')[:50] if mentions else ''}"
    return hashlib.md5(fingerprint.encode()).hexdigest()


def _classify_with_gemini(model_name: str, mentions: List[dict]) -> Optional[List[dict]]:
    """
    Classify all mentions for a model using Gemini, in batches of BATCH_SIZE.

    - Checks in-memory cache first (24h TTL)
    - Sends batches sequentially through GeminiSemaphore
    - Gracefully degrades individual failed batches to placeholder entries
    - Returns None only if every single batch fails

    Returns:
        Flat list of classification results (one per mention), or None on total failure.
    """
    cache_key = _make_cache_key(model_name, mentions)

    with _sentiment_cache_lock:
        entry = _sentiment_cache.get(cache_key)
        if entry and time.time() - entry["timestamp"] < SENTIMENT_CACHE_TTL:
            logger.debug(f"[{model_name}] In-memory sentiment cache hit")
            return entry["results"]

    batches = batch_mentions(mentions, BATCH_SIZE)
    total_batches = len(batches)
    all_results: List[dict] = []
    any_success = False

    for idx, batch in enumerate(batches, start=1):
        batch_results = analyze_batch_with_gemini(model_name, batch, idx, total_batches)

        if batch_results is not None:
            any_success = True
            aligned: List[Optional[dict]] = [None] * len(batch)
            for pos, item in enumerate(batch_results):
                if not isinstance(item, dict):
                    continue
                item_idx = item.get("index")
                if isinstance(item_idx, int) and 0 <= item_idx < len(batch) and aligned[item_idx] is None:
                    aligned[item_idx] = item
                elif pos < len(batch) and aligned[pos] is None:
                    aligned[pos] = item
            for item in aligned:
                all_results.append(
                    item
                    if item is not None
                    else {
                        "is_relevant": True,
                        "sentiment_score": None,
                        "is_strong_praise": False,
                        "is_strong_criticism": False,
                        "_fallback": True,
                    }
                )
        else:
            # Graceful degradation: placeholder entries keep index alignment
            logger.warning(
                f"[{model_name}] Batch {idx}/{total_batches} failed — "
                f"inserting {len(batch)} placeholder entries"
            )
            for _ in batch:
                all_results.append({
                    "is_relevant": True,
                    "sentiment_score": None,
                    "is_strong_praise": False,
                    "is_strong_criticism": False,
                    "_fallback": True,
                })

        # Brief inter-batch pause to reduce burst pressure on the API
        if idx < total_batches:
            time.sleep(0.5)

    if not any_success:
        return None

    with _sentiment_cache_lock:
        _sentiment_cache[cache_key] = {
            "timestamp": time.time(),
            "results": all_results,
        }

    return all_results


# ──────────────────────────────────────────────────────────────
# Sentiment scoring (Gemini-enhanced + VADER fallback)
# ──────────────────────────────────────────────────────────────

def analyze_sentiment_gemini(model_name: str, mentions: List[dict]) -> dict:
    """
    Analyze sentiment using Gemini classification.
    Falls back to VADER if Gemini fails entirely.

    Returns per-model sentiment metrics including confidence_score.
    """
    if not mentions:
        return {
            "community_sentiment": None,
            "mention_count": 0,
            "controversy_index": None,
            "sentiment_trend": None,
            "confidence_score": 0,
            "sentiment_method": "none",
        }

    if not _sentiment_keys_configured():
        result = _analyze_sentiment_vader(mentions)
        result["sentiment_method"] = "vader_fallback"
        return result

    classifications = _classify_with_gemini(model_name, mentions)

    if classifications and len(classifications) > 0:
        return _compute_gemini_sentiment(mentions, classifications)
    else:
        logger.info(f"[{model_name}] All Gemini batches failed — falling back to VADER")
        result = _analyze_sentiment_vader(mentions)
        result["sentiment_method"] = "vader_fallback"
        return result


def _compute_gemini_sentiment(mentions: List[dict], classifications: List[dict]) -> dict:
    """Compute sentiment metrics from Gemini classification results."""
    valid_scores = []
    strong_praise_count = 0
    strong_criticism_count = 0
    total_valid = 0

    for i, classification in enumerate(classifications):
        if i >= len(mentions):
            break

        is_relevant = classification.get("is_relevant", True)
        if not is_relevant:
            continue

        total_valid += 1
        raw_score = classification.get("sentiment_score")

        # Placeholder from a timed-out/failed batch — count toward total but not scores
        if raw_score is None:
            continue

        sentiment_score = max(-1.0, min(1.0, float(raw_score)))
        engagement = max(1, int(mentions[i].get("score") or 1))

        valid_scores.append({
            "score": sentiment_score,
            "engagement": engagement,
        })

        if classification.get("is_strong_praise", False):
            strong_praise_count += 1
        if classification.get("is_strong_criticism", False):
            strong_criticism_count += 1

    if not valid_scores:
        return {
            "community_sentiment": None,
            "mention_count": len(mentions),
            "controversy_index": None,
            "sentiment_trend": None,
            "confidence_score": 0,
            "sentiment_method": "gemini",
        }

    total_weight = sum(math.log(s["engagement"] + 1) for s in valid_scores)
    if total_weight > 0:
        weighted_sentiment = sum(
            s["score"] * math.log(s["engagement"] + 1) for s in valid_scores
        ) / total_weight
    else:
        weighted_sentiment = sum(s["score"] for s in valid_scores) / len(valid_scores)

    controversy = (strong_praise_count + strong_criticism_count) / total_valid if total_valid > 0 else 0

    if weighted_sentiment > 0.1:
        trend = "positive"
    elif weighted_sentiment < -0.1:
        trend = "negative"
    else:
        trend = "stable"

    confidence_score = min(1.0, total_valid / 30)

    # Guardrail for low sample sizes
    if total_valid < 10:
        confidence_score = min(confidence_score, 0.25)
    elif total_valid < 20:
        confidence_score = min(confidence_score, 0.6)

    return {
        "community_sentiment": round(weighted_sentiment, 4),
        "mention_count": len(mentions),
        "controversy_index": round(controversy, 4),
        "sentiment_trend": trend,
        "confidence_score": round(confidence_score, 2),
        "sentiment_method": "gemini",
        "valid_posts": total_valid,
        "strong_praise_count": strong_praise_count,
        "strong_criticism_count": strong_criticism_count,
    }


def _analyze_sentiment_vader(mentions: List[dict]) -> dict:
    """Analyze sentiment using VADER (fallback method)."""
    if not mentions:
        return {
            "community_sentiment": None,
            "mention_count": 0,
            "controversy_index": None,
            "sentiment_trend": None,
            "confidence_score": 0,
        }

    if not VADER_AVAILABLE:
        return {
            "community_sentiment": None,
            "mention_count": len(mentions),
            "controversy_index": None,
            "sentiment_trend": None,
            "confidence_score": 0,
            "_note": "VADER not installed",
        }

    analyzer = SentimentIntensityAnalyzer()
    scores = []
    mixed_count = 0

    for mention in mentions:
        text = mention.get("text", "")
        if not text.strip():
            continue
        vs = analyzer.polarity_scores(text)
        compound = vs["compound"]
        engagement = max(1, int(mention.get("score") or 1))
        scores.append({
            "compound": compound,
            "source": mention.get("source", "unknown"),
            "engagement": engagement,
        })
        if vs["pos"] > 0.1 and vs["neg"] > 0.1:
            mixed_count += 1

    if not scores:
        return {
            "community_sentiment": None,
            "mention_count": len(mentions),
            "controversy_index": None,
            "sentiment_trend": None,
            "confidence_score": 0,
        }

    total_weight = sum(math.log(s["engagement"] + 1) for s in scores)
    if total_weight > 0:
        weighted_sentiment = sum(
            s["compound"] * math.log(s["engagement"] + 1) for s in scores
        ) / total_weight
    else:
        weighted_sentiment = sum(s["compound"] for s in scores) / len(scores)

    controversy = mixed_count / len(scores) if scores else 0

    if weighted_sentiment > 0.1:
        trend = "positive"
    elif weighted_sentiment < -0.1:
        trend = "negative"
    else:
        trend = "stable"

    confidence_score = min(1.0, len(scores) / 30)

    return {
        "community_sentiment": round(weighted_sentiment, 4),
        "mention_count": len(mentions),
        "controversy_index": round(controversy, 4),
        "sentiment_trend": trend,
        "confidence_score": round(confidence_score, 2),
    }


# ──────────────────────────────────────────────────────────────
# Quote extraction for UI display
# ──────────────────────────────────────────────────────────────

_PROFANITY_WORDS = {
    "fuck", "fucking", "fucked", "shit", "shitty", "bullshit",
    "damn", "ass", "bitch", "crap", "dick",
    "bastard", "piss", "hell", "wtf", "stfu", "lmao",
}


def _basic_profanity_filter(text: str) -> str:
    """Replace profane words with asterisks. Conservative filter."""
    words = text.split()
    cleaned = []
    for word in words:
        if word.lower().strip(".,!?;:'\"") in _PROFANITY_WORDS:
            cleaned.append("***")
        else:
            cleaned.append(word)
    return " ".join(cleaned)


def _strip_emojis(text: str) -> str:
    """Remove emoji characters from text."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001f926-\U0001f937"
        "\U00010000-\U0010ffff"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text).strip()


def _clean_links(text: str) -> str:
    """Remove markdown links and bare URLs."""
    text = html.unescape(text)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'<(?:a|img)\b.*$', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _extract_community_examples(
    mentions: List[dict],
    gemini_classifications: Optional[List[dict]] = None,
    max_quotes: int = 3,
    model_name: Optional[str] = None,
) -> List[dict]:
    """
    Extract the best community quotes for UI display.

    Selection logic:
    - 1 highest positive sentiment post
    - 1 highest negative sentiment post
    - 1 most engaged neutral post
    """
    if not mentions:
        return []

    QUALITY_KEYWORDS = [
        "better", "worse", "performance", "accuracy",
        "fast", "slow", "hallucinate", "hallucinates",
        "quality", "benchmark", "impressive", "bad",
        "good", "excellent", "weak", "strong",
        "latency", "speed", "coding", "reasoning",
        "use", "used", "using", "tried", "experience",
        "reliable", "unreliable", "prefer", "switched",
        "love", "hate", "best", "worst", "smart",
        "amazing", "awesome", "cheaper", "expensive",
        "helpful", "capable", "solid", "disappointing",
        "favorite", "favourite", "recommend", "upgrade", "downgrade",
    ]
    LOW_SIGNAL_PATTERNS = re.compile(
        r"(?:files changed|src/|pull request|issue template|"
        r"implemented and verified|provenance|tracking:|"
        r"pre-submission backlog|release notes|##\s|```)",
        re.IGNORECASE,
    )

    candidates = []
    vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None

    for i, m in enumerate(mentions):
        text = (m.get("text") or "").strip()
        source = m.get("source", "")
        if source not in COMMUNITY_SOURCES:
            continue
        if LOW_SIGNAL_PATTERNS.search(text):
            continue

        # Prefer posts that evaluate the model
        text_lower = text.lower()
        quality_hits = sum(1 for kw in QUALITY_KEYWORDS if kw in text_lower)

        # Skip low-signal posts unless highly upvoted
        if quality_hits == 0 and (m.get("score") or 0) < 5:
            continue

        if len(text) < 20:
            continue

        if gemini_classifications and i < len(gemini_classifications):
            cls = gemini_classifications[i]
            if not cls.get("is_relevant", True):
                continue
            raw = cls.get("sentiment_score")
            score = float(raw) if raw is not None else 0.0
        elif vader:
            vs = vader.polarity_scores(text)
            score = vs["compound"]
        else:
            score = 0

        candidates.append({
            "text": text.replace("\n", " ").strip(),
            "source": source,
            "url": m.get("url", ""),
            "engagement": max(1, int(m.get("score") or 1)),
            "sentiment": score,
            "source_priority": SOURCE_PRIORITY.get(source, 99),
        })

    if not candidates:
        return []

    selected = []
    seen_texts: set = set()

    # 1) Highest positive
    for c in sorted(
        candidates,
        key=lambda c: (-c["sentiment"], c["source_priority"], -c["engagement"]),
    ):
        if c["sentiment"] > 0:
            selected.append(c)
            seen_texts.add(c["text"][:50].lower())
            break

    # 2) Highest negative
    for c in sorted(
        candidates,
        key=lambda c: (c["sentiment"], c["source_priority"], -c["engagement"]),
    ):
        if c["sentiment"] < 0 and c["text"][:50].lower() not in seen_texts:
            selected.append(c)
            seen_texts.add(c["text"][:50].lower())
            break

    # 3) Most engaged neutral
    neutral = sorted(
        [c for c in candidates if -0.15 < c["sentiment"] < 0.15 and c["text"][:50].lower() not in seen_texts],
        key=lambda c: (c["source_priority"], -c["engagement"]),
    )
    if neutral:
        selected.append(neutral[0])
        seen_texts.add(neutral[0]["text"][:50].lower())

    # Fill remaining slots by engagement
    if len(selected) < max_quotes:
        for c in sorted(
            [c for c in candidates if c["text"][:50].lower() not in seen_texts],
            key=lambda c: (c["source_priority"], -c["engagement"]),
        ):
            if len(selected) >= max_quotes:
                break
            selected.append(c)
            seen_texts.add(c["text"][:50].lower())

    quotes = []
    for c in selected[:max_quotes]:
        text = c["text"]
        text = _clean_links(text)
        text = _strip_emojis(text)
        if model_name:
            normalized_model = re.sub(r"[^a-z0-9]+", " ", model_name.lower()).strip()
            aliases = [normalized_model]
            parts = normalized_model.split()
            if parts and parts[0] in {"claude", "gpt", "gemini"} and len(parts) > 2:
                if not (parts[0] == "gemini" and parts[1].isdigit()):
                    aliases.append(" ".join(parts[1:]))
            normalized_text = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
            matching_alias = next(
                (
                    alias
                    for alias in aliases
                    if alias and re.search(rf"\b{re.escape(alias)}\b", normalized_text)
                ),
                None,
            )
            if not matching_alias:
                continue
            alias_pattern = r"\b" + r"[^a-z0-9]+".join(
                re.escape(part) for part in matching_alias.split()
            ) + r"\b"
            match = re.search(alias_pattern, text, re.IGNORECASE)
            if match and match.start() > 90:
                text = "…" + text[max(0, match.start() - 55):].lstrip()
        if len(text) > 220:
            text = text[:217].rsplit(" ", 1)[0] + "..."
        text = _basic_profanity_filter(text)
        if len(text) < 15:
            continue
        source_label = "Hacker News" if c["source"] == "HackerNews" else c["source"]
        quotes.append({
            "source": source_label,
            "text": text,
            "url": c["url"],
        })

    if not quotes:
        return [{
            "source": "System",
            "text": "No relevant AI-specific discussions found in last 30 days.",
            "url": "",
        }]

    return quotes


# ──────────────────────────────────────────────────────────────
# Phase 1 worker: scrape + clean + sample (no Gemini)
# ──────────────────────────────────────────────────────────────

def _scrape_model_mentions(
    model_name: str,
    mention_cache_dir: Optional[str],
) -> Tuple[str, List[dict]]:
    """
    Scrape, deduplicate, filter, and sample mentions for one model.
    Uses disk cache to avoid re-scraping within TTL.

    Returns:
        (model_name, cleaned_mentions)
    """
    cached = _load_mention_cache(model_name, mention_cache_dir)
    if cached is not None:
        cached = [
            mention
            for mention in _filter_model_relevance(model_name, cached)
            if mention.get("source") in COMMUNITY_SOURCES
        ]
        logger.info(f"[{model_name}] Using cached mentions — skipping scrape")
        return model_name, _sample_mentions(model_name, cached)

    logger.info(
        f"[{model_name}] Scraping Reddit / HN"
        + (" / X..." if os.environ.get("X_BEARER_TOKEN", "").strip() else "...")
    )
    raw: List[dict] = []
    raw.extend(scrape_reddit_mentions(model_name))
    raw.extend(scrape_hackernews_mentions(model_name))
    raw.extend(scrape_x_mentions(model_name))

    raw = _filter_model_relevance(model_name, raw)
    raw = _deduplicate_mentions(raw)
    raw = _filter_spam(raw)
    _save_mention_cache(model_name, raw, mention_cache_dir)

    sampled = _sample_mentions(model_name, raw)

    # Keep the worker contract identical for cache hits and fresh scrapes.
    # Returning a metadata dict here used to make _prefilter_for_gemini iterate
    # the strings "mentions" and "raw_count", crashing the weekly workflow.
    return model_name, sampled



# ──────────────────────────────────────────────────────────────
# Pre-filter: reduce Gemini load with cheap heuristics
# ──────────────────────────────────────────────────────────────

def _prefilter_for_gemini(mentions: list) -> list:
    """Cheap heuristic filter to reduce Gemini load."""
    if not mentions:
        return mentions

    KEY_HINTS = [
        "better", "worse", "fast", "slow", "good", "bad",
        "benchmark", "performance", "accuracy",
        "hallucinate", "quality", "impressive"
    ]

    filtered = []
    for m in mentions:
        text = (m.get("text") or "").lower()

        # keep if strong signal
        if any(k in text for k in KEY_HINTS):
            filtered.append(m)
            continue

        # keep if highly upvoted (important discussions)
        if m.get("score", 0) >= 8:
            filtered.append(m)

    if len(filtered) < 12:
        selected_ids = {id(item) for item in filtered}
        remainder = sorted(
            (item for item in mentions if id(item) not in selected_ids),
            key=lambda item: item.get("score", 0),
            reverse=True,
        )
        filtered.extend(remainder[: 12 - len(filtered)])

    # hard cap to protect quota
    return filtered[:36]


# ──────────────────────────────────────────────────────────────
# Phase 2 worker: classify + score + extract quotes (Gemini-gated)
# ──────────────────────────────────────────────────────────────

def process_model_sentiment(
    model_name: str,
    mentions: List[dict],
) -> dict:
    """
    Run Gemini classification + sentiment scoring for one model.

    This is Phase 2 and is called sequentially after all mentions are scraped,
    with Gemini access gated by GeminiSemaphore inside analyze_batch_with_gemini.

    Args:
        model_name: Name of the AI model
        mentions: Pre-scraped, cleaned, sampled mention list

    Returns:
        Sentiment result dict for this model.
    """
    model_start = time.time()
    logger.info(f"[{model_name}] Starting Gemini classification ({len(mentions)} mentions)")

    sentiment = analyze_sentiment_gemini(model_name, mentions)
    sentiment["model_name"] = model_name
    sentiment["scraped_at"] = datetime.now(timezone.utc).isoformat()
    sentiment["_experimental"] = True  # SAFETY: always labeled
    source_counts: Dict[str, int] = {}
    for mention in mentions:
        source = mention.get("source", "Unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
    sentiment["source_counts"] = source_counts

    # Retrieve Gemini classifications from cache for quote selection
    cache_key = _make_cache_key(model_name, mentions)
    with _sentiment_cache_lock:
        cached_entry = _sentiment_cache.get(cache_key)
    gemini_cls = cached_entry.get("results") if cached_entry else None

    sentiment["community_examples"] = _extract_community_examples(
        mentions,
        gemini_classifications=gemini_cls,
        max_quotes=3,
        model_name=model_name,
    )
    sentiment["top_quotes"] = sentiment["community_examples"]  # backward compat

    elapsed = time.time() - model_start
    logger.info(
        f"[{model_name}] Completed sentiment in {elapsed:.1f}s — "
        f"{sentiment['mention_count']} mentions, "
        f"sentiment={sentiment.get('community_sentiment', 'N/A')}, "
        f"method={sentiment.get('sentiment_method', 'unknown')}"
    )

    return sentiment


# ──────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────

def run_sentiment_pipeline(
    model_names: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, dict]:
    """
    Run the full sentiment pipeline in two phases:

    Phase 1 — Parallel scraping (up to MAX_SCRAPE_WORKERS threads):
        For each model: load disk cache or scrape Reddit + HN + optional X,
        deduplicate, filter spam, and sample to MAX_MENTIONS_PER_MODEL.

    Phase 2 — Controlled Gemini classification (sequential, semaphore-gated):
        For each model: send batches of 12 mentions to Gemini via
        GeminiSemaphore, with backpressure retry on quota errors, and
        VADER fallback if Gemini is fully unavailable.

    Returns dict of model_name → sentiment data.
    """
    pipeline_start = time.time()

    if model_names is None:
        model_names = get_models_for_sentiment()

    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "sentiment"
        )
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    mention_cache_dir = os.path.join(os.path.dirname(output_dir), "sentiment_cache")
    os.makedirs(mention_cache_dir, exist_ok=True)

    num_models = len(model_names)
    scrape_workers = min(MAX_SCRAPE_WORKERS, num_models)

    # ── Pre-initialize GeminiSemaphore based on live key state ──
    if _sentiment_keys_configured():
        _get_gemini_semaphore()

    logger.info(
        f"Sentiment pipeline: {num_models} models | "
        f"Phase 1 scrape workers: {scrape_workers} | "
        f"Phase 2 method: "
        f"{'Gemini + VADER fallback' if _sentiment_keys_configured() else 'VADER'}"
    )

    # ── Phase 1: Parallel scraping ────────────────────────────
    phase1_start = time.time()
    logger.info("=== Phase 1: Scraping mentions (parallel) ===")

    mentions_by_model: Dict[str, List[dict]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=scrape_workers) as executor:
        futures = {
            executor.submit(_scrape_model_mentions, name, mention_cache_dir): name
            for name in model_names
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                name, mentions = future.result()
                mentions_by_model[name] = mentions
                logger.info(f"[{name}] Phase 1 complete — {len(mentions)} mentions ready")
            except Exception as exc:
                model_name = futures[future]
                logger.error(f"[{model_name}] Scrape phase failed: {exc}", exc_info=True)
                mentions_by_model[model_name] = []

    phase1_elapsed = time.time() - phase1_start
    logger.info(f"=== Phase 1 complete in {phase1_elapsed:.1f}s ===")

    # ── Phase 2: Serial Gemini classification (semaphore-gated internally) ──
    phase2_start = time.time()
    logger.info("=== Phase 2: Gemini classification (semaphore-controlled) ===")

    results: Dict[str, dict] = {}

    for model_name in model_names:
        mentions = mentions_by_model.get(model_name, [])
        try:
            if not isinstance(mentions, list):
                raise TypeError(
                    f"Expected a list of mentions, got {type(mentions).__name__}"
                )
            mentions = _prefilter_for_gemini(mentions)
            sentiment = process_model_sentiment(model_name, mentions)
            results[model_name] = sentiment
        except Exception as exc:
            logger.error(f"[{model_name}] Unhandled exception in classification: {exc}", exc_info=True)
            results[model_name] = {
                "model_name": model_name,
                "community_sentiment": None,
                "mention_count": 0,
                "controversy_index": None,
                "sentiment_trend": None,
                "confidence_score": 0,
                "sentiment_method": "error",
                "_experimental": True,
                "scraped_at": datetime.now(timezone.utc).isoformat(),
                "community_examples": [],
                "top_quotes": [],
            }

    phase2_elapsed = time.time() - phase2_start
    logger.info(f"=== Phase 2 complete in {phase2_elapsed:.1f}s ===")

    # ── Save output ───────────────────────────────────────────
    output_path = os.path.join(output_dir, "latest.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(list(results.values()), f, indent=2, default=str)

    total_elapsed = time.time() - pipeline_start
    succeeded = sum(1 for v in results.values() if v.get("sentiment_method") not in ("error", "none"))
    gemini_success = sum(1 for v in results.values() if v.get("sentiment_method") == "gemini")
    vader_fallback = sum(1 for v in results.values() if v.get("sentiment_method") == "vader_fallback")

    logger.info(
        f"Sentiment pipeline complete — "
        f"{succeeded}/{num_models} succeeded "
        f"({gemini_success} Gemini, {vader_fallback} VADER fallback). "
        f"Total runtime: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min). "
        f"Output: {output_path}"
    )

    return results


def merge_sentiment_with_dataset(
    dataset: List[dict],
    sentiment_path: Optional[str] = None,
) -> List[dict]:
    """
    Merge sentiment data into the main model dataset.

    SAFETY: Sentiment fields are always prefixed/labeled as experimental.
    They NEVER influence any ranking calculations.
    """
    if sentiment_path is None:
        sentiment_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "sentiment", "latest.json"
        )

    if not os.path.exists(sentiment_path):
        logger.info("No sentiment data found. Skipping merge.")
        return dataset

    try:
        with open(sentiment_path, "r", encoding="utf-8") as f:
            sentiment_data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load sentiment data: {e}")
        return dataset

    sentiment_lookup: Dict[str, dict] = {}
    for s in sentiment_data:
        name = s.get("model_name", "").lower().strip()
        sentiment_lookup[name] = s

    for model in dataset:
        model_name = (model.get("canonical_name") or model.get("model_name") or "").lower().strip()
        matched = sentiment_lookup.get(model_name)
        if not matched:
            for sname, sdata in sentiment_lookup.items():
                if sname in model_name or model_name in sname:
                    matched = sdata
                    break

        if matched:
            model["community_sentiment"] = matched.get("community_sentiment")
            model["mention_count"] = matched.get("mention_count", 0)
            model["controversy_index"] = matched.get("controversy_index")
            model["sentiment_trend"] = matched.get("sentiment_trend")
            model["sentiment_experimental"] = True
        else:
            model["community_sentiment"] = None
            model["mention_count"] = 0
            model["controversy_index"] = None
            model["sentiment_trend"] = None
            model["sentiment_experimental"] = True

    return dataset


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from dotenv import load_dotenv
    load_dotenv()
    from utils.logger import setup_logging
    setup_logging()
    run_sentiment_pipeline()
