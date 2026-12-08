"""Transparent, offline review statistics for the MacBook Review Analyzer.

All aspect counts here are keyword *mentions*, never inferred aspect sentiment.
Source sentiment labels: 0 = negative, 1 = neutral, 2 = positive.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import pandas as pd

SENTIMENT_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

# Keywords are intentionally explainable. They are *not* an NLP/LLM classifier.
TOPIC_PATTERNS = {
    "Battery": r"\b(?:battery|charging|charger|charge|power life)\b",
    "Performance": r"\b(?:performance|fast|faster|speed|speedy|slow|sluggish|processor|cpu|chip|m1|m2|m3|m4|lag|lagging|ram)\b",
    "Price & value": r"\b(?:price|pricing|expensive|cheap|affordable|cost|worth|value|deal|dollar|budget)\b",
    "Screen & design": r"\b(?:screen|display|retina|resolution|design|color|colour|finish|keyboard|trackpad|bright|brightness)\b",
    "Portability": r"\b(?:weight|lightweight|light weight|portable|portability|heavy|thin|travel|carry)\b",
    "Software & setup": r"\b(?:macos|osx|mac os|software|windows|sequoia|setup|set up|apps|app|compatib|update|install|icloud|iphone|ipad)\b",
    "Ports & connectivity": r"\b(?:ports?|usb|thunderbolt|hdmi|bluetooth|wifi|wi-fi|connection|connectivity)\b",
    "Support & reliability": r"\b(?:support|repair|service|warranty|return|refund|crash|crashing|break|broken|defective|issue|problems?|failure|failed)\b",
}
_COMPILED = {topic: re.compile(pattern, re.I) for topic, pattern in TOPIC_PATTERNS.items()}
MACBOOK_PATTERN = re.compile(r"\bmac[\s-]?book\b", re.I)


def prepare_reviews(raw: pd.DataFrame, remove_duplicates: bool = True,
                    early_mentions_only: bool = False) -> pd.DataFrame:
    """Clean reviews and label source sentiment; preserve only present valid labels."""
    if "text" not in raw.columns:
        raise ValueError("The CSV must include a column named 'text'.")
    df = raw.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df.loc[df["text"].str.len().gt(0)].copy()
    if "label" in df.columns:
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df["sentiment"] = df["label"].map(SENTIMENT_MAP).fillna("Unlabeled")
    else:
        df["label"] = pd.NA
        df["sentiment"] = "Unlabeled"
    df["mentions_macbook"] = df["text"].str.contains(MACBOOK_PATTERN)
    if early_mentions_only:
        df = df.loc[df["text"].str[:300].str.contains(MACBOOK_PATTERN)].copy()
    if remove_duplicates:
        df["_normalized_text"] = df["text"].str.casefold().str.replace(r"\s+", " ", regex=True)
        df = df.drop_duplicates(subset="_normalized_text", keep="first").drop(columns="_normalized_text")
    df["topics"] = df["text"].map(find_topics)
    df = df.reset_index(drop=True)
    df["review_id"] = [f"R{i + 1:03d}" for i in range(len(df))]
    return df


def find_topics(text: str) -> list[str]:
    return [topic for topic, pattern in _COMPILED.items() if pattern.search(str(text))]


def topic_counts(df: pd.DataFrame) -> pd.Series:
    counter = Counter(topic for topics in df["topics"] for topic in topics)
    return pd.Series({topic: counter.get(topic, 0) for topic in TOPIC_PATTERNS}).sort_values(ascending=False)


def sentiment_counts(df: pd.DataFrame) -> pd.Series:
    c = df["sentiment"].value_counts()
    labels = SENTIMENT_ORDER + (["Unlabeled"] if "Unlabeled" in c else [])
    return pd.Series({label: int(c.get(label, 0)) for label in labels})


def offline_summary(df: pd.DataFrame) -> str:
    """An explicit rule-based descriptive overview. Not AI-generated."""
    if df.empty:
        return "No reviews match the current filters."
    c = sentiment_counts(df)
    total = len(df)
    p = int(c.get("Positive", 0))
    n = int(c.get("Negative", 0))
    neutral = int(c.get("Neutral", 0))
    topics = topic_counts(df)
    top = [(name, int(count)) for name, count in topics.items() if int(count) > 0][:3]
    top_text = ", ".join(f"{name} ({count} mentions)" for name, count in top) if top else "no predefined topics detected"
    return (f"Of **{total} reviews**, the source dataset labels **{p} positive**, "
            f"**{neutral} neutral**, and **{n} negative**. "
            f"Most frequently detected topics: **{top_text}**. "
            "These topic counts show *mentions*, not whether each topic was liked or disliked.")


def sample_for_ai(df: pd.DataFrame, max_reviews: int = 15) -> pd.DataFrame:
    """Reproducible, reasonably sentiment-balanced sample with no repeat reviews."""
    if df.empty:
        return df.copy()
    n = min(max(1, int(max_reviews)), len(df))
    if len(df) <= n:
        return df.copy()
    # Include some minority sentiment records, not just the most common label.
    selected: list[int] = []
    for sentiment in ("Negative", "Neutral", "Positive"):
        available = df.loc[df["sentiment"].eq(sentiment)]
        if not available.empty:
            samples = available.sample(n=min(2, len(available), n - len(selected)), random_state=23)
            selected.extend(samples.index.tolist())
        if len(selected) >= n:
            break
    remaining = df.drop(index=selected).sample(n=n - len(selected), random_state=23)
    selected.extend(remaining.index.tolist())
    return df.loc[selected].sort_index().copy()


def ai_input(sample: pd.DataFrame, max_chars: int = 1000) -> str:
    """Limit prompt size and label untrusted input records clearly."""
    blocks = []
    for _, row in sample.iterrows():
        text = str(row["text"])[:max_chars]
        blocks.append(f"[Review {row['review_id']} | source sentiment: {row['sentiment']}]\n{text}")
    return "\n\n--- END REVIEW ---\n\n".join(blocks)
