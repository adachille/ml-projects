"""Filesystem layout: hand-curated files in the project root, everything
generated (audio, caches, the playlist) under data/ (gitignored)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SONGCATCHER_DATA", PROJECT_ROOT / "data"))

SONGS_FILE = PROJECT_ROOT / "songs.json"
REJECTED_FILE = PROJECT_ROOT / "rejected.json"

FEED_CACHE = DATA_DIR / "feed.xml"
AUDIO_DIR = DATA_DIR / "audio"
SCORES_DIR = DATA_DIR / "scores"
CANDIDATES_DIR = DATA_DIR / "candidates"
REVIEW_CACHE_DIR = DATA_DIR / "review_cache"
PLAYLIST_DIR = DATA_DIR / "playlist"
COVER_FILE = DATA_DIR / "cover.jpg"
