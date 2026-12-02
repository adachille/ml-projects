"""The two hand-curated files, plus the candidate queue built from them.

songs.json     {"ep009": [{"start", "end", "title", "track"?, "version"?,
               "note"?}, ...]}  One entry per exported track. "track" sets the
               playlist position; "version" marks alternate cuts.
rejected.json  [{"slug", "start", "end", "note"?}, ...]
               Candidates reviewed and rejected, so `find` results that
               overlap them aren't shown again.
"""

import json
import re
from pathlib import Path
from typing import Any

from songcatcher import paths

SLUG_RE = re.compile(r"^ep\d{3}$")


def overlaps(a: dict, b: dict) -> bool:
    return bool(a["start"] < b["end"] and b["start"] < a["end"])


def _num(x: Any) -> float:
    """Round to 0.01s; keep whole seconds as ints so the JSON stays tidy."""
    v = round(float(x), 2)
    return int(v) if v.is_integer() else v


# --- songs.json --------------------------------------------------------------


def load_songs(path: Path = paths.SONGS_FILE) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def save_songs(labels: dict[str, list[dict]], path: Path = paths.SONGS_FILE) -> None:
    """Write songs.json, keeping its "_comment" and backing up the old file."""
    meta: dict[str, Any] = {}
    if path.exists():
        old = path.read_text()
        path.with_suffix(".json.bak").write_text(old)
        meta = {k: v for k, v in json.loads(old).items() if k.startswith("_")}
    path.write_text(json.dumps({**meta, **labels}, indent=2) + "\n")


def songs_from_list(songs: list[dict]) -> dict[str, list[dict]]:
    """Validate a flat list of songs (as sent by the editor) and group them by
    episode, sorted so versions of a song sit together (main cut first)."""
    labels: dict[str, list[dict]] = {}
    for s in songs:
        slug = s["slug"]
        if not SLUG_RE.match(slug):
            raise ValueError(f"bad episode slug {slug!r}")
        start, end = _num(s["start"]), _num(s["end"])
        if not 0 <= start < end:
            raise ValueError(f"{slug} {s.get('title')}: start must be before end")
        title = s.get("title", "").strip()
        if not title:
            raise ValueError(f"{slug} at {start}s: every song needs a title")
        entry: dict[str, Any] = {"start": start, "end": end, "title": title}
        if s.get("version", "").strip():
            entry["version"] = s["version"].strip()
        if s.get("track") not in (None, ""):
            track = int(s["track"])
            if track < 1:
                raise ValueError(f"{slug} {title}: track number must be 1 or more")
            entry["track"] = track
        if s.get("note"):
            entry["note"] = s["note"]
        labels.setdefault(slug, []).append(entry)
    for labs in labels.values():
        labs.sort(key=lambda e: (e["end"], e.get("version", "")))
    return dict(sorted(labels.items()))


# --- rejected.json -----------------------------------------------------------


def load_rejected(path: Path = paths.REJECTED_FILE) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def save_rejected(rejected: list[dict], path: Path = paths.REJECTED_FILE) -> None:
    clean = []
    for r in rejected:
        if not SLUG_RE.match(r["slug"]):
            raise ValueError(f"bad episode slug {r['slug']!r}")
        entry = {"slug": r["slug"], "start": _num(r["start"]), "end": _num(r["end"])}
        if r.get("note"):
            entry["note"] = r["note"]
        if entry not in clean:
            clean.append(entry)
    clean.sort(key=lambda r: (r["slug"], r["start"]))
    path.write_text(json.dumps(clean, indent=2) + "\n")


# --- candidate queue ---------------------------------------------------------


def load_candidates(slug: str) -> list[dict]:
    path = paths.CANDIDATES_DIR / f"{slug}.json"
    return json.loads(path.read_text()) if path.exists() else []


def pending_candidates(
    songs: dict[str, list[dict]], rejected: list[dict]
) -> list[dict]:
    """Candidates from `find` that don't overlap a kept song or a rejection,
    best first (songs have the highest Rapping scores)."""
    pending = []
    for path in sorted(paths.CANDIDATES_DIR.glob("ep*.json")):
        slug = path.stem
        done = songs.get(slug, []) + [r for r in rejected if r["slug"] == slug]
        for c in json.loads(path.read_text()):
            if not any(overlaps(c, d) for d in done):
                pending.append({**c, "slug": slug})
    pending.sort(key=lambda c: -c.get("rapping_max", 0))
    return pending
