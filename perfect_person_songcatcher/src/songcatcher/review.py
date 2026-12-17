"""Step 3: local web UI to review candidates and pick each song's start/end.

`songcatcher review` serves review.html on 127.0.0.1. Saving writes songs.json
and rejected.json, then rebuilds the playlist folder.

  GET  /                  the page
  GET  /api/state         songs, pending candidates, rejected
  GET  /api/window        loudness envelope + music score for an audio window
  GET  /api/audio         MP3 of an audio window (supports Range requests)
  GET  /api/transcript    Whisper segments for a window (cached)
  POST /api/save          {"songs": [...], "rejected": [...]}
"""

import functools
import json
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from songcatcher import paths, store
from songcatcher.detect import load_scores, music_over_speech_score
from songcatcher.export import export_playlist
from songcatcher.feed import Episode
from songcatcher.transcribe import load_audio_16k, transcribe_audio

PAGE = Path(__file__).with_name("review.html")
MAX_WINDOW_S = 15 * 60
_gpu_lock = threading.Lock()  # one Whisper (MLX) job at a time


@functools.cache
def _file_duration(path: Path) -> float:
    return float(sf.info(path).duration)


def audio_duration(slug: str) -> float | None:
    """Real length of the downloaded audio. The feed's itunes:duration can be
    stale (ep232 says 71.6 min; the file is 80.8), which would cut off the end."""
    src = paths.AUDIO_DIR / f"{slug}.mp3"
    if not store.SLUG_RE.match(slug) or not src.exists():
        return None
    return _file_duration(src)


def episode_duration(slug: str, ep: Episode | None) -> float | None:
    return audio_duration(slug) or (ep.duration_s if ep else None)


def window_bounds(slug: str, start: float, end: float, max_s: float) -> tuple:
    if not store.SLUG_RE.match(slug):
        raise ValueError("bad slug")
    start = max(0, int(start))
    end = min(int(max_s), int(np.ceil(end)))
    if not 0 < end - start <= MAX_WINDOW_S:
        raise ValueError("window must be between 0 and 15 minutes")
    return start, end


def window_audio(slug: str, start: int, end: int) -> Path:
    out = paths.REVIEW_CACHE_DIR / f"{slug}_{start}_{end}.mp3"
    if not out.exists():
        src = paths.AUDIO_DIR / f"{slug}.mp3"
        sr = sf.info(src).samplerate
        audio, _ = sf.read(src, start=start * sr, stop=end * sr)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp3")
        sf.write(tmp, audio, sr, format="MP3")
        tmp.rename(out)
    return out


def window_features(slug: str, start: int, end: int, fps: int = 10) -> dict:
    """Loudness envelope + the detector's music-over-speech score, at `fps`."""
    src = paths.AUDIO_DIR / f"{slug}.mp3"
    sr = sf.info(src).samplerate
    audio, _ = sf.read(src, start=start * sr, stop=end * sr, always_2d=True)
    mono = audio.mean(axis=1)
    hop = sr // fps
    n = len(mono) // hop
    rms = np.sqrt(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1))
    env = np.sqrt(rms / (rms.max() or 1.0))
    music: list[float] = []
    score_file = paths.SCORES_DIR / f"{slug}.npz"
    if score_file.exists():
        scores, classes, sfps = load_scores(score_file)
        m = music_over_speech_score(scores, classes)
        music = m[start * sfps : end * sfps].round(3).tolist()
    return {"fps": fps, "envelope": env.round(3).tolist(), "music": music}


def window_transcript(slug: str, start: int, end: int) -> list[dict]:
    """Whisper segments (absolute times) for a window, cached on disk."""
    cache = paths.REVIEW_CACHE_DIR / f"{slug}_{start}_{end}.transcript.json"
    if cache.exists():
        cached: list[dict] = json.loads(cache.read_text())
        return cached
    with _gpu_lock:
        audio = load_audio_16k(paths.AUDIO_DIR / f"{slug}.mp3", start, end - start)
        result = transcribe_audio(audio, condition_on_previous_text=False)
    segs = [
        {
            "start": start + s["start"],
            "end": start + s["end"],
            "text": s["text"].strip(),
        }
        for s in result["segments"]
    ]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(segs))
    return segs


def build_state(episodes: dict[int, Episode]) -> dict:
    def info(slug: str) -> dict:
        ep = episodes[int(slug.removeprefix("ep"))]
        return {
            "slug": slug,
            "episode_title": ep.title,
            "duration": episode_duration(slug, ep),
        }

    songs = store.load_songs()
    rejected = store.load_rejected()
    return {
        "songs": [
            {**info(slug), **{"version": "", "note": ""}, **lab}
            for slug, labs in songs.items()
            for lab in labs
        ],
        "candidates": [
            {**info(c["slug"]), **c} for c in store.pending_candidates(songs, rejected)
        ],
        "rejected": [{**info(r["slug"]), **r} for r in rejected],
    }


class ReviewHandler(BaseHTTPRequestHandler):
    episodes: dict[int, Episode] = {}

    def log_message(self, format: str, *args: Any) -> None:  # keep the CLI quiet
        pass

    def _json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _window(self) -> tuple[str, int, int]:
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        slug = q.get("slug", "")
        ep = self.episodes.get(int(slug.removeprefix("ep") or 0)) if slug else None
        max_s = episode_duration(slug, ep) or 10**6
        return (slug, *window_bounds(slug, float(q["start"]), float(q["end"]), max_s))

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        try:
            if route == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif route == "/api/state":
                self._json(build_state(self.episodes))
            elif route == "/api/window":
                self._json(window_features(*self._window()))
            elif route == "/api/transcript":
                self._json({"segments": window_transcript(*self._window())})
            elif route == "/api/audio":
                self._send(window_audio(*self._window()).read_bytes(), "audio/mpeg")
            else:
                self._json({"error": "not found"}, 404)
        except (ValueError, KeyError) as e:
            self._json({"error": str(e)}, 400)

    def _send(self, data: bytes, mime: str) -> None:
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else len(data) - 1
            else:  # suffix range: last N bytes
                a, b = len(data) - int(m.group(2)), len(data) - 1
            b = min(b, len(data) - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            data = data[a : b + 1]
        else:
            self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/save":
            return self._json({"error": "not found"}, 404)
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            songs = store.songs_from_list(payload["songs"])
            rejected = payload["rejected"]
        except (ValueError, KeyError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        store.save_songs(songs)
        store.save_rejected(rejected)
        exported = export_playlist(
            songs, self.episodes, paths.AUDIO_DIR, paths.PLAYLIST_DIR
        )
        self._json({"ok": True, "files": [p.name for _, p in exported]})


def serve(episodes: dict[int, Episode], port: int) -> None:
    ReviewHandler.episodes = episodes
    server = ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
    print(f"Review songs at http://127.0.0.1:{port}/  (Ctrl-C to stop)")
    server.serve_forever()
