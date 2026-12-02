"""Step 2: find stretches of each episode that are likely to be songs.

For each episode: score the audio (cached), detect "music without plain
talking" segments, then drop the two kinds of false positive that dominate:

* talking over a music bed (e.g. the "Get Real" segment): Speech stays high
* the show intro: anything starting in the first few seconds (the theme always
  opens the episode), or, when a pre-roll ad pushes it later, a candidate in
  the first few minutes whose transcript has the intro wording

Survivors are written to data/candidates/<slug>.json for review.
"""

import json
import re
import time
from collections.abc import Callable

from songcatcher import paths
from songcatcher.detect import Scorer, detect_segments, load_scores, score_file
from songcatcher.download import download_episode
from songcatcher.feed import Episode
from songcatcher.transcribe import load_audio_16k, transcribe_audio

MAX_SPEECH_MEAN = 0.2  # songs: ~0.05-0.13; talking over music: ~0.25-0.45
THEME_S = 10  # the intro theme starts within this many seconds
INTRO_WINDOW_S = 180  # pre-roll ads can push the intro this late
TRANSCRIBE_PAD_S = 3  # Whisper drops words at the very edges of a clip
# Whisper often hears "HeadGum" as "head gun"/"hate gum".
_INTRO_RE = re.compile(
    r"welcome (back )?to|where i'm perfect|h(ead|ate) ?g[ua][mn] podcast",
    re.IGNORECASE,
)


def shortlist(
    segments: list[dict], transcribe: Callable[[float, float], str]
) -> list[dict]:
    keep = []
    for seg in segments:
        if seg["speech_mean"] >= MAX_SPEECH_MEAN or seg["start"] < THEME_S:
            continue
        if seg["start"] < INTRO_WINDOW_S:
            if "text" not in seg:
                seg["text"] = transcribe(seg["start"], seg["end"])
            if _INTRO_RE.search(seg["text"]):
                continue
        keep.append(seg)
    return keep


def score_episodes(episodes: list[Episode]) -> None:
    """Download + score any episodes that haven't been scored yet."""
    scorer = None
    for ep in episodes:
        out = paths.SCORES_DIR / f"{ep.slug}.npz"
        if out.exists():
            continue
        audio = download_episode(paths.AUDIO_DIR, ep)
        scorer = scorer or Scorer()
        t0 = time.time()
        score_file(scorer, audio, out)
        print(f"{ep.slug}: scored in {time.time() - t0:.0f}s")


def find_candidates(episodes: list[Episode]) -> int:
    """Score (if needed), detect and shortlist. Returns total candidates."""
    # Score everything first: running Whisper (MLX) and the scorer (torch MPS)
    # back to back on the GPU can hang the scorer.
    score_episodes(episodes)

    total = 0
    paths.CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    for ep in episodes:
        scores, classes, fps = load_scores(paths.SCORES_DIR / f"{ep.slug}.npz")
        segments = [s.to_dict() for s in detect_segments(scores, classes, fps)]
        out = paths.CANDIDATES_DIR / f"{ep.slug}.json"
        # Reuse intro-check transcripts from a previous run.
        if out.exists():
            old = {
                (c["start"], c["end"]): c.get("text")
                for c in json.loads(out.read_text())
            }
            for seg in segments:
                if old.get((seg["start"], seg["end"])):
                    seg["text"] = old[(seg["start"], seg["end"])]
        audio_file = paths.AUDIO_DIR / f"{ep.slug}.mp3"

        def transcribe(start: float, end: float) -> str:
            start = max(0.0, start - TRANSCRIBE_PAD_S)
            audio = load_audio_16k(audio_file, start, end - start + TRANSCRIBE_PAD_S)
            return str(transcribe_audio(audio)["text"]).strip()

        kept = shortlist(segments, transcribe)
        out.write_text(json.dumps(kept, indent=2))
        total += len(kept)
        if kept:
            print(f"{ep.slug}: {len(kept)} candidate(s)")
    return total
