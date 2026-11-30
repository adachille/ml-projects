"""Find stretches of an episode that are likely to be songs.

Miles's songs are sung over a backing track, so the signal we use is "music is
playing and the model doesn't hear plain talking". A pretrained sound-event
model (PANNs Cnn14_DecisionLevelMax, trained on AudioSet) gives per-frame
probabilities for Music/Speech/Rapping; we cache them per episode at SCORE_FPS
and threshold `Music * (1 - Speech)`. (The AudioSet *singing* classes don't
fire on these songs at all, so we don't use them.)
"""

import csv
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import torch

from songcatcher.download import download_file
from songcatcher.feed import USER_AGENT

SAMPLE_RATE = 32000
MODEL_FPS = 100  # PANNs hop size 320 @ 32kHz
SCORE_FPS = 10  # resolution we cache scores at
# "Rapping" isn't part of the detection score (it also fires on talking over a
# beat) but is the best signal for ranking candidates: songs score highest.
KEPT_CLASSES = ["Music", "Speech", "Rapping"]

PANNS_DIR = Path.home() / "panns_data"  # hard-coded by panns_inference
LABELS_CSV = PANNS_DIR / "class_labels_indices.csv"
LABELS_URL = (
    "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/"
    "class_labels_indices.csv"
)
CHECKPOINT = PANNS_DIR / "Cnn14_DecisionLevelMax.pth"
CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/"
    "Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
)


def _ensure_panns_labels() -> None:
    """panns_inference reads this CSV when imported, and if it's missing tries
    to fetch it by shelling out to `wget` (often not installed). Fetch it
    ourselves first."""
    if not LABELS_CSV.exists():
        PANNS_DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(LABELS_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            LABELS_CSV.write_bytes(resp.read())


_ensure_panns_labels()
from panns_inference.models import Cnn14_DecisionLevelMax  # noqa: E402

# Tuned on the first confirmed songs: catches all of them while keeping ~3
# candidates per episode. A wide merge gap stitches songs back together where
# the vocals briefly drown out the beat.
DETECT_DEFAULTS = {
    "smooth_s": 5.0,
    "high": 0.35,
    "low": 0.25,
    "min_duration": 10.0,
    "merge_gap": 15.0,
}


# --- scoring ---------------------------------------------------------------


def ensure_checkpoint() -> None:
    if not CHECKPOINT.exists() or CHECKPOINT.stat().st_size < 3e8:
        download_file(CHECKPOINT_URL, CHECKPOINT, desc="PANNs checkpoint")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Scorer:
    def __init__(self, device: str | None = None) -> None:
        ensure_checkpoint()
        self.device = device or pick_device()
        with open(LABELS_CSV) as f:
            labels = [row[2] for row in list(csv.reader(f))[1:]]
        self.class_idx = [labels.index(c) for c in KEPT_CLASSES]
        model = Cnn14_DecisionLevelMax(
            sample_rate=SAMPLE_RATE,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14000,
            classes_num=len(labels),
        )
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        self.model = model.to(self.device).eval()

    def score(
        self,
        audio: np.ndarray,
        chunk_s: float = 30.0,
        context_s: float = 2.0,
        batch_size: int = 8,
    ) -> np.ndarray:
        """Return (frames, len(KEPT_CLASSES)) probabilities at MODEL_FPS.

        Audio is processed in fixed-size chunks with `context_s` of overlap on
        each side so chunk edges don't see artificial silence.
        """
        chunk = int(chunk_s * SAMPLE_RATE)
        ctx = int(context_s * SAMPLE_RATE)
        padded = np.pad(audio.astype(np.float32), (ctx, ctx + chunk))
        starts = list(range(0, len(audio), chunk))
        ctx_frames = int(context_s * MODEL_FPS)
        chunk_frames = int(chunk_s * MODEL_FPS)

        outputs: list[np.ndarray] = []
        for i in range(0, len(starts), batch_size):
            batch = np.stack(
                [padded[s : s + chunk + 2 * ctx] for s in starts[i : i + batch_size]]
            )
            with torch.no_grad():
                out = self.model(torch.from_numpy(batch).to(self.device), None)
            frames = out["framewise_output"][:, :, self.class_idx].float().cpu()
            outputs.extend(frames.numpy()[:, ctx_frames : ctx_frames + chunk_frames])

        total_frames = int(len(audio) / SAMPLE_RATE * MODEL_FPS)
        return np.concatenate(outputs)[:total_frames]


def pool(frames: np.ndarray, src_fps: int = MODEL_FPS, dst_fps: int = SCORE_FPS):
    """Mean-pool frame scores down to a coarser frame rate."""
    factor = src_fps // dst_fps
    n = (len(frames) // factor) * factor
    return frames[:n].reshape(-1, factor, frames.shape[1]).mean(axis=1)


def score_file(scorer: Scorer, audio_file: Path, out: Path) -> Path:
    audio, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
    scores = pool(scorer.score(audio))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        scores=scores.astype(np.float16),
        classes=np.array(KEPT_CLASSES),
        fps=SCORE_FPS,
    )
    return out


def load_scores(path: Path) -> tuple[np.ndarray, list[str], int]:
    data = np.load(path)
    return data["scores"].astype(np.float32), list(data["classes"]), int(data["fps"])


# --- segment finding -------------------------------------------------------


@dataclass
class Segment:
    start: float
    end: float
    music_mean: float = 0.0
    speech_mean: float = 0.0
    rapping_max: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return x
    return np.convolve(x, np.ones(width) / width, mode="same")


def find_segments(
    score: np.ndarray,
    fps: int,
    high: float,
    low: float,
    min_duration: float,
    merge_gap: float,
) -> list[Segment]:
    """Hysteresis thresholding: a segment starts when the score crosses `high`
    and extends outward while it stays above `low`. Segments separated by at
    most `merge_gap` seconds are merged, then anything shorter than
    `min_duration` is dropped."""
    above_low = score >= low
    spans: list[tuple[int, int]] = []
    i, n = 0, len(score)
    while i < n:
        if score[i] >= high:
            s = i
            while s > 0 and above_low[s - 1]:
                s -= 1
            e = i
            while e < n and above_low[e]:
                e += 1
            spans.append((s, e))
            i = e
        else:
            i += 1

    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= int(merge_gap * fps):
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))

    return [
        Segment(start=s / fps, end=e / fps)
        for s, e in merged
        if (e - s) / fps >= min_duration
    ]


def music_over_speech_score(scores: np.ndarray, classes: list[str]) -> np.ndarray:
    """High when music is playing and the model doesn't hear plain talking."""
    music = scores[:, classes.index("Music")]
    speech = scores[:, classes.index("Speech")]
    return np.asarray(music * (1.0 - speech))


def detect_segments(
    scores: np.ndarray, classes: list[str], fps: int, **overrides: float
) -> list[Segment]:
    params = {**DETECT_DEFAULTS, **overrides}
    smooth_s = params.pop("smooth_s")
    score = smooth(music_over_speech_score(scores, classes), int(smooth_s * fps))
    segments = find_segments(score, fps, **params)
    music = scores[:, classes.index("Music")]
    speech = scores[:, classes.index("Speech")]
    rap = scores[:, classes.index("Rapping")]
    for seg in segments:
        s, e = int(seg.start * fps), int(seg.end * fps)
        seg.music_mean = float(music[s:e].mean())
        seg.speech_mean = float(speech[s:e].mean())
        seg.rapping_max = float(rap[s:e].max())
    return segments
