"""Export confirmed songs (labels.json) as a tagged MP3 playlist."""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure
from mutagen.id3 import APIC, COMM, ID3, TALB, TDRC, TIT2, TPE1, TPE2, TRCK

from songcatcher.feed import Episode

ALBUM = "Perfect Person Songs"
ARTIST = "Miles Bonsignore"


@dataclass
class Track:
    number: int
    title: str
    episode_number: int
    episode_title: str
    year: str
    start: float
    end: float
    source: Path


def apply_fades(
    audio: np.ndarray, sr: int, fade_in_s: float, fade_out_s: float
) -> np.ndarray:
    """Linear fade in/out. Works on mono (n,) or multichannel (n, ch) audio."""
    out = audio.astype(np.float32, copy=True)
    n_in = min(int(fade_in_s * sr), len(out))
    n_out = min(int(fade_out_s * sr), len(out))
    shape = (-1,) + (1,) * (out.ndim - 1)
    if n_in:
        out[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32).reshape(shape)
    if n_out:
        out[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32).reshape(shape)
    return out


def normalize(
    audio: np.ndarray, target_rms_db: float = -18.0, peak_db: float = -1.0
) -> np.ndarray:
    """Scale to a common RMS loudness so tracks play at similar volume, without
    letting peaks exceed `peak_db` (simple gain, no compression)."""
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    if rms == 0 or peak == 0:
        return audio
    gain = min(10 ** (target_rms_db / 20) / rms, 10 ** (peak_db / 20) / peak)
    return (audio * gain).astype(np.float32)


def safe_filename(text: str) -> str:
    return re.sub(r"[^\w\s.,'&()!-]", "", text).strip().rstrip(".")


def make_cover(path: Path) -> Path:
    fig = Figure(figsize=(6, 6), dpi=100)
    fig.patch.set_facecolor("#f6c1d0")
    fig.text(
        0.5,
        0.58,
        "Perfect\nPerson",
        ha="center",
        va="center",
        fontsize=58,
        fontweight="bold",
        color="#2b1a33",
        linespacing=0.9,
    )
    fig.text(
        0.5,
        0.25,
        "the songs",
        ha="center",
        va="center",
        fontsize=30,
        style="italic",
        color="#2b1a33",
    )
    fig.savefig(path, facecolor=fig.get_facecolor())
    return path


def export_track(
    track: Track, total: int, out_dir: Path, cover: bytes, pad: float = 1.0
) -> Path:
    info = sf.info(track.source)
    sr = info.samplerate
    start = max(0.0, track.start - pad)
    end = min(info.duration, track.end + pad)
    audio, _ = sf.read(track.source, start=int(start * sr), stop=int(end * sr))
    audio = normalize(apply_fades(audio, sr, fade_in_s=0.3, fade_out_s=1.5))

    out = out_dir / f"{track.number:02d} - {safe_filename(track.title)}.mp3"
    sf.write(out, audio, sr, format="MP3")

    mm, ss = divmod(int(track.start), 60)
    hh, mm = divmod(mm, 60)
    tags = ID3()
    tags.add(TIT2(encoding=3, text=track.title))
    tags.add(TPE1(encoding=3, text=ARTIST))
    tags.add(TPE2(encoding=3, text=ARTIST))
    tags.add(TALB(encoding=3, text=ALBUM))
    tags.add(TRCK(encoding=3, text=f"{track.number}/{total}"))
    tags.add(TDRC(encoding=3, text=track.year))
    tags.add(
        COMM(
            encoding=3,
            lang="eng",
            desc="",
            text=f"From Perfect Person ep. {track.episode_title} "
            f"at {hh}:{mm:02d}:{ss:02d}",
        )
    )
    tags.add(APIC(encoding=3, mime="image/png", type=3, desc="Cover", data=cover))
    tags.save(out)
    return out


def write_m3u(out_dir: Path, tracks: list[tuple[Track, Path]]) -> Path:
    lines = ["#EXTM3U", f"#PLAYLIST:{ALBUM}"]
    for track, path in tracks:
        secs = int(sf.info(path).duration)
        lines.append(f"#EXTINF:{secs},{ARTIST} - {track.title}")
        lines.append(path.name)
    out = out_dir / f"{ALBUM}.m3u8"
    out.write_text("\n".join(lines) + "\n")
    return out


def track_title(label: dict) -> str:
    version = label.get("version")
    return f"{label['title']} ({version})" if version else label["title"]


def export_playlist(
    labels: dict[str, list[dict]],
    episodes: dict[int, Episode],
    audio_dir: Path,
    out_dir: Path,
) -> list[tuple[Track, Path]]:
    """Rebuild `out_dir` from labels: one track per entry (versions included),
    ordered by episode then start time."""
    songs = sorted(
        (
            (int(slug.removeprefix("ep")), lab)
            for slug, labs in labels.items()
            for lab in labs
        ),
        # Versions of a song share its end time, so they sit together, main first.
        key=lambda s: (s[0], s[1]["end"], s[1].get("version") or ""),
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cover = make_cover(out_dir / "cover.png").read_bytes()
    exported = []
    for i, (num, lab) in enumerate(songs, start=1):
        ep = episodes[num]
        track = Track(
            number=i,
            title=track_title(lab),
            episode_number=num,
            episode_title=ep.title,
            year=ep.published[:4],
            start=lab["start"],
            end=lab["end"],
            source=audio_dir / f"{ep.slug}.mp3",
        )
        exported.append((track, export_track(track, len(songs), out_dir, cover)))
    write_m3u(out_dir, exported)
    return exported
