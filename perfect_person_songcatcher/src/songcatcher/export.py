"""Export kept songs (songs.json) as a tagged MP3 playlist."""

import io
import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from mutagen.id3 import APIC, COMM, ID3, TALB, TDRC, TIT2, TPE1, TPE2, TRCK
from PIL import Image

from songcatcher import paths
from songcatcher.feed import USER_AGENT, Episode, fetch_feed, parse_cover_url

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
    text = re.sub(r"\s*/\s*", " - ", text)
    return re.sub(r"[^\w\s.,'&()!-]", "", text).strip().rstrip(".")


def podcast_cover(size: int = 1000) -> bytes:
    """The show's cover art from the RSS feed, resized to `size` px JPEG (it's
    embedded in every MP3, so keep it small). Cached in data/cover.jpg."""
    if not paths.COVER_FILE.exists():
        url = parse_cover_url(fetch_feed(paths.FEED_CACHE))
        if not url:
            raise RuntimeError("The podcast feed has no cover image")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            image = Image.open(io.BytesIO(resp.read())).convert("RGB")
        image.thumbnail((size, size))
        paths.COVER_FILE.parent.mkdir(parents=True, exist_ok=True)
        image.save(paths.COVER_FILE, "JPEG", quality=90)
    return paths.COVER_FILE.read_bytes()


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
    tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover))
    # ID3v2.3 rather than mutagen's default v2.4: it's what Spotify, Windows
    # and most other players read reliably (including embedded artwork).
    tags.update_to_v23()
    tags.save(out, v2_version=3)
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


def playlist_order(song: tuple[int, dict]) -> tuple:
    """Sort key: numbered tracks first; then by episode, with versions of a
    song (which share its end time) together, main cut first."""
    episode, lab = song
    track = lab.get("track")
    return (track is None, track or 0, episode, lab["end"], lab.get("version") or "")


def export_playlist(
    labels: dict[str, list[dict]],
    episodes: dict[int, Episode],
    audio_dir: Path,
    out_dir: Path,
) -> list[tuple[Track, Path]]:
    """Rebuild `out_dir` from labels: one track per entry (versions included).
    Songs with a "track" number come first in that order; the rest follow in
    episode order."""
    songs = sorted(
        (
            (int(slug.removeprefix("ep")), lab)
            for slug, labs in labels.items()
            for lab in labs
        ),
        key=playlist_order,
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cover = podcast_cover()
    (out_dir / "cover.jpg").write_bytes(cover)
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
