"""Download episode audio with resume-safe temp files."""

import urllib.request
from pathlib import Path

from tqdm import tqdm

from songcatcher.feed import USER_AGENT, Episode


def audio_path(audio_dir: Path, episode: Episode) -> Path:
    return audio_dir / f"{episode.slug}.mp3"


def download_file(url: str, dest: Path, desc: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
            while chunk := resp.read(1 << 16):
                out.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def download_episode(audio_dir: Path, episode: Episode) -> Path:
    dest = audio_path(audio_dir, episode)
    if dest.exists():
        return dest
    return download_file(episode.url, dest, desc=episode.slug)
