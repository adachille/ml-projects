"""Parse the podcast RSS feed into a list of episodes."""

import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

FEED_URL = "https://rss.art19.com/perfect-person"
USER_AGENT = "songcatcher/0.1 (personal podcast archiver)"
ITUNES_NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}

_NUMBER_RE = re.compile(r"^\s*(\d+)\s*:")


@dataclass(frozen=True)
class Episode:
    guid: str
    title: str
    number: int | None
    published: str  # ISO 8601
    duration_s: int | None
    url: str
    size_bytes: int | None

    @property
    def slug(self) -> str:
        """Stable, filesystem-friendly id used for every cached artifact."""
        if self.number is not None:
            return f"ep{self.number:03d}"
        safe = re.sub(r"[^a-zA-Z0-9]+", "-", self.title).strip("-").lower()
        return safe[:60] or self.guid


def parse_duration(text: str | None) -> int | None:
    """Parse itunes:duration, which may be 'HH:MM:SS', 'MM:SS', or seconds."""
    if not text:
        return None
    try:
        parts = [int(p) for p in text.strip().split(":")]
    except ValueError:
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def parse_episode_number(title: str) -> int | None:
    """Use the number in the title ("9: We Got Too Stoned..."): it's what
    listeners use. The feed's itunes:episode tag is unreliable: off by one for
    episodes 1-63 (it counts the trailer, which it tags as 1) and swaps
    152/153."""
    match = _NUMBER_RE.match(title)
    return int(match.group(1)) if match else None


def parse_feed(xml_bytes: bytes) -> list[Episode]:
    root = ET.fromstring(xml_bytes)
    episodes = []
    for item in root.iterfind("channel/item"):
        enclosure = item.find("enclosure")
        if enclosure is None or not enclosure.get("url"):
            continue
        title = (item.findtext("title") or "").strip()
        pub = item.findtext("pubDate")
        length = enclosure.get("length")
        episodes.append(
            Episode(
                guid=(item.findtext("guid") or "").strip(),
                title=title,
                number=parse_episode_number(title),
                published=parsedate_to_datetime(pub).isoformat() if pub else "",
                duration_s=parse_duration(
                    item.findtext("itunes:duration", namespaces=ITUNES_NS)
                ),
                url=enclosure.get("url", ""),
                size_bytes=int(length) if length and length.isdigit() else None,
            )
        )
    return episodes


def parse_cover_url(xml_bytes: bytes) -> str | None:
    """The show's artwork: <itunes:image href> or the RSS <image><url>."""
    channel = ET.fromstring(xml_bytes).find("channel")
    if channel is None:
        return None
    itunes = channel.find("itunes:image", ITUNES_NS)
    if itunes is not None and itunes.get("href"):
        return itunes.get("href")
    return channel.findtext("image/url") or None


def fetch_feed(cache_path: Path, url: str = FEED_URL, refresh: bool = False) -> bytes:
    if cache_path.exists() and not refresh:
        return cache_path.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data: bytes = resp.read()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(data)
    return data
