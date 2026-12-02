from songcatcher.feed import (
    parse_cover_url,
    parse_duration,
    parse_episode_number,
    parse_feed,
)

FEED = b"""<?xml version="1.0"?>
<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>
<item>
  <title>229: heinously offensive new company shirt (w/ Jake Cornell)</title>
  <guid>abc-229</guid>
  <pubDate>Wed, 25 Nov 2026 10:00:00 -0000</pubDate>
  <itunes:duration>01:10:13</itunes:duration>
  <enclosure url="https://example.com/229.mp3" length="67423085" type="audio/mpeg"/>
</item>
<item>
  <title>Welcome To Perfection: Show Trailer</title>
  <guid>trailer</guid>
  <itunes:duration>179</itunes:duration>
  <enclosure url="https://example.com/trailer.mp3" length="" type="audio/mpeg"/>
</item>
<item><title>No enclosure, skipped</title></item>
</channel></rss>"""


def test_parse_feed():
    eps = parse_feed(FEED)
    assert len(eps) == 2
    ep, trailer = eps
    assert ep.number == 229
    assert ep.slug == "ep229"
    assert ep.duration_s == 70 * 60 + 13
    assert ep.size_bytes == 67423085
    assert ep.published.startswith("2026-11-25")
    assert trailer.number is None
    assert trailer.slug == "welcome-to-perfection-show-trailer"
    assert trailer.size_bytes is None


def test_parse_duration():
    assert parse_duration("01:02:03") == 3723
    assert parse_duration("02:03") == 123
    assert parse_duration("95") == 95
    assert parse_duration("") is None
    assert parse_duration("abc") is None


def test_parse_episode_number_uses_title_only():
    assert parse_episode_number("12: foo") == 12
    assert parse_episode_number("Welcome To Perfection: Show Trailer") is None


def test_parse_cover_url():
    xml = (
        b'<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>'
        b"<image><url>https://x/rss.jpg</url></image>"
        b'<itunes:image href="https://x/itunes.jpg"/></channel></rss>'
    )
    assert parse_cover_url(xml) == "https://x/itunes.jpg"
    assert parse_cover_url(FEED) is None
