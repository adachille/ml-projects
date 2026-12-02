import numpy as np
import soundfile as sf
from mutagen.id3 import ID3

from songcatcher.export import (
    Track,
    apply_fades,
    export_track,
    normalize,
    playlist_order,
    safe_filename,
)


def test_fades_ramp_ends_and_keep_middle():
    audio = np.ones((100, 2), dtype=np.float32)
    out = apply_fades(audio, sr=10, fade_in_s=1.0, fade_out_s=2.0)
    assert out[0, 0] == 0.0 and out[-1, 1] == 0.0
    assert np.all(out[10:80] == 1.0)
    assert np.all(audio == 1.0)  # input untouched


def test_normalize_hits_rms_target_unless_peak_limited():
    quiet = np.full(1000, 0.01, dtype=np.float32)
    out = normalize(quiet, target_rms_db=-20, peak_db=0)
    assert abs(np.sqrt(np.mean(out**2)) - 0.1) < 1e-4
    spiky = np.zeros(1000, dtype=np.float32)
    spiky[0] = 0.5
    assert abs(np.max(np.abs(normalize(spiky, -6, -1))) - 10 ** (-1 / 20)) < 1e-4


def test_safe_filename():
    assert safe_filename("Don't You Want Get Real?") == "Don't You Want Get Real"
    assert safe_filename("Grateful / My Name Is Miles B.") == (
        "Grateful - My Name Is Miles B"
    )


def test_playlist_order_numbered_tracks_first_then_episode_order():
    songs = [
        (9, {"end": 3007, "title": "a", "track": 2}),
        (111, {"end": 4800, "title": "b", "track": 1}),
        (75, {"end": 1580, "title": "new, unnumbered"}),
        (9, {"end": 2997, "title": "c", "version": "Extended"}),
        (9, {"end": 2997, "title": "c"}),
    ]
    ordered = [
        s[1]["title"] + (s[1].get("version") or "")
        for s in sorted(songs, key=playlist_order)
    ]
    assert ordered == ["b", "a", "c", "cExtended", "new, unnumbered"]


def test_export_track_writes_id3v23_with_cover(tmp_path):
    src = tmp_path / "src.mp3"
    sf.write(src, np.zeros((44100 * 3, 2), dtype=np.float32), 44100, format="MP3")
    track = Track(1, "Song / Title", 9, "9: ep", "2022", 0.5, 2.0, src)
    out = export_track(track, 1, tmp_path, cover=b"\xff\xd8fakejpeg")
    tags = ID3(out)
    assert tags.version[:2] == (2, 3)
    assert tags.getall("APIC")[0].data == b"\xff\xd8fakejpeg"
    assert str(tags["TIT2"]) == "Song / Title" and str(tags["TRCK"]) == "1/1"
    assert out.name == "01 - Song - Title.mp3"
