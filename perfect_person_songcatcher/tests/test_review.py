import numpy as np
import pytest
import soundfile as sf

from songcatcher import paths
from songcatcher.feed import Episode
from songcatcher.review import episode_duration, window_bounds


def test_window_bounds_rounds_and_clamps():
    assert window_bounds("ep009", 10.4, 99.2, 3000) == (10, 100)
    assert window_bounds("ep009", 3500, 3700, 3600) == (3500, 3600)


@pytest.mark.parametrize(
    "args", [("ep009", 0, 20 * 60), ("../x", 0, 10), ("ep009", 50, 50)]
)
def test_window_bounds_rejects_bad_windows(args):
    with pytest.raises(ValueError):
        window_bounds(*args, 3000)


def test_episode_duration_prefers_downloaded_audio(tmp_path, monkeypatch):
    # The feed's duration can be stale (ep232: feed 71.6 min, audio 80.8 min).
    monkeypatch.setattr(paths, "AUDIO_DIR", tmp_path)
    sf.write(tmp_path / "ep232.mp3", np.zeros(44100 * 3), 44100, format="MP3")
    ep = Episode("g", "232: x", 232, "2026-12-16", 1, "https://x/232.mp3", None)
    assert episode_duration("ep232", ep) == pytest.approx(3, abs=0.1)
    assert episode_duration("ep231", ep) == 1
