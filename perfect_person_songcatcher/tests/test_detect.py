import numpy as np

from songcatcher.detect import KEPT_CLASSES, detect_segments, find_segments, pool

FPS = 10
PARAMS = {"high": 0.3, "low": 0.15, "min_duration": 1, "merge_gap": 4}


def make_score(n: int, spans: list[tuple[float, float, float]]) -> np.ndarray:
    score = np.zeros(n)
    for start, end, value in spans:
        score[int(start * FPS) : int(end * FPS)] = value
    return score


def test_hysteresis_extends_to_low_threshold():
    score = make_score(200, [(5, 7, 0.2), (7, 10, 0.5), (10, 12, 0.2)])
    (seg,) = find_segments(score, FPS, **PARAMS)
    assert (seg.start, seg.end) == (5.0, 12.0)


def test_low_only_region_is_ignored():
    assert find_segments(make_score(200, [(5, 15, 0.2)]), FPS, **PARAMS) == []


def test_merges_small_gaps_and_drops_short():
    score = make_score(600, [(10, 14, 0.5), (16, 20, 0.5), (40, 41, 0.9)])
    segs = find_segments(score, FPS, **{**PARAMS, "min_duration": 3})
    assert [(s.start, s.end) for s in segs] == [(10.0, 20.0)]


def test_pool_means_frames():
    frames = np.arange(40, dtype=float).reshape(20, 2)
    pooled = pool(frames, src_fps=100, dst_fps=10)
    assert pooled.shape == (2, 2)
    assert pooled[0, 0] == np.mean(np.arange(0, 20, 2))


def test_detect_segments_flags_music_without_speech():
    scores = np.zeros((900, len(KEPT_CLASSES)))
    music, speech = KEPT_CLASSES.index("Music"), KEPT_CLASSES.index("Speech")
    scores[:, speech] = 0.8  # people talking throughout...
    scores[100:400, music] = 0.6  # ...except a 30s song over a backing track
    scores[100:400, speech] = 0.1
    scores[600:800, music] = 0.6  # music bed under talking: not a candidate
    (seg,) = detect_segments(scores, KEPT_CLASSES, FPS)
    assert 9 <= seg.start <= 12 and 38 <= seg.end <= 41
    assert abs(seg.music_mean - 0.6) < 0.1
