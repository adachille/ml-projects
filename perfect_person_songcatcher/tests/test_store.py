import json

import pytest

from songcatcher import store


def song(**kw):
    return {"slug": "ep009", "start": 2920, "end": 2997, "title": "Miles B.", **kw}


def test_songs_from_list_groups_sorts_and_keeps_versions():
    labels = store.songs_from_list(
        [
            song(start=2853.0, version="Extended"),
            song(),
            song(slug="ep075", start=1553, end=1580, title="Hang Up, Santa"),
        ]
    )
    assert list(labels) == ["ep009", "ep075"]
    assert [e.get("version") for e in labels["ep009"]] == [None, "Extended"]
    assert labels["ep009"][1]["start"] == 2853 and isinstance(
        labels["ep009"][1]["start"], int
    )


@pytest.mark.parametrize(
    "bad", [song(start=3000), song(title="  "), song(slug="../etc"), song(start=-1)]
)
def test_songs_from_list_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        store.songs_from_list([bad])


def test_save_songs_keeps_comment_and_backs_up(tmp_path):
    path = tmp_path / "songs.json"
    path.write_text(json.dumps({"_comment": "hi", "ep001": []}))
    store.save_songs({"ep009": [{"start": 1, "end": 2, "title": "x"}]}, path)
    assert json.loads(path.read_text()) == {
        "_comment": "hi",
        "ep009": [{"start": 1, "end": 2, "title": "x"}],
    }
    assert json.loads((tmp_path / "songs.json.bak").read_text())["ep001"] == []


def test_save_rejected_dedupes_and_strips_display_fields(tmp_path):
    path = tmp_path / "rejected.json"
    r = {"slug": "ep014", "start": 2939.0, "end": 3060, "episode_title": "x"}
    store.save_rejected([r, r], path)
    assert json.loads(path.read_text()) == [
        {"slug": "ep014", "start": 2939, "end": 3060}
    ]


def test_pending_candidates_skips_kept_and_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(store.paths, "CANDIDATES_DIR", tmp_path)
    (tmp_path / "ep009.json").write_text(
        json.dumps(
            [
                {"start": 2858, "end": 3002, "rapping_max": 0.31},  # kept song
                {"start": 100, "end": 120, "rapping_max": 0.1},  # rejected
                {"start": 500, "end": 530, "rapping_max": 0.05},
                {"start": 900, "end": 930, "rapping_max": 0.4},
            ]
        )
    )
    pending = store.pending_candidates(
        {"ep009": [{"start": 2920, "end": 2997, "title": "x"}]},
        [{"slug": "ep009", "start": 105, "end": 110}],
    )
    assert [c["start"] for c in pending] == [900, 500]  # best first
    assert pending[0]["slug"] == "ep009"


def test_songs_from_list_keeps_track_numbers():
    labels = store.songs_from_list([song(track="3"), song(slug="ep075", track=None)])
    assert labels["ep009"][0]["track"] == 3
    assert "track" not in labels["ep075"][0]
    with pytest.raises(ValueError):
        store.songs_from_list([song(track=0)])
