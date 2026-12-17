# Perfect Person songcatcher

Find the little songs Miles sings on the *Perfect Person* podcast and turn
them into a playlist. The command is `songcatcher`.

Episodes come from the public RSS feed (`rss.art19.com/perfect-person`).
Everything runs locally. The clips are for personal listening only, so don't
republish them.

## Workflow

```sh
uv sync --extra dev

# 1. Pull episodes (find also downloads anything it needs)
uv run songcatcher feed                  # list episodes
uv run songcatcher download --latest 5   # or -e 9 111 / --all

# 2. Find sections likely to be songs
uv run songcatcher find --latest 5       # or -e 9 111 / --all

# 3. Review: keep/reject candidates, pick start/end, save -> playlist
uv run songcatcher review                # http://127.0.0.1:8767/
```

The review page lists:

- **Songs:** the tracks in the playlist.
- **To review:** new candidates from `find`, best first.
- **Rejected:** past rejections, each with a Restore button.

Each song or candidate has:

- an audio player for the surrounding few minutes
- a strip showing loudness and where the detector hears music
- a transcript you can click to jump to that moment
- controls to set or nudge the start and end, and to preview the selection

Use **Duplicate as new version** for alternate cuts, such as an Extended
version that keeps the lead-in. **Save & re-export** writes `songs.json` and
`rejected.json`, then rebuilds `data/playlist/`. `songcatcher export`
rebuilds the playlist on its own.

The playlist folder contains:

- tagged MP3s (title, artist, album, track number, source episode and time)
- the cover art
- `Perfect Person Songs.m3u8`

Each export rebuilds the folder, so copy it somewhere else before importing it
into Spotify (Local Files) or Apple Music.

## Files

| Path | What |
|---|---|
| `songs.json` | Kept songs. Each entry is one track: start/end are seconds into the feed audio. An optional `version` marks an alternate cut. |
| `rejected.json` | Rejected candidates, so `find` doesn't offer them again. |
| `data/` (gitignored) | Feed, audio, cached scores, candidates, review cache, playlist. |

Episode numbers come from the title ("9: We Got Too Stoned..."). The feed's
`itunes:episode` tag is unreliable: it numbers the trailer as 1 and swaps
152/153. Its `itunes:duration` can also be stale (ep232 says 71.6 min; the
audio is 80.8), so `review` uses the downloaded file's real length. Times are
in the feed audio, which differs from YouTube by a
different offset in each episode.

## How `find` works

1. **Score.** PANNs `Cnn14_DecisionLevelMax` is an AudioSet sound-event
   model. It gives per-frame Music, Speech and Rapping probabilities, cached
   per episode. Scoring takes ~50 s per episode on an M1 Max. The first run
   downloads the ~330 MB checkpoint into `~/panns_data/`.
2. **Detect.** Miles's songs are sung over a backing track, so `find`
   thresholds `Music × (1 − Speech)`. It smooths over 5 s, applies hysteresis
   at 0.35/0.25, merges segments less than 15 s apart and keeps segments of at
   least 10 s. The AudioSet *singing* classes don't fire on these songs, so
   they aren't used.
3. **Shortlist.** Drop:
   - talking over a music bed (mean Speech ≥ 0.2), e.g. the "Get Real"
     segment
   - the intro theme (anything starting in the first 10 s)
   - intros pushed later by a pre-roll ad: a short Whisper transcript is
     checked for the intro wording
4. Candidates are ranked by the Rapping score. The songs found so far all
   score highest.

On the full catalog this gives ~85 candidates from 229 episodes. It catches
every song sung over a backing track, but **not a cappella songs**: with no
music playing, the detector has nothing to fire on (e.g. the ep180 elf rap).
Those have to be added by hand. Add an entry to `songs.json`, then fine-tune it
in `songcatcher review`.

Whisper (`mlx-whisper`) needs Apple Silicon. Don't run two GPU jobs at once:
Whisper (MLX) and the scorer (torch MPS) can hang each other, so `find`
finishes all the scoring before it transcribes anything.
