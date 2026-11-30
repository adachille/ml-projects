"""songcatcher: pull episodes -> find likely songs -> review & export.

songcatcher feed                      list episodes
songcatcher download -e 9 111         (or --latest N / --all) fetch audio
songcatcher find --all                score + detect + shortlist candidates
songcatcher review                    web UI: keep/reject, pick start/end
songcatcher export                    rebuild the playlist from songs.json
"""

import argparse
from collections.abc import Sequence

from songcatcher import paths
from songcatcher.download import download_episode
from songcatcher.export import export_playlist
from songcatcher.feed import Episode, fetch_feed, parse_feed
from songcatcher.find import find_candidates
from songcatcher.review import serve
from songcatcher.store import load_rejected, load_songs, pending_candidates


def all_episodes(refresh: bool = False) -> list[Episode]:
    return parse_feed(fetch_feed(paths.FEED_CACHE, refresh=refresh))


def episodes_by_number() -> dict[int, Episode]:
    return {e.number: e for e in all_episodes() if e.number is not None}


def select_episodes(args: argparse.Namespace) -> list[Episode]:
    numbered = [e for e in all_episodes(args.refresh) if e.number is not None]
    if args.episodes:
        chosen = [e for e in numbered if e.number in set(args.episodes)]
        missing = set(args.episodes) - {e.number for e in chosen}
        if missing:
            raise SystemExit(f"Episode(s) not in feed: {sorted(missing)}")
        return chosen
    if args.all:
        return numbered
    if args.latest:
        return numbered[: args.latest]
    raise SystemExit("Pick episodes with -e N [N ...], --latest N, or --all")


def cmd_feed(args: argparse.Namespace) -> None:
    episodes = all_episodes(args.refresh)
    for e in episodes:
        print(
            f"{e.slug:>8}  {e.published[:10]}  "
            f"{(e.duration_s or 0) / 60:5.1f}m  {e.title}"
        )
    hours = sum(e.duration_s or 0 for e in episodes) / 3600
    gb = sum(e.size_bytes or 0 for e in episodes) / 1e9
    print(f"\n{len(episodes)} episodes, {hours:.0f} hours, {gb:.1f} GB")


def cmd_download(args: argparse.Namespace) -> None:
    for ep in select_episodes(args):
        print(download_episode(paths.AUDIO_DIR, ep))


def cmd_find(args: argparse.Namespace) -> None:
    episodes = select_episodes(args)
    total = find_candidates(episodes)
    pending = pending_candidates(load_songs(), load_rejected())
    print(
        f"\n{total} candidates across {len(episodes)} episodes; "
        f"{len(pending)} waiting for review. Next: songcatcher review"
    )


def cmd_review(args: argparse.Namespace) -> None:
    serve(episodes_by_number(), args.port)


def cmd_export(args: argparse.Namespace) -> None:
    exported = export_playlist(
        load_songs(), episodes_by_number(), paths.AUDIO_DIR, paths.PLAYLIST_DIR
    )
    for _, path in exported:
        print(path.name)
    print(f"\n{len(exported)} tracks in {paths.PLAYLIST_DIR}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="songcatcher",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--refresh", action="store_true", help="re-fetch the RSS feed")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_episodes(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("-e", "--episodes", type=int, nargs="+", help="episode numbers")
        p.add_argument("--latest", type=int, help="the N newest episodes")
        p.add_argument("--all", action="store_true", help="every episode")
        return p

    sub.add_parser("feed", help="list episodes").set_defaults(func=cmd_feed)
    with_episodes(
        sub.add_parser("download", help="download episode audio")
    ).set_defaults(func=cmd_download)
    with_episodes(
        sub.add_parser("find", help="score episodes and shortlist likely songs")
    ).set_defaults(func=cmd_find)
    p = sub.add_parser("review", help="web UI to keep/reject songs and set start/end")
    p.add_argument("--port", type=int, default=8767)
    p.set_defaults(func=cmd_review)
    sub.add_parser("export", help="rebuild the playlist from songs.json").set_defaults(
        func=cmd_export
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
