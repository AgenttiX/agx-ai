"""The ``agx-ai`` command: start, stop and show the status of configurations, defragment the RAM, or show info.

Run with ``uv run agx-ai {status,start,stop} [DIRECTORY]`` (or ``python -m agx_ai``). DIRECTORY is a configuration
directory of the repository, e.g. ``vllm-rtx3090-hyperqwen``; the default depends on the computer (see
:mod:`agx_ai.setups`, which also describes what ``start`` and ``stop`` do). ``stop`` without a directory stops all
configurations that run on this computer, except on agx-z2e those of the Radeon VII (the embedding model, the reranker
and its LLM servers), which ``--all`` stops too.

``uv run agx-ai info`` prints the hostname, the hostname to be used in this repository, the default configuration,
the OS, the kernel and whether profiling needs a kernel or GPU driver setting changed first (e.g. ``sudo sysctl
kernel.perf_event_paranoid=0``, see :mod:`agx_ai.utils.info`).

``uv run agx-ai compact`` defragments the RAM as ``start`` does (see :func:`agx_ai.setups.compact_memory`), without
starting anything. The exit code is 1 if the RAM was not defragmented.
"""

import argparse
from collections.abc import Sequence
import subprocess

from agx_ai.setups import (
    compact_memory,
    default_directory,
    resolve_directory,
    start,
    status,
    stop,
    stop_all_configurations,
)
from agx_ai.utils.info import print_info


def main(argv: Sequence[str] | None = None) -> None:
    """The command-line interface."""
    parser = argparse.ArgumentParser(
        prog="agx-ai", description="Start, stop and show the status of a configuration, defragment the RAM, "
                                    "or show system information.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="show information about this computer")
    commands.add_parser("compact", help="defragment the RAM (sudo sysctl vm.compact_memory=1)")
    help_dir = "the configuration directory, e.g. vllm-rtx3090-hyperqwen (default: this computer's)"
    help_stop_dir = ("the configuration directory, e.g. vllm-rtx3090-hyperqwen "
                     "(default: all configurations that run on this computer)")
    for name, help_text in (("status", "show the status"), ("start", "start a configuration"),
                            ("stop", "stop a configuration, or all of them")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("directory", nargs="?", help=help_stop_dir if name == "stop" else help_dir)
        if name == "start":
            sub.add_argument("--no-hugepages", action="store_true", help="do not reserve 1 GiB huge pages")
            sub.add_argument("--no-pull", action="store_true", help="do not pull the latest images")
            sub.add_argument("--no-compact-memory", action="store_true",
                             help="do not defragment the RAM (sudo sysctl vm.compact_memory=1) before the start")
            sub.add_argument("--keep-orphans", action="store_true",
                             help="keep the containers of services that are no longer in the compose file")
        elif name == "stop":
            sub.add_argument("--keep-hugepages", action="store_true", help="do not release the 1 GiB huge pages")
            sub.add_argument("--all", action="store_true", dest="stop_all",
                             help="also stop the configurations that this computer keeps running (on agx-z2e those of "
                                  "the Radeon VII: the embedding model, the reranker and its LLM servers), also as "
                                  "companions of the configuration")
    args = parser.parse_args(argv)
    if args.command == "info":
        print_info(default_directory())
        return
    if args.command == "compact":
        if not compact_memory():
            raise SystemExit("The RAM was not defragmented. This needs sudo: run it as a user in the group sudo, "
                             "without AI_AGENT set.")
        return
    if args.command == "stop" and args.directory is None:
        try:
            stop_all_configurations(keep_hugepages=args.keep_hugepages, stop_all=args.stop_all)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(exc.returncode) from exc
        return
    directory = resolve_directory(args.directory)
    try:
        if args.command == "start":
            start(directory, use_hugepages=not args.no_hugepages, pull=not args.no_pull,
                  remove_orphans=not args.keep_orphans, compact=not args.no_compact_memory)
        elif args.command == "stop":
            stop(directory, keep_hugepages=args.keep_hugepages, stop_all=args.stop_all)
        else:
            status(directory)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
