"""Command-line entry points for acquisition, benchmarking and figures."""

import argparse
import logging
from pathlib import Path

from .config import Config
from .data import load_domain
from .experiment import benchmark


def main() -> None:
    parser = argparse.ArgumentParser(prog="fairness-paradox")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("acquire", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--data", type=Path, default=Path("data"))
    run = commands.choices["run"]
    run.add_argument("--out", type=Path, required=True, help="New output directory")
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--download", action="store_true")
    plot = commands.add_parser("figures")
    plot.add_argument("--run", type=Path, required=True)
    plot.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "figures":
        from .figures import build_figures
        build_figures(args.run, args.out)
        return
    config = Config.read(args.config)
    if args.command == "acquire":
        failures = []
        for domain in (config.source, *config.geographic, *config.temporal):
            for task in config.tasks:
                try:
                    frame, _ = load_domain(domain, task, args.data, download=True)
                    logging.info("%s %s: %d eligible rows", domain.key, task, len(frame))
                except (OSError, ValueError, RuntimeError) as exc:
                    failures.append((domain.key, task))
                    logging.error("%s %s: %s", domain.key, task, exc)
        if failures:
            raise SystemExit(1)
        return
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not benchmark(config, args.config, args.data, args.out, args.download, args.threads):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
