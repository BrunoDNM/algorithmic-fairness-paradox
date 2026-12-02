"""Archive only aggregate tables and run metadata from a finished benchmark."""

import argparse
import gzip
import io
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.run / "metadata.json").read_text())
    if not metadata.get("complete"):
        parser.error("Only completed benchmark runs can be archived.")
    args.archive.mkdir(parents=True, exist_ok=False)
    for file in sorted(args.run.iterdir()):
        if file.name in ("metadata.json", "config.toml") or (
            file.suffix == ".csv" and file.stat().st_size < 100_000
        ):
            shutil.copyfile(file, args.archive / file.name)
        elif file.suffix == ".csv":
            destination = args.archive / (file.name + ".gz")
            with file.open("rb") as source, destination.open("wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                    with io.BufferedWriter(compressed) as buffered:
                        shutil.copyfileobj(source, buffered)


if __name__ == "__main__":
    main()
