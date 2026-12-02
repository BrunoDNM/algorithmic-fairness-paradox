"""Download Census person ZIP archives and cache official Folktables task frames."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from folktables import ACSEmployment, ACSIncome
from folktables.acs import adult_filter
from sklearn.model_selection import GroupShuffleSplit

from .config import Domain

TASKS = {"ACSIncome": ACSIncome, "ACSEmployment": ACSEmployment}
SENSITIVE = ("SEX", "RAC1P")
NUMERICAL = {"AGEP", "WKHP"}
REPLICATES = [f"PWGTP{i}" for i in range(1, 81)]
CACHE_VERSION = "v3"
RELATIONSHIP = dict(zip(
    (str(code) for code in range(20, 39)),
    ("00", "01", "13", "01", "13", "02", "03", "04", "05", "06",
     "07", "08", "09", "10", "12", "14", "15", "16", "17"), strict=True,
))
LOG = logging.getLogger(__name__)


def archive_url(domain: Domain) -> str:
    base = "https://www2.census.gov/programs-surveys/acs/data/pums"
    return f"{base}/{domain.year}/1-Year/csv_p{domain.state.lower()}.zip"


def person_member(archive: ZipFile) -> str:
    candidates = [n for n in archive.namelist() if Path(n).name.lower().startswith("psam_p")
                  and n.lower().endswith(".csv")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one person CSV, found {candidates}")
    return candidates[0]


def acquire(domain: Domain, root: Path, download: bool) -> Path:
    path = root / "raw" / f"{domain.key}.zip"
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(f"Missing {path}. Run acquire or pass --download.")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = archive_url(domain)
    for attempt in range(3):
        tmp = None
        try:
            LOG.info("Downloading %s (%d/3)", url, attempt + 1)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                tmp = Path(output.name)
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, output)
            with ZipFile(tmp) as archive:
                person_member(archive)
                if archive.testzip() is not None:
                    raise ValueError("ZIP CRC validation failed")
            os.replace(tmp, path)
            return path
        except (OSError, ValueError, EOFError, BadZipFile) as exc:
            LOG.warning("Download failed for %s: %s", domain.key, exc)
            if attempt == 2:
                raise RuntimeError(f"Unable to download {url}: {exc}") from exc
            time.sleep(2 ** attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to download {url}")


def task_frame(raw: pd.DataFrame, task_name: str) -> pd.DataFrame:
    task = TASKS[task_name]
    if "RELSHIPP" in raw:
        relationship = raw["RELSHIPP"].map(RELATIONSHIP)
        unknown = raw["RELSHIPP"].notna() & relationship.isna()
        if unknown.any():
            raise ValueError(f"Unknown RELSHIPP codes: {raw.loc[unknown, 'RELSHIPP'].unique()}")
        raw = raw.assign(RELP=relationship)
    elif "RELP" in raw:
        raw = raw.assign(RELP=raw["RELP"].replace({"11": "12"}))
    required = {*task.features, task.target, "SERIALNO", "SPORDER", "PWGTP", *REPLICATES}
    if missing := required.difference(raw.columns):
        raise ValueError(f"Person CSV missing required columns: {sorted(missing)}")
    official_features, labels, _ = task.df_to_pandas(raw)
    eligible = adult_filter(raw) if task_name == "ACSIncome" else raw
    if len(eligible) != len(labels) or not np.array_equal(
        official_features["AGEP"], eligible["AGEP"].fillna(0)
    ):
        raise ValueError("Folktables eligibility and metadata alignment failed")
    # Keep the original missingness for train-only imputation of the task features.
    columns = [*task.features, "SERIALNO", "SPORDER", "PWGTP", *REPLICATES]
    result = eligible[columns].copy()
    result["label"] = labels.to_numpy().reshape(-1).astype(np.int8)
    return result


def load_domain(domain: Domain, task_name: str, root: Path, *, download: bool = False) -> tuple[pd.DataFrame, dict]:
    raw_path = acquire(domain, root, download)
    with raw_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cache = root / "processed" / f"{CACHE_VERSION}-{domain.key}-{task_name}-{digest[:16]}.parquet"
    task = TASKS[task_name]
    if cache.exists():
        data = pd.read_parquet(cache)
    else:
        needed = set(task.features) | {task.target, "RELSHIPP", "SERIALNO", "SPORDER", "PWGTP", *REPLICATES}
        dtypes = {col: "object" for col in task.features if col not in NUMERICAL}
        dtypes["RELSHIPP"] = "object"
        dtypes["SERIALNO"] = "string"
        try:
            with ZipFile(raw_path) as archive, archive.open(person_member(archive)) as source:
                data = pd.concat(
                    [task_frame(chunk, task_name)
                     for chunk in pd.read_csv(source, usecols=lambda col: col in needed,
                                              dtype=dtypes, chunksize=50_000)],
                    ignore_index=True,
                )
        except BadZipFile as exc:
            raise ValueError(f"Invalid Census archive {raw_path}: {exc}") from exc
        data["state"] = domain.state
        data["year"] = domain.year
        validate(data, domain)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as file:
            tmp = Path(file.name)
        try:
            data.to_parquet(tmp, index=False)
            os.replace(tmp, cache)
        finally:
            tmp.unlink(missing_ok=True)
    provenance = {
        "domain": domain.key, "task": task_name, "url": archive_url(domain),
        "sha256": digest, "bytes": raw_path.stat().st_size, "eligible_rows": len(data),
        "source_file_mtime_utc": datetime.fromtimestamp(raw_path.stat().st_mtime, timezone.utc).isoformat(),
        "features": task.features, "numeric": sorted(NUMERICAL & set(task.features)),
        "sensitive_attributes": list(SENSITIVE), "person_weight": "PWGTP",
        "replicate_weights": REPLICATES, "cache_format": CACHE_VERSION,
        "relationship_harmonization": "RELSHIPP collapsed to shared 2018 codes, with RELP 11 merged into 12",
    }
    metadata_file = root / "metadata" / (cache.stem + ".json")
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=metadata_file.parent,
                                     delete=False) as file:
        json.dump(provenance, file, indent=2)
    os.replace(file.name, metadata_file)
    return data, provenance


def validate(data: pd.DataFrame, domain: Domain) -> None:
    if data.empty or data["label"].nunique() != 2:
        raise ValueError(f"{domain.key}: expected both classes")
    if data[["SERIALNO", "SPORDER", "PWGTP", *SENSITIVE, *REPLICATES]].isna().any().any():
        raise ValueError(f"{domain.key}: missing IDs, demographics, or survey weights")
    if data.duplicated(["SERIALNO", "SPORDER"]).any() or (data["PWGTP"] <= 0).any():
        raise ValueError(f"{domain.key}: duplicate person IDs or nonpositive person weights")
    if set(data["SEX"].astype(str)) != {"1", "2"}:
        raise ValueError(f"{domain.key}: expected Census SEX codes 1 and 2")


def subsample(data: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if 0 < n < len(data):
        return data.sample(n, random_state=seed).sort_index().reset_index(drop=True)
    return data.reset_index(drop=True)


def split_source(data: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    def partition(frame: pd.DataFrame, fraction: float, random_state: int):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=random_state)
        left, right = next(splitter.split(frame, groups=frame["SERIALNO"]))
        return frame.iloc[left], frame.iloc[right]

    development, test = partition(data, 0.2, seed)
    train, auxiliary = partition(development, 0.375, seed + 1)
    calibration, synthetic_development = partition(auxiliary, 0.5, seed + 2)
    splits = dict(train=train, calibration=calibration, development=synthetic_development, test=test)
    return {name: frame.reset_index(drop=True) for name, frame in splits.items()}


def group_values(frame: pd.DataFrame, attr: str = "SEX") -> np.ndarray:
    if attr == "intersection":
        return frame["SEX"].str.cat(frame["RAC1P"], sep=" / ").to_numpy(dtype=str)
    return frame[attr].to_numpy(dtype=str)
