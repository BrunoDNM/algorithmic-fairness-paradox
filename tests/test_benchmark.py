import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fairness_paradox.config import Config
from fairness_paradox.data import REPLICATES, TASKS
from fairness_paradox.experiment import benchmark


def test_offline_benchmark_exports_and_reports_missing_domains(tmp_path: Path):
    rng = np.random.default_rng(15)
    n = 600
    frame = pd.DataFrame({c: rng.integers(1, 4, n).astype(str)
                          for c in TASKS["ACSIncome"].features})
    frame = frame.assign(
        AGEP=rng.integers(20, 80, n), WKHP=rng.integers(10, 60, n),
        PINCP=rng.choice([20000, 60000], size=n), SEX=rng.choice(["1", "2"], size=n),
        RELP="00", SERIALNO=np.repeat(np.arange(n // 2), 2), SPORDER=np.tile([1, 2], n // 2),
        PWGTP=rng.integers(1, 40, size=n),
    )
    weights = pd.DataFrame({col: rng.integers(0, 40, n) for col in REPLICATES})
    raw = tmp_path / "raw"
    raw.mkdir()
    for state in ("CA", "MI"):
        with ZipFile(raw / f"2018-{state}.zip", "w") as archive:
            archive.writestr("psam_p00.csv", pd.concat([frame, weights], axis=1).to_csv(index=False))

    config_file = tmp_path / "experiment.toml"
    config_file.write_text("""
name = "test-fixture"
tasks = ["ACSIncome"]
seeds = [1, 2]
sample_size = 0
bootstrap = 24
min_cell = 2
survey_replicates = true
models = ["logistic"]
methods = ["erm", "safr"]
stress_levels = [0.5]
[source]
state = "CA"
year = 2018
[targets]
geographic = ["MI", "TX"]
""")
    output = tmp_path / "run"
    assert not benchmark(Config.read(config_file), config_file, tmp_path, output, False, 1)
    meta = json.loads((output / "metadata.json").read_text())
    assert not meta["complete"] and meta["failures"][0]["domain"] == "2018-TX"
    result = pd.read_csv(output / "metrics.csv")
    assert set(result.domain).issuperset({"2018-CA", "2018-MI"})
    assert "2018-TX" not in set(result.domain)
    pd.testing.assert_frame_equal(
        result.query("seed == 1").drop(columns="seed").reset_index(drop=True),
        result.query("seed == 2").drop(columns="seed").reset_index(drop=True),
    )
    contrasts = pd.read_csv(output / "contrasts.csv")
    assert "logistic/safr" in set(contrasts.method)
    for seed in (1, 2):
        assert (output / "checkpoints" / "ACSIncome" / f"logistic-safr-{seed}.joblib").is_file()
    assert all(len(p["sha256"]) == 64 for p in meta["provenance"])
