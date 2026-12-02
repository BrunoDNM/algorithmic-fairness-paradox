from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fairness_paradox.config import Config, Domain
from fairness_paradox.data import REPLICATES, TASKS, split_source, task_frame
from fairness_paradox.model import columns, preprocess


def mock_acs(task: str) -> pd.DataFrame:
    values = {name: ["2"] * 6 for name in TASKS[task].features}
    values.update(AGEP=[35, 16, 17, 35, 35, 35], PINCP=[50001, 60000, 50000, 100, 70000, 200],
                  WKHP=[40, 40, 1, 40, 0, 40], ESR=[1, 6, np.nan, 2, 1, 3],
                  RELP=["00", "01", "13", "11", "12", "01"],
                  SERIALNO=["A", "A", "B", "C", "D", "E"], SPORDER=[1, 2, 1, 1, 1, 1],
                  PWGTP=[10] * 6)
    values.update({weight: [5] * 6 for weight in REPLICATES})
    return pd.DataFrame(values)


@pytest.mark.parametrize("task", ["ACSIncome", "ACSEmployment"])
def test_folktables_outcomes_and_crosswalk(task):
    raw = mock_acs(task)
    new = raw.drop(columns="RELP").assign(RELSHIPP=["20", "21", "24", "34", "34", "23"])
    a = task_frame(raw, task)
    b = task_frame(new, task)
    _, labels, _ = TASKS[task].df_to_pandas(raw)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(a.label, labels.to_numpy().ravel())
    assert len(a) == (3 if task == "ACSIncome" else 6)
    with pytest.raises(ValueError, match="Unknown RELSHIPP"):
        task_frame(new.assign(RELSHIPP="99"), task)


def test_households_do_not_cross_partitions():
    frame = pd.DataFrame({"SERIALNO": np.repeat(np.arange(100).astype(str), 3)})
    split = split_source(frame, 8)
    assert sum(len(part) for part in split.values()) == len(frame)
    assert sum(part.SERIALNO.nunique() for part in split.values()) == 100
    for key, part in split_source(frame, 8).items():
        pd.testing.assert_frame_equal(part, split[key])


def test_preprocessing_uses_source_only_and_accepts_unknowns():
    train = mock_acs("ACSIncome")
    test = train.assign(AGEP=85, OCCP="never seen", RAC1P="8", SEX="1")
    test.loc[0, "WKHP"] = np.nan
    pre = preprocess(train, "ACSIncome")
    before = pre.get_feature_names_out()
    result = pre.transform(test[columns("ACSIncome")])
    assert np.isfinite(result).all()
    assert not any("never seen" in value or "RAC1P" in value or "SEX" in value for value in before)
    assert pre.transform(train[columns("ACSIncome")]).shape == result.shape


def test_parquet_and_csv_missing_categories_transform_identically(tmp_path):
    task = "ACSEmployment"
    train = pd.concat([mock_acs(task)] * 10, ignore_index=True)
    train.loc[::2, "ESP"] = np.nan
    train = task_frame(train, task)
    path = tmp_path / "categories.parquet"
    train.to_parquet(path)
    cold, warm = train[columns(task)], pd.read_parquet(path)[columns(task)]
    pre = preprocess(train, task)
    np.testing.assert_array_equal(pre.transform(cold), pre.transform(warm))
    np.testing.assert_array_equal(pre.transform(cold), preprocess(warm, task).transform(cold))


def test_temporal_split_is_chronological():
    c = Config.read(Path("configs/full.toml"))
    assert Domain("CA", 2022) in c.heldout
    assert all(d.year > c.source.year for d in c.temporal)
    with pytest.raises(ValueError):
        Domain("CA", 2020)
