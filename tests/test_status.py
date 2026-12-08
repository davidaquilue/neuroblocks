import json

import numpy as np
import pandas as pd
import pytest

from neuroblocks.derivatives import (
    STATUS_VALUES,
    read_status,
    validate_status,
    write_status,
)


def make_status():
    """Valid PET-like status table, deliberately unsorted, with an extra column."""
    return pd.DataFrame(
        {
            "participant_id": ["sub-B", "sub-A", "sub-A", "sub-A"],
            "session_id": ["ses-M00", "ses-M24", "ses-M00", "ses-M00"],
            "trc": ["18FAV45", "18FAV45", "18FAV1451", "18FAV45"],
            "status": ["missing", "excluded", "failed", "ok"],
            "reason": ["no PET for this tracer", "QC: motion", "SPM error", ""],
            "pvc_done": [False, True, False, True],
            "MeanMotion": [np.nan, 0.31, 0.12, 0.08],
        }
    )


def test_status_values():
    assert STATUS_VALUES == ("ok", "failed", "excluded", "missing")


def test_write_status_valid_table(tmp_path):
    written = write_status(
        tmp_path,
        make_status(),
        column_descriptions={
            "pvc_done": "Partial volume correction finished",
            "MeanMotion": {"Description": "Mean framewise motion", "Units": "mm"},
        },
    )
    # Sorted by key, columns in canonical order
    assert list(written.columns[:5]) == [
        "participant_id",
        "session_id",
        "trc",
        "status",
        "reason",
    ]
    keys = written[["participant_id", "session_id", "trc"]]
    assert list(keys.itertuples(index=False, name=None)) == [
        ("sub-A", "ses-M00", "18FAV1451"),
        ("sub-A", "ses-M00", "18FAV45"),
        ("sub-A", "ses-M24", "18FAV45"),
        ("sub-B", "ses-M00", "18FAV45"),
    ]

    lines = (tmp_path / "status.tsv").read_text(encoding="utf-8").splitlines()
    assert (
        lines[0]
        == "participant_id\tsession_id\ttrc\tstatus\treason\tpvc_done\tMeanMotion"
    )
    assert lines[2] == "sub-A\tses-M00\t18FAV45\tok\tn/a\tTrue\t0.08"
    assert lines[4].endswith("\tn/a")  # NaN MeanMotion

    descriptions = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert descriptions["pvc_done"] == {
        "Description": "Partial volume correction finished"
    }
    assert descriptions["MeanMotion"]["Units"] == "mm"

    read_back = read_status(tmp_path)
    pd.testing.assert_frame_equal(read_back, written)


def test_write_status_minimal_table_no_json(tmp_path):
    table = pd.DataFrame(
        {
            "participant_id": ["sub-A"],
            "session_id": ["ses-M00"],
            "status": ["ok"],
            "reason": [None],
        }
    )
    write_status(tmp_path, table)
    assert (tmp_path / "status.tsv").exists()
    assert not (tmp_path / "status.json").exists()
    assert read_status(tmp_path)["reason"].isna().all()


def test_write_status_does_not_modify_input(tmp_path):
    table = make_status()
    original = table.copy()
    write_status(
        tmp_path, table, column_descriptions={"pvc_done": "x", "MeanMotion": "y"}
    )
    pd.testing.assert_frame_equal(table, original)


def test_task_and_trc_are_part_of_the_key():
    table = make_status().drop(columns=["trc"])
    table = table.iloc[[1, 3]].assign(task=["rest", "rest"])  # different sessions
    assert len(validate_status(table)) == 2
    with pytest.raises(ValueError, match="duplicated"):
        validate_status(table.assign(session_id="ses-M00"))


def test_ok_reason_may_have_text():
    table = make_status()
    table.loc[3, "reason"] = "visually checked"
    validate_status(table)


@pytest.mark.parametrize(
    "modify, match",
    [
        (lambda t: t.drop(columns=["reason"]), "missing required columns"),
        (lambda t: t.drop(columns=["session_id"]), "missing required columns"),
        (lambda t: t.assign(participant_id="A"), "participant_id must be"),
        (lambda t: t.assign(participant_id="sub-A_B"), "participant_id must be"),
        (
            lambda t: t.assign(session_id=["M00", "ses-M24", "ses-M00", "ses-M00"]),
            "session_id must be",
        ),
        (lambda t: t.assign(trc=["trc-18FAV45", "x", "y", "z"]), "'trc' must be"),
        (lambda t: t.assign(trc=[None, "a", "b", "c"]), "'trc' must be"),
        (
            lambda t: t.assign(status=["missing", "excluded", "error", "ok"]),
            "status must be one of",
        ),
        (
            lambda t: t.assign(status=["missing", "excluded", "failed", "OK"]),
            "status must be one of",
        ),
        (
            lambda t: t.assign(reason=["", "QC: motion", "SPM error", ""]),
            "reason must not be empty",
        ),
        (
            lambda t: t.assign(reason=["n/a", "QC: motion", "SPM error", ""]),
            "reason must not be empty",
        ),
        (
            lambda t: t.assign(reason=[" ", "QC: motion", "SPM error", ""]),
            "reason must not be empty",
        ),
        (
            lambda t: t.assign(reason=["a\tb", "QC: motion", "SPM error", ""]),
            "tabs or line breaks",
        ),
        (lambda t: t.assign(trc="18FAV45"), "duplicated unit key"),
    ],
)
def test_write_status_rejects_violations(tmp_path, modify, match):
    with pytest.raises(ValueError, match=match):
        write_status(tmp_path, modify(make_status()))
    assert not (tmp_path / "status.tsv").exists()


def test_error_message_lists_offending_rows():
    table = make_status().assign(status=["missing", "excluded", "error", "ok"])
    with pytest.raises(ValueError) as error:
        validate_status(table)
    message = str(error.value)
    assert "row 2" in message
    assert "'sub-A'" in message and "'18FAV1451'" in message and "'error'" in message


def test_all_violations_reported_together():
    table = make_status().assign(
        participant_id=["A", "sub-A", "sub-A", "sub-A"],
        status=["missing", "excluded", "error", "ok"],
    )
    with pytest.raises(ValueError) as error:
        validate_status(table)
    assert "participant_id must be" in str(error.value)
    assert "status must be one of" in str(error.value)


def test_unknown_described_column(tmp_path):
    with pytest.raises(ValueError, match="not in the status table"):
        write_status(tmp_path, make_status(), column_descriptions={"PVS": "x"})


def test_warning_for_undescribed_extra_columns(tmp_path):
    with pytest.warns(UserWarning, match="MeanMotion"):
        write_status(tmp_path, make_status(), column_descriptions={"pvc_done": "x"})


def test_read_status_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_status(tmp_path)


def test_read_status_keeps_labels_as_strings(tmp_path):
    (tmp_path / "status.tsv").write_text(
        "participant_id\tsession_id\ttask\tstatus\treason\n"
        "sub-001\tses-01\t1\tok\tn/a\n",
        encoding="utf-8",
    )
    table = read_status(tmp_path)
    assert table.loc[0, "task"] == "1"
    assert pd.isna(table.loc[0, "reason"])
