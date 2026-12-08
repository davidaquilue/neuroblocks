"""
Functions to write, validate and read the status.tsv table of a derivative folder
(docs/neuroimaging_data_conventions.md, section 3.3): one row per expected unit of
the pipeline (participant x session x entities) with its status and reason.
"""

import re
import warnings
from pathlib import Path

import pandas as pd

from .provenance import _write_json

STATUS_VALUES = ("ok", "failed", "excluded", "missing")
REQUIRED_COLUMNS = ("participant_id", "session_id", "status", "reason")
# Entity columns that are part of the unit key when present (in ENTITY_ORDER order)
ENTITY_COLUMNS = ("task", "trc")
STATUS_FILENAME = "status.tsv"
STATUS_JSON_FILENAME = "status.json"

_PARTICIPANT_RE = re.compile(r"^sub-[a-zA-Z0-9]+$")
_SESSION_RE = re.compile(r"^ses-[a-zA-Z0-9]+$")
_ENTITY_VALUE_RE = re.compile(r"^[a-zA-Z0-9]+$")
_EMPTY_STRINGS = ("", "n/a")
_MAX_ROWS_IN_MESSAGE = 20


def _is_empty(value):
    if isinstance(value, str):
        return value.strip() in _EMPTY_STRINGS
    return pd.isna(value)


def _matches(series, regex):
    return series.map(lambda v: isinstance(v, str) and bool(regex.match(v)))


def _has_tsv_breaking_chars(value):
    return isinstance(value, str) and any(c in value for c in "\t\n\r")


def _key_columns(table):
    entities = [col for col in ENTITY_COLUMNS if col in table.columns]
    return ["participant_id", "session_id", *entities]


def _describe_rows(table, mask, column, key_columns):
    """Lists the offending rows (row number, key and offending value)."""
    shown = key_columns + ([column] if column and column not in key_columns else [])
    offending = table[mask]
    lines = [
        f"    row {i}: " + ", ".join(f"{col}={row[col]!r}" for col in shown)
        for i, row in offending.head(_MAX_ROWS_IN_MESSAGE).iterrows()
    ]
    if len(offending) > _MAX_ROWS_IN_MESSAGE:
        lines.append(f"    ... and {len(offending) - _MAX_ROWS_IN_MESSAGE} more")
    return "\n".join(lines)


def validate_status(status_df) -> pd.DataFrame:
    """
    Validates a status table and returns a normalized copy: empty strings and "n/a"
    as missing values, columns ordered as participant_id, session_id, entity columns
    (task, trc), status, reason, extra columns; rows sorted by the unit key.

    Checks:
    - required columns: participant_id, session_id, status, reason;
    - participant_id is "sub-<label>" and session_id is "ses-<label>", with
      alphanumeric labels; entity columns (task, trc), if present, contain
      alphanumeric values without prefix;
    - status is one of STATUS_VALUES;
    - reason is not empty when status is not "ok";
    - no tabs or line breaks in text values;
    - one row per unit key (participant_id, session_id + entity columns present).

    :param status_df: pd.DataFrame, one row per expected unit of the pipeline.
    :return: pd.DataFrame, validated and normalized copy (index reset).
    :raises ValueError: listing every violation and the offending rows.
    """
    if not isinstance(status_df, pd.DataFrame):
        raise ValueError(
            f"status_df must be a pandas DataFrame, got {type(status_df).__name__}."
        )
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in status_df.columns]
    if missing_columns:
        raise ValueError(
            f"Invalid status table: missing required columns {missing_columns}. "
            f"Required columns: {list(REQUIRED_COLUMNS)}."
        )

    table = status_df.copy().reset_index(drop=True)
    for col in table.columns:
        if table[col].dtype == object or pd.api.types.is_string_dtype(table[col]):
            table[col] = table[col].map(lambda v: None if _is_empty(v) else v)

    key_columns = _key_columns(table)
    checks = [
        (
            "participant_id must be 'sub-<label>' with an alphanumeric label",
            ~_matches(table["participant_id"], _PARTICIPANT_RE),
            "participant_id",
        ),
        (
            "session_id must be 'ses-<label>' with an alphanumeric label",
            ~_matches(table["session_id"], _SESSION_RE),
            "session_id",
        ),
    ]
    for col in key_columns[2:]:
        checks.append(
            (
                f"'{col}' must be a non-empty alphanumeric value without prefix",
                ~_matches(table[col], _ENTITY_VALUE_RE),
                col,
            )
        )
    valid_status = table["status"].isin(STATUS_VALUES)
    checks.append(
        (f"status must be one of {list(STATUS_VALUES)}", ~valid_status, "status")
    )
    checks.append(
        (
            "reason must not be empty when status is not 'ok'",
            valid_status & (table["status"] != "ok") & table["reason"].isna(),
            "status",
        )
    )
    for col in table.columns:
        checks.append(
            (
                f"'{col}' contains tabs or line breaks",
                table[col].map(_has_tsv_breaking_chars).astype(bool),
                col,
            )
        )
    checks.append(
        (
            f"duplicated unit key {key_columns}",
            table.duplicated(subset=key_columns, keep=False),
            None,
        )
    )

    violations = [
        f"- {message}:\n{_describe_rows(table, mask, column, key_columns)}"
        for message, mask, column in checks
        if mask.any()
    ]
    if violations:
        raise ValueError("Invalid status table:\n" + "\n".join(violations))

    first_columns = [*key_columns, "status", "reason"]
    extra_columns = [col for col in table.columns if col not in first_columns]
    table = table[first_columns + extra_columns]
    return table.sort_values(key_columns, kind="mergesort").reset_index(drop=True)


def write_status(derivative_dir, status_df, column_descriptions=None) -> pd.DataFrame:
    """
    Validates the status table (see validate_status) and writes it to
    <derivative_dir>/status.tsv, with "n/a" for missing values. If
    column_descriptions is given, also writes status.json.

    :param derivative_dir: path-like, derivatives/<derivative_name> folder.
    :param status_df: pd.DataFrame, one row per expected unit of the pipeline, with
        columns participant_id, session_id, [task, trc,] status, reason and
        optional extra columns.
    :param column_descriptions: dict {column: {"Description": ..., "Units": ...,
        "Levels": {...}}} describing the extra columns (a str value is used as
        "Description"). Keys must be columns of the table.
    :return: pd.DataFrame, the table as written (validated, ordered and sorted).
    :raises ValueError: if the table is not valid (listing the offending rows), or a
        described column is not in the table.
    """
    table = validate_status(status_df)

    extra_columns = [
        col for col in table.columns if col not in (*REQUIRED_COLUMNS, *ENTITY_COLUMNS)
    ]
    descriptions = None
    if column_descriptions is not None:
        unknown = [col for col in column_descriptions if col not in table.columns]
        if unknown:
            raise ValueError(
                f"column_descriptions describes columns not in the status table: "
                f"{unknown}."
            )
        descriptions = {
            col: {"Description": desc} if isinstance(desc, str) else desc
            for col, desc in column_descriptions.items()
        }
    undescribed = [col for col in extra_columns if col not in (descriptions or {})]
    if undescribed:
        warnings.warn(
            f"Extra status columns without description in status.json: {undescribed}",
            stacklevel=2,
        )

    derivative_dir = Path(derivative_dir)
    derivative_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        derivative_dir / STATUS_FILENAME,
        sep="\t",
        index=False,
        na_rep="n/a",
        lineterminator="\n",
        encoding="utf-8",
    )
    if descriptions is not None:
        _write_json(derivative_dir / STATUS_JSON_FILENAME, descriptions)
    return table


def read_status(derivative_dir) -> pd.DataFrame:
    """
    Reads and validates <derivative_dir>/status.tsv. "n/a" and empty cells are read
    as missing values; key, status and reason columns are read as strings.

    :param derivative_dir: path-like, derivatives/<derivative_name> folder.
    :return: pd.DataFrame with the status table (see validate_status).
    :raises FileNotFoundError: if status.tsv does not exist.
    :raises ValueError: if the table is not valid.
    """
    path = Path(derivative_dir) / STATUS_FILENAME
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    string_columns = {
        col: str for col in (*REQUIRED_COLUMNS, *ENTITY_COLUMNS) if col in header
    }
    table = pd.read_csv(
        path,
        sep="\t",
        dtype=string_columns,
        na_values=list(_EMPTY_STRINGS),
        keep_default_na=False,
        encoding="utf-8",
    )
    return validate_status(table)
