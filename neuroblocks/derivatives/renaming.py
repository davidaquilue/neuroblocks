"""
TEMPORARY DURING DERIVATIVE AND PIPELINES UPDATES

Generic, logged and idempotent renaming of files inside a folder. Used by the
per-pipeline migration scripts that rename existing outputs to the names of the
neuroimaging data conventions (section 2).
"""

import hashlib
import os
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pandas as pd

LOG_COLUMNS = ("old_path", "new_path", "sha256", "date")
PLAN_COLUMNS = ("old_path", "new_path", "action", "note")


def sha256sum(path, chunk_size=2**20) -> str:
    """Returns the sha256 hex digest of the content of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_posix(path):
    """Returns the path as a relative POSIX str, or None if it is not relative."""
    path = Path(path)
    if path.is_absolute() or path.drive or path.root or ".." in path.parts:
        return None
    if not path.parts:
        return None
    return path.as_posix()


def _is_exact_name_on_disk(path):
    """True if the file exists with exactly this (case-sensitive) name."""
    return path.name in os.listdir(path.parent)


def _plan_row(root_dir, old_rel, new_rel):
    """Decides what to do with one (old, new) pair by looking at the filesystem."""
    old_path, new_path = root_dir / old_rel, root_dir / new_rel
    if old_rel == new_rel:
        return "skip", "old and new paths are the same"
    if old_path.exists() and not old_path.is_file():
        return "error", "source is not a file"
    if new_path.exists() and not new_path.is_file():
        return "error", "target exists and is not a file"

    old_exists, new_exists = old_path.is_file(), new_path.is_file()
    if old_exists and new_exists and os.path.samefile(old_path, new_path):
        # Case-only rename on a case-insensitive filesystem
        if _is_exact_name_on_disk(new_path):
            return "skip", "already renamed"
        return "rename", ""
    if old_exists and not new_exists:
        return "rename", ""
    if old_exists and new_exists:
        if sha256sum(old_path) == sha256sum(new_path):
            return "skip", (
                "target already exists with identical content; source left in place"
            )
        return "error", "target already exists with a different content"
    if new_exists:
        return "skip", "already renamed"
    return "error", "source not found and target does not exist"


def plan_renaming(root_dir, mapping) -> pd.DataFrame:
    """
    Plans the renaming of files inside root_dir without changing anything.

    :param root_dir: path-like, folder containing the files.
    :param mapping: iterable of (old_path, new_path) pairs, or dict {old: new}, with
        paths relative to root_dir.
    :return: pd.DataFrame with columns old_path, new_path, action ("rename", "skip"
        or "error") and note (reason of skips and errors).
    """
    root_dir = Path(root_dir)
    pairs = mapping.items() if isinstance(mapping, Mapping) else mapping

    rows, seen = [], set()
    for old, new in pairs:
        old_rel, new_rel = _relative_posix(old), _relative_posix(new)
        if old_rel is None or new_rel is None:
            rows.append(
                {
                    "old_path": str(old),
                    "new_path": str(new),
                    "action": "error",
                    "note": "paths must be relative to root_dir and stay inside it",
                }
            )
            continue
        if (old_rel, new_rel) in seen:  # Same pair given twice
            continue
        seen.add((old_rel, new_rel))
        rows.append({"old_path": old_rel, "new_path": new_rel})

    # Conflicts within the mapping (case-insensitive where the filesystem is)
    valid = [row for row in rows if "action" not in row]
    targets = Counter(os.path.normcase(row["new_path"]) for row in valid)
    sources = Counter(os.path.normcase(row["old_path"]) for row in valid)
    for row in valid:
        old_key = os.path.normcase(row["old_path"])
        new_key = os.path.normcase(row["new_path"])
        if targets[new_key] > 1:
            action, note = "error", f"{targets[new_key]} sources map to this target"
        elif sources[old_key] > 1:
            action, note = "error", "source maps to several targets"
        elif new_key in sources and new_key != old_key:
            action, note = (
                "error",
                (
                    "target is also a source in the mapping (chained renames are not "
                    "supported)"
                ),
            )
        else:
            action, note = _plan_row(root_dir, row["old_path"], row["new_path"])
        row.update(action=action, note=note)
    return pd.DataFrame(rows, columns=list(PLAN_COLUMNS))


def _print_plan(plan, root_dir):
    """Prints a summary of the plan, the planned renames and the problems."""
    counts = plan["action"].value_counts()
    print(
        f"Renaming plan in {root_dir} (dry run): {counts.get('rename', 0)} to "
        f"rename, {counts.get('skip', 0)} skipped, {counts.get('error', 0)} problems."
    )
    for row in plan[plan["action"].isin(("rename", "error"))].itertuples():
        note = f"  ({row.note})" if row.note else ""
        print(f"  [{row.action}] {row.old_path} -> {row.new_path}{note}")


def apply_renaming(
    root_dir, mapping, dry_run=True, log_name="renaming_log.tsv"
) -> pd.DataFrame:
    """
    Renames files inside root_dir according to mapping, logging every rename.

    - Dry run (default): prints the planned renames and any problem, and returns the
      plan. Nothing is changed.
    - Otherwise: if there is any problem, raises ValueError before renaming anything.
      Else renames the files (creating the target folders) and appends one line per
      rename to <root_dir>/<log_name> (TSV: old_path, new_path, sha256 of the
      content, date).
    - Idempotent: pairs whose source is gone and whose target exists are skipped, so
      the same mapping can be applied again after an interrupted run.

    Problems: paths not relative to root_dir, source not found, source or target not
    a file, target existing with a different content, two sources mapping to the
    same target, one source mapping to several targets, or a target that is also a
    source (chained renames). A target that exists with the same content as the
    source is skipped and the source left in place.

    Empty source folders are not removed.

    :param root_dir: path-like, folder containing the files.
    :param mapping: iterable of (old_path, new_path) pairs, or dict {old: new}, with
        paths relative to root_dir.
    :param dry_run: bool, if True (default) only plan and print.
    :param log_name: str, name of the log file inside root_dir.
    :return: pd.DataFrame with columns old_path, new_path, action and note. After a
        real run, action is "renamed" or "skip".
    :raises ValueError: (not in dry run) if any problem is found.
    """
    root_dir = Path(root_dir)
    plan = plan_renaming(root_dir, mapping)

    if dry_run:
        _print_plan(plan, root_dir)
        return plan

    errors = plan[plan["action"] == "error"]
    if len(errors) > 0:
        lines = [
            f"  {row.old_path} -> {row.new_path}: {row.note}"
            for row in errors.itertuples()
        ]
        raise ValueError(
            f"Nothing renamed: {len(errors)} problems in the mapping:\n"
            + "\n".join(lines)
        )

    log_path = root_dir / log_name
    to_rename = plan.index[plan["action"] == "rename"]
    if len(to_rename) > 0:
        write_header = not log_path.exists() or log_path.stat().st_size == 0
        with open(log_path, "a", encoding="utf-8", newline="\n") as log:
            if write_header:
                log.write("\t".join(LOG_COLUMNS) + "\n")
            for i in to_rename:
                old_rel, new_rel = plan.loc[i, "old_path"], plan.loc[i, "new_path"]
                old_path, new_path = root_dir / old_rel, root_dir / new_rel
                checksum = sha256sum(old_path)
                new_path.parent.mkdir(parents=True, exist_ok=True)
                old_path.rename(new_path)
                date = datetime.now().isoformat(timespec="seconds")
                log.write("\t".join((old_rel, new_rel, checksum, date)) + "\n")
                log.flush()
                plan.loc[i, "action"] = "renamed"

    n_skipped = int((plan["action"] == "skip").sum())
    print(
        f"Renamed {len(to_rename)} files in {root_dir}, {n_skipped} skipped"
        + (f"; log: {log_path}" if len(to_rename) > 0 else ".")
    )
    return plan
