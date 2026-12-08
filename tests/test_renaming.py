import hashlib
import os

import pandas as pd
import pytest

from neuroblocks.derivatives import apply_renaming

OLD_NAMES = {
    "sub-A/ses-M00/func/sub-A_ses-M00_task-rest_bold_Schaefer400.npy": (
        "sub-A/ses-M00/func/"
        "sub-A_ses-M00_task-rest_atlas-Schaefer400_desc-denoisedbp_meas-timeseries.npy"
    ),
    "sub-A/ses-M00/pet/sub-A_ses-M00_trc-18FAV45_pet_Schaefer400_CL_pvc.npy": (
        "sub-A/ses-M00/pet/"
        "sub-A_ses-M00_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy"
    ),
    "template_CN (Ab+)/sub-B_ses-M00_GMvol_Schaefer400.npy": (
        "tpl-CNAbpos/sub-B_ses-M00_atlas-Schaefer400_tpl-CNAbpos_meas-GMV.npy"
    ),
}


@pytest.fixture
def root(tmp_path):
    for i, old in enumerate(OLD_NAMES):
        path = tmp_path / old
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"content {i}".encode())
    return tmp_path


def read_log(root):
    return pd.read_csv(root / "renaming_log.tsv", sep="\t")


def test_dry_run_changes_nothing(root, capsys):
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    plan = apply_renaming(root, OLD_NAMES.items())
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before
    assert list(plan.columns) == ["old_path", "new_path", "action", "note"]
    assert (plan["action"] == "rename").all()
    output = capsys.readouterr().out
    assert "dry run" in output and "3 to rename" in output
    assert "[rename] template_CN (Ab+)/sub-B_ses-M00_GMvol_Schaefer400.npy" in output


def test_real_run(root):
    contents = {new: (root / old).read_bytes() for old, new in OLD_NAMES.items()}
    plan = apply_renaming(root, list(OLD_NAMES.items()), dry_run=False)

    assert (plan["action"] == "renamed").all()
    for old, new in OLD_NAMES.items():
        assert not (root / old).exists()
        assert (root / new).read_bytes() == contents[new]

    log = read_log(root)
    assert list(log.columns) == ["old_path", "new_path", "sha256", "date"]
    pairs = log[["old_path", "new_path"]].itertuples(index=False, name=None)
    assert list(pairs) == list(OLD_NAMES.items())
    for row in log.itertuples():
        expected = hashlib.sha256(contents[row.new_path]).hexdigest()
        assert row.sha256 == expected
        pd.Timestamp(row.date)


def test_idempotent(root, capsys):
    apply_renaming(root, OLD_NAMES, dry_run=False)
    log_before = (root / "renaming_log.tsv").read_text(encoding="utf-8")

    plan = apply_renaming(root, OLD_NAMES, dry_run=True)
    assert (plan["action"] == "skip").all()
    assert (plan["note"] == "already renamed").all()

    plan = apply_renaming(root, OLD_NAMES, dry_run=False)
    assert (plan["action"] == "skip").all()
    assert (root / "renaming_log.tsv").read_text(encoding="utf-8") == log_before


def test_partial_previous_run_and_log_appended(root):
    first_old, first_new = next(iter(OLD_NAMES.items()))
    apply_renaming(root, [(first_old, first_new)], dry_run=False)

    plan = apply_renaming(root, OLD_NAMES, dry_run=False)
    assert list(plan["action"]) == ["skip", "renamed", "renamed"]
    log = read_log(root)  # one header, three renames
    assert len(log) == 3


def test_custom_log_name(root):
    apply_renaming(root, OLD_NAMES, dry_run=False, log_name="migration.tsv")
    assert (root / "migration.tsv").exists()
    assert not (root / "renaming_log.tsv").exists()


def assert_conflict(root, mapping, note):
    """The dry run reports the problem; the real run raises and renames nothing."""
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan = apply_renaming(root, mapping, dry_run=True)
    assert plan["note"].str.contains(note, regex=False).any()
    with pytest.raises(ValueError, match="Nothing renamed"):
        apply_renaming(root, mapping, dry_run=False)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert after == before


def test_conflict_target_exists_with_different_content(root):
    old, new = next(iter(OLD_NAMES.items()))
    (root / new).write_bytes(b"something else")
    assert_conflict(root, OLD_NAMES, "different content")


def test_target_exists_with_same_content(root):
    old, new = next(iter(OLD_NAMES.items()))
    (root / new).write_bytes((root / old).read_bytes())
    plan = apply_renaming(root, OLD_NAMES, dry_run=False)
    assert list(plan["action"]) == ["skip", "renamed", "renamed"]
    assert (root / old).exists()  # never deleted


def test_conflict_two_sources_same_target(root):
    olds = list(OLD_NAMES)
    mapping = [(olds[0], "same.npy"), (olds[1], "same.npy"), (olds[2], "other.npy")]
    assert_conflict(root, mapping, "2 sources map to this target")


@pytest.mark.skipif(
    os.path.normcase("A") != os.path.normcase("a"),
    reason="case-sensitive platform",
)
def test_conflict_target_differs_only_in_case(root):
    olds = list(OLD_NAMES)
    mapping = [(olds[0], "Same.npy"), (olds[1], "same.npy")]
    assert_conflict(root, mapping, "2 sources map to this target")


def test_conflict_source_to_several_targets(root):
    old = next(iter(OLD_NAMES))
    assert_conflict(root, [(old, "a.npy"), (old, "b.npy")], "several targets")


def test_conflict_chained_renames(root):
    olds = list(OLD_NAMES)
    mapping = [(olds[0], olds[1]), (olds[1], "c.npy")]
    assert_conflict(root, mapping, "chained")


def test_conflict_source_not_found(root):
    assert_conflict(root, [("missing.npy", "new.npy")], "source not found")


@pytest.mark.parametrize(
    "mapping", [[("../outside.npy", "a.npy")], [("a.npy", "/abs/a.npy")]]
)
def test_conflict_paths_outside_root(root, mapping):
    assert_conflict(root, mapping, "relative")


def test_duplicated_identical_pairs_are_merged(root):
    old, new = next(iter(OLD_NAMES.items()))
    plan = apply_renaming(root, [(old, new), (old, new)], dry_run=False)
    assert list(plan["action"]) == ["renamed"]
