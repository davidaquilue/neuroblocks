import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from neuroblocks.derivatives import provenance, write_dataset_description
from neuroblocks.derivatives.provenance import remote_url_to_https

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not found")

PARAMETERS = {
    "bids_path": "D:/data/bids",
    "participants_tsv_name": "participants.tsv",
    "which_sessions": "all",
    "derivatives_name": "fmri_prepro",
    "denoising": {"bandpass": [0.008, 0.08], "regressors": ["wm", "csf"]},
}


def git(repo, *args):
    """Runs git in repo with a fixed identity, independent of the user config."""
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            "-C",
            str(repo),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def no_parent_repo(tmp_path, monkeypatch):
    """Prevents git from finding a repository above tmp_path."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return tmp_path


@pytest.fixture
def code_repo(no_parent_repo):
    """git repository with one commit, tagged v1.0.0, and an ssh origin remote."""
    repo = no_parent_repo / "fmri-pipeline"
    repo.mkdir()
    git(repo, "init")
    (repo / "pipeline.py").write_text("print('hello')\n", encoding="utf-8")
    git(repo, "add", "pipeline.py")
    git(repo, "commit", "-m", "first commit")
    git(repo, "tag", "v1.0.0")
    git(repo, "remote", "add", "origin", "git@github.com:someone/fmri-pipeline.git")
    return repo


@needs_git
def test_in_git_repository(code_repo, tmp_path):
    derivative_dir = tmp_path / "bids" / "derivatives" / "fmri_prepro"
    written = write_dataset_description(
        derivative_dir,
        pipeline_name="fmri-pipeline",
        code_dir=code_repo,
        parameters=PARAMETERS,
        description="CONN preprocessing",
        software={"CONN": "22.v2407", "SPM": "25.01.02"},
    )

    on_disk = json.loads(
        (derivative_dir / "dataset_description.json").read_text(encoding="utf-8")
    )
    assert on_disk == written
    assert list(written) == [
        "Name",
        "BIDSVersion",
        "DatasetType",
        "GeneratedBy",
        "SourceDatasets",
        "GeneratedOn",
        "Software",
    ]
    assert written["Name"] == "fmri_prepro"
    assert written["BIDSVersion"] == provenance.BIDS_VERSION
    assert written["DatasetType"] == "derivative"
    assert written["GeneratedBy"] == [
        {
            "Name": "fmri-pipeline",
            "Version": "v1.0.0",
            "CodeURL": "https://github.com/someone/fmri-pipeline",
            "Commit": git(code_repo, "rev-parse", "HEAD"),
            "Description": "CONN preprocessing",
        }
    ]
    assert written["SourceDatasets"] == [
        {"URL": Path("D:/data/bids").resolve().as_uri()}
    ]
    datetime.fromisoformat(written["GeneratedOn"])
    assert written["Software"] == {
        "Python": platform.python_version(),
        "CONN": "22.v2407",
        "SPM": "25.01.02",
    }

    parameters = json.loads(
        (derivative_dir / "parameters.json").read_text(encoding="utf-8")
    )
    assert parameters == PARAMETERS
    assert "\n    " in (derivative_dir / "parameters.json").read_text(encoding="utf-8")


@needs_git
def test_dirty_and_untagged_versions(code_repo, tmp_path):
    (code_repo / "pipeline.py").write_text("print('changed')\n", encoding="utf-8")
    written = write_dataset_description(tmp_path / "out", "p", code_repo, {})
    assert written["GeneratedBy"][0]["Version"] == "v1.0.0-dirty"

    git(code_repo, "commit", "-am", "second commit")
    written = write_dataset_description(tmp_path / "out", "p", code_repo, {})
    version = written["GeneratedBy"][0]["Version"]
    assert version.startswith("v1.0.0-1-g") and not version.endswith("-dirty")


@needs_git
def test_code_dir_can_be_a_file(code_repo, tmp_path):
    written = write_dataset_description(
        tmp_path / "out", "p", code_repo / "pipeline.py", {}
    )
    assert written["GeneratedBy"][0]["Version"] == "v1.0.0"


@needs_git
def test_repository_without_remote(code_repo, tmp_path):
    git(code_repo, "remote", "remove", "origin")
    with pytest.warns(UserWarning, match="CodeURL"):
        written = write_dataset_description(tmp_path / "out", "p", code_repo, {})
    assert written["GeneratedBy"][0]["CodeURL"] == "unknown"
    assert written["GeneratedBy"][0]["Version"] == "v1.0.0"


@needs_git
def test_outside_any_repository(no_parent_repo):
    code_dir = no_parent_repo / "not_a_repo"
    code_dir.mkdir()
    with pytest.warns(UserWarning, match="Could not get git information"):
        written = write_dataset_description(
            no_parent_repo / "derivatives" / "pet_suvr", "pet-pipeline", code_dir, {}
        )
    generated_by = written["GeneratedBy"][0]
    assert generated_by["Version"] == "unknown"
    assert generated_by["Commit"] == "unknown"
    assert generated_by["CodeURL"] == "unknown"
    assert (no_parent_repo / "derivatives" / "pet_suvr" / "parameters.json").exists()


def test_git_not_installed(tmp_path, monkeypatch):
    def raise_not_found(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", raise_not_found)
    with pytest.warns(UserWarning, match="Could not get git information"):
        written = write_dataset_description(tmp_path, "p", tmp_path, {})
    assert written["GeneratedBy"][0]["Commit"] == "unknown"


def test_options(tmp_path, monkeypatch):
    monkeypatch.setattr(
        provenance,
        "get_git_info",
        lambda code_dir: dict.fromkeys(("Version", "Commit", "CodeURL"), "unknown"),
    )
    written = write_dataset_description(
        tmp_path / "derivatives" / "x",
        "p",
        tmp_path,
        {"bids_path": tmp_path / "bids", "derivatives_name": "x"},
        name="Custom name",
        software={"Python": "3.11"},
        source_datasets=[{"URL": "https://example.org/bids", "Version": "1.0"}],
    )
    assert written["Name"] == "Custom name"
    assert written["Software"] == {"Python": "3.11"}
    assert written["SourceDatasets"] == [
        {"URL": "https://example.org/bids", "Version": "1.0"}
    ]
    # Path values in the parameters are written as strings
    parameters = json.loads(
        (tmp_path / "derivatives" / "x" / "parameters.json").read_text("utf-8")
    )
    assert parameters["bids_path"] == str(tmp_path / "bids")

    written = write_dataset_description(tmp_path / "y", "p", tmp_path, {})
    assert written["SourceDatasets"] == []


def test_parameters_not_serializable(tmp_path):
    derivative_dir = tmp_path / "out"
    with pytest.raises(TypeError):
        write_dataset_description(derivative_dir, "p", tmp_path, {"x": object()})
    assert not derivative_dir.exists()


@pytest.mark.parametrize(
    "remote, expected",
    [
        ("git@github.com:user/repo.git", "https://github.com/user/repo"),
        ("github.com:user/repo", "https://github.com/user/repo"),
        ("ssh://git@github.com/user/repo.git", "https://github.com/user/repo"),
        ("ssh://git@gitlab.org:2222/group/repo.git", "https://gitlab.org/group/repo"),
        ("https://github.com/user/repo.git", "https://github.com/user/repo"),
        ("https://github.com/user/repo/", "https://github.com/user/repo"),
        ("https://user:token@github.com/user/repo.git", "https://github.com/user/repo"),
        ("C:\\repos\\repo", "C:\\repos\\repo"),
        ("/srv/git/repo.git", "/srv/git/repo.git"),
        ("file:///srv/git/repo.git", "file:///srv/git/repo.git"),
    ],
)
def test_remote_url_to_https(remote, expected):
    assert remote_url_to_https(remote) == expected
