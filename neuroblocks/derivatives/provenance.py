"""
Functions to document what produced a derivative folder: dataset_description.json
and parameters.json (docs/neuroimaging_data_conventions.md, sections 3.1 and 3.2).
"""

import json
import os
import platform
import re
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

BIDS_VERSION = "1.10.0"
UNKNOWN = "unknown"


def _run_git(code_dir, *args):
    """
    Runs a git command in code_dir. Returns (output, error), one of them None.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(code_dir), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:  # e.g. git not installed
        return None, str(error)
    if result.returncode != 0:
        return None, result.stderr.strip() or f"exit code {result.returncode}"
    return result.stdout.strip(), None


def remote_url_to_https(url):
    """
    Converts a git remote URL to a browsable https URL without credentials and
    without the ".git" suffix:
    - "git@github.com:user/repo.git" -> "https://github.com/user/repo"
    - "ssh://git@github.com/user/repo.git" -> "https://github.com/user/repo"
    - "https://user:token@github.com/user/repo.git" -> "https://github.com/user/repo"
    Other URLs (local paths, file://) are returned unchanged.
    """
    url = url.strip()
    if re.match(r"^[a-zA-Z]:[\\/]", url):  # Windows path, e.g. C:\repos\x
        return url
    if re.match(r"^(https?|ssh|git)://", url):
        host_and_path = re.sub(r"^[a-z]+://", "", url)
        host_and_path = re.sub(r"^[^@/]*@", "", host_and_path)  # drop credentials
        host, _, path = host_and_path.partition("/")
        host = re.sub(r":\d+$", "", host)  # drop ssh/git ports
        url = f"https://{host}/{path}"
    else:
        scp_like = re.match(r"^(?:[^@/]+@)?([^:/]+):(?!//)(.+)$", url)
        if not scp_like:
            return url
        url = f"https://{scp_like.group(1)}/{scp_like.group(2)}"
    url = url.rstrip("/")
    if url.endswith(".git"):
        url = url[: -len(".git")]
    return url


def get_git_info(code_dir):
    """
    Gets the version, commit and code URL of the git repository containing code_dir.

    Never fails: values that cannot be obtained (git not installed, code_dir not in a
    repository, no "origin" remote...) are "unknown" and a warning is issued.

    :param code_dir: path-like, directory (or file) inside the git repository.
    :return: dict with keys "Version" (git describe --tags --always --dirty),
        "Commit" (git rev-parse HEAD) and "CodeURL" (https URL of remote "origin").
    """
    code_dir = Path(code_dir)
    if code_dir.is_file():
        code_dir = code_dir.parent

    commands = {
        "Version": ("describe", "--tags", "--always", "--dirty"),
        "Commit": ("rev-parse", "HEAD"),
        "CodeURL": ("remote", "get-url", "origin"),
    }
    info, errors = {}, []
    for key, args in commands.items():
        output, error = _run_git(code_dir, *args)
        if output is None:
            info[key] = UNKNOWN
            errors.append(f"{key} (git {' '.join(args)}): {error}")
        else:
            info[key] = remote_url_to_https(output) if key == "CodeURL" else output
    if errors:
        warnings.warn(
            f"Could not get git information from {code_dir}; set to '{UNKNOWN}':\n  "
            + "\n  ".join(errors),
            stacklevel=3,
        )
    return info


def _source_dataset_entry(source):
    """dicts are kept as they are; paths are converted to {"URL": "file:///..."}."""
    if isinstance(source, dict):
        return source
    return {"URL": Path(source).resolve().as_uri()}


def _json_default(obj):
    """Allows Path objects in the parameters (written as strings)."""
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path, content):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(content, f, indent=4, ensure_ascii=False, default=_json_default)
        f.write("\n")


def write_dataset_description(
    derivative_dir,
    pipeline_name,
    code_dir,
    parameters,
    description="",
    software=None,
    source_datasets=None,
    name=None,
) -> dict:
    """
    Writes dataset_description.json and parameters.json at the top level of a
    derivative folder (section 3 of the neuroimaging data conventions). To be called
    at the end of every pipeline run.

    :param derivative_dir: path-like, derivatives/<derivative_name> folder (created
        if it does not exist).
    :param pipeline_name: str, name of the pipeline, e.g. "fmri-pipeline".
    :param code_dir: path-like, directory (or file) inside the git repository of the
        pipeline, e.g. Path(__file__).parent. Version, commit and code URL are read
        from it; if not available they are "unknown" and a warning is issued.
    :param parameters: dict with the parameters used for the run, written as they
        are to parameters.json (Path values are written as strings).
    :param description: str, short description of what the pipeline did.
    :param software: dict {software: version}, e.g. {"CONN": "22.v2407"}. The
        running Python version is added as "Python" unless given.
    :param source_datasets: list of dicts in BIDS format (e.g. [{"URL": "..."}]) or
        of paths (converted to {"URL": "file:///..."}). Defaults to
        parameters["bids_path"] if present, otherwise an empty list.
    :param name: str, "Name" of the dataset. Defaults to the folder name.
    :return: dict with the content written to dataset_description.json.
    """
    # Fail early (nothing written) if the parameters are not JSON serializable
    json.dumps(parameters, default=_json_default)

    derivative_dir = Path(derivative_dir)
    if source_datasets is None:
        bids_path = parameters.get("bids_path")
        source_datasets = [bids_path] if bids_path else []
    software = {"Python": platform.python_version(), **(software or {})}

    git_info = get_git_info(code_dir)
    dataset_description = {
        "Name": name if name is not None else derivative_dir.resolve().name,
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": pipeline_name,
                "Version": git_info["Version"],
                "CodeURL": git_info["CodeURL"],
                "Commit": git_info["Commit"],
                "Description": description,
            }
        ],
        "SourceDatasets": [_source_dataset_entry(s) for s in source_datasets],
        "GeneratedOn": datetime.now().isoformat(timespec="seconds"),
        "Software": software,
    }

    derivative_dir.mkdir(parents=True, exist_ok=True)
    _write_json(derivative_dir / "parameters.json", parameters)
    _write_json(derivative_dir / "dataset_description.json", dataset_description)
    return dataset_description
