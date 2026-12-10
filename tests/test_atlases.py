import filecmp
import importlib.util
import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroblocks import atlases
from neuroblocks.atlases import ATLAS_NAMES, get_atlas_files


def missing(module):
    return importlib.util.find_spec(module) is None


needs_nibabel = pytest.mark.skipif(missing("nibabel"), reason="needs nibabel")
needs_scipy = pytest.mark.skipif(missing("scipy"), reason="needs scipy")
needs_nilearn = pytest.mark.skipif(missing("nilearn"), reason="needs nilearn")

COLUMNS = ["index", "name", "hemisphere", "network"]
JSON_KEYS = [
    "Name",
    "Description",
    "NumberOfROIs",
    "Space",
    "Resolution",
    "Image",
    "ROIOrder",
    "Columns",
    "Source",
    "Reference",
    "License",
]
ATLASES_DIR = Path(atlases.__file__).parent
# Images used by get_parcellation_nifti that live in the repository
PIPELINE_IMAGES = {
    "Glasser": ATLASES_DIR / "Glasser" / "glasser_MNI152NLin6Asym_labels_p20.nii.gz",
    "DBS80": ATLASES_DIR / "DBS80" / "dbs80symm_2mm.nii.gz",
}


def read_labels(name):
    return pd.read_csv(
        get_atlas_files(name)["tsv"],
        sep="\t",
        dtype={"name": str, "hemisphere": str, "network": str},
        keep_default_na=False,
        na_values=["n/a"],
    )


def read_sidecar(name):
    return json.loads(get_atlas_files(name)["json"].read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_image(name):
    import nibabel as nib

    image = nib.load(get_atlas_files(name)["image"])
    return np.rint(np.asarray(image.dataobj)).astype(np.int64), image.affine


@lru_cache(maxsize=None)
def centroid_x(name):
    """World x coordinate of the centroid of every label, as {label: x}."""
    from nibabel.affines import apply_affine
    from scipy import ndimage

    data, affine = load_image(name)
    labels = np.unique(data[data != 0])
    centroids = ndimage.center_of_mass(data != 0, labels=data, index=labels)
    x = apply_affine(affine, np.array(centroids))[:, 0]
    return pd.Series(x, index=labels).to_dict()


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_tsv_columns_and_order(name):
    labels = read_labels(name)
    assert list(labels.columns) == COLUMNS
    assert labels["index"].tolist() == list(range(1, len(labels) + 1))


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_tsv_format(name):
    lines = get_atlas_files(name)["tsv"].read_text(encoding="utf-8").splitlines()
    assert lines[0] == "\t".join(COLUMNS)
    # Four non-empty fields per row: missing values are written as n/a
    rows = [line.split("\t") for line in lines[1:]]
    assert [row for row in rows if len(row) != 4 or "" in row] == []


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_names_unique_and_non_empty(name):
    names = read_labels(name)["name"]
    assert names.notna().all()
    assert (names.str.strip() != "").all()
    assert not names.duplicated().any(), names[names.duplicated()].tolist()


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_hemisphere_values(name):
    assert set(read_labels(name)["hemisphere"]) <= {"L", "R"}


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_network_values(name):
    network = read_labels(name)["network"]
    if name.startswith("Schaefer"):
        assert set(network) == {
            "Vis",
            "SomMot",
            "DorsAttn",
            "SalVentAttn",
            "Limbic",
            "Cont",
            "Default",
        }
    else:
        assert network.isna().all()


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_sidecar(name):
    sidecar = read_sidecar(name)
    assert list(sidecar) == JSON_KEYS
    assert sidecar["NumberOfROIs"] == len(read_labels(name))
    assert sidecar["Image"] == get_atlas_files(name)["image"].name
    assert list(sidecar["Columns"]) == COLUMNS
    assert sidecar["ROIOrder"] == (
        "row i of the TSV is element i of the parcellated arrays "
        "(label i + 1 in the image)"
    )


def test_schaefer_sizes():
    for name in ATLAS_NAMES:
        match = re.fullmatch(r"Schaefer(\d+)", name)
        if match:
            assert read_sidecar(name)["NumberOfROIs"] == int(match.group(1))


@needs_nibabel
@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_index_matches_image_labels(name):
    data, _ = load_image(name)
    image_labels = np.unique(data[data != 0]).tolist()
    assert read_labels(name)["index"].tolist() == image_labels


@needs_nibabel
@needs_scipy
@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_hemisphere_matches_centroid(name):
    x = centroid_x(name)
    rows = read_labels(name)[["index", "name", "hemisphere"]]
    wrong = [
        (index, roi, hemisphere, round(x[index], 1))
        for index, roi, hemisphere in rows.itertuples(index=False, name=None)
        if (hemisphere == "L" and x[index] >= 0)
        or (hemisphere == "R" and x[index] <= 0)
    ]
    assert wrong == []


@pytest.mark.parametrize("name", sorted(PIPELINE_IMAGES))
def test_image_is_pipeline_image(name):
    assert filecmp.cmp(
        get_atlas_files(name)["image"], PIPELINE_IMAGES[name], shallow=False
    )


@needs_nilearn
@pytest.mark.parametrize("name", [n for n in ATLAS_NAMES if n.startswith("Schaefer")])
def test_schaefer_image_is_nilearn_image(name):
    from nilearn.datasets import get_data_dirs

    n_rois = int(name[len("Schaefer") :])
    file_name = f"Schaefer2018_{n_rois}Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    cached = [Path(d) / "schaefer_2018" / file_name for d in get_data_dirs()]
    cached = [path for path in cached if path.is_file()]
    if not cached:
        pytest.skip(f"{file_name} not in the nilearn cache")
    assert filecmp.cmp(get_atlas_files(name)["image"], cached[0], shallow=False)


@pytest.mark.parametrize("name", ATLAS_NAMES)
def test_get_atlas_files(name):
    files = get_atlas_files(name)
    assert set(files) == {"tsv", "json", "image"}
    assert all(isinstance(path, Path) and path.is_file() for path in files.values())
    assert files["tsv"].name == f"atlas-{name}_dseg.tsv"
    assert files["json"].name == f"atlas-{name}_dseg.json"
    assert files["image"].name == f"atlas-{name}_dseg.nii.gz"


@pytest.mark.parametrize("name", ["Schaefer300", "schaefer400", "DK", ""])
def test_get_atlas_files_unknown_name(name):
    with pytest.raises(ValueError) as excinfo:
        get_atlas_files(name)
    assert all(atlas in str(excinfo.value) for atlas in ATLAS_NAMES)


def test_get_atlas_files_missing_file(tmp_path, monkeypatch):
    for kind in ("tsv", "json"):
        shutil.copy(get_atlas_files("DBS80")[kind], tmp_path)
    monkeypatch.setattr(atlases, "DSEG_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="atlas-DBS80_dseg.nii.gz"):
        get_atlas_files("DBS80")
