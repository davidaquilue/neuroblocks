"""
Write the atlas label files of docs/neuroimaging_data_conventions.md (section 4.1)
into neuroblocks/atlases/dseg/, for every atlas in neuroblocks.atlases.ATLAS_NAMES:

- atlas-<name>_dseg.tsv: one row per ROI, ordered by index (label value in the
  image). Element i of every parcellated array is the ROI with index i + 1.
- atlas-<name>_dseg.json: description, space, source, reference and license.
- atlas-<name>_dseg.nii.gz: byte-identical copy of the image used by the pipelines
  (neuroblocks.data_preparation.parcellation_tools.get_parcellation_nifti).

The script is re-runnable: the same inputs give the same files. Run it from the
repository root, in the environment used by the pipelines (its nilearn cache holds
the Schaefer images):

    python -m neuroblocks.atlases.scripts.make_dseg_files [ATLAS ...] [--out-dir DIR]
"""

import argparse
import inspect
import json
import re
import shutil
from pathlib import Path

import nilearn
import nilearn.datasets
import numpy as np
import pandas as pd
from nibabel.freesurfer import read_annot

from neuroblocks.atlases import ATLAS_NAMES, DSEG_DIR
from neuroblocks.data_preparation.parcellation_tools import get_parcellation_nifti

ATLASES_DIR = Path(__file__).resolve().parents[1]

COLUMNS = ["index", "name", "hemisphere", "network"]
NA = "n/a"
ROI_ORDER = (
    "row i of the TSV is element i of the parcellated arrays (label i + 1 in the image)"
)
NOT_RECORDED = "n/a (not recorded when the atlas was added to neuroblocks)"

SCHAEFER_REFERENCE = (
    "Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo XN, Holmes AJ, Eickhoff SB, "
    "Yeo BTT (2018). Local-Global Parcellation of the Human Cerebral Cortex from "
    "Intrinsic Functional Connectivity MRI. Cerebral Cortex, 28(9), 3095-3114. "
    "doi:10.1093/cercor/bhx179"
)
GLASSER_REFERENCE = (
    "Glasser MF, Coalson TS, Robinson EC, Hacker CD, Harwell J, Yacoub E, Ugurbil K, "
    "Andersson J, Beckmann CF, Jenkinson M, Smith SM, Van Essen DC (2016). A "
    "multi-modal parcellation of human cerebral cortex. Nature, 536(7615), 171-178. "
    "doi:10.1038/nature18933"
)


def column_descriptions(network):
    return {
        "index": "Label value of the ROI in the atlas image (1..N)",
        "name": "ROI name",
        "hemisphere": "Hemisphere of the ROI: L (left), R (right) or n/a",
        "network": network,
    }


def schaefer_base_url():
    """Default download URL of nilearn's Schaefer fetcher (holds the label version)."""
    source = inspect.getsource(nilearn.datasets.fetch_atlas_schaefer_2018)
    match = re.search(r"base_url = \(\s*((?:\"[^\"]*\"\s*)+)\)", source)
    if match is None:
        raise RuntimeError(
            f"Default base_url not found in nilearn {nilearn.__version__}; "
            "update schaefer_base_url()"
        )
    return "".join(re.findall(r"\"([^\"]*)\"", match.group(1)))


def schaefer(name):
    n_rois = int(re.fullmatch(r"Schaefer(\d+)", name).group(1))
    # Same call as get_parcellation_nifti (7 networks by default)
    atlas = nilearn.datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, resolution_mm=2)
    lut = atlas["lut"]
    lut = lut[lut["index"] != 0]

    rows = []
    for index, label in lut[["index", "name"]].itertuples(index=False, name=None):
        match = re.fullmatch(r"7Networks_((LH|RH)_([A-Za-z]+)_.+)", label)
        if match is None:
            raise ValueError(f"Unexpected Schaefer label: {label!r}")
        roi_name, hemisphere, network = match.groups()
        rows.append((int(index), roi_name, hemisphere[0], network))

    base_url = schaefer_base_url()
    label_version = re.search(r"/ThomasYeoLab/CBIG/([^/]+)/", base_url).group(1)
    image_file = Path(atlas["maps"]).name
    metadata = {
        "Name": f"Schaefer2018 {n_rois} parcels, 7 networks",
        "Description": (
            f"Schaefer 2018 local-global cortical parcellation, {n_rois} parcels "
            "assigned to the 7 Yeo networks, volumetric version in FSL MNI152 space "
            "(2 mm)"
        ),
        "Space": "MNI152NLin6Asym",
        "Network": (
            "Yeo 7-network assignment of the ROI (Vis, SomMot, DorsAttn, "
            "SalVentAttn, Limbic, Cont, Default)"
        ),
        "Source": (
            f"nilearn {nilearn.__version__}, nilearn.datasets."
            f"fetch_atlas_schaefer_2018(n_rois={n_rois}, resolution_mm=2); "
            f"Schaefer label version {label_version} (CBIG repository): "
            f"{base_url}{image_file}"
        ),
        "Reference": SCHAEFER_REFERENCE,
        "License": "MIT (CBIG repository, https://github.com/ThomasYeoLab/CBIG)",
    }
    return rows, metadata, Path(atlas["maps"])


def glasser(name):
    rows = []
    for annot_hemi, prefix in (("lh", "L_"), ("rh", "R_")):
        _, _, names = read_annot(
            ATLASES_DIR / "Glasser" / f"{annot_hemi}.HCP-MMP1.annot"
        )
        names = [roi.decode() for roi in names]
        for roi in [roi for roi in names if roi != "???"]:
            if not roi.startswith(prefix):
                raise ValueError(
                    f"{annot_hemi}.HCP-MMP1.annot: unexpected name {roi!r}"
                )
            roi_name = roi[: -len("_ROI")] if roi.endswith("_ROI") else roi
            # Labels 1-180: lh in annot order; 181-360: rh (label 180 + k = rh index k)
            rows.append((len(rows) + 1, roi_name, prefix[0], NA))

    metadata = {
        "Name": "HCP-MMP1.0 (Glasser 2016)",
        "Description": (
            "HCP multi-modal cortical parcellation (HCP-MMP1.0), 180 ROIs per "
            "hemisphere, volumetric version in MNI152NLin6Asym. Labels 1-180 are the "
            "left hemisphere ROIs in lh.HCP-MMP1.annot order, labels 181-360 the right "
            "hemisphere ROIs in rh.HCP-MMP1.annot order"
        ),
        "Space": "MNI152NLin6Asym",
        "Network": "n/a for every ROI (no network assignment)",
        "Source": (
            "neuroblocks repository: atlases/Glasser/"
            "glasser_MNI152NLin6Asym_labels_p20.nii.gz (original download source not "
            "recorded); ROI names from atlases/Glasser/lh.HCP-MMP1.annot and "
            "rh.HCP-MMP1.annot"
        ),
        "Reference": GLASSER_REFERENCE,
        "License": (
            "HCP-MMP1.0: Human Connectome Project Open Access Data Use Terms; terms of "
            "the volumetric MNI152NLin6Asym version not recorded"
        ),
    }
    return rows, metadata, None


def dbs80(name):
    text = (ATLASES_DIR / "DBS80" / "dbs80symm_labels.txt").read_text(encoding="utf-8")
    # "<index>\t<name>" pairs, separated by whitespace
    pairs = re.findall(r"(\d+)\t(.+?)(?=\s+\d+\t|\s*\Z)", text, flags=re.S)

    rows = []
    for index, roi_name in pairs:
        roi_name = roi_name.strip()
        hemisphere = roi_name.split(" ", 1)[0]
        if hemisphere not in ("left", "right"):
            raise ValueError(f"dbs80symm_labels.txt: no hemisphere in {roi_name!r}")
        rows.append((int(index), roi_name, hemisphere[0].upper(), NA))

    metadata = {
        "Name": "DBS80",
        "Description": (
            "DBS80 symmetric parcellation: 40 ROIs per hemisphere, 31 cortical "
            "(Desikan-Killiany regions and insula) and 9 subcortical (thalamus, "
            "nucleus accumbens, caudate, putamen, GPe, GPi, STN, amygdala, "
            "hippocampus). Labels 1-40 are the left hemisphere, labels 41-80 the "
            "right hemisphere in reverse order"
        ),
        # Grid of the image: FSL MNI152 2 mm (91 x 109 x 91)
        "Space": "MNI152NLin6Asym",
        "Network": "n/a for every ROI (no network assignment)",
        "Source": (
            "neuroblocks repository: atlases/DBS80/dbs80symm_2mm.nii.gz and "
            "dbs80symm_labels.txt (original source not recorded)"
        ),
        "Reference": NOT_RECORDED,
        "License": NOT_RECORDED,
    }
    return rows, metadata, None


def resolution(image):
    zooms = [float(zoom) for zoom in image.header.get_zooms()[:3]]
    if len(set(zooms)) == 1:
        return f"{zooms[0]:g} mm isotropic"
    return " x ".join(f"{zoom:g}" for zoom in zooms) + " mm"


def check_labels(name, labels, image):
    """Index must be 1..N and match the non-zero labels of the image."""
    n_rois = len(labels)
    if list(labels["index"]) != list(range(1, n_rois + 1)):
        raise ValueError(f"{name}: index is not 1..{n_rois}")

    data = np.asarray(image.dataobj)
    image_labels = np.unique(data[data != 0])
    if not np.array_equal(image_labels, np.round(image_labels)):
        raise ValueError(f"{name}: non-integer labels in the image")
    if list(image_labels.astype(int)) != list(labels["index"]):
        raise ValueError(f"{name}: image labels differ from index 1..{n_rois}")

    if labels["name"].eq("").any() or labels["name"].duplicated().any():
        raise ValueError(f"{name}: ROI names must be unique and non-empty")


def make_atlas(name, out_dir):
    if name.startswith("Schaefer"):
        rows, metadata, labels_image = schaefer(name)
    elif name == "Glasser":
        rows, metadata, labels_image = glasser(name)
    elif name == "DBS80":
        rows, metadata, labels_image = dbs80(name)
    else:
        raise ValueError(f"No label source for atlas {name!r}")

    image = get_parcellation_nifti(name)
    image_path = Path(image.get_filename())
    if labels_image is not None and labels_image.resolve() != image_path.resolve():
        raise ValueError(f"{name}: labels and image come from different files")

    labels = pd.DataFrame(rows, columns=COLUMNS)
    check_labels(name, labels, image)

    stem = f"atlas-{name}_dseg"
    labels.to_csv(
        out_dir / f"{stem}.tsv",
        sep="\t",
        index=False,
        na_rep=NA,
        encoding="utf-8",
        lineterminator="\n",
    )

    sidecar = {
        "Name": metadata["Name"],
        "Description": metadata["Description"],
        "NumberOfROIs": len(labels),
        "Space": metadata["Space"],
        "Resolution": resolution(image),
        "Image": f"{stem}.nii.gz",
        "ROIOrder": ROI_ORDER,
        "Columns": column_descriptions(metadata["Network"]),
        "Source": metadata["Source"],
        "Reference": metadata["Reference"],
        "License": metadata["License"],
    }
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
        f.write("\n")

    shutil.copyfile(image_path, out_dir / f"{stem}.nii.gz")
    print(f"{name}: {len(labels)} ROIs, image {image_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "atlases",
        nargs="*",
        default=ATLAS_NAMES,
        metavar="ATLAS",
        help=f"atlases to write (default: all of {ATLAS_NAMES})",
    )
    parser.add_argument("--out-dir", type=Path, default=DSEG_DIR)
    args = parser.parse_args(argv)
    unknown = [name for name in args.atlases if name not in ATLAS_NAMES]
    if unknown:
        parser.error(f"unknown atlases {unknown}; choose from {ATLAS_NAMES}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.atlases:
        make_atlas(name, args.out_dir)


if __name__ == "__main__":
    main()
