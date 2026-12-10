# Atlases

`atlases` Contents Description
------------

Contents
------------
Atlas images and masks used by the parcellation code
(`neuroblocks.data_preparation.parcellation_tools`) and by the feature extraction
(Centiloid cortical VOI, cerebellar masks, tau VOIs), and the atlas label files of
the [neuroimaging data conventions](../../docs/neuroimaging_data_conventions.md)
(section 4.1; API in section 7.4).

### `dseg/`: atlas label files
For every atlas in `ATLAS_NAMES` (`Schaefer100`, `Schaefer200`, `Schaefer400`,
`Schaefer600`, `Schaefer1000`, `Glasser`, `DBS80`):

- `atlas-<name>_dseg.tsv`: one row per ROI, ordered by `index` (the label value in
  the image, exactly `1..N`), with columns `index`, `name`, `hemisphere` (`L`, `R`
  or `n/a`) and `network` (or `n/a`). Row `i` is element `i` of every parcellated
  array.
- `atlas-<name>_dseg.json`: name, description, number of ROIs, space, resolution,
  image, ROI order, column descriptions, source (with versions), reference and
  license.
- `atlas-<name>_dseg.nii.gz`: byte-identical copy of the image used by
  `get_parcellation_nifti`.

```python
from neuroblocks.atlases import ATLAS_NAMES, get_atlas_files

get_atlas_files("Schaefer400")  # {"tsv": Path, "json": Path, "image": Path}
```

`get_atlas_files` raises a `ValueError` (listing `ATLAS_NAMES`) for an unknown
atlas and a `FileNotFoundError` if a file is missing.

### `scripts/make_dseg_files.py`
Writes the files of `dseg/`. Never edit them by hand: re-run the script from the
repository root, in the environment (and nilearn cache) used by the pipelines:

```
python -m neuroblocks.atlases.scripts.make_dseg_files            # all atlases
python -m neuroblocks.atlases.scripts.make_dseg_files Glasser    # one atlas
```

Label sources:

- `Schaefer<N>`: `nilearn.datasets.fetch_atlas_schaefer_2018(n_rois=N,
  resolution_mm=2)` (7 networks). The JSON records the nilearn version and the
  Schaefer label version.
- `Glasser`: `Glasser/glasser_MNI152NLin6Asym_labels_p20.nii.gz`, names from
  `Glasser/lh.HCP-MMP1.annot` (labels 1-180) and `Glasser/rh.HCP-MMP1.annot`
  (labels 181-360).
- `DBS80`: `DBS80/dbs80symm_2mm.nii.gz`, names from `DBS80/dbs80symm_labels.txt`.

Before writing, the script checks that `index` is `1..N` and equal to the labels
of the image, and that names are unique. Re-running it gives the same files.

### Other folders
- `Glasser/`, `DBS80/`, `DesikanKilliany/`: images and labels of the parcellations.
- `Diedrichsen_2009_atlas/`: cerebellar lobules atlas.
- `cerebellar_masks/`, `Hammersmith_atlas_SPM5.nii.gz`: reference regions for PET
  SUVR.
- `CL_voi_ctx_2mm.nii`: cortical VOI for Centiloid.
- `tau_vois/`: CenTauR VOIs.

Technical details
---------------------------
- `get_atlas_files` only uses the Python standard library. The script needs
  `nibabel`, `nilearn`, `numpy`, `pandas` and `neuromaps` (through
  `parcellation_tools`).
- The `dseg/` files are package data (setuptools_scm and `include_package_data`):
  they are installed only once committed. `.gitattributes` keeps the TSV and JSON
  files with LF line endings on every platform.
- The Glasser and DBS80 JSON files state that their original download source (and,
  for DBS80, reference and license) were not recorded.
- Tests: `tests/test_atlases.py`.
