# Neuroimaging Data Conventions

Version 0.4 (2026-12-11)

Shared conventions for describing neuroimaging outputs. They apply to:

- the preprocessing pipelines (fMRI, PET, VBM), which write derivative folders;
- the dataset releases, which are built from those derivatives;
- the `neuroblocks` code that writes or reads these outputs
  (`neuroblocks.derivatives`, `neuroblocks.bids_utils.naming`, the atlas label
  files in `neuroblocks.atlases` and the parcellated data loaders in
  `neuroblocks.data_loading`).

The rest of `neuroblocks` (EEG, statistics, plotting...) is out of scope.

The conventions are inspired by
[BIDS derivatives](https://bids-specification.readthedocs.io/en/stable/derivatives/introduction.html)
and kept deliberately small. The interaction between these three key players is 
described in the following diagram:

```mermaid
---
config:
  flowchart:
    wrappingWidth: 320
---
flowchart LR
    subgraph NB["`**neuroblocks**
    shared library used by every pipeline and by dataset-releases`"]
        direction TB
        conv["`**docs/neuroimaging_data_conventions.md**
        naming + derivative contract`"]
        helpers["`**derivatives**
        provenance + status helpers`"]
        atl["`**atlases**
        images + label files`"]
        parc["`**parcellation**`"]
        load["`**loaders, stats, plotting**`"]
        conv ~~~ helpers ~~~ atl ~~~ parc ~~~ load
    end

    subgraph MAIN[" "]
        direction TB
        raw[("`**BIDS raw dataset**
        sub-X/ses-Y/anat, func, pet`")]

        subgraph PIPES["Preprocessing pipelines"]
            direction LR
            fmri["`**fmri-pipeline**
            CONN + Python QC`"]
            pet["`**pet-pipeline**
            SPM + PETPVC + Python`"]
            vbm["`**vbm-pipeline**
            SPM + Python`"]
            fmri ~~~ pet ~~~ vbm
        end

        deriv[("`**derivatives/name/**
        outputs + dataset_description.json
        + parameters.json + status.tsv`")]

        subgraph REL["dataset-releases"]
            direction LR
            cfg["`**datasets/name/config**
            inclusion rules, atlases`"]
            build["`**build_release.py**
            status, inclusion, copy,
            tables, docs, validation`"]
            cfg --> build
        end

        release[("`**Release dataset vX.Y**
        participants.tsv, sessions.tsv,
        atlases/, sub-X/ses-Y/`")]

        raw --> PIPES --> deriv --> REL --> release
    end

    NB ~~~ MAIN
    style MAIN fill:none,stroke:none
```

Scope of version 0.4:

- **DONE IN VERSION 0.2** for the fMRI and PET pipelines: the derivative folder 
  contract
  (section 3): `dataset_description.json`, `parameters.json` and `status.tsv`.
- **DONE IN VERSION 0.3**: the atlas label files (4.1) of every atlas used by the
  pipelines, shipped with `neuroblocks` (7.4).
- **DONE IN THIS VERSION**: the sidecars of dataset releases (4, 6.1), as written
  by the release builder of `dataset-releases`.
- **Required for new code** and for the dataset releases: names and variants
  (section 2), arrays and tables (sections 4-5), variants in releases (6.1).
- **Existing derivatives are renamed in place** to the names of section 2, by a
  migration script in each pipeline repository. Pipelines
  write the new names from then on, and the `neuroblocks` loaders read them by
  default (7.3).

Words in capitals (MUST, SHOULD, MAY) follow their usual meaning in standards.

---

## 1. Roles of the repositories

| Repository | Role | Does not |
|---|---|---|
| `neuroblocks` | Shared library: these conventions, provenance and status helpers, atlases and label files, parcellation, loaders, stats, plotting | contain dataset-specific code or configuration |
| Preprocessing pipelines (`fmri-pipeline`, `pet-pipeline`, `vbm-pipeline`) | Turn a BIDS dataset into one or more derivative folders that follow section 3. Decide what "ok" means for each of their sessions | decide which participants enter a release; contain dataset paths in committed code |
| `dataset-releases` | Build versioned, ready-to-use datasets from the derivatives, with one configuration per dataset (inclusion rules, atlases, variants) | process images |

---

## 2. Names

### 2.1 Identifiers

- `participant_id`: `sub-<label>`; `session_id`: `ses-<label>` (as in BIDS).
- Labels and entity values are alphanumeric only (`[a-zA-Z0-9]+`): no `_`, no
  `-`, no spaces, no parentheses. CamelCase is fine, e.g. `tpl-CNAbpos` instead of
  `template_CN (Ab+)`.
- No spaces in any file or folder name that the code creates.

### 2.2 Entities (key-value pairs)

File names are `_`-separated `key-value` pairs, in this order, followed by the
extension. Only the entities that apply are used.

| Order | Entity | Meaning | Example |
|---|---|---|---|
| 1 | `sub` | participant | `sub-ADNI006S0731` |
| 2 | `ses` | session (`ses-longitudinal` for between-session measures) | `ses-M132` |
| 3 | `task` | fMRI task | `task-rest` |
| 4 | `trc` | PET tracer | `trc-18FAV45` |
| 5 | `atlas` | parcellation | `atlas-Schaefer400` |
| 6 | `tpl` | template used (e.g. SHOOT group template) | `tpl-CNAbpos` |
| 7 | `desc` | processing variant | `desc-pvc`, `desc-denoisedbp` |
| 8 | `meas` | measure stored in the file (always last) | `meas-timeseries`, `meas-SUVR`, `meas-CL`, `meas-GMV`, `meas-GMVAPC` |

Examples:

```
sub-ADNI006S0731_ses-M132_task-rest_atlas-Schaefer400_desc-denoisedbp_meas-timeseries.npy
sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy
sub-ADNI006S0731_ses-M132_atlas-Schaefer400_tpl-CNAbpos_meas-GMV.npy
sub-ADNI006S0731_ses-longitudinal_atlas-Schaefer400_tpl-all_meas-GMVAPC.npy
```

New `meas` and `desc` values MUST be documented in the sidecar JSON of section 4. 
**`desc` values are chosen by each pipeline**, as long as they are alphanumeric, 
declared in the pipeline's parameters.json, and documented in the derivative's sidecar 
JSON. 
Different processing variants of the same data must use different desc values.

### 2.3 Variants

Variants are versions of the same output that differ only in their existing
entities: `desc` for processing choices (e.g. PVC), `meas` for the measure (SUVR,
CL), `tpl` for the template. They can sit side by side in the same folder:

```
sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy
sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-nopvc_meas-SUVR.npy
sub-ADNI006S0731_ses-M132_atlas-Schaefer400_tpl-all_meas-GMV.npy
sub-ADNI006S0731_ses-M132_atlas-Schaefer400_tpl-CNAbneg_meas-GMV.npy
```

1. When a folder holds several variants, the distinguishing entity MUST be
   written in every file name, including the default one (`desc-nopvc`, never a
   missing `desc`).
2. `desc` holds one value; several processing choices are combined in CamelCase
   (e.g. `desc-pvcWholeCereb`).
3. `status.tsv` has one row per unit, not per variant (3.3), and loaders must be
   told which variant to read (7.3).

---

## 3. Derivative folder contract

Every pipeline writes its outputs to `<bids_path>/derivatives/<derivative_name>/`
with BIDS-like `sub-*/ses-*/<datatype>/` subfolders, and MUST write at its top level:

```
derivatives/<derivative_name>/
├── dataset_description.json   # what produced this folder (3.1)
├── parameters.json            # exact copy of the parameters used (3.2)
├── status.tsv                 # one row per expected unit, with its status (3.3)
├── status.json                # optional: description of extra status columns
├── logs/                      # optional: free-form logs, never parsed
└── sub-*/ses-*/...            # outputs
```

### 3.1 `dataset_description.json`

Written with `neuroblocks.derivatives.write_dataset_description(...)` at the end of
every run.

```json
{
  "Name": "fmri_prepro_denoised_bp_008_08",
  "BIDSVersion": "1.10.0",
  "DatasetType": "derivative",
  "GeneratedBy": [
    {
      "Name": "fmri-pipeline",
      "Version": "v1.0.0-3-g7a3aa9d-dirty",
      "CodeURL": "https://github.com/<user>/fmri-pipeline",
      "Commit": "7a3aa9d...",
      "Description": "CONN 22.v2407 preprocessing, denoising, QC (step 5)"
    }
  ],
  "SourceDatasets": [{"URL": "file:///<bids_path>"}],
  "GeneratedOn": "2026-12-07T16:30:00",
  "Software": {"MATLAB": "R2024b", "CONN": "22.v2407", "SPM": "25.01.02", "Python": "3.11"}
}
```

- `Version` is `git describe --tags --always --dirty`. A `-dirty` suffix means
  the code had uncommitted changes: data used in a release SHOULD come from a
  clean, tagged version.
- `Commit`, `GeneratedOn` and `Software` are additions to BIDS (allowed).

### 3.2 `parameters.json`

An exact copy of the parameters file used for the run. Its common keys are:

| Key | Meaning |
|---|---|
| `bids_path` | root of the BIDS dataset |
| `participants_tsv_name` | participants file to process |
| `which_sessions` | `all` or `first` |
| `derivatives_name` | output folder name (pipelines with several outputs MAY use several keys) |

Pipeline-specific settings go in their own sections. Committed parameter files
SHOULD NOT contain personal or dataset-specific paths (use
`parameters.example.json`; tracked as an open issue for existing pipelines).

### 3.3 `status.tsv`

One row per **expected unit** of the pipeline: every participant x session (x
tracer, x task...) found in the input BIDS dataset for that modality, including
the ones whose input is missing. It is the authoritative answer to "what
happened to this session"; logs are not.

| Column | Required | Values |
|---|---|---|
| `participant_id` | yes | `sub-<label>` |
| `session_id` | yes | `ses-<label>` |
| `<entity>` | if the unit has one, e.g. `trc`, `task` | entity value without prefix, e.g. `18FAV45` |
| `status` | yes | `ok`, `failed`, `excluded`, `missing` |
| `reason` | yes (empty only if `ok`) | short free text, e.g. `QC: extreme MeanMotion; extreme PVS` |
| extra columns | optional | pipeline-specific, described in `status.json` (e.g. `MeanMotion`, `PVS`, `pvc_done`) |

The unit key is `participant_id`, `session_id` and the entity columns present. It
identifies one row, and its entity values are never empty: a unit whose input is
missing still has its expected entity value (e.g. `trc` of the missing tracer).

Status describes **processing units, not variants** (2.3). Entity columns are
only those that define a unit (e.g. `trc`, `task`). Entities that only distinguish
the outputs of a unit (`atlas`, `desc`, `meas`) are never status columns. When a
variant can fail independently of the others (e.g. PVC), its availability is an
extra boolean column (e.g. `pvc_done`) described in `status.json`. `status` then
refers to the outputs that the pipeline declares as required.

Meaning of `status`:

- `ok`: all expected outputs exist and passed the pipeline's own QC.
- `failed`: processing error; outputs absent or incomplete.
- `excluded`: processed, but excluded by QC (automatic or manual).
- `missing`: required input not available (e.g. no PET for that tracer/session).

Written with `neuroblocks.derivatives.write_status(...)`, which validates the
columns and values. Each pipeline decides the status of its units (for example,
fMRI uses the step 5 QC exclusions; PET checks that the SUVR/CL and PVC outputs
exist). The same status step is run on existing derivatives to create their
`status.tsv` retroactively.

---

## 4. Arrays and sidecars

- Parcellated data are `.npy` arrays: regional values `(n_rois,)` or time series
  `(n_timepoints, n_rois)`, `float32` or `float64`.
- Column/element order MUST match the rows of the atlas label file (4.1).
- Missing values are `NaN` and MUST be explained (status reason or sidecar). They
  are never filled (with zeros, or with values of another variant): a file with
  NaN ROIs keeps its shape, and the sidecar of its file type states why NaNs can
  appear (e.g. "ROIs with too little grey matter after PVC are NaN").
- One sidecar JSON per file type describes all matching files (BIDS
  inheritance): same entities without `sub`/`ses`, at the derivative root, e.g.
  `atlas-Schaefer400_desc-pvc_meas-CL.json` (for releases, see below):

```json
{
  "Description": "Regional amyloid PET in Centiloid units, after partial volume correction",
  "Units": "Centiloid",
  "Shape": "(n_rois,)",
  "ReferenceRegion": "whole cerebellum",
  "PartialVolumeCorrection": "Muller-Gartner (PETPVC)",
  "Atlas": "atlases/atlas-Schaefer400_dseg.tsv"
}
```

- Each variant (2.3) has its own sidecar, e.g. `atlas-Schaefer400_desc-pvc_meas-CL.json`
  and `atlas-Schaefer400_desc-nopvc_meas-CL.json`.
- Sidecars of derived measures MUST state how they were derived when this depends
  on another entity. For example, the SUVR-to-Centiloid conversion is
  tracer-specific: the `meas-CL` sidecar states the equation used for each `trc`.

In **dataset releases**, sidecars are not at the release root but in
`sidecars/<derivative>/`, the folder of the derivative they come from, so that the root
only holds the dataset files (description, README, tables). A release sidecar is named by
the entities of its file type without `sub`, `ses` and `atlas`, e.g.
`sidecars/abeta_wc_pvc/trc-18FAV45_desc-pvc_meas-CL.json`, and describes that file type for
every atlas: its `Atlas` field is `atlases/atlas-<atlas>_dseg.tsv`, where `<atlas>` is the
atlas entity of the file, and `Atlases` lists the atlases it applies to. When the sidecars
of a file type differ between atlases, one sidecar per atlas is kept (with `atlas` in its
name). Tracer-specific fields are kept for the tracer of the file type only.

Because the sidecars are no longer found by the BIDS inheritance principle, the release
availability table gives the sidecar of every file (`sidecar` column, path relative to the
release root).

### 4.1 Atlas label files

`neuroblocks` is the single source of atlases. For every atlas in
`neuroblocks.atlases.ATLAS_NAMES` (`Schaefer100`, `Schaefer200`, `Schaefer400`,
`Schaefer600`, `Schaefer1000`, `Glasser`, `DBS80`) it ships three files in
`neuroblocks/atlases/dseg/`, which releases copy to their `atlases/` folder:

```
atlas-<name>_dseg.tsv      # one row per ROI, in array order
atlas-<name>_dseg.json     # description, space, source, reference, license
atlas-<name>_dseg.nii.gz   # the atlas image used by the pipelines
```

`atlas-<name>_dseg.tsv` is a table (section 5: UTF-8, tab-separated, `n/a` for
missing values) with one row per ROI, ordered by `index`:

| Column | Meaning |
|---|---|
| `index` | label value in the atlas image |
| `name` | ROI name, unique |
| `hemisphere` | `L`, `R` or `n/a` |
| `network` | e.g. Yeo network, or `n/a` |

`index` is exactly `1..N` and equal to the non-zero labels of the image. Element
`i` of every parcellated array (section 4) is the ROI with index `i + 1`, i.e. row
`i` of the TSV.

`atlas-<name>_dseg.json`:

```json
{
  "Name": "Schaefer2018 400 parcels, 7 networks",
  "Description": "Schaefer 2018 local-global cortical parcellation, ...",
  "NumberOfROIs": 400,
  "Space": "MNI152NLin6Asym",
  "Resolution": "2 mm isotropic",
  "Image": "atlas-Schaefer400_dseg.nii.gz",
  "ROIOrder": "row i of the TSV is element i of the parcellated arrays (label i + 1 in the image)",
  "Columns": {"index": "...", "name": "...", "hemisphere": "...", "network": "..."},
  "Source": "nilearn 0.12.0, nilearn.datasets.fetch_atlas_schaefer_2018(n_rois=400, resolution_mm=2); Schaefer label version v0.14.3-Update_Yeo2011_Schaefer2018_labelname (CBIG repository): https://...",
  "Reference": "Schaefer A, Kong R, ... (2018). ... Cerebral Cortex, 28(9), 3095-3114. doi:10.1093/cercor/bhx179",
  "License": "MIT (CBIG repository, https://github.com/ThomasYeoLab/CBIG)"
}
```

The image is a byte-identical copy of the one used by the parcellation code
(`neuroblocks.data_preparation.parcellation_tools.get_parcellation_nifti`). The
labels come from:

| Atlas | Image | `name` | `hemisphere` | `network` |
|---|---|---|---|---|
| `Schaefer<N>` | `nilearn.datasets.fetch_atlas_schaefer_2018(n_rois=N, resolution_mm=2)`: 7 networks, FSL MNI152 (`MNI152NLin6Asym`), 2 mm | nilearn label without `7Networks_`, e.g. `LH_Vis_1` | `LH`/`RH` | field after the hemisphere, e.g. `Vis` |
| `Glasser` | `atlases/Glasser/glasser_MNI152NLin6Asym_labels_p20.nii.gz`, 1 mm | `lh.HCP-MMP1.annot` (labels 1-180, annot order) and `rh.HCP-MMP1.annot` (label 180 + k = rh index k), without `_ROI`, e.g. `L_V1` | `L_`/`R_` prefix | `n/a` |
| `DBS80` | `atlases/DBS80/dbs80symm_2mm.nii.gz`, 2 mm | `atlases/DBS80/dbs80symm_labels.txt`, e.g. `left caudal anterior cingulate` | `left`/`right` prefix | `n/a` |

The files are written by a script (7.4) and never edited by hand. Changing the
image, names or order of an atlas changes the meaning of the parcellated arrays,
an incompatible change of the outputs (MAJOR, section 6).

---

## 5. Tables

- TSV only, UTF-8, `n/a` for missing values.
- First columns `participant_id` and, for per-session tables, `session_id`.
- Long format: one row per participant (participant tables) or per participant x
  session (session tables). No `_ses0`/`_ses1` column suffixes.
- Each table has a `.json` data dictionary describing every column:
  `{"<column>": {"Description": "...", "Units": "...", "Levels": {...}}}`.

---

## 6. Versioning and releases

- Every repository uses semantic version tags `vMAJOR.MINOR.PATCH`:
  - MAJOR: outputs change incompatibly (names, units, contents);
  - MINOR: new outputs or options, existing outputs unchanged;
  - PATCH: fixes without changes to outputs.
- Derivatives record the version that produced them (3.1).
- Dataset releases are folders `<dataset>_v<MAJOR>.<MINOR>/`, are built only by
  `dataset-releases` (never edited by hand), and include `dataset_description.json`
  (with the versions of every pipeline used), `README.md` and `CHANGES.md`.

### 6.1 Variants in releases

Releases carry as many processed variants as possible, so users can compare
processing choices (PVC or not, template, tracer, measure) without a new release.

- The release configuration lists the variants to include for each modality
  (atlases, `trc`, `tpl`, `desc`, `meas`) and names one **primary variant**,
  which decides inclusion. A session enters the release if it has the primary
  variant; the other configured variants are copied whenever they exist.
- The release contains a per-session availability table, built by scanning the
  derivatives (file names parsed with `parse_name`), that records which variants
  exist for each session, the number of NaN ROIs in each file and the sidecar that
  describes it (4). NaN counts are
  per file, not per session, because they depend on the atlas.
- The release configuration sets a NaN policy per variant: `keep` (the file is
  copied with its NaNs and listed in the availability table) or `drop_file` (the
  file is left out). Inclusion only depends on the primary variant, so a session
  whose PVC file has NaNs stays in the release through its complete no-PVC
  variant.
- The release README documents which participants have each variant, including
  why some are missing by design. For example, if a group template is only
  applied to the members of its group, the template membership table is
  provided.
- The final validation of a build checks that every included session has every
  variant that the availability table claims, and that no file contains NaNs
  that the availability table does not list.

---

## 7. Reference implementation (neuroblocks)

Requirements: Python standard library, `numpy` and `pandas`. Every validation error
is a `ValueError` with a message that lists the offending values or rows.

### 7.1 Names: `neuroblocks.bids_utils.naming`

```python
ENTITY_ORDER = ["sub", "ses", "task", "trc", "atlas", "tpl", "desc", "meas"]

build_name(entities: dict, extension: str = ".npy") -> str
parse_name(filename) -> tuple[dict, str]
```

- `build_name` orders the entities as in section 2.2. It rejects unknown entities
  and values that are not alphanumeric. `sub` and `ses` values may be given with or
  without their prefix (`"sub-ADNI006S0731"` or `"ADNI006S0731"`).
- `parse_name` is the inverse of `build_name`. It parses the last component of a
  path, returns the values without prefix and returns the extension from the first
  `.` (e.g. `.nii.gz`). It rejects unknown or repeated entities, a wrong order,
  invalid values and parts that are not `key-value` (e.g. the old positional
  suffixes `_bold_Schaefer400`). `parse_name(build_name(e)) == (e, ".npy")` for
  any valid `e` with unprefixed values.

```python
from neuroblocks.bids_utils.naming import build_name, parse_name

build_name({"sub": "ADNI006S0731", "ses": "M132", "trc": "18FAV45",
            "atlas": "Schaefer400", "desc": "pvc", "meas": "CL"})
# 'sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy'
```

### 7.2 Derivative folders: `neuroblocks.derivatives`

```python
write_dataset_description(derivative_dir, pipeline_name, code_dir, parameters,
                          description="", software=None, source_datasets=None,
                          name=None) -> dict

STATUS_VALUES = ("ok", "failed", "excluded", "missing")
write_status(derivative_dir, status_df, column_descriptions=None) -> pd.DataFrame
read_status(derivative_dir) -> pd.DataFrame
validate_status(status_df) -> pd.DataFrame
```

`write_dataset_description` writes `dataset_description.json` (3.1) and
`parameters.json` (3.2), and returns the content of `dataset_description.json`:

- `Version`, `Commit` and `CodeURL` come from the git repository that contains
  `code_dir` (`git describe --tags --always --dirty`, `git rev-parse HEAD`, and
  `git remote get-url origin` converted to https, without credentials or `.git`).
  If git or the repository is not available, the values are `"unknown"` and a
  warning is issued. This never fails.
- `Name` defaults to the folder name.
- `SourceDatasets` defaults to `parameters["bids_path"]` as a `file://` URL. Paths
  are converted the same way, and dicts are kept as they are.
- `Software` always includes the running `Python` version unless given.
- `parameters.json` is the dict as given, indented; `Path` values are written as
  strings.

`write_status` validates the table and writes `status.tsv` (3.3), plus
`status.json` if `column_descriptions` is given. It checks:

- the required columns;
- `sub-`/`ses-` prefixes and alphanumeric labels;
- non-empty, alphanumeric entity values (`task`, `trc`);
- `status` values;
- a non-empty `reason` when `status` is not `ok`;
- no tabs or line breaks in text values;
- one row per unit key (`participant_id`, `session_id` and the entity columns
  present).

Rows are sorted by the unit key. Columns are ordered as `participant_id`,
`session_id`, entity columns, `status`, `reason`, then the extra columns. Missing
values are written as `n/a`. Extra columns not described in `column_descriptions`
trigger a warning. `read_status` reads the table back and validates it again.

Typical end of a pipeline run:

```python
from pathlib import Path
from neuroblocks.derivatives import write_dataset_description, write_status

write_dataset_description(
    derivative_dir,                # Path to derivatives/<derivative_name>
    pipeline_name="fmri-pipeline",
    code_dir=Path(__file__).parent,  # git repository of the pipeline (version, commit)
    parameters=parameters,         # dict; also copied to parameters.json
    description="CONN 22.v2407 preprocessing and denoising",
    software={"MATLAB": "R2024b", "CONN": "22.v2407", "SPM": "25.01.02"},
)
write_status(                      # validates and writes status.tsv (+ status.json)
    derivative_dir,
    status_df,
    column_descriptions={"MeanMotion": {"Description": "Mean framewise displacement",
                                        "Units": "mm"}},
)
```

### 7.3 Loaders: `neuroblocks.data_loading`

```python
conventions_pattern(entities, capture=(), extension=".npy") -> str

PETParcellatedLoader(dir_to_load, parcellation_str, in_centiloid=False,
                     subset_participants=None, naming="conventions", desc=None)
BOLDParcellatedLoader(dir_to_load, parcellation_str, subset_participants=None,
                      naming="conventions", desc=None)
GMVParcellatedLoader(template_names, templates_root_dir, parcellation_str,
                     subset_participants=None, load_atrophy_rates=False,
                     naming="conventions")
```

Since `neuroblocks` 1.0.0 the parcellated data loaders read the names of section 2
by default (`naming="conventions"`):

| Loader | Matched names |
|---|---|
| PET | `sub-X_ses-Y_trc-Z_atlas-<parcellation_str>[_desc-<desc>]_meas-<CL\|SUVR>.npy` |
| BOLD | `sub-X_ses-Y_task-rest_atlas-<parcellation_str>[_desc-<desc>]_meas-timeseries.npy` |
| GMV | `sub-X_ses-Y_atlas-<parcellation_str>_tpl-<one of template_names>_meas-<GMV\|GMVAPC>.npy` |

- Files are selected with the regex built by `conventions_pattern`, which matches
  the given entities **exactly**. A variant entity must therefore be given
  whenever the files have it (e.g. `desc="pvc"`), and a selection never matches
  two variants of the same unit (2.3).
- For GMV, the whole `templates_root_dir` is scanned, as the template is read
  from `tpl`. Each participant/session should belong to only one of the requested
  `template_names`; otherwise only one of its files is kept.
- A warning is issued when a scan matches no files (e.g. a missing `desc`, or
  derivatives read with the wrong naming).
- Derivatives that have not been renamed are read with `naming="legacy"` (the old
  positional names). The loaded data has the same structure in both modes.

### 7.4 Atlases: `neuroblocks.atlases`

```python
ATLAS_NAMES = ["Schaefer100", "Schaefer200", "Schaefer400", "Schaefer600",
               "Schaefer1000", "Glasser", "DBS80"]

get_atlas_files(name) -> dict[str, Path]
```

- `get_atlas_files` returns the paths of the label files of an atlas (4.1) for the
  keys `"tsv"`, `"json"` and `"image"`. It raises a `ValueError` listing
  `ATLAS_NAMES` for an unknown name, and a `FileNotFoundError` if a file is
  missing. The files are installed with the package.
- The files are written by `neuroblocks/atlases/scripts/make_dseg_files.py`. It
  needs `nibabel`, `nilearn` and `neuromaps`, and is run from the repository root,
  in the environment (and nilearn cache) used by the pipelines:
  `python -m neuroblocks.atlases.scripts.make_dseg_files [ATLAS ...]`. Before
  writing, it checks that `index` is `1..N` and equal to the labels of the image.
  Re-running it gives the same files.

```python
import pandas as pd
from neuroblocks.atlases import get_atlas_files

files = get_atlas_files("Schaefer400")
labels = pd.read_csv(files["tsv"], sep="\t")  # row i <-> element i of the arrays
```

---

## Changes

- 0.4 (2026-12-11): release sidecars are in `sidecars/<derivative>/`, merged across
  atlases, and listed in the availability table (4, 6.1).
- 0.3 (2026-12-09): atlas label files (4.1) for every atlas in `ATLAS_NAMES`,
  shipped in `neuroblocks/atlases/dseg/`: TSV columns and format, `index` exactly
  `1..N` (it fixes the array order), JSON fields, byte-identical image, and the
  source of the labels of each atlas. `neuroblocks.atlases.get_atlas_files` and
  the generator script (7.4).

- 0.2 (2026-12-08): existing derivatives are renamed in place by a migration
  script in each pipeline repository (no renaming helper in `neuroblocks`), and
  the loaders read the new names by default since `neuroblocks` 1.0.0 (scope,
  7.3).
- 0.1 (2026-12-07): first draft. Section 7 describes the implemented API; the
  status unit key is made explicit (3.3). Variants: naming (2.3), status (3.3),
  sidecars (4), releases (6.1) and loaders (7.3). Missing values: never filled,
  explained in sidecars (4), counted and handled per variant in releases (6.1).
