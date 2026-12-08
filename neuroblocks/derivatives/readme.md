# BIDS-management of ``derivatives`` - Assistance for Dataset Release

`derivatives` Contents Description
------------

Contents
------------
Whole Brain Modeling of Alzheimer's Disease is clearly unfeasible (or very 
aspirational) without multi-modal neuroimaging data that has been specifically 
processed and parcellated for the purpose of the modeling studies.

Currently, three neuroimaging processing pipelines (fMRI, PET, VBM) have been 
implemented to extract relevant parcellated neuronal and biological information from 
large online AD cohorts (started with ADNI, expanding into other cohorts).

Starting from a raw BIDS, these pipelines produce a series of outputs 
(``derivatives`` folder) that are later aggregated in a well-documented dataset 
release. Here, we aim to provide a series of functions and utilities that improve 
the documentation and alignment of these outputs in order to generate reliable 
and traceable data releases.

The following diagram portrays how the preprocessing pipelines, neuroblocks and the 
dataset releases fit together.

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
            status, inclusion, renaming,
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

The contract that these helpers implement is described in
[`docs/neuroimaging_data_conventions.md`](../../docs/neuroimaging_data_conventions.md)
(section 3, derivative folder contract; section 7, API).

### `provenance.py`
- `write_dataset_description(derivative_dir, pipeline_name, code_dir, parameters,
  description="", software=None, source_datasets=None, name=None)`: writes
  `dataset_description.json` (pipeline name, git version/commit/URL of `code_dir`,
  source dataset, date, software versions) and `parameters.json` (copy of the
  parameters dict). Git values are `"unknown"`, with a warning, when git or the
  repository is not available. It never fails because of git.

### `status.py`
- `STATUS_VALUES = ("ok", "failed", "excluded", "missing")`.
- `write_status(derivative_dir, status_df, column_descriptions=None)`: validates
  and writes `status.tsv` (one row per expected unit) and, optionally,
  `status.json` describing the extra columns.
- `read_status(derivative_dir)`: reads and validates `status.tsv`.
- `validate_status(status_df)`: validation only. It returns the normalized table
  (sorted, canonical column order) or raises `ValueError` listing the offending
  rows.

### `renaming.py`
- `apply_renaming(root_dir, mapping, dry_run=True, log_name="renaming_log.tsv")`:
  renames files from a list of `(old_path, new_path)` pairs relative to
  `root_dir`. By default it only does a dry run. Every rename is logged with the
  sha256 of the file. It is idempotent, and on any conflict it raises before
  renaming anything. Used by the migration scripts of each pipeline repository.
- `plan_renaming(root_dir, mapping)`: the plan only (what the dry run returns).

Technical details
---------------------------
- Only the Python standard library, `numpy` and `pandas` are used.
- Nothing in this subpackage is dataset-specific: dataset paths, names and rules
  live in the pipelines and in `dataset-releases`.
- Tests: `tests/test_provenance.py`, `tests/test_status.py`,
  `tests/test_renaming.py`.
