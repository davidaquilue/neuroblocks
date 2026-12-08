# Data Loading

`data_loading` Contents Description
------------

Contents
------------
### `loader.py`
- `FlexibleBIDSLoader`: scans a BIDS(-like) folder with a regex (`pattern`, or one of
  `PRESETS`) and stores the paths of the matching files in a nested dict
  `data[sub][ses][modality]` (PET: `data[sub][ses]["pet"][tracer]`).
- `conventions_pattern(entities, capture=(), extension=".npy")`: builds the regex
  that matches file names following the
  [neuroimaging data conventions](../../docs/neuroimaging_data_conventions.md)
  with exactly the given entities. `sub` and `ses` are always captured; `capture`
  adds others (`trc` is captured as `tracer`).

### `parcellation_loaders.py`
`PETParcellatedLoader`, `BOLDParcellatedLoader` and `GMVParcellatedLoader` load
parcellated `.npy` data. Each takes a `naming` argument:

- `naming="conventions"` (default since neuroblocks 1.0.0): key-value names, matched
  with `conventions_pattern`:

| Loader | Matched names |
|---|---|
| `PETParcellatedLoader` | `sub-X_ses-Y_trc-Z_atlas-<parcellation_str>[_desc-<desc>]_meas-<CL\|SUVR>.npy` (`CL` if `in_centiloid`) |
| `BOLDParcellatedLoader` | `sub-X_ses-Y_task-rest_atlas-<parcellation_str>[_desc-<desc>]_meas-timeseries.npy` |
| `GMVParcellatedLoader` | `sub-X_ses-Y_atlas-<parcellation_str>_tpl-<one of template_names>_meas-<GMV\|GMVAPC>.npy` |

Entities are matched exactly: if the files have a `desc` entity, `desc` must be
given (e.g. `desc="pvc"`), otherwise nothing is loaded. For GMV, the whole
`templates_root_dir` is scanned, as the template is read from the `tpl` entity.

- `naming="legacy"`: old positional names, e.g.
  `sub-X_ses-Y_task-rest_bold_Schaefer400.npy`, for derivatives that have not been
  renamed.

If no file matches, a warning is issued (e.g. renamed derivatives read with
`naming="legacy"`, or a missing `desc`).

The loaded data has the same structure in both modes. Session keys are the labels
without prefix (`M00`; `longitudinal` instead of `avg` for GMVAPC).

```python
from neuroblocks.data_loading.parcellation_loaders import BOLDParcellatedLoader

loader = BOLDParcellatedLoader(derivative_dir, "Schaefer400",
                               naming="conventions", desc="denoisedbp")
bold = loader.get_parcellated_data_in_simple_dict()
```

### `eeg_loaders.py`
EEG data loaders (out of the scope of the neuroimaging data conventions).

Technical details
---------------------------
Tests: `tests/test_parcellation_loaders.py` (both naming modes).
