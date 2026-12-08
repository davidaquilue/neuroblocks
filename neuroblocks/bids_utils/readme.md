# BIDS utilities

`bids_utils` Contents Description
------------

Contents
------------
### `participants_utils.py`
Load, subset and complete (with session metadata) the `participants.tsv` table of a
BIDS dataset.

### `naming.py`
Build and parse file names following section 2 of the
[neuroimaging data conventions](../../docs/neuroimaging_data_conventions.md):
`_`-separated `key-value` entities in a fixed order, followed by the extension.

- `ENTITY_ORDER = ["sub", "ses", "task", "trc", "atlas", "tpl", "desc", "meas"]`
- `build_name(entities, extension=".npy")`: orders and validates the entities
  (unknown keys and non-alphanumeric values raise `ValueError`). `sub`/`ses`
  values may be given with or without prefix.
- `parse_name(filename)`: inverse of `build_name`. Returns `(entities, extension)`
  with unprefixed values. It raises `ValueError` on unknown or repeated keys, a
  wrong order or invalid values.

```python
from neuroblocks.bids_utils.naming import build_name, parse_name

name = build_name({"sub": "sub-ADNI006S0731", "ses": "M132", "task": "rest",
                   "atlas": "Schaefer400", "desc": "denoisedbp",
                   "meas": "timeseries"})
# 'sub-ADNI006S0731_ses-M132_task-rest_atlas-Schaefer400_desc-denoisedbp_meas-timeseries.npy'
entities, extension = parse_name(name)
```

Technical details
---------------------------
Tests: `tests/test_naming.py`.
