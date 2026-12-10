"""
Atlas images and label files (docs/neuroimaging_data_conventions.md, section 4.1).

The label files of every atlas in ``ATLAS_NAMES`` live in ``atlases/dseg/``:

- ``atlas-<name>_dseg.tsv``: one row per ROI in array order (``index``, ``name``,
  ``hemisphere``, ``network``);
- ``atlas-<name>_dseg.json``: source, reference, space and image of the atlas;
- ``atlas-<name>_dseg.nii.gz``: the atlas image used by the pipelines.

They are written by ``scripts/make_dseg_files.py``.
"""

from pathlib import Path

ATLAS_NAMES = [
    "Schaefer100",
    "Schaefer200",
    "Schaefer400",
    "Schaefer600",
    "Schaefer1000",
    "Glasser",
    "DBS80",
]

DSEG_DIR = Path(__file__).parent / "dseg"

__all__ = ["ATLAS_NAMES", "DSEG_DIR", "get_atlas_files"]


def get_atlas_files(name):
    """
    Return the paths of the label files of an atlas.

    :param name: atlas name, one of ``ATLAS_NAMES`` (e.g. ``"Schaefer400"``).
    :return: dict with ``Path`` values for the keys ``"tsv"``, ``"json"`` and
        ``"image"``.
    :raises ValueError: if ``name`` is not in ``ATLAS_NAMES``.
    :raises FileNotFoundError: if one of the files is missing.
    """
    if name not in ATLAS_NAMES:
        raise ValueError(f"Unknown atlas {name!r}. Available atlases: {ATLAS_NAMES}")

    stem = f"atlas-{name}_dseg"
    files = {
        "tsv": DSEG_DIR / f"{stem}.tsv",
        "json": DSEG_DIR / f"{stem}.json",
        "image": DSEG_DIR / f"{stem}.nii.gz",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing label files of atlas {name!r}: {missing}")
    return files
