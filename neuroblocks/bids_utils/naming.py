"""
Functions to build and parse file names following the neuroimaging data conventions
(docs/neuroimaging_data_conventions.md, section 2).

A name is a series of ``_``-separated ``key-value`` entities, in the fixed order of
ENTITY_ORDER, followed by an extension, e.g.
``sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy``.
"""

import re
from pathlib import Path

ENTITY_ORDER = ["sub", "ses", "task", "trc", "atlas", "tpl", "desc", "meas"]

# Entity values (and sub/ses labels) are alphanumeric only
_VALUE_RE = re.compile(r"^[a-zA-Z0-9]+$")
# Extension: empty or one or more ".alphanumeric" parts, e.g. ".npy", ".nii.gz"
_EXTENSION_RE = re.compile(r"^(\.[a-zA-Z0-9]+)*$")
# Entities whose values may be given with their prefix ("sub-X" or "X")
_PREFIXED_ENTITIES = ("sub", "ses")


def _check_value(key, value):
    """Returns the value without its prefix, raising ValueError if invalid."""
    if not isinstance(value, str):
        raise ValueError(
            f"Value of entity '{key}' must be a string, got {type(value).__name__}: "
            f"{value!r}"
        )
    if key in _PREFIXED_ENTITIES and value.startswith(f"{key}-"):
        value = value[len(key) + 1 :]
    if not _VALUE_RE.match(value):
        raise ValueError(
            f"Invalid value for entity '{key}': {value!r}. Values must be "
            f"alphanumeric only (no '_', '-', spaces or parentheses)."
        )
    return value


def _check_extension(extension):
    if not isinstance(extension, str) or not _EXTENSION_RE.match(extension):
        raise ValueError(
            f"Invalid extension {extension!r}. Must be empty or start with '.' and "
            f"contain alphanumeric parts only, e.g. '.npy' or '.nii.gz'."
        )


def build_name(entities: dict, extension: str = ".npy") -> str:
    """
    Builds a file name from a dictionary of entities, in the order of ENTITY_ORDER.

    Example:
        build_name({"atlas": "Schaefer400", "sub": "sub-ADNI006S0731",
                    "ses": "M132", "meas": "timeseries"})
        -> "sub-ADNI006S0731_ses-M132_atlas-Schaefer400_meas-timeseries.npy"

    :param entities: dict {entity: value}. Keys must be in ENTITY_ORDER; values must
        be alphanumeric strings. The values of "sub" and "ses" may be given with or
        without their prefix ("sub-ADNI006S0731" or "ADNI006S0731").
    :param extension: file extension including the leading dot (".npy", ".nii.gz",
        ".json"...), or "" for no extension.
    :return: str with the file name.
    :raises ValueError: if entities is empty, a key is unknown, a value or the
        extension is invalid.
    """
    if not entities:
        raise ValueError("At least one entity is required to build a name.")
    unknown = [key for key in entities if key not in ENTITY_ORDER]
    if unknown:
        raise ValueError(
            f"Unknown entities {unknown}. Allowed entities, in order: {ENTITY_ORDER}"
        )
    _check_extension(extension)

    parts = [
        f"{key}-{_check_value(key, entities[key])}"
        for key in ENTITY_ORDER
        if key in entities
    ]
    return "_".join(parts) + extension


def parse_name(filename) -> tuple[dict, str]:
    """
    Parses a file name into its entities and extension (inverse of build_name).

    Example:
        parse_name("sub-ADNI006S0731_ses-M132_atlas-Schaefer400_meas-CL.npy")
        -> ({"sub": "ADNI006S0731", "ses": "M132", "atlas": "Schaefer400",
             "meas": "CL"}, ".npy")

    :param filename: str or path-like; only the last path component is parsed.
    :return: tuple (entities, extension). Entity values are returned without prefix,
        so parse_name(build_name(e)) == e when the sub/ses values of e are given
        without prefix. The extension starts at the first "." (e.g. ".nii.gz") and
        is "" if there is none.
    :raises ValueError: if a part is not a key-value pair, a key is unknown or
        repeated, the entities are not in ENTITY_ORDER, or a value is invalid.
    """
    name = Path(filename).name
    stem, dot, extension = name.partition(".")
    extension = dot + extension
    _check_extension(extension)
    if not stem:
        raise ValueError(f"No entities found in file name {name!r}.")

    entities = {}
    last_position = -1
    for part in stem.split("_"):
        key, sep, value = part.partition("-")
        if not sep:
            raise ValueError(
                f"Invalid part {part!r} in {name!r}: expected 'key-value'."
            )
        if key not in ENTITY_ORDER:
            raise ValueError(
                f"Unknown entity {key!r} in {name!r}. Allowed entities, in order: "
                f"{ENTITY_ORDER}"
            )
        if key in entities:
            raise ValueError(f"Entity {key!r} is repeated in {name!r}.")
        position = ENTITY_ORDER.index(key)
        if position < last_position:
            raise ValueError(
                f"Entities in {name!r} are not in the expected order {ENTITY_ORDER}."
            )
        last_position = position
        if not _VALUE_RE.match(value):
            raise ValueError(
                f"Invalid value for entity '{key}' in {name!r}: {value!r}. Values "
                f"must be alphanumeric only (no '_', '-', spaces or parentheses)."
            )
        entities[key] = value
    return entities, extension
