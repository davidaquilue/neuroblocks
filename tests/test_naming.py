import pytest

from neuroblocks.bids_utils.naming import ENTITY_ORDER, build_name, parse_name

EXAMPLES = [
    (
        {
            "sub": "ADNI006S0731",
            "ses": "M132",
            "task": "rest",
            "atlas": "Schaefer400",
            "desc": "denoisedbp",
            "meas": "timeseries",
        },
        ".npy",
        "sub-ADNI006S0731_ses-M132_task-rest_atlas-Schaefer400_desc-denoisedbp"
        "_meas-timeseries.npy",
    ),
    (
        {
            "sub": "ADNI006S0731",
            "ses": "M132",
            "trc": "18FAV45",
            "atlas": "Schaefer400",
            "desc": "pvc",
            "meas": "CL",
        },
        ".npy",
        "sub-ADNI006S0731_ses-M132_trc-18FAV45_atlas-Schaefer400_desc-pvc_meas-CL.npy",
    ),
    (
        {
            "sub": "ADNI006S0731",
            "ses": "longitudinal",
            "atlas": "Schaefer400",
            "tpl": "all",
            "meas": "GMVAPC",
        },
        ".npy",
        "sub-ADNI006S0731_ses-longitudinal_atlas-Schaefer400_tpl-all_meas-GMVAPC.npy",
    ),
    (
        {"atlas": "Schaefer400", "desc": "pvc", "meas": "CL"},
        ".json",
        "atlas-Schaefer400_desc-pvc_meas-CL.json",
    ),
    ({"sub": "01", "ses": "01"}, ".nii.gz", "sub-01_ses-01.nii.gz"),
    ({"sub": "01"}, "", "sub-01"),
]


@pytest.mark.parametrize("entities, extension, expected", EXAMPLES)
def test_build_name(entities, extension, expected):
    assert build_name(entities, extension) == expected


@pytest.mark.parametrize("entities, extension, expected", EXAMPLES)
def test_round_trip(entities, extension, expected):
    assert parse_name(build_name(entities, extension)) == (entities, extension)
    assert build_name(*parse_name(expected)) == expected


def test_build_name_orders_entities():
    shuffled = {"meas": "CL", "atlas": "Schaefer100", "ses": "M00", "sub": "X1"}
    assert build_name(shuffled) == "sub-X1_ses-M00_atlas-Schaefer100_meas-CL.npy"


def test_build_name_accepts_sub_ses_prefixes():
    with_prefix = {"sub": "sub-ADNI006S0731", "ses": "ses-M132", "meas": "CL"}
    without_prefix = {"sub": "ADNI006S0731", "ses": "M132", "meas": "CL"}
    assert build_name(with_prefix) == build_name(without_prefix)
    assert parse_name(build_name(with_prefix))[0] == without_prefix


def test_default_extension():
    assert build_name({"sub": "A"}) == "sub-A.npy"


def test_parse_name_uses_last_path_component(tmp_path):
    path = tmp_path / "sub-A" / "sub-A_ses-B_meas-CL.npy"
    assert parse_name(path) == ({"sub": "A", "ses": "B", "meas": "CL"}, ".npy")
    assert parse_name(str(path))[0]["meas"] == "CL"


def test_entity_order():
    assert ENTITY_ORDER == ["sub", "ses", "task", "trc", "atlas", "tpl", "desc", "meas"]


@pytest.mark.parametrize(
    "entities",
    [
        {},
        {"run": "1"},
        {"sub": "A", "suffix": "bold"},
        {"sub": "A_B"},
        {"sub": "A-B"},
        {"tpl": "template_CN (Ab+)"},
        {"tpl": "CN Abpos"},
        {"atlas": "atlas-Schaefer400"},  # prefix only allowed for sub/ses
        {"sub": ""},
        {"sub": "sub-"},
        {"ses": 1},
        {"meas": None},
    ],
)
def test_build_name_rejects_invalid_entities(entities):
    with pytest.raises(ValueError):
        build_name(entities)


@pytest.mark.parametrize("extension", ["npy", ".n_py", ". npy", ".npy."])
def test_build_name_rejects_invalid_extension(extension):
    with pytest.raises(ValueError, match="extension"):
        build_name({"sub": "A"}, extension)


@pytest.mark.parametrize(
    "filename, match",
    [
        ("sub-A_run-1.npy", "Unknown entity"),
        ("sub-A_ses-B_bold.npy", "key-value"),
        ("ses-B_sub-A.npy", "order"),
        ("sub-A_meas-CL_atlas-X.npy", "order"),
        ("sub-A_sub-B.npy", "repeated"),
        ("sub-A_ses-B-C.npy", "Invalid value"),
        ("sub-A_tpl-.npy", "Invalid value"),
        ("sub-A_tpl-CN (Ab+).npy", "Invalid value"),
        (".npy", "No entities"),
        ("sub-A__ses-B.npy", "key-value"),
        # Old positional names
        ("sub-X_ses-Y_task-rest_bold_Schaefer400.npy", "key-value"),
        ("sub-X_ses-Y_trc-18FAV45_pet_Schaefer400_CL_pvc.npy", "key-value"),
    ],
)
def test_parse_name_rejects_invalid_names(filename, match):
    with pytest.raises(ValueError, match=match):
        parse_name(filename)
