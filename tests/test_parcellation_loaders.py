import re

import numpy as np
import pytest

from neuroblocks.bids_utils.naming import build_name
from neuroblocks.data_loading.loader import conventions_pattern
from neuroblocks.data_loading.parcellation_loaders import (
    BOLDParcellatedLoader,
    GMVParcellatedLoader,
    PETParcellatedLoader,
)


def save(root, folder, name, array):
    path = root / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def save_entities(root, datatype, entities, array):
    folder = f"sub-{entities['sub']}/ses-{entities['ses']}/{datatype}"
    save(root, folder, build_name(entities), array)


def test_conventions_pattern():
    pattern = re.compile(
        conventions_pattern(
            {
                "atlas": "Schaefer100",
                "tpl": ["all", "CNAbneg"],
                "desc": None,
                "meas": "GMV",
            }
        )
    )
    match = pattern.search("sub-A_ses-M00_atlas-Schaefer100_tpl-CNAbneg_meas-GMV.npy")
    assert match.groupdict() == {"sub": "A", "ses": "M00"}
    for name in (
        "sub-A_ses-M00_atlas-Schaefer100_tpl-CNAbpos_meas-GMV.npy",  # other tpl
        "sub-A_ses-M00_atlas-Schaefer100_tpl-all_desc-x_meas-GMV.npy",  # extra desc
        "sub-A_ses-M00_atlas-Schaefer1000_tpl-all_meas-GMV.npy",  # other atlas
        "sub-A_ses-M00_atlas-Schaefer100_tpl-all_meas-GMV.json",  # other extension
        "atlas-Schaefer100_tpl-all_meas-GMV.npy",  # no sub/ses
    ):
        assert pattern.search(name) is None, name

    pattern = re.compile(conventions_pattern({"meas": "CL"}, capture=("trc",)))
    match = pattern.search("sub-A_ses-M00_trc-18FAV45_meas-CL.npy")
    assert match.groupdict() == {"sub": "A", "ses": "M00", "tracer": "18FAV45"}


@pytest.fixture
def pet_root(tmp_path):
    """PET derivative with pvc/nopvc variants, SUVR/CL measures and two tracers."""
    value = 0.0
    for sub in ("A", "B"):
        for trc in ("18FAV45", "18FFBB"):
            for desc in ("pvc", "nopvc"):
                for meas in ("SUVR", "CL"):
                    value += 1
                    entities = {
                        "sub": sub,
                        "ses": "M00",
                        "trc": trc,
                        "atlas": "Schaefer100",
                        "desc": desc,
                        "meas": meas,
                    }
                    save_entities(tmp_path, "pet", entities, np.full(100, value))
    # Legacy name in the same folder: ignored in conventions mode
    save(
        tmp_path,
        "sub-A/ses-M00/pet",
        "sub-A_ses-M00_trc-18FAV45_pet_Schaefer100_CL.npy",
        np.zeros(100),
    )
    return tmp_path


def test_pet_conventions(pet_root):
    loader = PETParcellatedLoader(
        pet_root, "Schaefer100", in_centiloid=True, naming="conventions", desc="pvc"
    )
    simple = loader.get_parcellated_data_in_simple_dict()
    assert sorted(simple) == ["A", "B"]
    assert sorted(simple["A"]) == ["18FAV45", "18FFBB"]
    # 2nd file written for sub-A: trc-18FAV45, desc-pvc, meas-CL
    assert simple["A"]["18FAV45"][0] == 2

    loader = PETParcellatedLoader(
        pet_root,
        "Schaefer100",
        subset_participants=["sub-B"],
        naming="conventions",
        desc="nopvc",
    )
    data = loader.get_parcellated_data()
    assert list(data) == ["B"]
    assert data["B"]["M00"]["pet"]["18FFBB"]["path"].endswith(
        "_desc-nopvc_meas-SUVR.npy"
    )


def test_pet_conventions_desc_must_match_exactly(pet_root):
    # The files have a desc entity: without desc, nothing matches
    loader = PETParcellatedLoader(pet_root, "Schaefer100", naming="conventions")
    with pytest.warns(UserWarning, match="No files"):
        assert loader.get_parcellated_data() == {}


def test_default_naming_is_conventions(pet_root, tmp_path):
    loader = PETParcellatedLoader(
        pet_root, "Schaefer100", in_centiloid=True, desc="pvc"
    )
    assert sorted(loader.get_parcellated_data_in_simple_dict()) == ["A", "B"]
    entities = {
        "sub": "A",
        "ses": "M00",
        "task": "rest",
        "atlas": "Schaefer100",
        "desc": "denoisedbp",
        "meas": "timeseries",
    }
    save_entities(tmp_path / "bold", "func", entities, np.ones((50, 100)))
    loader = BOLDParcellatedLoader(tmp_path / "bold", "Schaefer100", desc="denoisedbp")
    assert list(loader.get_parcellated_data_in_simple_dict()) == ["A"]

    entities = {
        "sub": "A",
        "ses": "M00",
        "atlas": "Schaefer100",
        "tpl": "all",
        "meas": "GMV",
    }
    save_entities(tmp_path / "vbm", "anat", entities, np.ones(100))
    loader = GMVParcellatedLoader(["all"], tmp_path / "vbm", "Schaefer100")
    assert list(loader.get_parcellated_data_in_simple_dict()) == ["A"]


def test_legacy_names_read_with_conventions_warn(tmp_path):
    save(
        tmp_path,
        "sub-A/ses-M00/func",
        "sub-A_ses-M00_task-rest_bold_Schaefer100.npy",
        np.ones((50, 100)),
    )
    loader = BOLDParcellatedLoader(tmp_path, "Schaefer100", desc="denoisedbp")
    with pytest.warns(UserWarning, match="No files"):
        assert loader.get_parcellated_data_in_simple_dict() == {}


def test_bold_conventions(tmp_path):
    rng = np.random.default_rng(0)
    for sub, ses in (("A", "M00"), ("A", "M24"), ("B", "M00")):
        entities = {
            "sub": sub,
            "ses": ses,
            "task": "rest",
            "atlas": "Schaefer100",
            "desc": "denoisedbp",
            "meas": "timeseries",
        }
        save_entities(tmp_path, "func", entities, rng.standard_normal((50, 100)))
    loader = BOLDParcellatedLoader(
        tmp_path, "Schaefer100", naming="conventions", desc="denoisedbp"
    )
    fc = loader.get_fc_in_simple_dict()
    assert sorted(fc) == ["A", "B"]
    assert sorted(fc["A"]) == ["M00", "M24"]
    assert fc["B"]["M00"].shape == (100, 100)


def test_gmv_conventions(tmp_path):
    for sub, tpl in (("A", "all"), ("B", "all"), ("A", "CNAbneg"), ("C", "CNAbpos")):
        root = tmp_path / f"tpl-{tpl}"
        entities = {
            "sub": sub,
            "ses": "M00",
            "atlas": "Schaefer100",
            "tpl": tpl,
            "meas": "GMV",
        }
        save_entities(root, "anat", entities, np.ones(100))
        entities.update(ses="longitudinal", meas="GMVAPC")
        save_entities(root, "anat", entities, np.full(100, 2.0))

    loader = GMVParcellatedLoader(
        ["all"], tmp_path, "Schaefer100", naming="conventions"
    )
    assert sorted(loader.get_parcellated_data_in_simple_dict()) == ["A", "B"]
    assert "tpl-all" in loader.data["A"]["M00"]["GMvol"]["path"]

    loader = GMVParcellatedLoader(
        ["CNAbneg", "CNAbpos"], tmp_path, "Schaefer100", naming="conventions"
    )
    assert sorted(loader.get_parcellated_data_in_simple_dict()) == ["A", "C"]

    loader = GMVParcellatedLoader(
        ["all"], tmp_path, "Schaefer100", load_atrophy_rates=True, naming="conventions"
    )
    simple = loader.get_parcellated_data_in_simple_dict()
    assert simple["A"]["longitudinal"][0] == 2.0


def test_invalid_naming(tmp_path):
    with pytest.raises(ValueError, match="naming"):
        PETParcellatedLoader(tmp_path, "Schaefer100", naming="new")


# Legacy names (naming="legacy"): behaviour unchanged


def test_pet_legacy(pet_root):
    loader = PETParcellatedLoader(
        pet_root, "Schaefer100", in_centiloid=True, naming="legacy"
    )
    simple = loader.get_parcellated_data_in_simple_dict()
    assert list(simple) == ["A"]  # only the legacy file
    assert simple["A"]["18FAV45"][0] == 0


def test_bold_legacy(tmp_path):
    save(
        tmp_path,
        "sub-A/ses-M00/func",
        "sub-A_ses-M00_task-rest_bold_Schaefer100.npy",
        np.ones((50, 100)),
    )
    loader = BOLDParcellatedLoader(tmp_path, "Schaefer100", naming="legacy")
    assert loader.get_parcellated_data_in_simple_dict()["A"]["M00"].shape == (50, 100)


def test_gmv_legacy(tmp_path):
    for template, sub in (("template_all", "A"), ("template_CN (Ab+)", "B")):
        save(
            tmp_path / template,
            f"sub-{sub}/ses-M00/anat",
            f"sub-{sub}_ses-M00_GMvol_Schaefer100.npy",
            np.ones(100),
        )
        save(
            tmp_path / template,
            f"sub-{sub}/ses-avg/anat",
            f"sub-{sub}_ses-avg_GMvolAPC_Schaefer100.npy",
            np.full(100, 2.0),
        )
    templates = ["template_all", "template_CN (Ab+)"]
    loader = GMVParcellatedLoader(templates, tmp_path, "Schaefer100", naming="legacy")
    assert sorted(loader.get_parcellated_data_in_simple_dict()) == ["A", "B"]

    loader = GMVParcellatedLoader(
        templates, tmp_path, "Schaefer100", load_atrophy_rates=True, naming="legacy"
    )
    assert loader.get_parcellated_data_in_simple_dict()["B"]["avg"][0] == 2.0
