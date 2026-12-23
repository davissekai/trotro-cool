"""Comprehensive positive, CLI, and invariant-rejection tests for spec/schema.py."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from spec.schema import DEFAULT_SPEC_PATH, SystemParams, load_system_params


@pytest.fixture(scope="module")
def _base_raw_data() -> dict[str, Any]:
    return json.loads(DEFAULT_SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def valid_raw(_base_raw_data: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(_base_raw_data)


# --- Positive & CLI Tests (4) ---


def test_default_system_params_loads_and_matches_locked_hero() -> None:
    import spec

    assert spec.DEFAULT_SPEC_PATH == DEFAULT_SPEC_PATH
    assert spec.SystemParams is SystemParams
    assert spec.load_system_params is load_system_params

    params = load_system_params(DEFAULT_SPEC_PATH)
    hero = params.get_hero_sku()
    assert hero.sku_code == "SKU-M"
    assert hero.total_roof_mass_kg == pytest.approx(86.0)
    assert hero.total_vehicle_height_mm == pytest.approx(2983.0)
    assert hero.total_system_mass_kg == pytest.approx(141.0)
    assert hero.electrical.pack_kwh == pytest.approx(5.376)
    assert hero.usable_pack_kwh == pytest.approx(4.5696)
    assert params.skus.sku_l_coaster.total_roof_mass_kg == pytest.approx(98.0)
    assert params.skus.sku_l_coaster.total_vehicle_height_mm == pytest.approx(2900.0)
    assert params.skus.sku_s_hiace.total_roof_mass_kg == pytest.approx(48.0)
    assert params.skus.sku_s_hiace.total_vehicle_height_mm == pytest.approx(2530.0)


def test_cli_exits_zero_on_valid_spec() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "spec.schema"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert "SKU-M" in proc.stdout
    assert "SKU-L" in proc.stdout
    assert "SKU-S" in proc.stdout


def test_cli_exits_nonzero_on_invalid_spec(
    valid_raw: dict[str, Any], tmp_path: Path
) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["electrical"]["v_max_charge_v"] = 65.0
    bad_file = tmp_path / "bad_params.json"
    bad_file.write_text(json.dumps(valid_raw), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "spec.schema", "--spec", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert proc.stderr.strip() != ""


def test_cli_exits_nonzero_on_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    proc = subprocess.run(
        [sys.executable, "-m", "spec.schema", "--spec", str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert proc.stderr.strip() != ""


# --- Invariant Rejection Perturbation Tests (25+ distinct cases) ---


def test_rejects_extra_unknown_key(valid_raw: dict[str, Any]) -> None:
    valid_raw["metadata"]["unexpected_key"] = 123
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SystemParams.model_validate(valid_raw)


def test_rejects_roof_mass_exceeding_limit(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["cooling_pod"]["mass_pod_kg"] = 130.0
    with pytest.raises(ValidationError, match=r"total roof mass .* roof dynamic limit"):
        SystemParams.model_validate(valid_raw)


def test_rejects_pod_height_above_230mm(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["cooling_pod"]["height_mm"] = 235.0
    with pytest.raises(ValidationError, match=r"exceeds 230\.0 mm profile ceiling"):
        SystemParams.model_validate(valid_raw)


def test_rejects_vehicle_height_above_2990mm(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["cooling_pod"]["mount_stack_mm"] = 50.0
    with pytest.raises(ValidationError, match=r"exceeds 2990\.0 mm ceiling"):
        SystemParams.model_validate(valid_raw)


def test_rejects_hiace_height_above_sku_target_2600mm(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_s_hiace"]["cooling_pod"]["mount_stack_mm"] = 160.0
    with pytest.raises(ValidationError, match=r"exceeds target_max_height_mm \(2600\.0 mm\)"):
        SystemParams.model_validate(valid_raw)


def test_rejects_vehicle_height_above_legal_4500mm(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_l_coaster"]["vehicle"]["exterior_height_mm"] = 4300.0
    with pytest.raises(ValidationError, match=r"legal max \(4500\.0 mm\)"):
        SystemParams.model_validate(valid_raw)


def test_rejects_standing_aisle_headroom_below_1850mm(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["vehicle"]["min_aisle_headroom_mm"] = 1820.0
    valid_raw["skus"]["sku_m_sprinter"]["vehicle"]["actual_aisle_headroom_mm"] = 1820.0
    with pytest.raises(ValidationError, match=r"1850\.0 mm"):
        SystemParams.model_validate(valid_raw)


def test_rejects_hiace_headroom_above_cabin_height(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_s_hiace"]["vehicle"]["actual_aisle_headroom_mm"] = 1650.0
    with pytest.raises(ValidationError, match="Headroom ordering violated"):
        SystemParams.model_validate(valid_raw)


def test_rejects_selv_voltage_violation(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["electrical"]["v_max_charge_v"] = 60.0
    with pytest.raises(ValidationError, match="Voltage ordering/SELV violated"):
        SystemParams.model_validate(valid_raw)


def test_rejects_voltage_ordering_violation(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["electrical"]["v_min_v"] = 52.0
    with pytest.raises(ValidationError, match="Voltage ordering/SELV violated"):
        SystemParams.model_validate(valid_raw)


def test_rejects_pack_kwh_arithmetic_mismatch(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["electrical"]["pack_kwh"] = 5.12
    with pytest.raises(ValidationError, match=r"pack_kwh .* mismatches"):
        SystemParams.model_validate(valid_raw)


def test_rejects_solar_total_wp_mismatch(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["solar_canopy"]["total_wp"] = 1200
    with pytest.raises(ValidationError, match=r"total_wp .* must equal n_panels \* panel_wp"):
        SystemParams.model_validate(valid_raw)


def test_rejects_boost_below_nominal_capacity(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["cooling_pod"]["capacity_boost_kw"] = 6.5
    with pytest.raises(ValidationError, match="capacity_boost_kw must be >= capacity_nom_kw"):
        SystemParams.model_validate(valid_raw)


def test_rejects_cop_elec_power_mismatch(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["cooling_pod"]["elec_power_nom_kw"] = 3.5
    with pytest.raises(ValidationError, match=r"elec_power_nom_kw .* mismatches"):
        SystemParams.model_validate(valid_raw)


def test_rejects_cell_clamp_above_50kn(valid_raw: dict[str, Any]) -> None:
    valid_raw["mechanical_manufacturing"]["battery_vault"]["cell_clamp_max_kn"] = 55.0
    with pytest.raises(ValidationError, match=r"<= 50\.0 kN"):
        SystemParams.model_validate(valid_raw)


def test_rejects_battery_vault_too_narrow_for_cells(valid_raw: dict[str, Any]) -> None:
    valid_raw["mechanical_manufacturing"]["battery_vault"]["width_mm"] = 250.0
    with pytest.raises(ValidationError, match=r"Vault internal width .* insufficient"):
        SystemParams.model_validate(valid_raw)


def test_rejects_32v_fuse_on_48v_pack(valid_raw: dict[str, Any]) -> None:
    valid_raw["electrical_protection"]["fuse_voltage_rating_v"] = 32.0
    with pytest.raises(ValidationError, match=r"Main fuse voltage .* must be >= .* max charge voltage"):
        SystemParams.model_validate(valid_raw)


def test_rejects_low_aic_fuse(valid_raw: dict[str, Any]) -> None:
    valid_raw["electrical_protection"]["fuse_aic_a"] = 1000
    with pytest.raises(ValidationError, match=r"Main DC fuse AIC .* >= 2500 A"):
        SystemParams.model_validate(valid_raw)


def test_rejects_ina226_low_vcm_sensor(valid_raw: dict[str, Any]) -> None:
    valid_raw["electrical_protection"]["current_sensor_vcm_max_v"] = 36.0
    with pytest.raises(ValidationError, match="current_sensor_vcm_max_v must strictly exceed tvs_clamp_v"):
        SystemParams.model_validate(valid_raw)


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_match"),
    [
        ("primary", "R290", "Primary refrigerant must be R134a"),
        ("oil", "PAG", "Dielectric compressor oil must be POE68"),
        ("r1234yf_ready", False, "R1234yf drop-in ready"),
    ],
)
def test_rejects_prohibited_refrigerant_and_pag_oil(
    valid_raw: dict[str, Any], field: str, bad_value: Any, expected_match: str
) -> None:
    valid_raw["refrigerant"][field] = bad_value
    with pytest.raises(ValidationError, match=expected_match):
        SystemParams.model_validate(valid_raw)


def test_rejects_non_hnbr_seals(valid_raw: dict[str, Any]) -> None:
    valid_raw["refrigerant"]["seals"] = "NBR"
    with pytest.raises(ValidationError, match="HNBR"):
        SystemParams.model_validate(valid_raw)


def test_rejects_nameplate_missing_no_lpg(valid_raw: dict[str, Any]) -> None:
    valid_raw["refrigerant"]["nameplate_text"] = "ELECTRIC COMPRESSOR — R134a + POE68 ONLY — NO PAG"
    with pytest.raises(ValidationError, match="NO LPG"):
        SystemParams.model_validate(valid_raw)


def test_rejects_co2_limit_above_2000ppm(valid_raw: dict[str, Any]) -> None:
    valid_raw["climate"]["comfort_targets"]["co2_max_ppm"] = 2200.0
    with pytest.raises(ValidationError, match=r"co2_max <= 2000\.0"):
        SystemParams.model_validate(valid_raw)


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_match"),
    [
        ("v_jet_min_m_s", 0.5, r"v_jet_min_m_s .* >= 0\.8 m/s"),
        ("v_jet_max_m_s", 1.5, r"v_jet_max_m_s .* <= 1\.2 m/s"),
    ],
)
def test_rejects_jet_velocity_out_of_ashrae55_bounds(
    valid_raw: dict[str, Any], field: str, bad_value: float, expected_match: str
) -> None:
    valid_raw["climate"]["comfort_targets"][field] = bad_value
    with pytest.raises(ValidationError, match=expected_match):
        SystemParams.model_validate(valid_raw)


def test_rejects_psychrometric_ordering_violation(valid_raw: dict[str, Any]) -> None:
    valid_raw["climate"]["cases"]["a1"]["t_dp_c"] = 30.0
    with pytest.raises(ValidationError, match="Moist-air temperature ordering violated"):
        SystemParams.model_validate(valid_raw)


def test_rejects_inverted_landed_cost_multipliers(valid_raw: dict[str, Any]) -> None:
    valid_raw["economics_ghana"]["landed_mult_waiver_2027"] = 1.45
    with pytest.raises(
        ValidationError,
        match="landed_mult_waiver_2027 must be strictly less than landed_mult_conservative",
    ):
        SystemParams.model_validate(valid_raw)


def test_rejects_low_hdt_polymer(valid_raw: dict[str, Any]) -> None:
    valid_raw["mechanical_manufacturing"]["polymer_min_hdt_c"] = 72.0
    with pytest.raises(ValidationError, match=r"Polymer minimum HDT must be >= 95\.0 C"):
        SystemParams.model_validate(valid_raw)


def test_rejects_non_5052_h32_sheet_alloy(valid_raw: dict[str, Any]) -> None:
    valid_raw["mechanical_manufacturing"]["sheet_alloy"] = "6061-T6"
    with pytest.raises(ValidationError, match="5052-H32"):
        SystemParams.model_validate(valid_raw)


def test_rejects_invalid_coating_standard(valid_raw: dict[str, Any]) -> None:
    valid_raw["mechanical_manufacturing"]["coating_standard"] = "AAMA 2603"
    with pytest.raises(ValidationError, match="AAMA 2604"):
        SystemParams.model_validate(valid_raw)


def test_rejects_2oz_pcb_annular_ring_violation(valid_raw: dict[str, Any]) -> None:
    valid_raw["electrical_protection"]["pcb_min_annular_2oz_mm"] = 0.15
    with pytest.raises(ValidationError, match=r"annular ring must be >= 0\.254 mm"):
        SystemParams.model_validate(valid_raw)


@pytest.mark.parametrize(
    ("section_path", "non_finite_value"),
    [
        (("climate", "cases", "a1", "hi_c"), float("nan")),
        (("climate", "cases", "a1", "wbgt_in_c"), float("inf")),
        (("climate", "comfort_targets", "delta_set_c"), float("-inf")),
        (("skus", "sku_m_sprinter", "vehicle", "roof_dynamic_limit_kg"), float("inf")),
    ],
)
def test_rejects_non_finite_floats_in_model_validate(
    valid_raw: dict[str, Any],
    section_path: tuple[str, ...],
    non_finite_value: float,
) -> None:
    cursor: dict[str, Any] = valid_raw
    for key in section_path[:-1]:
        cursor = cursor[key]
    cursor[section_path[-1]] = non_finite_value
    with pytest.raises(ValidationError, match="finite number"):
        SystemParams.model_validate(valid_raw)


@pytest.mark.parametrize("constant_token", ["NaN", "Infinity", "-Infinity"])
def test_rejects_non_standard_json_constants_in_load_and_cli(
    valid_raw: dict[str, Any], tmp_path: Path, constant_token: str
) -> None:
    valid_raw["climate"]["cases"]["a1"]["wbgt_in_c"] = 999999.12345
    bad_json = json.dumps(valid_raw).replace("999999.12345", constant_token)
    bad_file = tmp_path / f"non_finite_{constant_token}.json"
    bad_file.write_text(bad_json, encoding="utf-8")

    with pytest.raises(
        ValueError, match=f"Non-standard JSON constant not permitted: {constant_token}"
    ):
        load_system_params(bad_file)

    proc = subprocess.run(
        [sys.executable, "-m", "spec.schema", "--spec", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[FAIL]" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_cli_exits_cleanly_on_non_utf8_file(tmp_path: Path) -> None:
    bad_bin = tmp_path / "non_utf8.bin"
    bad_bin.write_bytes(b"\xff\xfe\x00\x80\x81")

    proc = subprocess.run(
        [sys.executable, "-m", "spec.schema", "--spec", str(bad_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[FAIL]" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_rejects_bool_coercion_into_numeric_and_literal_fields(valid_raw: dict[str, Any]) -> None:
    case_float = copy.deepcopy(valid_raw)
    case_float["skus"]["sku_m_sprinter"]["vehicle"]["sprinter_h3_grp_roof_limit_kg"] = False
    with pytest.raises(
        ValidationError,
        match="Boolean value False is not permitted for field 'sprinter_h3_grp_roof_limit_kg'",
    ):
        SystemParams.model_validate(case_float)

    case_literal = copy.deepcopy(valid_raw)
    case_literal["skus"]["sku_s_hiace"]["cooling_pod"]["n_circuits"] = True
    with pytest.raises(
        ValidationError,
        match="Boolean value True is not permitted for field 'n_circuits'",
    ):
        SystemParams.model_validate(case_literal)

    case_int = copy.deepcopy(valid_raw)
    case_int["mechanical_manufacturing"]["battery_vault"]["cell_rows"] = True
    with pytest.raises(
        ValidationError,
        match="Boolean value True is not permitted for field 'cell_rows'",
    ):
        SystemParams.model_validate(case_int)


def test_preserves_json_int_to_float_and_list_to_tuple(valid_raw: dict[str, Any]) -> None:
    valid_raw["skus"]["sku_m_sprinter"]["vehicle"]["roof_dynamic_limit_kg"] = 150
    params = SystemParams.model_validate(valid_raw)
    assert isinstance(params.skus.sku_m_sprinter.vehicle.roof_dynamic_limit_kg, float)
    assert params.skus.sku_m_sprinter.vehicle.roof_dynamic_limit_kg == pytest.approx(150.0)
    assert isinstance(params.refrigerant.prohibited_oils, tuple)


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster"])
def test_rejects_disabling_standing_headroom_on_large_skus(
    valid_raw: dict[str, Any], sku_key: str
) -> None:
    valid_raw["skus"][sku_key]["vehicle"]["requires_standing_headroom"] = False
    with pytest.raises(ValidationError, match="requires standing aisle headroom"):
        SystemParams.model_validate(valid_raw)

