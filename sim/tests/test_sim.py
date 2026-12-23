"""Comprehensive physics, conservation, perturbation, and artifact tests for M2 simulations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from CoolProp.CoolProp import HAPropsSI

from sim.duct_airflow import haaland_friction_factor, run_duct_airflow
from sim.power_duty_cycle import run_power_duty_cycle
from sim.psychrometrics import (
    gagge_set_c,
    heat_index_c,
    run_psychrometrics,
    state_from_tdb_w,
)
from sim.run_all import main as run_all_main
from sim.thermal_load import run_thermal_load
from sim.trade_study import run_trade_study
from sim.transient_cabin import run_transient_cabin
from spec.schema import SystemParams, load_system_params


@pytest.fixture(scope="module")
def ssot() -> SystemParams:
    return load_system_params()


@pytest.fixture(scope="module")
def psychro(ssot: SystemParams):
    return run_psychrometrics(ssot)


@pytest.fixture(scope="module")
def thermal(ssot: SystemParams, psychro):
    return run_thermal_load(ssot, psychro)


@pytest.fixture(scope="module")
def trade(ssot: SystemParams, psychro, thermal):
    return run_trade_study(ssot, psychro, thermal)


@pytest.fixture(scope="module")
def transient(ssot: SystemParams, psychro, thermal):
    return run_transient_cabin(ssot, psychro, thermal)


@pytest.fixture(scope="module")
def ducts(ssot: SystemParams, psychro):
    return run_duct_airflow(ssot, psychro)


@pytest.fixture(scope="module")
def power(ssot: SystemParams):
    return run_power_duty_cycle(ssot)


# ---------------------------------------------------------------------------
# F02: Psychrometrics & ASHRAE 55 Comfort
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key",
    ["a1", "a2", "b", "c", "d_harmattan", "cabin_adaptive", "evap_supply"],
)
def test_f02_coolprop_crosscheck_case(ssot: SystemParams, psychro, case_key: str) -> None:
    p_pa = ssot.climate.atm_pressure_kpa * 1000.0
    st = psychro.cases[case_key]
    t_k = st.t_db_c + 273.15
    r_frac = st.rh_pct / 100.0
    assert st.t_dp_c == pytest.approx(HAPropsSI("Tdp", "T", t_k, "P", p_pa, "R", r_frac) - 273.15, abs=0.05)
    assert st.t_wb_c == pytest.approx(HAPropsSI("Twb", "T", t_k, "P", p_pa, "R", r_frac) - 273.15, abs=0.05)
    assert st.w_g_kg == pytest.approx(HAPropsSI("W", "T", t_k, "P", p_pa, "R", r_frac) * 1000.0, abs=0.05)
    assert st.h_kj_kg == pytest.approx(HAPropsSI("Hda", "T", t_k, "P", p_pa, "R", r_frac) / 1000.0, abs=0.1)


def test_f02_moist_air_ordering_and_indices(psychro) -> None:
    for cid in ("a1", "a2", "b", "c", "d_harmattan"):
        st = psychro.cases[cid]
        assert st.t_dp_c <= st.t_wb_c <= st.t_db_c
        assert st.hi_c >= st.t_db_c
        assert st.wbgt_in_c == pytest.approx(0.7 * st.t_wb_c + 0.3 * st.t_db_c, abs=1e-6)


def test_f02_heat_index_low_and_high_rh_branches() -> None:
    hi_dry = heat_index_c(40.0, 10.0)
    hi_humid = heat_index_c(30.0, 90.0)
    assert hi_dry < 40.0
    assert hi_humid > 38.0


def test_f02_gagge_set_elevated_air_speed_credit(psychro) -> None:
    comfort = psychro.cabin_adaptive_comfort
    assert comfort["delta_set_c"] <= -2.5
    assert comfort["delta_set_c"] == pytest.approx(-3.08, abs=0.35)
    sweep_map = {round(pt.v_air_m_s, 1): pt for pt in psychro.air_speed_sweep}
    assert sweep_map[0.8].ashrae_55_local_control_req is False
    assert sweep_map[1.0].ashrae_55_local_control_req is True
    assert sweep_map[1.2].set_c < sweep_map[0.8].set_c < sweep_map[0.2].set_c


def test_f02_gagge_set_monotonic_in_temp_and_rh() -> None:
    s_cool = gagge_set_c(24.0, 50.0, 1.0)
    s_warm = gagge_set_c(28.0, 50.0, 1.0)
    s_humid = gagge_set_c(28.0, 75.0, 1.0)
    assert s_cool < s_warm < s_humid


def test_f02_state_from_tdb_w_saturation_guard() -> None:
    sat = state_from_tdb_w("sat_test", 25.0, 0.050, 101.325)
    assert sat.rh_pct == pytest.approx(100.0, abs=0.1)


def test_f02_evaporative_failure_cases(psychro) -> None:
    for eid in ("dec_a1", "dec_a2", "iec_a1", "iec_a2"):
        res = psychro.evaporative_failure_cases[eid]
        assert res.dehumidifies is False
        assert res.moisture_removed_g_kg <= 1e-6
        assert res.leaving_hi_c >= 33.5
        assert res.leaving_rh_pct >= 90.0


# ---------------------------------------------------------------------------
# F03: Steady-State & Passive/ERV Thermal Load
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"])
def test_f03_energy_conservation_per_sku(thermal, sku_key: str) -> None:
    sku_data = thermal.skus[sku_key]
    for cid, case_data in sku_data["cases"].items():
        for cfg_name in ("baseline", "passive_only", "passive_plus_erv"):
            bd = case_data[cfg_name]
            sum_w = (
                bd["metabolic_sensible_w"]
                + bd["metabolic_latent_w"]
                + bd["roof_w"]
                + bd["glazing_w"]
                + bd["walls_floor_firewall_w"]
                + bd["ventilation_w"]
            )
            assert sum_w / 1000.0 == pytest.approx(bd["total_load_kw"], abs=1e-4), (
                f"{sku_key}/{cid}/{cfg_name}"
            )
            assert bd["total_sensible_kw"] + bd["total_latent_kw"] == pytest.approx(
                bd["total_load_kw"], abs=1e-6
            )


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster"])
def test_f03_passive_erv_reduction_and_co2_limits(ssot: SystemParams, thermal, sku_key: str) -> None:
    sku_spec = getattr(ssot.skus, sku_key)
    for cid in ("a1", "a2"):
        case_data = thermal.skus[sku_key]["cases"][cid]
        pe = case_data["passive_plus_erv"]
        assert 40.0 <= pe["reduction_pct"] <= 48.0
        assert pe["total_load_kw"] < sku_spec.cooling_pod.capacity_nom_kw
        assert pe["co2_steady_ppm"] <= 2000.0
    a1_load = thermal.skus[sku_key]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    a2_load = thermal.skus[sku_key]["cases"]["a2"]["passive_plus_erv"]["total_load_kw"]
    assert a2_load > a1_load


def test_f03_sku_ordering_and_hiace_adaptive_point(thermal) -> None:
    l_s = thermal.skus["sku_s_hiace"]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    l_m = thermal.skus["sku_m_sprinter"]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    l_l = thermal.skus["sku_l_coaster"]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    assert l_s < l_m < l_l

    s_adap = thermal.skus["sku_s_hiace"]["cases"]["a1"]["adaptive_28_5c_en14750"]
    assert s_adap["total_load_kw"] < l_s
    assert s_adap["total_load_kw"] < 3.8


def test_f03_harmattan_vs_humid_latent_share(thermal) -> None:
    m_a2 = thermal.skus["sku_m_sprinter"]["cases"]["a2"]["passive_plus_erv"]
    m_d = thermal.skus["sku_m_sprinter"]["cases"]["d_harmattan"]["passive_plus_erv"]
    assert m_d["shr"] > m_a2["shr"]
    assert m_d["total_latent_kw"] < m_a2["total_latent_kw"]


def test_f03_perturbation_sensitivity_n_pax_and_rh(ssot: SystemParams) -> None:
    raw = ssot.model_dump()
    raw["skus"]["sku_m_sprinter"]["vehicle"]["n_pax"] = 28
    raw["climate"]["cases"]["a1"]["rh_pct"] = 72.0
    perturbed = SystemParams.model_validate(raw)

    base_res = run_thermal_load(ssot)
    pert_res = run_thermal_load(perturbed)
    q_base = base_res.skus["sku_m_sprinter"]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    q_pert = pert_res.skus["sku_m_sprinter"]["cases"]["a1"]["passive_plus_erv"]["total_load_kw"]
    assert q_pert > q_base + 1.0


# ---------------------------------------------------------------------------
# F04: Trade Study Elimination Proofs
# ---------------------------------------------------------------------------


def test_f04_cooling_tech_verdicts_and_physics(trade) -> None:
    by_id = {c.id: c for c in trade.cooling_technologies}
    assert set(by_id) == {"dec", "iec", "tec", "pcm", "oem_belt", "trotrocool_48"}
    selected = [c.id for c in trade.cooling_technologies if c.verdict == "SELECTED"]
    assert selected == ["trotrocool_48"]
    assert by_id["dec"].dehumidifies is False and by_id["dec"].leaving_hi_c > 35.0
    assert by_id["iec"].dehumidifies is False and by_id["iec"].leaving_hi_c > 35.0
    assert by_id["tec"].elec_power_7kw_kw > 15.0
    assert by_id["pcm"].mass_60min_kg > 150.0
    assert by_id["oem_belt"].idle_capacity_pct <= 45.0
    assert by_id["trotrocool_48"].feasible is True
    assert by_id["trotrocool_48"].roof_mass_kg < 150.0


def test_f04_distribution_topology_verdicts(trade) -> None:
    by_id = {d.id: d for d in trade.air_distribution_topologies}
    assert set(by_id) == {"cantrail_jets", "hydronic_fancoil", "six_pod_dx"}
    assert by_id["cantrail_jets"].verdict == "SELECTED"
    assert by_id["cantrail_jets"].cabin_refrigerant_joints == 0
    assert by_id["cantrail_jets"].cabin_drain_pans == 0
    assert by_id["cantrail_jets"].aisle_headroom_mm >= 1850.0
    assert by_id["hydronic_fancoil"].verdict == "REJECTED"
    assert by_id["hydronic_fancoil"].cop_penalty_pct >= 12.0
    assert by_id["six_pod_dx"].verdict == "REJECTED"
    assert by_id["six_pod_dx"].cabin_refrigerant_joints > 10


def test_f04_perturbation_sensitivity_capacity(ssot: SystemParams) -> None:
    raw = ssot.model_dump()
    raw["skus"]["sku_m_sprinter"]["cooling_pod"]["capacity_nom_kw"] = 8.0
    raw["skus"]["sku_m_sprinter"]["cooling_pod"]["elec_power_nom_kw"] = 8.0 / 2.47
    perturbed = SystemParams.model_validate(raw)
    base_trd = run_trade_study(ssot)
    pert_trd = run_trade_study(perturbed)
    tec_base = next(c for c in base_trd.cooling_technologies if c.id == "tec")
    tec_pert = next(c for c in pert_trd.cooling_technologies if c.id == "tec")
    assert tec_pert.elec_power_7kw_kw > tec_base.elec_power_7kw_kw


# ---------------------------------------------------------------------------
# F05: 60-Min Transient Cabin ODE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster"])
def test_f05_pulldown_and_baselines(transient, sku_key: str) -> None:
    for cid in ("case_a1", "case_a2"):
        m = transient.skus[sku_key][cid]["metrics"]
        assert m["t_0_c"] == pytest.approx(42.0, abs=1e-6)
        assert m["t_2min_post_purge_c"] < 37.5
        assert m["t_15min_c"] < 30.0
        assert m["t_60min_c"] <= 28.0
        assert m["set_60min_c"] <= 25.0
        assert m["uncooled_t_60min_c"] > 50.0
        assert m["active_only_t_60min_c"] > 35.0
        assert m["active_only_t_60min_c"] > m["t_60min_c"] + 8.0


def test_f05_co2_condensate_and_mist_boost(ssot: SystemParams, transient) -> None:
    for sku_key in ("sku_m_sprinter", "sku_l_coaster"):
        sku_spec = getattr(ssot.skus, sku_key)
        for cid in ("case_a1", "case_a2"):
            m = transient.skus[sku_key][cid]["metrics"]
            assert m["peak_co2_ppm"] <= 2000.0
            assert (
                sku_spec.cooling_pod.condensate_min_l_hr
                <= m["steady_condensate_l_hr"]
                <= sku_spec.cooling_pod.condensate_max_l_hr * 1.15
            )
            assert m["steady_condensate_l_hr"] < ssot.mechanical_manufacturing.drain_capacity_min_l_hr
            assert 8.0 <= m["mist_cop_boost_pct"] <= 12.0

    m_hero = transient.skus["sku_m_sprinter"]["case_a1"]["metrics"]
    assert m_hero["sealed_recirc_peak_co2_ppm"] > 3000.0


def test_f05_n_plus_1_fault_mode_graceful_degradation(transient) -> None:
    for sku_key in ("sku_m_sprinter", "sku_l_coaster"):
        m = transient.skus[sku_key]["case_a1"]["metrics"]
        assert "n_plus_1_fault_t_60min_c" in m
        assert m["n_plus_1_fault_t_60min_c"] < 35.0
        assert m["n_plus_1_fault_set_60min_c"] < m["uncooled_t_60min_c"] - 18.0


def test_f05_sku_s_hiace_runs_and_cools_vs_uncooled(transient) -> None:
    m = transient.skus["sku_s_hiace"]["case_a1"]["metrics"]
    assert m["t_60min_c"] < m["active_only_t_60min_c"] < m["uncooled_t_60min_c"]
    assert m["peak_co2_ppm"] <= 2000.0


# ---------------------------------------------------------------------------
# F06: Cantrail Ducts & Personal Microclimate Jets
# ---------------------------------------------------------------------------


def test_f06_haaland_laminar_and_turbulent() -> None:
    assert haaland_friction_factor(1000.0, 1e-4) == pytest.approx(0.064, abs=1e-6)
    f_turb = haaland_friction_factor(50000.0, 5e-4)
    assert 0.018 < f_turb < 0.030


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"])
def test_f06_mass_conservation_and_darcy_validity(ducts, sku_key: str) -> None:
    res = ducts.skus[sku_key]
    total_noz_l_s = res.n_rails * sum(res.balanced.nozzle_flows_l_s)
    assert total_noz_l_s == pytest.approx(res.total_airflow_nom_l_s, rel=1e-4)
    assert res.reynolds_inlet > 4000.0
    assert 0.01 < res.darcy_friction_factor < 0.06
    assert res.dp_system_total_pa > res.dp_pod_coil_filter_pa > 0.0


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"])
def test_f06_balancing_jet_velocity_blower_and_acoustics(ducts, sku_key: str) -> None:
    res = ducts.skus[sku_key]
    assert res.balanced.maldistribution_pct < res.unbalanced.maldistribution_pct
    assert res.balanced.maldistribution_pct <= 4.0
    for vh in res.balanced.head_jet_v_m_s:
        assert 0.80 <= vh <= 1.20
    rel_pwr_err = abs(res.blower_power_calc_w - res.blower_power_spec_w) / res.blower_power_spec_w
    assert rel_pwr_err <= 0.15
    assert res.blower_operating_margin_pa > 0.0
    assert res.noise_margin_dba >= 10.0
    assert res.cabin_acoustic_dba < res.traffic_baseline_dba


def test_f06_perturbation_sensitivity_duct_geometry(ssot: SystemParams) -> None:
    raw = ssot.model_dump()
    raw["skus"]["sku_m_sprinter"]["ducts"]["width_mm"] = 110.0
    raw["skus"]["sku_m_sprinter"]["ducts"]["n_nozzles"] = 16
    perturbed = SystemParams.model_validate(raw)

    base_d = run_duct_airflow(ssot).skus["sku_m_sprinter"]
    pert_d = run_duct_airflow(perturbed).skus["sku_m_sprinter"]
    assert pert_d.dp_duct_total_pa > base_d.dp_duct_total_pa
    assert pert_d.nozzle_diameter_mm != pytest.approx(base_d.nozzle_diameter_mm, abs=0.1)


# ---------------------------------------------------------------------------
# F07: 48V Power, Storage & 14-Hr Shift Duty Cycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster"])
def test_f07_selv_endurance_and_cruise_recovery(power, sku_key: str) -> None:
    res = power.skus[sku_key]
    assert res.selv_compliant is True
    assert res.v_max_charge_v < 60.0
    assert 100.0 <= res.engine_off_jam_endurance_min <= 140.0
    assert 7.0 <= res.jam_60min_idle_recovery_min <= 13.0


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster"])
def test_f07_14hr_shift_tier1_vs_tier2_and_stress(power, sku_key: str) -> None:
    res = power.skus[sku_key]
    assert res.tier1_survives_shift is True
    assert res.tier1_min_soc_pct >= 15.0
    assert res.tier2_survives_shift is False
    assert res.tier2_cruise_net_w < 0.0
    assert res.overcast_monsoon_min_soc_pct >= 15.0
    assert res.harmattan_stress_min_soc_pct >= 15.0
    assert len(res.shift_14hr["time_hr"]) == 840


def test_f07_sku_s_power_and_vault_temperature(power) -> None:
    res = power.skus["sku_s_hiace"]
    assert res.selv_compliant is True
    assert res.engine_off_jam_endurance_min > 240.0
    assert res.tier1_survives_shift is True
    assert res.vault_shaded_max_c < 45.0 < res.roof_soak_max_c


@pytest.mark.parametrize("sku_key", ["sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"])
def test_f07_cable_i2r_and_ampacity(power, sku_key: str) -> None:
    cab = power.skus[sku_key].cable_sizing
    assert cab.dv_48v_pct < 2.0
    assert cab.i2r_reduction_factor == pytest.approx(16.0, abs=0.2)
    min_margin = 1.75 if sku_key == "sku_l_coaster" else 2.0
    assert cab.ampacity_derated_a > min_margin * cab.i_48v_nom_a


def test_f07_perturbation_sensitivity_pack_kwh(ssot: SystemParams) -> None:
    raw = ssot.model_dump()
    raw["skus"]["sku_m_sprinter"]["electrical"]["pack_ah"] = 140.0
    raw["skus"]["sku_m_sprinter"]["electrical"]["pack_kwh"] = 51.2 * 140.0 / 1000.0
    perturbed = SystemParams.model_validate(raw)

    base_p = run_power_duty_cycle(ssot).skus["sku_m_sprinter"]
    pert_p = run_power_duty_cycle(perturbed).skus["sku_m_sprinter"]
    assert pert_p.engine_off_jam_endurance_min > base_p.engine_off_jam_endurance_min + 30.0


# ---------------------------------------------------------------------------
# End-to-End Pipeline & Plotting Artifacts
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")


def test_run_all_no_plots_json_only(tmp_path: Path) -> None:
    rc = run_all_main(["--output-dir", str(tmp_path), "--no-plots"])
    assert rc == 0
    assert (tmp_path / "simulation_summary.json").exists()
    assert not (tmp_path / "figures").exists()


def test_run_all_pipeline_and_figures(tmp_path: Path) -> None:
    rc = run_all_main(["--output-dir", str(tmp_path)])
    assert rc == 0

    summary_path = tmp_path / "simulation_summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_all_finite(data)

    for key in (
        "metadata",
        "f02_psychrometrics",
        "f03_thermal_load",
        "f04_trade_study",
        "f05_transient_cabin",
        "f06_duct_airflow",
        "f07_power_duty_cycle",
        "stripdown_variants",
        "artifacts",
    ):
        assert key in data

    variants = {v["variant_id"]: v for v in data["stripdown_variants"]["variants"]}
    assert set(variants) == {
        "v1_full_trotrocool_48",
        "v2a_no_solar_safari",
        "v2b_trotro_lite",
        "v0_passive_exhaust_only",
    }
    assert variants["v2a_no_solar_safari"]["roof_shade_savings_w"] == pytest.approx(
        variants["v1_full_trotrocool_48"]["roof_shade_savings_w"], abs=1e-6
    )
    assert variants["v2a_no_solar_safari"]["ballpark_usd"] < variants["v1_full_trotrocool_48"]["ballpark_usd"]
    assert variants["v2b_trotro_lite"]["target_set_c"] <= 25.0
    assert variants["v0_passive_exhaust_only"]["achieved_t_60min_c"] > 36.0

    expected_stems = [
        "fig01_psychrometric_chart",
        "fig02_heat_load_waterfall",
        "fig03_trade_study_pareto",
        "fig04_transient_pulldown_co2",
        "fig05_duct_nozzle_airflow",
        "fig06_power_duty_cycle_soc",
        "fig07_stripdown_comparison",
    ]
    fig_dir = tmp_path / "figures"
    for stem in expected_stems:
        png = fig_dir / f"{stem}.png"
        svg = fig_dir / f"{stem}.svg"
        assert png.exists() and png.stat().st_size > 10_000
        assert svg.exists() and svg.stat().st_size > 10_000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert "<svg" in svg.read_text(encoding="utf-8")[:1000]
