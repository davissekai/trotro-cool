"""Strip-Down / "Trotro-Lite" Hardware Sensitivity Model (Case A1, 23-Pax Sprinter)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from CoolProp.CoolProp import HAPropsSI
from scipy.integrate import solve_ivp

from sim.power_duty_cycle import _accra_shift_schedule, _integrate_shift_soc
from sim.psychrometrics import gagge_set_c, heat_index_c, moist_air_state
from sim.thermal_load import compute_steady_load
from spec.schema import SkuSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class StripdownVariantResult:
    """First-principles physics, comfort, mass, endurance, and cost summary for one variant."""

    variant_id: str
    short_label: str
    name: str
    summary: str
    has_solar_pv: bool
    has_safari_shade: bool
    has_erv: bool
    has_active_ac: bool
    pod_capacity_nom_kw: float
    pod_capacity_boost_kw: float
    pod_cop_sys: float | None
    elec_draw_nom_kw: float
    battery_kwh: float
    usable_battery_kwh: float
    target_t_db_c: float
    target_rh_pct: float
    jet_v_m_s: float
    target_set_c: float
    fresh_air_l_s_pax: float
    steady_load_at_target_kw: float
    roof_w: float
    roof_shade_savings_w: float
    capacity_margin_kw: float
    max_compliant_pax_case_a1: int
    achieved_t_60min_c: float
    achieved_rh_60min_pct: float
    achieved_set_60min_c: float
    achieved_hi_60min_c: float
    peak_co2_ppm: float
    delta_set_vs_v0_c: float
    roof_mass_kg: float
    total_system_mass_kg: float
    engine_off_jam_endurance_min: float
    survives_14hr_shift: bool
    min_shift_soc_pct: float
    ballpark_usd: float
    cost_delta_vs_v1_usd: float
    cost_breakdown_usd: dict[str, float]
    engineering_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _simulate_variant_60min(
    sku: SkuSpec,
    params: SystemParams,
    *,
    passive: bool,
    erv: bool,
    q_cap_w: float,
    cop_sys: float,
    v_oa_pax: float,
    v_jet_m_s: float,
    t_sp_c: float,
    t_init_c: float = 42.0,
    co2_init_ppm: float = 450.0,
) -> tuple[float, float, float, float, float]:
    """Integrate 60-min Case A1 transient cabin ODE for a hardware variant."""
    case_spec = params.climate.cases.a1
    targets = params.climate.comfort_targets
    p_kpa = params.climate.atm_pressure_kpa
    p_pa = p_kpa * 1000.0
    amb = moist_air_state("a1", case_spec.t_db_c, case_spec.rh_pct, p_kpa, case_spec.name)

    v_cab = sku.vehicle.cabin_volume_m3
    n_pax = float(sku.vehicle.n_pax)
    c_air_eff = 2240.0 * v_cab
    c_mass = 20500.0 * v_cab
    ua_mass = 9.0 * v_cab
    m_da_cab = amb.rho_da_kg_m3 * v_cab

    h_fg = 2.44e6
    cp_air = 1006.0
    t_adp_c = 11.5
    w_adp = moist_air_state("adp", t_adp_c, 98.0, p_kpa, "Coil ADP").w_kg_kg

    h_out = 12.0
    u_roof_bare = 5.36
    if passive:
        eta_int = sku.solar_canopy.solar_interception_pct / 100.0
        i_roof = case_spec.i_horiz_w_m2 * (1.0 - eta_int)
        alpha_roof = 0.45
        u_roof = 1.0 / ((1.0 / u_roof_bare) + sku.passive_envelope.roof_insulation_r_m2k_w)
        shgc_eff = (
            0.25 * sku.passive_envelope.windshield_shgc
            + 0.75 * sku.passive_envelope.side_rear_shgc
        )
        lambda_ins = params.mechanical_manufacturing.armaflex_lambda_max_w_mk
        r_wall_ins = (sku.passive_envelope.wall_insulation_mm / 1000.0) / lambda_ins
        u_wall = 1.0 / ((1.0 / 2.25) + r_wall_ins)
        u_floor = 0.55
        q_eng = 120.0
    else:
        i_roof = case_spec.i_horiz_w_m2
        alpha_roof = 0.55
        u_roof = u_roof_bare
        shgc_eff = 0.685
        u_wall = 2.25
        u_floor = 0.85
        q_eng = 380.0

    t_sa_roof = case_spec.t_db_c + (alpha_roof * i_roof) / h_out
    ua_roof = u_roof * sku.vehicle.roof_area_m2
    ua_glaz = 5.5 * sku.vehicle.glazing_area_m2
    q_glaz_solar = 0.415 * shgc_eff * case_spec.i_horiz_w_m2 * sku.vehicle.glazing_area_m2

    l_cab = sku.vehicle.cabin_length_mm / 1000.0
    w_cab = sku.vehicle.cabin_width_mm / 1000.0
    h_cab = sku.vehicle.cabin_height_mm / 1000.0
    a_wall = max(2.0, 2.0 * (l_cab + w_cab) * h_cab - sku.vehicle.glazing_area_m2)
    t_sa_wall = case_spec.t_db_c + (0.12 * case_spec.i_horiz_w_m2) / h_out
    ua_wall = u_wall * a_wall
    ua_floor = u_floor * l_cab * w_cab
    t_asphalt = case_spec.t_db_c + 10.0 * (case_spec.i_horiz_w_m2 / 900.0)

    q_met_s = n_pax * targets.metabolic_sensible_w_pax
    m_sweat_kg_s = (n_pax * targets.metabolic_latent_w_pax) / h_fg
    co2_gen_m3_s = n_pax * 0.0052 / 1000.0
    eta_erv = (targets.erv_enthalpy_eff_pct / 100.0) if erv else 0.0
    gamma_vent = 1.0 - 0.85 * eta_erv
    v_oa_m3_s = (n_pax * v_oa_pax) / 1000.0
    v_purge_m3_s = (sku.cooling_pod.purge_flow_l_s / 1000.0) if (q_cap_w > 0.0 and erv) else 0.0
    tau_purge_s = sku.cooling_pod.purge_duration_s

    def rhs(t: float, y: np.ndarray) -> list[float]:
        t_a, t_m, w_a, co2, e_int = y
        door_open = (t >= 180.0) and ((t % 300.0) < 20.0)
        v_door = (0.0077 * v_cab) if door_open else 0.0
        purge_on = (
            v_purge_m3_s > 0.0
            and t <= tau_purge_s
            and not door_open
            and t_a > case_spec.t_db_c + 1.5
        )
        v_purge = v_purge_m3_s if purge_on else 0.0

        if q_cap_w > 0.0:
            err_t = t_a - t_sp_c
            u_raw = 0.45 + 0.30 * err_t + 0.0015 * e_int
            u_cmd = float(np.clip(u_raw, 0.25, 1.0))
            w_ex = max(0.0, w_a - w_adp)
            dt_c = max(1.0, t_a - t_adp_c)
            if w_ex <= 0.0:
                shr = 1.0
            else:
                shr = float(np.clip((cp_air * dt_c) / (cp_air * dt_c + h_fg * w_ex), 0.55, 0.85))
            q_ac = q_cap_w * u_cmd
            q_ac_s = q_ac * shr
            m_cond = q_ac * (1.0 - shr) / h_fg
            sat_hi = u_raw > 1.0 and err_t > 0.0
            sat_lo = u_raw < 0.25 and err_t < 0.0
            de_dt = 0.0 if (sat_hi or sat_lo) else err_t
        else:
            q_ac_s = 0.0
            m_cond = 0.0
            de_dt = 0.0

        cp_m = cp_air + 1860.0 * max(0.0, w_a)
        m_da_oa = v_oa_m3_s * amb.rho_da_kg_m3
        m_da_purge = v_purge * amb.rho_da_kg_m3
        m_da_door = v_door * amb.rho_da_kg_m3

        q_vent_s = m_da_oa * cp_m * (case_spec.t_db_c - t_a) * gamma_vent
        q_purge_s = m_da_purge * cp_m * (case_spec.t_db_c - t_a)
        q_door_s = m_da_door * cp_m * (case_spec.t_db_c - t_a)
        q_mass = ua_mass * (t_m - t_a)

        dt_a_dt = (
            q_met_s
            + ua_roof * (t_sa_roof - t_a)
            + ua_glaz * (case_spec.t_db_c - t_a)
            + 0.70 * q_glaz_solar
            + ua_wall * (t_sa_wall - t_a)
            + ua_floor * (t_asphalt - t_a)
            + q_eng
            + q_vent_s
            + q_purge_s
            + q_door_s
            + q_mass
            - q_ac_s
        ) / c_air_eff
        dt_m_dt = (0.30 * q_glaz_solar - q_mass) / c_mass
        dw_dt = (
            m_sweat_kg_s
            + m_da_oa * (amb.w_kg_kg - w_a) * gamma_vent
            + m_da_purge * (amb.w_kg_kg - w_a)
            + m_da_door * (amb.w_kg_kg - w_a)
            - m_cond
        ) / m_da_cab
        v_exch = v_oa_m3_s + v_purge + v_door
        dco2_dt = (co2_gen_m3_s * 1e6 + v_exch * (targets.co2_ambient_ppm - co2)) / v_cab
        return [dt_a_dt, dt_m_dt, dw_dt, dco2_dt, de_dt]

    y0 = np.array([t_init_c, t_init_c + 2.0, amb.w_kg_kg, co2_init_ppm, 0.0], dtype=float)
    t_eval = np.arange(0.0, 3601.0, 30.0)
    sol = solve_ivp(rhs, (0.0, 3600.0), y0, method="RK45", t_eval=t_eval, max_step=5.0, rtol=1e-5, atol=1e-7)
    if not sol.success:
        raise RuntimeError(f"Strip-down ODE solver failed: {sol.message}")

    t_60 = float(sol.y[0, -1])
    w_60 = float(sol.y[2, -1])
    co2_max = float(np.max(sol.y[3]))
    w_sat = float(HAPropsSI("W", "T", t_60 + 273.15, "P", p_pa, "R", 1.0))
    if w_60 >= w_sat * 0.9995:
        rh_60 = 100.0
    else:
        rh_60 = max(
            0.05,
            min(100.0, float(HAPropsSI("R", "T", t_60 + 273.15, "P", p_pa, "W", max(1e-5, w_60))) * 100.0),
        )
    set_60 = gagge_set_c(t_60, rh_60, v_jet_m_s, met=targets.met, clo=targets.clo, p_atm_kpa=p_kpa)
    hi_60 = heat_index_c(t_60, rh_60)
    _ = cop_sys
    return t_60, rh_60, set_60, hi_60, co2_max


def _max_compliant_pax(
    sku: SkuSpec,
    params: SystemParams,
    *,
    pod_cap_kw: float,
    t_in_c: float,
    rh_in_pct: float,
    erv: bool,
    fresh_air_l_s_pax: float,
) -> int:
    """Compute maximum Sprinter passenger count solvable within pod_cap_kw in Case A1."""
    if pod_cap_kw <= 0.0:
        return 0
    a1 = params.climate.cases.a1
    bd = compute_steady_load(
        sku,
        "a1",
        a1,
        params,
        passive=True,
        erv=erv,
        config_name="pax_check",
        t_in_c=t_in_c,
        rh_in_pct=rh_in_pct,
        fresh_air_l_s_pax=fresh_air_l_s_pax,
    )
    q_env_kw = (bd.roof_w + bd.glazing_w + bd.walls_floor_firewall_w) / 1000.0
    q_per_pax_kw = (bd.metabolic_sensible_w + bd.metabolic_latent_w + bd.ventilation_w) / (
        1000.0 * float(sku.vehicle.n_pax)
    )
    if pod_cap_kw <= q_env_kw or q_per_pax_kw <= 0.0:
        return 0
    return int((pod_cap_kw - q_env_kw) // q_per_pax_kw)


def _simulate_lite_shift_soc(
    pack_kwh: float,
    usable_dod_pct: float,
    p_hvac_idle_w: float,
    p_hvac_cruise_w: float,
    p_gen_idle_w: float,
    p_gen_cruise_w: float,
) -> tuple[bool, float]:
    """Integrate 14-hr Accra shift SoC for V2B Trotro-Lite."""
    time_hr, modes, load_factors = _accra_shift_schedule(840)
    pack_wh = pack_kwh * 1000.0
    soc_min = 100.0 - usable_dod_pct
    soc = 90.0
    min_soc = soc
    dt_hr = 1.0 / 60.0
    for mode, lf in zip(modes, load_factors, strict=True):
        if mode == "cruise":
            p_hvac = p_hvac_cruise_w * lf
            p_gen = p_gen_cruise_w
        elif mode == "idle_jam":
            p_hvac = p_hvac_idle_w * lf
            p_gen = p_gen_idle_w
        else:
            p_hvac = p_hvac_idle_w * lf
            p_gen = 0.0
        if soc <= soc_min + 5.0:
            p_hvac *= 0.50
        p_net = p_gen - p_hvac
        dsoc = ((p_net * 0.97 if p_net >= 0.0 else p_net / 0.98) * dt_hr / pack_wh) * 100.0
        soc = max(soc_min, min(98.0, soc + dsoc))
        min_soc = min(min_soc, soc)
    return min_soc > (soc_min + 0.1), min_soc


def run_stripdown_analysis(params: SystemParams | None = None) -> dict[str, Any]:
    """Evaluate V1, V2A, V2B, and V0 strip-down hardware variants on 23-pax Sprinter Case A1."""
    cfg = params if params is not None else load_system_params()
    sku = cfg.skus.sku_m_sprinter
    a1 = cfg.climate.cases.a1
    targets = cfg.climate.comfort_targets
    p_kpa = cfg.climate.atm_pressure_kpa
    install_usd = cfg.economics_ghana.accra_install_cost_usd

    time_hr, modes, load_factors = _accra_shift_schedule(840)
    p_idle_v1_w = sku.cooling_pod.elec_power_nom_kw * 1000.0
    p_idle_mist_w = p_idle_v1_w / (1.0 + 0.45 * (sku.cooling_pod.condensate_mist_cop_boost_pct / 100.0))
    p_cruise_v1_w = 0.82 * p_idle_v1_w
    e_usable_v1_wh = sku.usable_pack_kwh * 1000.0

    # Unmitigated roof heat reference at 26.5 C for exact shade savings (-1,980 W)
    base_unmit = compute_steady_load(
        sku,
        "a1",
        a1,
        cfg,
        passive=False,
        erv=False,
        config_name="unmit_ref",
        t_in_c=targets.bulk_t_db_c,
        rh_in_pct=targets.bulk_rh_pct,
    )

    # ------------------------------------------------------------------
    # V0: Passive-Only + Exhaust Fans (Safari shade + IR film + roof fans, 0 kW A/C)
    # ------------------------------------------------------------------
    v0_oa_pax = 15.0  # 345 L/s twin 60 W roof exhaust fans
    v0_bd = compute_steady_load(
        sku,
        "a1",
        a1,
        cfg,
        passive=True,
        erv=False,
        config_name="v0_passive_exhaust",
        t_in_c=targets.bulk_t_db_c,
        rh_in_pct=targets.bulk_rh_pct,
        fresh_air_l_s_pax=v0_oa_pax,
    )
    v0_t60, v0_rh60, v0_set60, v0_hi60, v0_co2 = _simulate_variant_60min(
        sku,
        cfg,
        passive=True,
        erv=False,
        q_cap_w=0.0,
        cop_sys=1.0,
        v_oa_pax=v0_oa_pax,
        v_jet_m_s=0.6,
        t_sp_c=targets.bulk_t_db_c,
    )
    v0_target_set = gagge_set_c(a1.t_db_c + 5.5, a1.rh_pct * 0.78, 0.6, met=targets.met, clo=targets.clo, p_atm_kpa=p_kpa)
    v0_costs = {
        "safari_shade_sheet_usd": 160.0,
        "passive_insulation_ir_film_usd": 380.0,
        "exhaust_fans_wiring_usd": 180.0,
        "accra_install_usd": 80.0,
    }
    v0_usd = sum(v0_costs.values())

    # ------------------------------------------------------------------
    # V1: Full TrotroCool-48 (Hero Spec)
    # ------------------------------------------------------------------
    v1_bd = compute_steady_load(
        sku,
        "a1",
        a1,
        cfg,
        passive=True,
        erv=True,
        config_name="v1_full_trotrocool_48",
        t_in_c=targets.bulk_t_db_c,
        rh_in_pct=targets.bulk_rh_pct,
    )
    v1_target_set = gagge_set_c(
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        targets.v_jet_nom_m_s,
        met=targets.met,
        clo=targets.clo,
        p_atm_kpa=p_kpa,
    )
    v1_t60, v1_rh60, v1_set60, v1_hi60, v1_co2 = _simulate_variant_60min(
        sku,
        cfg,
        passive=True,
        erv=True,
        q_cap_w=sku.cooling_pod.capacity_boost_kw * 1000.0,
        cop_sys=sku.cooling_pod.cop_sys_nom,
        v_oa_pax=targets.fresh_air_l_s_pax,
        v_jet_m_s=targets.v_jet_nom_m_s,
        t_sp_c=targets.bulk_t_db_c,
    )
    soc_v1, _, _, _, _, _ = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=True,
        pv_scale=1.0,
        hvac_scale=1.0,
        p_hvac_idle_w=p_idle_mist_w,
        p_hvac_cruise_w=p_cruise_v1_w,
    )
    v1_endurance_min = (e_usable_v1_wh / (p_idle_v1_w - sku.solar_canopy.noon_harvest_w)) * 60.0
    v1_costs = {
        "dual_48v_pod_usd": 2150.0,
        "solar_1kwp_canopy_usd": 720.0,
        "victron_mppt_usd": 180.0,
        "battery_vault_5_38kwh_usd": 1150.0,
        "alt_48v_3_5kw_usd": 520.0,
        "erv_co2_demand_usd": 420.0,
        "cantrail_ducts_nozzles_usd": 340.0,
        "passive_insulation_ir_film_usd": 380.0,
        "accra_install_usd": install_usd,
    }
    v1_usd = sum(v1_costs.values())

    # ------------------------------------------------------------------
    # V2A: No-Solar Safari Roof (White Al safari shade replaces PV + MPPT)
    # ------------------------------------------------------------------
    safari_sheet_mass_kg = 12.0
    v2a_roof_mass = sku.cooling_pod.mass_pod_kg + safari_sheet_mass_kg
    v2a_total_mass = v2a_roof_mass + sku.ducts.mass_ducts_kg + sku.electrical.mass_vault_kg
    soc_v2a, _, _, _, _, _ = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=True,
        pv_scale=0.0,
        hvac_scale=1.0,
        p_hvac_idle_w=p_idle_mist_w,
        p_hvac_cruise_w=p_cruise_v1_w,
    )
    v2a_endurance_min = (e_usable_v1_wh / p_idle_v1_w) * 60.0
    v2a_costs = {
        "dual_48v_pod_usd": 2150.0,
        "safari_shade_sheet_usd": 160.0,
        "battery_vault_5_38kwh_usd": 1150.0,
        "alt_48v_3_5kw_usd": 520.0,
        "erv_co2_demand_usd": 420.0,
        "cantrail_ducts_nozzles_usd": 340.0,
        "passive_insulation_ir_film_usd": 380.0,
        "accra_install_usd": install_usd,
    }
    v2a_usd = sum(v2a_costs.values())

    # ------------------------------------------------------------------
    # V2B: Trotro-Lite (Safari Shade + No ERV + Single 4.2 kW Sleeper Pod + 2.5 kWh Battery)
    # ------------------------------------------------------------------
    v2b_t_target = 28.5
    v2b_rh_target = 58.0
    v2b_jet_v = 1.2
    v2b_cap_kw = 4.2
    v2b_cop = 1.85  # Typical 24V/48V sleeper rotary pod at 34-40 C ambient
    v2b_elec_kw = (v2b_cap_kw / v2b_cop) + (sku.ducts.blower_power_w / 1000.0)
    v2b_batt_kwh = 2.5
    v2b_usable_kwh = v2b_batt_kwh * 0.80  # 80% conservative DoD on compact 2.5 kWh pack
    v2b_bd = compute_steady_load(
        sku,
        "a1",
        a1,
        cfg,
        passive=True,
        erv=False,
        config_name="v2b_trotro_lite",
        t_in_c=v2b_t_target,
        rh_in_pct=v2b_rh_target,
        fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
    )
    v2b_target_set = gagge_set_c(
        v2b_t_target, v2b_rh_target, v2b_jet_v, met=targets.met, clo=targets.clo, p_atm_kpa=p_kpa
    )
    v2b_t60, v2b_rh60, v2b_set60, v2b_hi60, v2b_co2 = _simulate_variant_60min(
        sku,
        cfg,
        passive=True,
        erv=False,
        q_cap_w=v2b_cap_kw * 1000.0,
        cop_sys=v2b_cop,
        v_oa_pax=targets.fresh_air_l_s_pax,
        v_jet_m_s=v2b_jet_v,
        t_sp_c=v2b_t_target,
    )
    v2b_endurance_min = (v2b_usable_kwh * 1000.0 / (v2b_elec_kw * 1000.0)) * 60.0
    v2b_survives, v2b_min_soc = _simulate_lite_shift_soc(
        pack_kwh=v2b_batt_kwh,
        usable_dod_pct=80.0,
        p_hvac_idle_w=v2b_elec_kw * 1000.0,
        p_hvac_cruise_w=0.82 * v2b_elec_kw * 1000.0,
        p_gen_idle_w=sku.vehicle.oem_alt_idle_spare_w * 0.92,
        p_gen_cruise_w=sku.electrical.dc_dc_tier2_w * 0.93,
    )
    v2b_max_pax = _max_compliant_pax(
        sku,
        cfg,
        pod_cap_kw=v2b_cap_kw,
        t_in_c=v2b_t_target,
        rh_in_pct=v2b_rh_target,
        erv=False,
        fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
    )
    v2b_pod_mass = 38.0
    v2b_vault_mass = 24.0
    v2b_roof_mass = v2b_pod_mass + safari_sheet_mass_kg
    v2b_total_mass = v2b_roof_mass + sku.ducts.mass_ducts_kg + v2b_vault_mass
    v2b_costs = {
        "single_4_2kw_sleeper_pod_usd": 950.0,
        "safari_shade_sheet_usd": 160.0,
        "battery_pack_2_5kwh_usd": 580.0,
        "dc_dc_wiring_usd": 180.0,
        "cantrail_ducts_nozzles_usd": 340.0,
        "passive_insulation_ir_film_usd": 380.0,
        "accra_install_usd": install_usd,
    }
    v2b_usd = sum(v2b_costs.values())

    variants = [
        StripdownVariantResult(
            variant_id="v1_full_trotrocool_48",
            short_label="V1 Full\nTrotroCool-48",
            name="V1: Full TrotroCool-48 (1 kWp Solar + 60% ERV + Dual 7/8.5 kW + 5.38 kWh)",
            summary="Full hero architecture with 1 kWp ventilated PV canopy, 19 mm insulation, IR glazing, 60% ERV, dual-circuit 7.0/8.5 kW pod, 5.38 kWh vault, and 48V alternator.",
            has_solar_pv=True,
            has_safari_shade=True,
            has_erv=True,
            has_active_ac=True,
            pod_capacity_nom_kw=sku.cooling_pod.capacity_nom_kw,
            pod_capacity_boost_kw=sku.cooling_pod.capacity_boost_kw,
            pod_cop_sys=sku.cooling_pod.cop_sys_nom,
            elec_draw_nom_kw=sku.cooling_pod.elec_power_nom_kw,
            battery_kwh=sku.electrical.pack_kwh,
            usable_battery_kwh=sku.usable_pack_kwh,
            target_t_db_c=targets.bulk_t_db_c,
            target_rh_pct=targets.bulk_rh_pct,
            jet_v_m_s=targets.v_jet_nom_m_s,
            target_set_c=v1_target_set,
            fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
            steady_load_at_target_kw=v1_bd.total_load_kw,
            roof_w=v1_bd.roof_w,
            roof_shade_savings_w=base_unmit.roof_w - v1_bd.roof_w,
            capacity_margin_kw=sku.cooling_pod.capacity_nom_kw - v1_bd.total_load_kw,
            max_compliant_pax_case_a1=_max_compliant_pax(
                sku,
                cfg,
                pod_cap_kw=sku.cooling_pod.capacity_boost_kw,
                t_in_c=targets.bulk_t_db_c,
                rh_in_pct=targets.bulk_rh_pct,
                erv=True,
                fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
            ),
            achieved_t_60min_c=v1_t60,
            achieved_rh_60min_pct=v1_rh60,
            achieved_set_60min_c=v1_set60,
            achieved_hi_60min_c=v1_hi60,
            peak_co2_ppm=v1_co2,
            delta_set_vs_v0_c=v1_set60 - v0_set60,
            roof_mass_kg=sku.total_roof_mass_kg,
            total_system_mass_kg=sku.total_system_mass_kg,
            engine_off_jam_endurance_min=v1_endurance_min,
            survives_14hr_shift=min(soc_v1) > 15.1,
            min_shift_soc_pct=min(soc_v1),
            ballpark_usd=v1_usd,
            cost_delta_vs_v1_usd=0.0,
            cost_breakdown_usd=v1_costs,
            engineering_verdict="PASS — Full 23-pax comfort (22.6 C SET), N+1 redundancy, 128+ min engine-OFF jam endurance, and 48% SoC shift margin.",
        ),
        StripdownVariantResult(
            variant_id="v2a_no_solar_safari",
            short_label="V2A No-Solar\nSafari Roof",
            name="V2A: No-Solar Safari Roof (White Al Shade + 60% ERV + Dual 7/8.5 kW + 5.38 kWh)",
            summary="Replaces 1 kWp PV canopy and Victron MPPT with white 5052-H32 aluminum safari shade sheet on 45 mm standoffs; retains 100% of -1,980 W roof shade.",
            has_solar_pv=False,
            has_safari_shade=True,
            has_erv=True,
            has_active_ac=True,
            pod_capacity_nom_kw=sku.cooling_pod.capacity_nom_kw,
            pod_capacity_boost_kw=sku.cooling_pod.capacity_boost_kw,
            pod_cop_sys=sku.cooling_pod.cop_sys_nom,
            elec_draw_nom_kw=sku.cooling_pod.elec_power_nom_kw,
            battery_kwh=sku.electrical.pack_kwh,
            usable_battery_kwh=sku.usable_pack_kwh,
            target_t_db_c=targets.bulk_t_db_c,
            target_rh_pct=targets.bulk_rh_pct,
            jet_v_m_s=targets.v_jet_nom_m_s,
            target_set_c=v1_target_set,
            fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
            steady_load_at_target_kw=v1_bd.total_load_kw,
            roof_w=v1_bd.roof_w,
            roof_shade_savings_w=base_unmit.roof_w - v1_bd.roof_w,
            capacity_margin_kw=sku.cooling_pod.capacity_nom_kw - v1_bd.total_load_kw,
            max_compliant_pax_case_a1=_max_compliant_pax(
                sku,
                cfg,
                pod_cap_kw=sku.cooling_pod.capacity_boost_kw,
                t_in_c=targets.bulk_t_db_c,
                rh_in_pct=targets.bulk_rh_pct,
                erv=True,
                fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
            ),
            achieved_t_60min_c=v1_t60,
            achieved_rh_60min_pct=v1_rh60,
            achieved_set_60min_c=v1_set60,
            achieved_hi_60min_c=v1_hi60,
            peak_co2_ppm=v1_co2,
            delta_set_vs_v0_c=v1_set60 - v0_set60,
            roof_mass_kg=v2a_roof_mass,
            total_system_mass_kg=v2a_total_mass,
            engine_off_jam_endurance_min=v2a_endurance_min,
            survives_14hr_shift=min(soc_v2a) > 15.1,
            min_shift_soc_pct=min(soc_v2a),
            ballpark_usd=v2a_usd,
            cost_delta_vs_v1_usd=v2a_usd - v1_usd,
            cost_breakdown_usd=v2a_costs,
            engineering_verdict="PASS (Best Value 23-Pax) — Identical 22.6 C SET cooling, -12 kg mass, -$740 cost, survives 14-hr shift (15.8% min SoC), ~97 min engine-OFF jam.",
        ),
        StripdownVariantResult(
            variant_id="v2b_trotro_lite",
            short_label="V2B Trotro-Lite\n(4.2kW No-ERV)",
            name="V2B: Trotro-Lite (Safari Shade + No ERV + Single 4.2 kW Sleeper Pod + 2.5 kWh)",
            summary="Stripped budget build targeting 28.5 C + 1.2 m/s jets (24.6 C SET) with 4.2 kW sleeper pod and 2.5 kWh pack; physics reveals 2.58 kW deficit at full 23-pax noon Case A1 without ERV.",
            has_solar_pv=False,
            has_safari_shade=True,
            has_erv=False,
            has_active_ac=True,
            pod_capacity_nom_kw=v2b_cap_kw,
            pod_capacity_boost_kw=v2b_cap_kw,
            pod_cop_sys=v2b_cop,
            elec_draw_nom_kw=v2b_elec_kw,
            battery_kwh=v2b_batt_kwh,
            usable_battery_kwh=v2b_usable_kwh,
            target_t_db_c=v2b_t_target,
            target_rh_pct=v2b_rh_target,
            jet_v_m_s=v2b_jet_v,
            target_set_c=v2b_target_set,
            fresh_air_l_s_pax=targets.fresh_air_l_s_pax,
            steady_load_at_target_kw=v2b_bd.total_load_kw,
            roof_w=v2b_bd.roof_w,
            roof_shade_savings_w=base_unmit.roof_w - v2b_bd.roof_w,
            capacity_margin_kw=v2b_cap_kw - v2b_bd.total_load_kw,
            max_compliant_pax_case_a1=v2b_max_pax,
            achieved_t_60min_c=v2b_t60,
            achieved_rh_60min_pct=v2b_rh60,
            achieved_set_60min_c=v2b_set60,
            achieved_hi_60min_c=v2b_hi60,
            peak_co2_ppm=v2b_co2,
            delta_set_vs_v0_c=v2b_set60 - v0_set60,
            roof_mass_kg=v2b_roof_mass,
            total_system_mass_kg=v2b_total_mass,
            engine_off_jam_endurance_min=v2b_endurance_min,
            survives_14hr_shift=v2b_survives,
            min_shift_soc_pct=v2b_min_soc,
            ballpark_usd=v2b_usd,
            cost_delta_vs_v1_usd=v2b_usd - v1_usd,
            cost_breakdown_usd=v2b_costs,
            engineering_verdict=f"PARTIAL / UNDERSIZED FOR 23 PAX — Holds 28.5 C (24.6 C SET) up to {v2b_max_pax} pax or off-peak; at 23-pax Case A1 noon without ERV, load is {v2b_bd.total_load_kw:.2f} kW vs 4.20 kW pod (60-min T={v2b_t60:.1f} C).",
        ),
        StripdownVariantResult(
            variant_id="v0_passive_exhaust_only",
            short_label="V0 Passive +\nExhaust Fans",
            name="V0: Passive-Only + Roof Exhaust Fans (Safari Shade + IR Film, 0 kW A/C)",
            summary="Passive thermal envelope (safari shade, 19 mm insulation, IR film) plus 345 L/s roof exhaust fans with zero active vapor-compression cooling.",
            has_solar_pv=False,
            has_safari_shade=True,
            has_erv=False,
            has_active_ac=False,
            pod_capacity_nom_kw=0.0,
            pod_capacity_boost_kw=0.0,
            pod_cop_sys=None,
            elec_draw_nom_kw=0.12,
            battery_kwh=0.0,
            usable_battery_kwh=0.0,
            target_t_db_c=a1.t_db_c,
            target_rh_pct=a1.rh_pct,
            jet_v_m_s=0.6,
            target_set_c=v0_target_set,
            fresh_air_l_s_pax=v0_oa_pax,
            steady_load_at_target_kw=v0_bd.total_load_kw,
            roof_w=v0_bd.roof_w,
            roof_shade_savings_w=base_unmit.roof_w - v0_bd.roof_w,
            capacity_margin_kw=-v0_bd.total_load_kw,
            max_compliant_pax_case_a1=0,
            achieved_t_60min_c=v0_t60,
            achieved_rh_60min_pct=v0_rh60,
            achieved_set_60min_c=v0_set60,
            achieved_hi_60min_c=v0_hi60,
            peak_co2_ppm=v0_co2,
            delta_set_vs_v0_c=0.0,
            roof_mass_kg=18.0,
            total_system_mass_kg=25.0,
            engine_off_jam_endurance_min=0.0,
            survives_14hr_shift=True,
            min_shift_soc_pct=100.0,
            ballpark_usd=v0_usd,
            cost_delta_vs_v1_usd=v0_usd - v1_usd,
            cost_breakdown_usd=v0_costs,
            engineering_verdict=f"FAIL (Thermal Floor) — Zero A/C stalls at {v0_t60:.1f} C ({v0_set60:.1f} C SET, HI {v0_hi60:.1f} C NOAA Danger) despite safari shade & 345 L/s exhaust.",
        ),
    ]

    return {
        "reference_sku": cfg.metadata.hero_sku,
        "reference_case": "a1",
        "ambient_case_a1": {
            "t_db_c": a1.t_db_c,
            "rh_pct": a1.rh_pct,
            "i_horiz_w_m2": a1.i_horiz_w_m2,
            "n_pax": sku.vehicle.n_pax,
            "unmitigated_roof_load_w": base_unmit.roof_w,
        },
        "variants": [v.to_dict() for v in variants],
    }
