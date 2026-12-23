"""Feature F05: Coupled 6-State 60-Min Transient Cabin Pull-Down, Door-Stops & CO2 ODE Solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from sim.psychrometrics import (
    PsychrometricsResult,
    gagge_set_c,
    heat_index_c,
    moist_air_state,
    run_psychrometrics,
)
from sim.thermal_load import ThermalLoadResult, run_thermal_load
from spec.schema import ClimateCaseSpec, SkuSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class TransientScenarioResult:
    """60-minute transient cabin ODE simulation output for one scenario."""

    scenario_id: str
    sku_code: str
    case_id: str
    t_s: list[float]
    time_min: list[float]
    t_air_c: list[float]
    t_mass_c: list[float]
    rh_pct: list[float]
    hi_c: list[float]
    set_jet_c: list[float]
    co2_ppm: list[float]
    q_ac_kw: list[float]
    p_elec_kw: list[float]
    condensate_rate_l_hr_series: list[float]
    condensate_cum_l: list[float]
    t_0_c: float
    t_2min_c: float
    t_10min_c: float
    t_15min_c: float
    t_60min_c: float
    rh_60min_pct: float
    set_15min_c: float
    set_60min_c: float
    co2_max_ppm: float
    condensate_rate_l_hr: float
    total_condensate_l: float
    mist_cop_boost_pct: float
    coil_temp_min_c: float
    purge_interlock_closed_below_amb: bool
    purge_damper_interlock_ok: bool
    purge_stopped_s: float

    def to_summary_series(self) -> dict[str, Any]:
        return {
            "t_cabin_c": self.t_air_c,
            "t_seats_c": self.t_mass_c,
            "rh_pct": self.rh_pct,
            "set_eff_c": self.set_jet_c,
            "hi_c": self.hi_c,
            "co2_ppm": self.co2_ppm,
            "condensate_l_hr": self.condensate_rate_l_hr_series,
            "condensate_cum_l": self.condensate_cum_l,
            "q_cooling_kw": self.q_ac_kw,
            "p_elec_kw": self.p_elec_kw,
        }


@dataclass(frozen=True)
class TransientCabinResult:
    """Complete F05 transient simulation suite across SKUs and Accra Cases A1/A2."""

    skus: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"skus": self.skus}


def simulate_transient_scenario(
    sku: SkuSpec,
    case_id: str,
    case_spec: ClimateCaseSpec,
    params: SystemParams,
    *,
    scenario_id: str,
    active_ac: bool,
    passive: bool,
    erv: bool,
    use_purge: bool = True,
    door_stops: bool = True,
    n_active_circuits: int | None = None,
    fault_time_s: float | None = None,
    fault_circuits: int = 1,
    t_init_c: float = 42.0,
    t_mass_init_c: float = 44.0,
    co2_init_ppm: float = 450.0,
    recirc_only: bool = False,
    t_end_s: float = 3600.0,
    dt_eval_s: float = 30.0,
) -> TransientScenarioResult:
    """Integrate the 6-state cabin thermal, moisture, CO2, PI, and condensate ODE."""
    targets = params.climate.comfort_targets
    p_kpa = params.climate.atm_pressure_kpa
    amb = moist_air_state(case_id, case_spec.t_db_c, case_spec.rh_pct, p_kpa, case_spec.name)

    v_cab = sku.vehicle.cabin_volume_m3
    n_pax = float(sku.vehicle.n_pax)
    c_air_eff = 2240.0 * v_cab
    c_mass = 20500.0 * v_cab
    ua_mass = 9.0 * v_cab
    m_da_cab = amb.rho_da_kg_m3 * v_cab

    h_fg = 2.44e6  # J/kg latent heat of vaporization at ~25 C
    cp_air = 1006.0
    t_adp_c = 11.5
    adp_state = moist_air_state("adp", t_adp_c, 98.0, p_kpa, "Coil ADP")
    w_adp = adp_state.w_kg_kg
    t_adp_fault_c = 15.0
    adp_fault_state = moist_air_state("adp_fault", t_adp_fault_c, 98.0, p_kpa, "Coil ADP N+1")
    w_adp_fault = adp_fault_state.w_kg_kg

    # Envelope parameters synchronized with F03 thermal_load.py
    h_out = 12.0
    u_roof_bare = 5.36
    if passive:
        eta_int = sku.solar_canopy.solar_interception_pct / 100.0
        i_roof = case_spec.i_horiz_w_m2 * (1.0 - eta_int)
        alpha_roof = 0.45
        u_roof = 1.0 / ((1.0 / u_roof_bare) + sku.passive_envelope.roof_insulation_r_m2k_w)
    else:
        i_roof = case_spec.i_horiz_w_m2
        alpha_roof = 0.55
        u_roof = u_roof_bare
    t_sa_roof = case_spec.t_db_c + (alpha_roof * i_roof) / h_out
    ua_roof = u_roof * sku.vehicle.roof_area_m2

    u_glass = 5.5
    f_orient = 0.415
    if passive:
        shgc_eff = (
            0.25 * sku.passive_envelope.windshield_shgc
            + 0.75 * sku.passive_envelope.side_rear_shgc
        )
    else:
        shgc_eff = 0.685
    ua_glaz = u_glass * sku.vehicle.glazing_area_m2
    q_glaz_solar = f_orient * shgc_eff * case_spec.i_horiz_w_m2 * sku.vehicle.glazing_area_m2

    l_cab = sku.vehicle.cabin_length_mm / 1000.0
    w_cab = sku.vehicle.cabin_width_mm / 1000.0
    h_cab = sku.vehicle.cabin_height_mm / 1000.0
    a_wall = max(2.0, 2.0 * (l_cab + w_cab) * h_cab - sku.vehicle.glazing_area_m2)
    t_sa_wall = case_spec.t_db_c + (0.12 * case_spec.i_horiz_w_m2) / h_out
    u_wall_bare = 2.25
    if passive:
        lambda_ins = params.mechanical_manufacturing.armaflex_lambda_max_w_mk
        r_wall_ins = (sku.passive_envelope.wall_insulation_mm / 1000.0) / lambda_ins
        u_wall = 1.0 / ((1.0 / u_wall_bare) + r_wall_ins)
    else:
        u_wall = u_wall_bare
    ua_wall = u_wall * a_wall

    a_floor = l_cab * w_cab
    t_asphalt = case_spec.t_db_c + 10.0 * (case_spec.i_horiz_w_m2 / 900.0)
    u_floor = 0.55 if passive else 0.85
    ua_floor = u_floor * a_floor

    q_eng = (120.0 if (passive and sku.passive_envelope.firewall_blanket_present) else 380.0) * (
        (n_pax / 23.0) ** 0.35
    )
    q_met_s = n_pax * targets.metabolic_sensible_w_pax
    m_sweat_kg_s = (n_pax * targets.metabolic_latent_w_pax) / h_fg
    co2_gen_m3_s = n_pax * 0.0052 / 1000.0

    t_sp = 28.5 if sku.cooling_pod.capacity_nom_kw < 5.0 else targets.bulk_t_db_c
    v_oa_nom_m3_s = n_pax * targets.fresh_air_l_s_pax / 1000.0
    v_purge_m3_s = sku.cooling_pod.purge_flow_l_s / 1000.0
    tau_purge_s = sku.cooling_pod.purge_duration_s
    eta_erv = (targets.erv_enthalpy_eff_pct / 100.0) if erv else 0.0
    f_erv = 0.85

    n_circ_init = sku.cooling_pod.n_circuits if n_active_circuits is None else n_active_circuits
    cond_nom_l_hr = 0.5 * (sku.cooling_pod.condensate_min_l_hr + sku.cooling_pod.condensate_max_l_hr)
    mist_max_boost = sku.cooling_pod.condensate_mist_cop_boost_pct / 100.0

    def _instantaneous_controls(t: float, y: np.ndarray) -> dict[str, float]:
        t_a, t_m, w_a, co2, e_int, _m_cond = y
        door_open = door_stops and (t >= 180.0) and ((t % 300.0) < 20.0)

        # CO2-demand ERV staging
        is_faulted = fault_time_s is not None and t >= fault_time_s
        n_circ_now = fault_circuits if is_faulted else n_circ_init

        if recirc_only:
            v_oa = 0.12 * v_oa_nom_m3_s
            gamma_vent = 1.0
        elif is_faulted:
            # EN 14750 extreme-heat trim (2.22 L/s/pax) during N+1 fault
            v_oa = n_pax * 2.22 / 1000.0
            gamma_vent = 1.0 - f_erv * eta_erv
        else:
            if co2 < targets.co2_purge_trigger_ppm:
                v_oa = 0.70 * v_oa_nom_m3_s
            elif co2 <= targets.co2_max_ppm:
                v_oa = 1.00 * v_oa_nom_m3_s
            elif co2 <= targets.co2_fail_open_ppm:
                v_oa = 1.15 * v_oa_nom_m3_s
            else:
                v_oa = 1.35 * v_oa_nom_m3_s
            gamma_vent = 1.0 if (co2 > targets.co2_fail_open_ppm and t_a > case_spec.t_db_c) else (
                1.0 - f_erv * eta_erv
            )

        purge_active = (
            use_purge
            and passive
            and active_ac
            and (t <= tau_purge_s)
            and (not door_open)
            and (t_a > case_spec.t_db_c + 1.5)
        )
        v_purge = v_purge_m3_s if purge_active else 0.0
        v_door = (0.0077 * v_cab) if door_open else 0.0
        if not active_ac and not passive:
            # Cracked windows in uncooled baseline trotro
            v_door += 0.004 * v_cab

        # Dual-circuit PI controller + condensate mist-slinger boost
        if active_ac:
            q_cap_base_w = (
                sku.cooling_pod.capacity_boost_kw * 1000.0 * (n_circ_now / sku.cooling_pod.n_circuits)
            )
            err_t = t_a - t_sp
            u_raw = 0.45 + 0.30 * err_t + 0.0015 * e_int
            u_cmd = float(np.clip(u_raw, 0.25, 1.0))

            t_adp_eff = t_adp_fault_c if is_faulted else t_adp_c
            w_adp_eff = w_adp_fault if is_faulted else w_adp
            w_excess = max(0.0, w_a - w_adp_eff)
            dt_coil = max(1.0, t_a - t_adp_eff)
            if w_excess <= 0.0:
                shr_coil = 1.0
            else:
                shr_coil = float(
                    np.clip(
                        (cp_air * dt_coil) / (cp_air * dt_coil + h_fg * w_excess),
                        0.55,
                        0.85,
                    )
                )

            # Anti-icing thermostat cutout floor (>= 2.0 C minimum coil surface temp)
            t_coil_c = max(2.0, t_adp_eff - 6.5 * u_cmd)

            # Preliminary condensate rate for mist-slinger feedback
            q_prelim_w = q_cap_base_w * u_cmd
            m_cond_prelim_l_hr = (q_prelim_w * (1.0 - shr_coil) / h_fg) * 3600.0
            if m_cond_prelim_l_hr > 1.0 and passive:
                mist_boost = min(
                    0.12,
                    mist_max_boost * (m_cond_prelim_l_hr / max(0.5, cond_nom_l_hr)),
                )
            else:
                mist_boost = 0.0

            # In single-circuit or N+1 faulted mode, full condenser airflow + mist-slinger
            # condenser precooling boost remaining circuit capacity
            unloading_gain = 0.12 if is_faulted else 0.0
            q_cap_eff_w = (
                q_cap_base_w * (1.0 + mist_boost + unloading_gain)
                if (is_faulted or sku.cooling_pod.n_circuits == 1)
                else q_cap_base_w
            )
            q_ac_w = q_cap_eff_w * u_cmd
            q_ac_s_w = q_ac_w * shr_coil
            m_cond_kg_s = (q_ac_w * (1.0 - shr_coil)) / h_fg
            cop_eff = sku.cooling_pod.cop_sys_nom * (1.0 + mist_boost)
            p_elec_w = q_ac_w / cop_eff
        else:
            u_raw = 0.0
            u_cmd = 0.0
            q_ac_w = 0.0
            q_ac_s_w = 0.0
            m_cond_kg_s = 0.0
            mist_boost = 0.0
            p_elec_w = 0.0
            t_coil_c = t_a

        return {
            "v_oa": v_oa,
            "gamma_vent": gamma_vent,
            "v_purge": v_purge,
            "v_door": v_door,
            "u_raw": u_raw,
            "u_cmd": u_cmd,
            "q_ac_w": q_ac_w,
            "q_ac_s_w": q_ac_s_w,
            "m_cond_kg_s": m_cond_kg_s,
            "mist_boost": mist_boost,
            "p_elec_w": p_elec_w,
            "t_coil_c": t_coil_c,
        }

    def rhs(t: float, y: np.ndarray) -> list[float]:
        t_a, t_m, w_a, co2, _e_int, _m_cond = y
        ctrl = _instantaneous_controls(t, y)

        q_roof = ua_roof * (t_sa_roof - t_a)
        q_glaz_cond = ua_glaz * (case_spec.t_db_c - t_a)
        q_wall = ua_wall * (t_sa_wall - t_a)
        q_floor = ua_floor * (t_asphalt - t_a)

        # 70% of glazing solar heats air/fast surfaces, 30% heats interior seat thermal mass
        q_solar_to_air = 0.70 * q_glaz_solar
        q_solar_to_mass = 0.30 * q_glaz_solar

        cp_m = cp_air + 1860.0 * max(0.0, w_a)
        m_da_oa = ctrl["v_oa"] * amb.rho_da_kg_m3
        m_da_purge = ctrl["v_purge"] * amb.rho_da_kg_m3
        m_da_door = ctrl["v_door"] * amb.rho_da_kg_m3

        q_vent_s = m_da_oa * cp_m * (case_spec.t_db_c - t_a) * ctrl["gamma_vent"]
        q_purge_s = m_da_purge * cp_m * (case_spec.t_db_c - t_a)
        q_door_s = m_da_door * cp_m * (case_spec.t_db_c - t_a)

        q_mass_to_air = ua_mass * (t_m - t_a)

        dt_a_dt = (
            q_met_s
            + q_roof
            + q_glaz_cond
            + q_solar_to_air
            + q_wall
            + q_floor
            + q_eng
            + q_vent_s
            + q_purge_s
            + q_door_s
            + q_mass_to_air
            - ctrl["q_ac_s_w"]
        ) / c_air_eff

        dt_m_dt = (q_solar_to_mass - q_mass_to_air) / c_mass

        dw_dt = (
            m_sweat_kg_s
            + m_da_oa * (amb.w_kg_kg - w_a) * ctrl["gamma_vent"]
            + m_da_purge * (amb.w_kg_kg - w_a)
            + m_da_door * (amb.w_kg_kg - w_a)
            - ctrl["m_cond_kg_s"]
        ) / m_da_cab

        v_exch_co2 = ctrl["v_oa"] + ctrl["v_purge"] + ctrl["v_door"]
        dco2_dt = (
            co2_gen_m3_s * 1e6 + v_exch_co2 * (targets.co2_ambient_ppm - co2)
        ) / v_cab

        # Conditional integration anti-windup for PI
        err_t = t_a - t_sp
        saturated_high = ctrl["u_raw"] > 1.0 and err_t > 0.0
        saturated_low = ctrl["u_raw"] < 0.25 and err_t < 0.0
        de_int_dt = 0.0 if (not active_ac or saturated_high or saturated_low) else err_t

        dm_cond_dt = ctrl["m_cond_kg_s"]
        return [dt_a_dt, dt_m_dt, dw_dt, dco2_dt, de_int_dt, dm_cond_dt]

    t_eval = np.arange(0.0, t_end_s + 0.5 * dt_eval_s, dt_eval_s)
    y0 = np.array(
        [t_init_c, t_mass_init_c, amb.w_kg_kg, co2_init_ppm, 0.0, 0.0],
        dtype=float,
    )
    sol = solve_ivp(
        rhs,
        (0.0, t_end_s),
        y0,
        method="RK45",
        t_eval=t_eval,
        max_step=5.0,
        rtol=1e-5,
        atol=1e-7,
    )
    if not sol.success:
        raise RuntimeError(f"Transient ODE solver failed for {scenario_id}: {sol.message}")

    t_arr = sol.t.tolist()
    t_air_arr = sol.y[0].tolist()
    t_mass_arr = sol.y[1].tolist()
    w_arr = sol.y[2].tolist()
    co2_arr = sol.y[3].tolist()
    m_cond_arr = sol.y[5].tolist()

    rh_arr: list[float] = []
    hi_arr: list[float] = []
    set_jet_arr: list[float] = []
    q_ac_kw_arr: list[float] = []
    p_elec_kw_arr: list[float] = []
    cond_rate_arr: list[float] = []
    mist_boost_arr: list[float] = []
    coil_temp_arr: list[float] = []
    v_purge_arr: list[float] = []

    from CoolProp.CoolProp import HAPropsSI

    p_pa = p_kpa * 1000.0
    for idx, t_val in enumerate(t_arr):
        y_col = sol.y[:, idx]
        ctrl = _instantaneous_controls(t_val, y_col)
        is_fault_step = fault_time_s is not None and t_val >= fault_time_s
        v_jet = (
            targets.v_jet_max_m_s
            if (active_ac and is_fault_step)
            else (targets.v_jet_nom_m_s if active_ac else 0.15)
        )
        t_c_i = t_air_arr[idx]
        t_k_i = t_c_i + 273.15
        w_sat_i = float(HAPropsSI("W", "T", t_k_i, "P", p_pa, "R", 1.0))
        if w_arr[idx] >= w_sat_i * 0.9995:
            rh_pct_i = 100.0
        else:
            rh_pct_i = max(
                0.05,
                min(100.0, float(HAPropsSI("R", "T", t_k_i, "P", p_pa, "W", max(1e-5, w_arr[idx]))) * 100.0),
            )
        rh_arr.append(rh_pct_i)
        hi_arr.append(heat_index_c(t_c_i, rh_pct_i))
        set_jet_arr.append(
            gagge_set_c(
                t_c_i,
                rh_pct_i,
                v_jet,
                met=targets.met,
                clo=targets.clo,
                p_atm_kpa=p_kpa,
            )
        )
        q_ac_kw_arr.append(ctrl["q_ac_w"] / 1000.0)
        p_elec_kw_arr.append(ctrl["p_elec_w"] / 1000.0)
        cond_rate_arr.append(ctrl["m_cond_kg_s"] * 3600.0)
        mist_boost_arr.append(ctrl["mist_boost"] * 100.0)
        coil_temp_arr.append(ctrl["t_coil_c"])
        v_purge_arr.append(ctrl["v_purge"])

    def _interp(target_s: float, series: list[float]) -> float:
        return float(np.interp(target_s, t_arr, series))

    # Mean condensate rate over the 1-hour run (L/hr) and steady mist-slinger COP boost
    mean_cond_rate = m_cond_arr[-1] / (t_end_s / 3600.0)
    tail_boost = [b for t_v, b in zip(t_arr, mist_boost_arr, strict=True) if t_v >= 2700.0]
    steady_mist_boost = float(np.mean(tail_boost)) if tail_boost else mist_boost_arr[-1]
    coil_min_c = min(coil_temp_arr)
    purge_closed_below_amb = all(
        v_p == 0.0
        for t_c_i, v_p in zip(t_air_arr, v_purge_arr, strict=True)
        if t_c_i <= case_spec.t_db_c + 1.5
    )
    active_purge_times = [t_v for t_v, v_p in zip(t_arr, v_purge_arr, strict=True) if v_p > 0.0]
    purge_stopped_s = (
        min(tau_purge_s, active_purge_times[-1]) if active_purge_times else 0.0
    )

    return TransientScenarioResult(
        scenario_id=scenario_id,
        sku_code=sku.sku_code,
        case_id=case_id,
        t_s=t_arr,
        time_min=[t_v / 60.0 for t_v in t_arr],
        t_air_c=t_air_arr,
        t_mass_c=t_mass_arr,
        rh_pct=rh_arr,
        hi_c=hi_arr,
        set_jet_c=set_jet_arr,
        co2_ppm=co2_arr,
        q_ac_kw=q_ac_kw_arr,
        p_elec_kw=p_elec_kw_arr,
        condensate_rate_l_hr_series=cond_rate_arr,
        condensate_cum_l=m_cond_arr,
        t_0_c=t_air_arr[0],
        t_2min_c=_interp(120.0, t_air_arr),
        t_10min_c=_interp(600.0, t_air_arr),
        t_15min_c=_interp(900.0, t_air_arr),
        t_60min_c=t_air_arr[-1],
        rh_60min_pct=rh_arr[-1],
        set_15min_c=_interp(900.0, set_jet_arr),
        set_60min_c=set_jet_arr[-1],
        co2_max_ppm=max(co2_arr),
        condensate_rate_l_hr=mean_cond_rate,
        total_condensate_l=m_cond_arr[-1],
        mist_cop_boost_pct=steady_mist_boost,
        coil_temp_min_c=coil_min_c,
        purge_interlock_closed_below_amb=purge_closed_below_amb,
        purge_damper_interlock_ok=purge_closed_below_amb,
        purge_stopped_s=purge_stopped_s,
    )


def run_transient_cabin(
    params: SystemParams | None = None,
    psychro: PsychrometricsResult | None = None,
    thermal: ThermalLoadResult | None = None,
) -> TransientCabinResult:
    """Execute F05 60-min transient ODE suite for all 3 SKUs across Cases A1 and A2."""
    cfg = params if params is not None else load_system_params()
    if psychro is None:
        _ = run_psychrometrics(cfg)
    if thermal is None:
        _ = run_thermal_load(cfg)

    sku_map = {
        "sku_m_sprinter": cfg.skus.sku_m_sprinter,
        "sku_l_coaster": cfg.skus.sku_l_coaster,
        "sku_s_hiace": cfg.skus.sku_s_hiace,
    }
    cases = {
        "a1": cfg.climate.cases.a1,
        "a2": cfg.climate.cases.a2,
    }

    skus_out: dict[str, Any] = {}
    for sku_key, sku in sku_map.items():
        sku_entry: dict[str, Any] = {}
        for case_id, cspec in cases.items():
            uncooled = simulate_transient_scenario(
                sku,
                case_id,
                cspec,
                cfg,
                scenario_id="uncooled",
                active_ac=False,
                passive=False,
                erv=False,
                use_purge=False,
                door_stops=True,
            )
            active_only = simulate_transient_scenario(
                sku,
                case_id,
                cspec,
                cfg,
                scenario_id="active_no_passive",
                active_ac=True,
                passive=False,
                erv=False,
                use_purge=False,
                door_stops=True,
            )
            tc48 = simulate_transient_scenario(
                sku,
                case_id,
                cspec,
                cfg,
                scenario_id="trotrocool_48",
                active_ac=True,
                passive=True,
                erv=True,
                use_purge=True,
                door_stops=True,
            )

            case_dict: dict[str, Any] = {
                "time_min": tc48.time_min,
                "uncooled": uncooled.to_summary_series(),
                "active_no_passive": active_only.to_summary_series(),
                "trotrocool_48": tc48.to_summary_series(),
                "metrics": {
                    "t_0_c": tc48.t_0_c,
                    "t_2min_post_purge_c": tc48.t_2min_c,
                    "t_10min_c": tc48.t_10min_c,
                    "t_15min_c": tc48.t_15min_c,
                    "t_60min_c": tc48.t_60min_c,
                    "rh_60min_pct": tc48.rh_60min_pct,
                    "set_15min_c": tc48.set_15min_c,
                    "set_60min_c": tc48.set_60min_c,
                    "peak_co2_ppm": tc48.co2_max_ppm,
                    "steady_condensate_l_hr": tc48.condensate_rate_l_hr,
                    "total_condensate_l": tc48.total_condensate_l,
                    "mist_cop_boost_pct": tc48.mist_cop_boost_pct,
                    "coil_temp_min_c": tc48.coil_temp_min_c,
                    "purge_interlock_closed_below_amb": tc48.purge_interlock_closed_below_amb,
                    "purge_damper_interlock_ok": tc48.purge_damper_interlock_ok,
                    "purge_stopped_s": tc48.purge_stopped_s,
                    "uncooled_t_60min_c": uncooled.t_60min_c,
                    "active_only_t_60min_c": active_only.t_60min_c,
                },
            }

            if case_id == "a1":
                sku_entry["door_opening"] = {
                    "door_interval_s": 300.0,
                    "door_duration_s": 20.0,
                    "door_start_s": 180.0,
                    "t_15min_c": tc48.t_15min_c,
                    "t_60min_c": tc48.t_60min_c,
                    "set_60min_c": tc48.set_60min_c,
                    "rh_60min_pct": tc48.rh_60min_pct,
                    "peak_co2_ppm": tc48.co2_max_ppm,
                }

            if sku.cooling_pod.n_circuits == 2:
                fault = simulate_transient_scenario(
                    sku,
                    case_id,
                    cspec,
                    cfg,
                    scenario_id="n_plus_1_fault",
                    active_ac=True,
                    passive=True,
                    erv=True,
                    use_purge=False,
                    door_stops=True,
                    n_active_circuits=2,
                    fault_time_s=1800.0,
                    fault_circuits=1,
                    t_init_c=cfg.climate.comfort_targets.bulk_t_db_c,
                    t_mass_init_c=cfg.climate.comfort_targets.bulk_t_db_c + 1.5,
                    co2_init_ppm=1600.0,
                )
                case_dict["n_plus_1_fault"] = fault.to_summary_series()
                case_dict["metrics"]["n_plus_1_fault_t_60min_c"] = fault.t_60min_c
                case_dict["metrics"]["n_plus_1_fault_set_60min_c"] = fault.set_60min_c
                case_dict["metrics"]["n_plus_1_fault_co2_max_ppm"] = fault.co2_max_ppm

            if sku_key == cfg.metadata.hero_sku and case_id == "a1":
                recirc = simulate_transient_scenario(
                    sku,
                    case_id,
                    cspec,
                    cfg,
                    scenario_id="sealed_recirc",
                    active_ac=True,
                    passive=True,
                    erv=False,
                    use_purge=False,
                    door_stops=False,
                    recirc_only=True,
                )
                case_dict["sealed_recirc"] = recirc.to_summary_series()
                case_dict["metrics"]["sealed_recirc_peak_co2_ppm"] = recirc.co2_max_ppm

            sku_entry[f"case_{case_id}"] = case_dict

        skus_out[sku_key] = sku_entry

    return TransientCabinResult(skus=skus_out)
