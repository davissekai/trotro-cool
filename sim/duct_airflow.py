"""Feature F06: Dual-Rail Cantrail Duct Network, Jet Entrainment & Blower Matching."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from CoolProp.CoolProp import HAPropsSI

from sim.psychrometrics import PsychrometricsResult, run_psychrometrics
from spec.schema import SkuSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class RailSolveOutput:
    """Solved 1D Darcy-Weisbach + static-regain pressure and nozzle flow profile."""

    mode: str
    ps_inlet_pa: float
    ps_end_pa: float
    maldistribution_pct: float
    nozzle_flows_l_s: list[float]
    nozzle_exit_v_m_s: list[float]
    head_jet_v_m_s: list[float]
    station_ps_pa: list[float]
    min_head_jet_v_m_s: float
    max_head_jet_v_m_s: float
    mean_head_jet_v_m_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkuDuctAirflowResult:
    """Complete F06 duct network, blower curve match, and cabin acoustics for one SKU."""

    sku_code: str
    total_airflow_nom_l_s: float
    total_airflow_boost_l_s: float
    supply_t_db_c: float
    supply_rh_pct: float
    supply_rho_kg_m3: float
    supply_mu_pa_s: float
    duct_inner_width_mm: float
    duct_inner_height_mm: float
    duct_dh_mm: float
    duct_de_mm: float
    rail_inlet_velocity_m_s: float
    reynolds_inlet: float
    darcy_friction_factor: float
    n_rails: int
    n_nozzles: int
    nozzle_diameter_mm: float
    nozzle_cd: float
    throw_distance_m: float
    jet_constant_kv: float
    unbalanced: RailSolveOutput
    balanced: RailSolveOutput
    jet_decay_profile: dict[str, list[float]]
    dp_pod_coil_filter_pa: float
    dp_duct_total_pa: float
    dp_system_total_pa: float
    blower_model: str
    blower_eta_total: float
    blower_power_calc_w: float
    blower_power_spec_w: float
    blower_pwm_nom_pct: float
    blower_operating_margin_pa: float
    fan_curve: dict[str, Any]
    cabin_acoustic_dba: float
    traffic_baseline_dba: float
    noise_margin_dba: float
    aisle_headroom_mm: float
    harmattan_fouled_filter: dict[str, Any]
    partially_closed_nozzles: dict[str, Any]
    condensation_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unbalanced"] = self.unbalanced.to_dict()
        d["balanced"] = self.balanced.to_dict()
        return d


@dataclass(frozen=True)
class DuctAirflowResult:
    """Complete F06 results across all 3 SKUs."""

    skus: dict[str, SkuDuctAirflowResult]

    def to_dict(self) -> dict[str, Any]:
        return {"skus": {k: v.to_dict() for k, v in self.skus.items()}}


def haaland_friction_factor(reynolds: float, rel_roughness: float) -> float:
    """Explicit Colebrook-White Darcy friction factor via Haaland (1983)."""
    if reynolds <= 1.0:
        return 64.0
    if reynolds < 2300.0:
        return 64.0 / reynolds
    term = (rel_roughness / 3.7) ** 1.11 + 6.9 / reynolds
    return (-1.8 * math.log10(term)) ** -2


def _solve_rail_forward(
    ps_inlet_pa: float,
    v_dot_rail_m3_s: float,
    a_duct_m2: float,
    d_h_m: float,
    dx_m: float,
    a_noz_m2: float,
    cd_list: list[float],
    rho_kg_m3: float,
    mu_pa_s: float,
    roughness_m: float = 5e-5,
    r_regain: float = 0.70,
    k_tee: float = 0.08,
) -> tuple[float, list[float], list[float]]:
    """March along a single cantrail duct integrating static regain and Darcy losses."""
    n_stations = len(cd_list)
    v_curr = v_dot_rail_m3_s
    ps_curr = ps_inlet_pa
    q_list: list[float] = []
    ps_list: list[float] = []

    for i in range(n_stations):
        ps_list.append(ps_curr)
        q_i = cd_list[i] * a_noz_m2 * math.sqrt(max(0.0, 2.0 * ps_curr / rho_kg_m3))
        q_list.append(q_i)
        v_next = max(0.0, v_curr - q_i)
        u_curr = v_curr / a_duct_m2
        u_next = v_next / a_duct_m2

        if i < n_stations - 1:
            re_next = (rho_kg_m3 * u_next * d_h_m) / mu_pa_s if u_next > 0.0 else 0.0
            f_next = haaland_friction_factor(re_next, roughness_m / d_h_m)
            dp_regain = r_regain * 0.5 * rho_kg_m3 * (u_curr**2 - u_next**2)
            dp_fric = f_next * (dx_m / d_h_m) * 0.5 * rho_kg_m3 * (u_next**2)
            dp_tee = k_tee * 0.5 * rho_kg_m3 * (u_curr**2)
            ps_curr = max(1.0, ps_curr + dp_regain - dp_fric - dp_tee)
        v_curr = v_next

    return sum(q_list), q_list, ps_list


def _bisect_rail_inlet_ps(
    v_dot_rail_m3_s: float,
    a_duct_m2: float,
    d_h_m: float,
    dx_m: float,
    a_noz_m2: float,
    cd_list: list[float],
    rho_kg_m3: float,
    mu_pa_s: float,
) -> tuple[float, list[float], list[float]]:
    """Find rail inlet static pressure satisfying mass conservation sum(q_i) = V_dot_rail."""
    lo = 5.0
    hi = 5000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        q_sum, _, _ = _solve_rail_forward(
            mid, v_dot_rail_m3_s, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_list, rho_kg_m3, mu_pa_s
        )
        if q_sum < v_dot_rail_m3_s:
            lo = mid
        else:
            hi = mid
        if abs(q_sum - v_dot_rail_m3_s) < 1e-8:
            break
    ps_0 = 0.5 * (lo + hi)
    _, q_list, ps_list = _solve_rail_forward(
        ps_0, v_dot_rail_m3_s, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_list, rho_kg_m3, mu_pa_s
    )
    return ps_0, q_list, ps_list


def _build_rail_output(
    mode: str,
    ps_0: float,
    q_list: list[float],
    ps_list: list[float],
    a_noz_m2: float,
    d_noz_m: float,
    x_throw_m: float,
    k_v: float,
) -> RailSolveOutput:
    q_mean = sum(q_list) / len(q_list)
    maldist_pct = ((max(q_list) - min(q_list)) / q_mean) * 100.0 if q_mean > 0.0 else 0.0
    v_exit = [q / a_noz_m2 for q in q_list]
    decay_factor = min(1.0, (k_v * d_noz_m) / x_throw_m)
    v_head = [v0 * decay_factor for v0 in v_exit]
    return RailSolveOutput(
        mode=mode,
        ps_inlet_pa=ps_0,
        ps_end_pa=ps_list[-1],
        maldistribution_pct=maldist_pct,
        nozzle_flows_l_s=[q * 1000.0 for q in q_list],
        nozzle_exit_v_m_s=v_exit,
        head_jet_v_m_s=v_head,
        station_ps_pa=ps_list,
        min_head_jet_v_m_s=min(v_head),
        max_head_jet_v_m_s=max(v_head),
        mean_head_jet_v_m_s=sum(v_head) / len(v_head),
    )


def analyze_sku_duct_airflow(sku: SkuSpec, params: SystemParams) -> SkuDuctAirflowResult:
    """Solve coupled cantrail duct hydraulics, blower match, and cabin acoustics for one SKU."""
    targets = params.climate.comfort_targets
    p_pa = params.climate.atm_pressure_kpa * 1000.0

    t_sup_c = targets.evap_supply_t_db_c
    rh_sup_pct = targets.evap_supply_rh_pct
    t_sup_k = t_sup_c + 273.15
    t_cab_k = targets.bulk_t_db_c + 273.15

    v_ha_sup = float(HAPropsSI("Vha", "T", t_sup_k, "P", p_pa, "R", rh_sup_pct / 100.0))
    rho_sup = 1.0 / v_ha_sup
    mu_sup = float(HAPropsSI("mu", "T", t_sup_k, "P", p_pa, "R", rh_sup_pct / 100.0))
    h_sup_j_kg = float(HAPropsSI("Hha", "T", t_sup_k, "P", p_pa, "R", rh_sup_pct / 100.0))
    h_cab_j_kg = float(
        HAPropsSI("Hha", "T", t_cab_k, "P", p_pa, "R", targets.bulk_rh_pct / 100.0)
    )
    dh_j_kg = max(5000.0, h_cab_j_kg - h_sup_j_kg)

    # First-principles design airflow from pod cooling capacity & enthalpy delta,
    # bounded by minimum nozzle momentum flow (18 L/s/nozzle) for personal jet throw
    v_dot_therm_m3_s = (sku.cooling_pod.capacity_nom_kw * 1000.0) / (rho_sup * dh_j_kg)
    v_dot_nom_m3_s = max(v_dot_therm_m3_s, sku.ducts.n_nozzles * 0.018)
    v_dot_boost_m3_s = max(
        (sku.cooling_pod.capacity_boost_kw * 1000.0) / (rho_sup * dh_j_kg),
        v_dot_nom_m3_s * 1.15,
    )

    # Duct internal geometry (subtract 2 x 1.5 mm structural shell wall)
    wall_mm = 3.0
    w_in_mm = max(20.0, sku.ducts.width_mm - wall_mm)
    h_in_mm = max(20.0, sku.ducts.height_mm - wall_mm)
    w_in_m = w_in_mm / 1000.0
    h_in_m = h_in_mm / 1000.0
    a_duct_m2 = w_in_m * h_in_m
    d_h_m = (2.0 * w_in_m * h_in_m) / (w_in_m + h_in_m)
    d_e_m = 1.30 * ((w_in_m * h_in_m) ** 0.625) / ((w_in_m + h_in_m) ** 0.25)

    n_rails = sku.ducts.n_rails
    n_per_rail = sku.ducts.n_nozzles // n_rails
    dx_m = (sku.ducts.length_mm / 1000.0) / n_per_rail
    v_dot_rail_m3_s = v_dot_nom_m3_s / n_rails

    u_inlet = v_dot_rail_m3_s / a_duct_m2
    re_inlet = (rho_sup * u_inlet * d_h_m) / mu_sup
    f_inlet = haaland_friction_factor(re_inlet, 5e-5 / d_h_m)

    # Geometry-driven slant throw from cantrail nozzle to seated passenger head/chest
    w_cab_m = sku.vehicle.cabin_width_mm / 1000.0
    h_cab_m = sku.vehicle.cabin_height_mm / 1000.0
    y_nozzle = 0.5 * w_cab_m - (sku.ducts.width_mm / 1000.0)
    z_nozzle = h_cab_m - 0.5 * (sku.ducts.height_mm / 1000.0)
    y_pax_target = 0.21 * w_cab_m
    z_pax_target = min(1.12, 0.57 * h_cab_m)
    x_throw_m = math.sqrt((y_nozzle - y_pax_target) ** 2 + (z_nozzle - z_pax_target) ** 2)

    # Size nozzle diameter for target exit velocity v0_target = 7.5 m/s at nominal rail flow
    v0_target = 7.5
    q_noz_nom = v_dot_rail_m3_s / n_per_rail
    d_noz_m = math.sqrt((4.0 * q_noz_nom) / (math.pi * v0_target))
    a_noz_m2 = 0.25 * math.pi * (d_noz_m**2)
    cd_nom = 0.68
    k_v = 2.15

    # Unbalanced uniform orifice/damper opening across all stations
    cd_unbal = [cd_nom] * n_per_rail
    ps0_u, q_u, ps_u = _bisect_rail_inlet_ps(
        v_dot_rail_m3_s, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_unbal, rho_sup, mu_sup
    )
    unbal_out = _build_rail_output(
        "unbalanced", ps0_u, q_u, ps_u, a_noz_m2, d_noz_m, x_throw_m, k_v
    )

    # Balanced static-regain commissioning trim (iteratively equalize station flow via damper trim)
    cd_bal = list(cd_unbal)
    for _ in range(12):
        ps0_b, q_b, ps_b = _bisect_rail_inlet_ps(
            v_dot_rail_m3_s, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_bal, rho_sup, mu_sup
        )
        cd_bal = [cd * math.sqrt(q_noz_nom / max(1e-9, q_i)) for cd, q_i in zip(cd_bal, q_b, strict=True)]
        # Keep max Cd capped at 0.72 physical nozzle discharge limit
        scale_down = cd_nom / max(cd_bal)
        cd_bal = [cd * scale_down for cd in cd_bal]
    ps0_b, q_b, ps_b = _bisect_rail_inlet_ps(
        v_dot_rail_m3_s, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_bal, rho_sup, mu_sup
    )
    bal_out = _build_rail_output(
        "balanced", ps0_b, q_b, ps_b, a_noz_m2, d_noz_m, x_throw_m, k_v
    )

    # Abramovich / ASHRAE centerline jet decay profile for plotting
    v0_mean = sum(bal_out.nozzle_exit_v_m_s) / len(bal_out.nozzle_exit_v_m_s)
    dist_grid = [0.05 + 0.05 * i for i in range(30)]
    v_decay = [v0_mean * min(1.0, (k_v * d_noz_m) / x) for x in dist_grid]

    # Pod + Harmattan filter + wet coil + Y-plenum pressure drop
    # Evaporator coils are sized for 2.5 m/s design face velocity to prevent condensate carryover
    a_coil_m2 = v_dot_nom_m3_s / 2.5
    v_face = v_dot_nom_m3_s / a_coil_m2
    dp_pod_pa = 170.0 * ((v_face / 2.5) ** 1.65)
    dp_duct_pa = ps0_b + 0.5 * rho_sup * (u_inlet**2)
    dp_sys_pa = dp_pod_pa + dp_duct_pa

    # COTS Blower curve matching: SPAL 006-B40-22 (24V Brushless IP68 Dual-Wheel Centrifugal)
    # Single high-static dual-wheel unit (420 L/s free air) for <=300 L/s; high-flow/dual unit (540 L/s) for >300 L/s
    is_high_flow = v_dot_nom_m3_s > 0.30
    dp_shutoff_pa = 680.0
    v_free_m3_s = 0.540 if is_high_flow else 0.420

    def _fan_dp(v_m3_s: float, gamma: float) -> float:
        ratio = v_m3_s / max(1e-6, gamma * v_free_m3_s)
        if ratio >= 1.0:
            return 0.0
        return (gamma**2) * dp_shutoff_pa * (1.0 - (ratio**1.85))

    # Solve PWM duty gamma_nom in (0.1, 1.0] where fan curve equals system resistance
    lo_g, hi_g = 0.15, 1.0
    for _ in range(50):
        mid_g = 0.5 * (lo_g + hi_g)
        if _fan_dp(v_dot_nom_m3_s, mid_g) < dp_sys_pa:
            lo_g = mid_g
        else:
            hi_g = mid_g
    gamma_nom = 0.5 * (lo_g + hi_g)
    dp_max_at_nom_flow = _fan_dp(v_dot_nom_m3_s, 1.0)
    operating_margin_pa = dp_max_at_nom_flow - dp_sys_pa

    # Electrical blower power using centrifugal fan efficiency curve around BEP (phi_bep = 0.65)
    phi_flow = v_dot_nom_m3_s / v_free_m3_s
    phi_bep = 0.65
    eta_peak = 0.625
    eta_tot = max(0.45, eta_peak * (1.0 - 0.95 * ((phi_flow - phi_bep) / phi_bep) ** 2))
    p_blower_calc_w = (v_dot_nom_m3_s * dp_sys_pa) / eta_tot

    # Fan curve samples for plotting (V in L/s vs Pa at 60%, 80%, 100% PWM + system curve)
    v_grid_l_s = [float(v) for v in range(0, int(v_free_m3_s * 1000.0) + 10, 20)]
    sys_curve_pa = [dp_sys_pa * ((v / 1000.0) / v_dot_nom_m3_s) ** 2 for v in v_grid_l_s]
    fan_100_pa = [_fan_dp(v / 1000.0, 1.0) for v in v_grid_l_s]
    fan_80_pa = [_fan_dp(v / 1000.0, 0.80) for v in v_grid_l_s]
    fan_60_pa = [_fan_dp(v / 1000.0, 0.60) for v in v_grid_l_s]

    # Sabine cabin acoustic SPL (dBA) vs 74 dBA Accra diesel idle baseline
    v_cfm = v_dot_nom_m3_s * 2118.88
    dp_inh2o = dp_sys_pa / 248.84
    lw_fan = 40.0 + 10.0 * math.log10(max(1.0, v_cfm)) + 20.0 * math.log10(max(0.1, dp_inh2o)) - 4.0
    lw_fan_ducted = lw_fan - 8.0  # Armaflex Class O lined plenum insertion loss

    l_cab_m = sku.vehicle.cabin_length_mm / 1000.0
    s_cab_m2 = 2.0 * (l_cab_m * w_cab_m + l_cab_m * h_cab_m + w_cab_m * h_cab_m)
    alpha_bar = 0.35
    r_cab = (s_cab_m2 * alpha_bar) / (1.0 - alpha_bar)
    lp_fan = lw_fan_ducted + 10.0 * math.log10((1.0 / (4.0 * math.pi * (x_throw_m**2))) + (4.0 / r_cab))
    lp_jet = 45.0 + 25.0 * math.log10(max(0.5, v0_mean / 7.5))
    lp_pod = 72.0 - 22.0  # Rooftop pod attenuated by 19 mm insulated roof + canopy
    lp_total = 10.0 * math.log10((10.0 ** (lp_fan / 10.0)) + (10.0 ** (lp_jet / 10.0)) + (10.0 ** (lp_pod / 10.0)))
    traffic_baseline_dba = 74.0

    blower_desc = (
        "SPAL 006-B40-22 High-Flow / Dual-Blower (24V Brushless IP68 Centrifugal)"
        if is_high_flow
        else "SPAL 006-B40-22 (24V Brushless IP68 Dual-Wheel Centrifugal)"
    )

    # 1. Harmattan fouled-filter (2x pod/filter DP) solved against 100% PWM SPAL fan curve
    k_sys_fouled = (2.0 * dp_pod_pa + dp_duct_pa) / (v_dot_nom_m3_s**2)
    lo_f, hi_f = 0.05 * v_dot_nom_m3_s, v_free_m3_s * 0.999
    for _ in range(60):
        mid_f = 0.5 * (lo_f + hi_f)
        if _fan_dp(mid_f, 1.0) > k_sys_fouled * (mid_f**2):
            lo_f = mid_f
        else:
            hi_f = mid_f
    v_fouled_m3_s = 0.5 * (lo_f + hi_f)
    flow_retention_pct = (v_fouled_m3_s / v_dot_nom_m3_s) * 100.0
    v_jet_fouled = bal_out.mean_head_jet_v_m_s * (v_fouled_m3_s / v_dot_nom_m3_s)
    harmattan_fouled_filter = {
        "dp_pod_clean_pa": dp_pod_pa,
        "dp_pod_fouled_pa": 2.0 * dp_pod_pa,
        "dp_system_fouled_pa": k_sys_fouled * (v_fouled_m3_s**2),
        "airflow_fouled_l_s": v_fouled_m3_s * 1000.0,
        "flow_retention_pct": flow_retention_pct,
        "v_jet_mean_m_s": v_jet_fouled,
        "pwm_pct": 100.0,
    }

    # 2. Partially closed nozzles (50% of nozzles closed on each rail) with EC blower
    # static-pressure limiting (capped at <= 1.25x nominal rail inlet static pressure)
    cd_partial = [cd_bal[i] if (i % 2 == 0) else 1e-4 for i in range(n_per_rail)]
    ps_target_partial = 1.25 * ps0_b
    lo_v, hi_v = 0.1 * v_dot_rail_m3_s, v_dot_rail_m3_s
    for _ in range(60):
        mid_v = 0.5 * (lo_v + hi_v)
        ps_test, _, _ = _bisect_rail_inlet_ps(
            mid_v, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_partial, rho_sup, mu_sup
        )
        if ps_test < ps_target_partial:
            lo_v = mid_v
        else:
            hi_v = mid_v
    v_rail_partial = 0.5 * (lo_v + hi_v)
    ps0_p, q_p, ps_p = _bisect_rail_inlet_ps(
        v_rail_partial, a_duct_m2, d_h_m, dx_m, a_noz_m2, cd_partial, rho_sup, mu_sup
    )
    partial_out = _build_rail_output(
        "partial_50pct_closed", ps0_p, q_p, ps_p, a_noz_m2, d_noz_m, x_throw_m, k_v
    )
    open_head_jets = [partial_out.head_jet_v_m_s[i] for i in range(0, n_per_rail, 2)]
    partially_closed_nozzles = {
        "n_closed_per_rail": n_per_rail // 2,
        "airflow_total_l_s": n_rails * v_rail_partial * 1000.0,
        "ps_inlet_pa": ps0_p,
        "v_jet_max_m_s": max(open_head_jets),
        "v_jet_mean_open_m_s": sum(open_head_jets) / len(open_head_jets),
    }

    # 3. Duct surface condensation / sweating check (13 mm AF/Armaflex Class O vs bare aluminum)
    t_dp_cab_c = float(
        HAPropsSI("Tdp", "T", t_cab_k, "P", p_pa, "R", targets.bulk_rh_pct / 100.0) - 273.15
    )
    pr_air = 0.71
    k_air = 0.0255
    nu_duct = 0.023 * (max(2300.0, re_inlet) ** 0.8) * (pr_air**0.4)
    h_in_duct = (nu_duct * k_air) / d_h_m
    r_in = 1.0 / h_in_duct
    r_wall = 0.0015 / 138.0  # 1.5 mm 5052-H32 aluminum shell
    r_out = 1.0 / 8.0  # Natural + mixed cabin convection
    lambda_arm = params.mechanical_manufacturing.armaflex_lambda_max_w_mk
    r_ins = (sku.ducts.insulation_mm / 1000.0) / lambda_arm
    t_cab_c = targets.bulk_t_db_c
    t_outer_bare_c = t_sup_c + (t_cab_c - t_sup_c) * (r_in + r_wall) / (r_in + r_wall + r_out)
    t_outer_ins_c = t_sup_c + (t_cab_c - t_sup_c) * (r_in + r_wall + r_ins) / (
        r_in + r_wall + r_ins + r_out
    )
    condensation_check = {
        "cabin_dew_point_c": t_dp_cab_c,
        "insulated_surface_t_c": t_outer_ins_c,
        "uninsulated_surface_t_c": t_outer_bare_c,
        "insulation_mm": sku.ducts.insulation_mm,
        "armaflex_lambda_w_mk": lambda_arm,
        "insulated_sweats": t_outer_ins_c <= t_dp_cab_c,
        "uninsulated_sweats": t_outer_bare_c <= t_dp_cab_c,
    }

    return SkuDuctAirflowResult(
        sku_code=sku.sku_code,
        total_airflow_nom_l_s=v_dot_nom_m3_s * 1000.0,
        total_airflow_boost_l_s=v_dot_boost_m3_s * 1000.0,
        supply_t_db_c=t_sup_c,
        supply_rh_pct=rh_sup_pct,
        supply_rho_kg_m3=rho_sup,
        supply_mu_pa_s=mu_sup,
        duct_inner_width_mm=w_in_mm,
        duct_inner_height_mm=h_in_mm,
        duct_dh_mm=d_h_m * 1000.0,
        duct_de_mm=d_e_m * 1000.0,
        rail_inlet_velocity_m_s=u_inlet,
        reynolds_inlet=re_inlet,
        darcy_friction_factor=f_inlet,
        n_rails=n_rails,
        n_nozzles=sku.ducts.n_nozzles,
        nozzle_diameter_mm=d_noz_m * 1000.0,
        nozzle_cd=cd_nom,
        throw_distance_m=x_throw_m,
        jet_constant_kv=k_v,
        unbalanced=unbal_out,
        balanced=bal_out,
        jet_decay_profile={"distance_m": dist_grid, "centerline_v_m_s": v_decay},
        dp_pod_coil_filter_pa=dp_pod_pa,
        dp_duct_total_pa=dp_duct_pa,
        dp_system_total_pa=dp_sys_pa,
        blower_model=blower_desc,
        blower_eta_total=eta_tot,
        blower_power_calc_w=p_blower_calc_w,
        blower_power_spec_w=sku.ducts.blower_power_w,
        blower_pwm_nom_pct=gamma_nom * 100.0,
        blower_operating_margin_pa=operating_margin_pa,
        fan_curve={
            "flow_l_s": v_grid_l_s,
            "system_pa": sys_curve_pa,
            "pwm_100_pa": fan_100_pa,
            "pwm_80_pa": fan_80_pa,
            "pwm_60_pa": fan_60_pa,
        },
        cabin_acoustic_dba=lp_total,
        traffic_baseline_dba=traffic_baseline_dba,
        noise_margin_dba=traffic_baseline_dba - lp_total,
        aisle_headroom_mm=sku.vehicle.actual_aisle_headroom_mm,
        harmattan_fouled_filter=harmattan_fouled_filter,
        partially_closed_nozzles=partially_closed_nozzles,
        condensation_check=condensation_check,
    )


def run_duct_airflow(
    params: SystemParams | None = None,
    psychro: PsychrometricsResult | None = None,
) -> DuctAirflowResult:
    """Execute F06 cantrail duct & personal jet airflow simulation across all 3 SKUs."""
    cfg = params if params is not None else load_system_params()
    if psychro is None:
        _ = run_psychrometrics(cfg)

    sku_map = {
        "sku_m_sprinter": cfg.skus.sku_m_sprinter,
        "sku_l_coaster": cfg.skus.sku_l_coaster,
        "sku_s_hiace": cfg.skus.sku_s_hiace,
    }
    results = {k: analyze_sku_duct_airflow(sku, cfg) for k, sku in sku_map.items()}
    return DuctAirflowResult(skus=results)
