"""Feature F03: Steady-State & Passive/ERV Co-Design Cabin Thermal Load Model."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from sim.psychrometrics import PsychrometricsResult, moist_air_state, run_psychrometrics
from spec.schema import ClimateCaseSpec, SkuSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class LoadBreakdown:
    """Component-level steady-state cabin cooling load breakdown."""

    sku_code: str
    case_id: str
    config_name: str
    passive: bool
    erv: bool
    t_in_c: float
    rh_in_pct: float
    fresh_air_l_s_pax: float
    metabolic_sensible_w: float
    metabolic_latent_w: float
    roof_w: float
    glazing_w: float
    walls_floor_firewall_w: float
    wall_w: float
    floor_w: float
    firewall_w: float
    ventilation_sensible_w: float
    ventilation_latent_w: float
    ventilation_w: float
    total_sensible_kw: float
    total_latent_kw: float
    total_load_kw: float
    shr: float
    co2_steady_ppm: float
    reduction_pct: float = 0.0
    canopy_savings_w: float = 0.0
    glazing_savings_w: float = 0.0
    walls_savings_w: float = 0.0
    erv_savings_w: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThermalLoadResult:
    """Complete F03 thermal load budget across all SKUs and Accra climate cases."""

    skus: dict[str, Any]
    low_oa_recirculation_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skus": self.skus,
            "low_oa_recirculation_check": self.low_oa_recirculation_check,
        }


def compute_steady_load(
    sku: SkuSpec,
    case_id: str,
    case_spec: ClimateCaseSpec,
    params: SystemParams,
    *,
    passive: bool,
    erv: bool,
    config_name: str,
    t_in_c: float | None = None,
    rh_in_pct: float | None = None,
    fresh_air_l_s_pax: float | None = None,
    f_erv: float = 0.85,
) -> LoadBreakdown:
    """Compute first-principles steady-state thermal load and CO2 mass balance."""
    targets = params.climate.comfort_targets
    p_kpa = params.climate.atm_pressure_kpa
    t_in = targets.bulk_t_db_c if t_in_c is None else t_in_c
    rh_in = targets.bulk_rh_pct if rh_in_pct is None else rh_in_pct
    v_oa_pax = targets.fresh_air_l_s_pax if fresh_air_l_s_pax is None else fresh_air_l_s_pax

    n_pax = float(sku.vehicle.n_pax)
    t_amb = case_spec.t_db_c
    i_horiz = case_spec.i_horiz_w_m2
    h_out = 12.0  # Stationary (0 km/h) exterior convective+radiative film, W/(m2*K)

    # 1. Metabolic sensible & latent load
    q_met_s = n_pax * targets.metabolic_sensible_w_pax
    q_met_l = n_pax * targets.metabolic_latent_w_pax

    # 2. Roof sol-air & conduction load (bare steel vs ventilated PV canopy + roof insulation)
    u_roof_bare = 5.36
    if passive:
        eta_intercept = sku.solar_canopy.solar_interception_pct / 100.0
        i_roof = i_horiz * (1.0 - eta_intercept)
        alpha_roof = 0.45
        u_roof = 1.0 / ((1.0 / u_roof_bare) + sku.passive_envelope.roof_insulation_r_m2k_w)
    else:
        i_roof = i_horiz
        alpha_roof = 0.55
        u_roof = u_roof_bare
    t_sa_roof = t_amb + (alpha_roof * i_roof) / h_out
    q_roof = max(0.0, u_roof * sku.vehicle.roof_area_m2 * (t_sa_roof - t_in))

    # 3. Glazing conductive + solar transmission load
    u_glass = 5.5
    f_orient = 0.415
    if passive:
        shgc_eff = (
            0.25 * sku.passive_envelope.windshield_shgc
            + 0.75 * sku.passive_envelope.side_rear_shgc
        )
    else:
        shgc_eff = 0.685
    q_glaz = (
        u_glass * sku.vehicle.glazing_area_m2 * (t_amb - t_in)
        + f_orient * shgc_eff * i_horiz * sku.vehicle.glazing_area_m2
    )
    q_glaz = max(0.0, q_glaz)

    # 4. Opaque walls, asphalt-radiating underbody floor, and engine doghouse/firewall
    l_cab = sku.vehicle.cabin_length_mm / 1000.0
    w_cab = sku.vehicle.cabin_width_mm / 1000.0
    h_cab = sku.vehicle.cabin_height_mm / 1000.0
    a_wall = max(2.0, 2.0 * (l_cab + w_cab) * h_cab - sku.vehicle.glazing_area_m2)
    t_sa_wall = t_amb + (0.12 * i_horiz) / h_out
    u_wall_bare = 2.25
    if passive:
        lambda_ins = params.mechanical_manufacturing.armaflex_lambda_max_w_mk
        r_wall_ins = (sku.passive_envelope.wall_insulation_mm / 1000.0) / lambda_ins
        u_wall = 1.0 / ((1.0 / u_wall_bare) + r_wall_ins)
    else:
        u_wall = u_wall_bare
    q_wall = max(0.0, u_wall * a_wall * (t_sa_wall - t_in))

    a_floor = l_cab * w_cab
    t_asphalt = t_amb + 10.0 * (i_horiz / 900.0)
    u_floor = 0.55 if passive else 0.85
    q_floor = max(0.0, u_floor * a_floor * (t_asphalt - t_in))

    use_blanket = passive and sku.passive_envelope.firewall_blanket_present
    q_eng_base = 120.0 if use_blanket else 380.0
    q_eng = q_eng_base * ((n_pax / 23.0) ** 0.35)
    q_wfe = q_wall + q_floor + q_eng

    # 5. Fresh-air ventilation (CoolProp HAPropsSI real-gas enthalpy) + 60% ERV + CO2 balance
    amb_state = moist_air_state(case_id, case_spec.t_db_c, case_spec.rh_pct, p_kpa, case_spec.name)
    in_state = moist_air_state("cabin", t_in, rh_in, p_kpa, "Cabin Setpoint")

    v_oa_m3_s = (n_pax * v_oa_pax) / 1000.0
    m_da_kg_s = v_oa_m3_s * amb_state.rho_da_kg_m3

    q_vent_tot_0 = max(0.0, m_da_kg_s * (amb_state.h_kj_kg - in_state.h_kj_kg) * 1000.0)
    cp_m = 1006.0 + 1860.0 * in_state.w_kg_kg
    q_vent_s_0 = max(0.0, m_da_kg_s * cp_m * (t_amb - t_in))
    q_vent_l_0 = max(0.0, q_vent_tot_0 - q_vent_s_0)

    eta_erv = (targets.erv_enthalpy_eff_pct / 100.0) if erv else 0.0
    gamma_vent = 1.0 - f_erv * eta_erv

    q_vent_s = gamma_vent * q_vent_s_0
    q_vent_l = gamma_vent * q_vent_l_0
    q_vent = q_vent_s + q_vent_l

    co2_gen_l_s_pax = 0.0052
    co2_ss_ppm = targets.co2_ambient_ppm + (co2_gen_l_s_pax * 1e6) / v_oa_pax

    total_sensible_kw = (q_met_s + q_roof + q_glaz + q_wfe + q_vent_s) / 1000.0
    total_latent_kw = (q_met_l + q_vent_l) / 1000.0
    total_load_kw = total_sensible_kw + total_latent_kw
    shr = total_sensible_kw / total_load_kw if total_load_kw > 0.0 else 1.0

    return LoadBreakdown(
        sku_code=sku.sku_code,
        case_id=case_id,
        config_name=config_name,
        passive=passive,
        erv=erv,
        t_in_c=t_in,
        rh_in_pct=rh_in,
        fresh_air_l_s_pax=v_oa_pax,
        metabolic_sensible_w=q_met_s,
        metabolic_latent_w=q_met_l,
        roof_w=q_roof,
        glazing_w=q_glaz,
        walls_floor_firewall_w=q_wfe,
        wall_w=q_wall,
        floor_w=q_floor,
        firewall_w=q_eng,
        ventilation_sensible_w=q_vent_s,
        ventilation_latent_w=q_vent_l,
        ventilation_w=q_vent,
        total_sensible_kw=total_sensible_kw,
        total_latent_kw=total_latent_kw,
        total_load_kw=total_load_kw,
        shr=shr,
        co2_steady_ppm=co2_ss_ppm,
    )


def _with_savings(
    target: LoadBreakdown,
    baseline: LoadBreakdown,
    passive_only: LoadBreakdown | None = None,
) -> LoadBreakdown:
    """Annotate a mitigated LoadBreakdown with percentage reduction and subsystem savings."""
    red_pct = (
        (baseline.total_load_kw - target.total_load_kw) / baseline.total_load_kw * 100.0
        if baseline.total_load_kw > 0.0
        else 0.0
    )
    canopy_sav = max(0.0, baseline.roof_w - target.roof_w)
    glaz_sav = max(0.0, baseline.glazing_w - target.glazing_w)
    walls_sav = max(0.0, baseline.walls_floor_firewall_w - target.walls_floor_firewall_w)
    erv_sav = (
        max(0.0, passive_only.ventilation_w - target.ventilation_w)
        if passive_only is not None
        else 0.0
    )
    return LoadBreakdown(
        sku_code=target.sku_code,
        case_id=target.case_id,
        config_name=target.config_name,
        passive=target.passive,
        erv=target.erv,
        t_in_c=target.t_in_c,
        rh_in_pct=target.rh_in_pct,
        fresh_air_l_s_pax=target.fresh_air_l_s_pax,
        metabolic_sensible_w=target.metabolic_sensible_w,
        metabolic_latent_w=target.metabolic_latent_w,
        roof_w=target.roof_w,
        glazing_w=target.glazing_w,
        walls_floor_firewall_w=target.walls_floor_firewall_w,
        wall_w=target.wall_w,
        floor_w=target.floor_w,
        firewall_w=target.firewall_w,
        ventilation_sensible_w=target.ventilation_sensible_w,
        ventilation_latent_w=target.ventilation_latent_w,
        ventilation_w=target.ventilation_w,
        total_sensible_kw=target.total_sensible_kw,
        total_latent_kw=target.total_latent_kw,
        total_load_kw=target.total_load_kw,
        shr=target.shr,
        co2_steady_ppm=target.co2_steady_ppm,
        reduction_pct=red_pct,
        canopy_savings_w=canopy_sav,
        glazing_savings_w=glaz_sav,
        walls_savings_w=walls_sav,
        erv_savings_w=erv_sav,
    )


def run_thermal_load(
    params: SystemParams | None = None,
    psychro: PsychrometricsResult | None = None,
) -> ThermalLoadResult:
    """Execute F03 steady-state thermal load model for all 3 SKUs and all 5 Accra cases."""
    cfg = params if params is not None else load_system_params()
    if psychro is None:
        _ = run_psychrometrics(cfg)

    targets = cfg.climate.comfort_targets
    climate_cases: dict[str, ClimateCaseSpec] = {
        "a1": cfg.climate.cases.a1,
        "a2": cfg.climate.cases.a2,
        "b": cfg.climate.cases.b,
        "c": cfg.climate.cases.c,
        "d_harmattan": cfg.climate.cases.d_harmattan,
    }
    sku_map: dict[str, SkuSpec] = {
        "sku_m_sprinter": cfg.skus.sku_m_sprinter,
        "sku_l_coaster": cfg.skus.sku_l_coaster,
        "sku_s_hiace": cfg.skus.sku_s_hiace,
    }

    skus_out: dict[str, Any] = {}
    for sku_key, sku in sku_map.items():
        is_hiace = sku_key == "sku_s_hiace"
        t_in_primary = 28.5 if is_hiace else targets.bulk_t_db_c
        rh_in_primary = 60.0 if is_hiace else targets.bulk_rh_pct
        f_erv_primary = 1.0 if is_hiace else 0.85

        cases_out: dict[str, Any] = {}
        for case_id, cspec in climate_cases.items():
            base = compute_steady_load(
                sku,
                case_id,
                cspec,
                cfg,
                passive=False,
                erv=False,
                config_name="baseline",
                t_in_c=t_in_primary,
                rh_in_pct=rh_in_primary,
                f_erv=f_erv_primary,
            )
            pas_only_raw = compute_steady_load(
                sku,
                case_id,
                cspec,
                cfg,
                passive=True,
                erv=False,
                config_name="passive_only",
                t_in_c=t_in_primary,
                rh_in_pct=rh_in_primary,
                f_erv=f_erv_primary,
            )
            pas_erv_raw = compute_steady_load(
                sku,
                case_id,
                cspec,
                cfg,
                passive=True,
                erv=True,
                config_name="passive_plus_erv",
                t_in_c=t_in_primary,
                rh_in_pct=rh_in_primary,
                f_erv=f_erv_primary,
            )
            pas_only = _with_savings(pas_only_raw, base)
            pas_erv = _with_savings(pas_erv_raw, base, pas_only_raw)

            conv_base = compute_steady_load(
                sku,
                case_id,
                cspec,
                cfg,
                passive=False,
                erv=False,
                config_name="conventional_24c_vdv236",
                t_in_c=targets.conventional_ref_t_db_c,
                rh_in_pct=targets.conventional_ref_rh_pct,
                fresh_air_l_s_pax=4.17,
            )

            case_entry: dict[str, Any] = {
                "baseline": base.to_dict(),
                "passive_only": pas_only.to_dict(),
                "passive_plus_erv": pas_erv.to_dict(),
                "conventional_24c_vdv236": conv_base.to_dict(),
                "pod_capacity_nom_kw": sku.cooling_pod.capacity_nom_kw,
                "pod_capacity_boost_kw": sku.cooling_pod.capacity_boost_kw,
            }

            if is_hiace:
                # Budget single-circuit SKU-S EN 14750 extreme-heat trim (28.5 C + 1.2 m/s jets, 2.22 L/s/pax, f_erv=1.0)
                s_base_285 = compute_steady_load(
                    sku,
                    case_id,
                    cspec,
                    cfg,
                    passive=False,
                    erv=False,
                    config_name="baseline_adaptive_28_5c",
                    t_in_c=28.5,
                    rh_in_pct=rh_in_primary,
                    fresh_air_l_s_pax=2.22,
                    f_erv=1.0,
                )
                s_pas_285 = compute_steady_load(
                    sku,
                    case_id,
                    cspec,
                    cfg,
                    passive=True,
                    erv=False,
                    config_name="passive_adaptive_28_5c",
                    t_in_c=28.5,
                    rh_in_pct=rh_in_primary,
                    fresh_air_l_s_pax=2.22,
                    f_erv=1.0,
                )
                s_erv_285_raw = compute_steady_load(
                    sku,
                    case_id,
                    cspec,
                    cfg,
                    passive=True,
                    erv=True,
                    config_name="passive_plus_erv_adaptive_28_5c",
                    t_in_c=28.5,
                    rh_in_pct=rh_in_primary,
                    fresh_air_l_s_pax=2.22,
                    f_erv=1.0,
                )
                case_entry["adaptive_28_5c_en14750"] = _with_savings(
                    s_erv_285_raw, s_base_285, s_pas_285
                ).to_dict()

            cases_out[case_id] = case_entry

        skus_out[sku_key] = {
            "sku_code": sku.sku_code,
            "n_pax": sku.vehicle.n_pax,
            "cases": cases_out,
        }

    # Pure recirculation / sealed-infiltration IAQ violation check (0.12x nominal OA)
    hero = cfg.get_hero_sku()
    v_oa_recirc_pax = 0.12 * targets.fresh_air_l_s_pax
    co2_gen_l_s_pax = 0.0052
    co2_recirc_ss = targets.co2_ambient_ppm + (co2_gen_l_s_pax * 1e6) / v_oa_recirc_pax
    v_oa_recirc_m3_s = (float(hero.vehicle.n_pax) * v_oa_recirc_pax) / 1000.0
    co2_15min = co2_recirc_ss - (co2_recirc_ss - targets.co2_ambient_ppm) * math.exp(
        -v_oa_recirc_m3_s * 900.0 / hero.vehicle.cabin_volume_m3
    )
    low_oa_check = {
        "sku_code": hero.sku_code,
        "fresh_air_l_s_pax": v_oa_recirc_pax,
        "co2_15min_ppm": co2_15min,
        "co2_steady_ppm": co2_recirc_ss,
        "co2_ppm": co2_15min,
        "co2_fail_open_ppm": targets.co2_fail_open_ppm,
        "violates_co2_limit": co2_15min > targets.co2_fail_open_ppm,
    }

    return ThermalLoadResult(skus=skus_out, low_oa_recirculation_check=low_oa_check)
