"""Feature F02: Accra Coastal Humid-Heat Psychrometric & ASHRAE 55 Comfort Engine."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import CoolProp
from CoolProp.CoolProp import HAPropsSI

from spec.schema import ClimateCaseSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class MoistAirState:
    """NIST-grade CoolProp moist-air state with tropical thermal stress indices."""

    label: str
    name: str
    t_db_c: float
    rh_pct: float
    p_kpa: float
    t_dp_c: float
    t_wb_c: float
    w_g_kg: float
    w_kg_kg: float
    h_kj_kg: float
    v_da_m3_kg: float
    v_ha_m3_kg: float
    rho_da_kg_m3: float
    rho_moist_kg_m3: float
    rho_kg_m3: float
    mu_pa_s: float
    hi_c: float
    wbgt_in_c: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AirSpeedComfortPoint:
    """ASHRAE 55 Gagge 2-node SET comfort evaluation at a given air speed."""

    v_air_m_s: float
    set_c: float
    delta_set_vs_0_2_c: float
    delta_set_vs_0_1_c: float
    ashrae_55_local_control_req: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaporativeProcessResult:
    """Thermodynamic leaving state for Direct (DEC) or Indirect Dew-Point (IEC) cooling."""

    process_id: str
    mode: str
    ambient_case: str
    effectiveness: float
    leaving_t_db_c: float
    leaving_rh_pct: float
    leaving_w_g_kg: float
    leaving_h_kj_kg: float
    leaving_hi_c: float
    leaving_wbgt_in_c: float
    moisture_removed_g_kg: float
    dehumidifies: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PsychrometricsResult:
    """Complete F02 psychrometric and comfort evaluation output."""

    atm_pressure_kpa: float
    coolprop_version: str
    cases: dict[str, MoistAirState]
    cabin_adaptive_comfort: dict[str, float]
    air_speed_sweep: list[AirSpeedComfortPoint]
    evaporative_failure_cases: dict[str, EvaporativeProcessResult]

    def to_dict(self) -> dict[str, Any]:
        cases_dict: dict[str, Any] = {}
        for k, state in self.cases.items():
            d = state.to_dict()
            if k == "cabin_adaptive":
                d.update(self.cabin_adaptive_comfort)
            cases_dict[k] = d
        return {
            "atm_pressure_kpa": self.atm_pressure_kpa,
            "coolprop_version": self.coolprop_version,
            "cases": cases_dict,
            "air_speed_sweep": [pt.to_dict() for pt in self.air_speed_sweep],
            "evaporative_failure_cases": {
                k: v.to_dict() for k, v in self.evaporative_failure_cases.items()
            },
        }


def heat_index_c(t_db_c: float, rh_pct: float) -> float:
    """Compute full NOAA NWS Rothfusz Heat Index (degC) with low/high RH adjustments."""
    t_f = 1.8 * t_db_c + 32.0
    rh = max(0.0, min(100.0, rh_pct))

    hi_simple = 0.5 * (t_f + 61.0 + 1.2 * (t_f - 68.0) + 0.094 * rh)
    if 0.5 * (hi_simple + t_f) < 80.0:
        hi_f = hi_simple
    else:
        hi_f = (
            -42.379
            + 2.04901523 * t_f
            + 10.14333127 * rh
            - 0.22475541 * t_f * rh
            - 6.83783e-3 * t_f**2
            - 5.481717e-2 * rh**2
            + 1.22874e-3 * (t_f**2) * rh
            + 8.5282e-4 * t_f * (rh**2)
            - 1.99e-6 * (t_f**2) * (rh**2)
        )
        if rh < 13.0 and 80.0 <= t_f <= 112.0:
            hi_f -= ((13.0 - rh) / 4.0) * math.sqrt(max(0.0, (17.0 - abs(t_f - 95.0)) / 17.0))
        elif rh > 85.0 and 80.0 <= t_f <= 87.0:
            hi_f += ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)

    return (hi_f - 32.0) / 1.8


def wbgt_indoor_c(t_db_c: float, t_wb_c: float, t_g_c: float | None = None) -> float:
    """Compute ISO 7243 indoor WBGT = 0.7 * Twb + 0.3 * Tg."""
    globe_c = t_db_c if t_g_c is None else t_g_c
    return 0.7 * t_wb_c + 0.3 * globe_c


def moist_air_state(
    label: str,
    t_db_c: float,
    rh_pct: float,
    p_kpa: float = 101.325,
    name: str = "",
) -> MoistAirState:
    """Evaluate exact NIST/ASHRAE moist-air properties via CoolProp.CoolProp.HAPropsSI."""
    t_k = t_db_c + 273.15
    p_pa = p_kpa * 1000.0
    rh_frac = max(1e-4, min(1.0, rh_pct / 100.0))

    t_dp_c = float(HAPropsSI("Tdp", "T", t_k, "P", p_pa, "R", rh_frac)) - 273.15
    t_wb_c = float(HAPropsSI("Twb", "T", t_k, "P", p_pa, "R", rh_frac)) - 273.15
    w_kg_kg = float(HAPropsSI("W", "T", t_k, "P", p_pa, "R", rh_frac))
    h_kj_kg = float(HAPropsSI("Hda", "T", t_k, "P", p_pa, "R", rh_frac)) / 1000.0
    v_da_m3_kg = float(HAPropsSI("Vda", "T", t_k, "P", p_pa, "R", rh_frac))
    v_ha_m3_kg = float(HAPropsSI("Vha", "T", t_k, "P", p_pa, "R", rh_frac))
    mu_pa_s = float(HAPropsSI("mu", "T", t_k, "P", p_pa, "R", rh_frac))

    rho_da_kg_m3 = 1.0 / v_da_m3_kg
    rho_moist_kg_m3 = 1.0 / v_ha_m3_kg
    hi_c = heat_index_c(t_db_c, rh_frac * 100.0)
    wbgt_c = wbgt_indoor_c(t_db_c, t_wb_c)

    return MoistAirState(
        label=label,
        name=name or label,
        t_db_c=t_db_c,
        rh_pct=rh_frac * 100.0,
        p_kpa=p_kpa,
        t_dp_c=t_dp_c,
        t_wb_c=t_wb_c,
        w_g_kg=w_kg_kg * 1000.0,
        w_kg_kg=w_kg_kg,
        h_kj_kg=h_kj_kg,
        v_da_m3_kg=v_da_m3_kg,
        v_ha_m3_kg=v_ha_m3_kg,
        rho_da_kg_m3=rho_da_kg_m3,
        rho_moist_kg_m3=rho_moist_kg_m3,
        rho_kg_m3=rho_moist_kg_m3,
        mu_pa_s=mu_pa_s,
        hi_c=hi_c,
        wbgt_in_c=wbgt_c,
    )


def state_from_tdb_w(
    label: str,
    t_db_c: float,
    w_kg_kg: float,
    p_kpa: float = 101.325,
    name: str = "",
) -> MoistAirState:
    """Invert (T_db, W) to a saturated-clamped CoolProp MoistAirState."""
    t_k = t_db_c + 273.15
    p_pa = p_kpa * 1000.0
    w_sat = float(HAPropsSI("W", "T", t_k, "P", p_pa, "R", 1.0))
    if w_kg_kg >= w_sat * 0.9995:
        rh_pct = 100.0
    else:
        w_clamped = max(1e-5, w_kg_kg)
        rh_frac = float(HAPropsSI("R", "T", t_k, "P", p_pa, "W", w_clamped))
        rh_pct = max(0.05, min(100.0, rh_frac * 100.0))
    return moist_air_state(label=label, t_db_c=t_db_c, rh_pct=rh_pct, p_kpa=p_kpa, name=name)


def _p_sat_torr(t_c: float) -> float:
    """Antoine-form water vapor saturation pressure in Torr per ASHRAE 55 Gagge model."""
    return math.exp(18.6686 - 4030.183 / (t_c + 235.0))


def gagge_set_c(
    t_db_c: float,
    rh_pct: float,
    v_air_m_s: float,
    met: float = 1.15,
    clo: float = 0.5,
    t_r_c: float | None = None,
    p_atm_kpa: float = 101.325,
    use_v_rel: bool = False,
) -> float:
    """Solve ASHRAE 55 Gagge Two-Node Standard Effective Temperature (SET, degC)."""
    tr = t_db_c if t_r_c is None else t_r_c
    patm = p_atm_kpa / 101.325
    vapor_pressure = (max(0.0, min(100.0, rh_pct)) / 100.0) * _p_sat_torr(t_db_c)
    air_speed = max(v_air_m_s, 0.1)
    if use_v_rel and met > 1.0:
        air_speed += 0.3 * (met - 1.0)

    k_clo = 0.25
    body_weight = 69.9
    body_surface_area = 1.8258
    met_factor = 58.2
    sbc = 5.6697e-8
    c_sw = 170.0
    c_dil = 120.0
    c_str = 0.5
    temp_skin_neutral = 33.7
    temp_core_neutral = 36.49
    temp_body_neutral = 36.49
    skin_blood_flow_neutral = 6.3

    temp_skin = temp_skin_neutral
    temp_core = 36.8
    skin_blood_flow = skin_blood_flow_neutral
    alfa = 0.1
    esk = 0.1 * met

    r_clo = 0.155 * clo
    f_a_cl = 1.0 + 0.15 * clo
    lr = 2.2 / patm
    rm = met * met_factor
    m = rm

    if clo <= 0.0:
        w_crit = 0.38 * (air_speed**-0.29)
        i_cl = 1.0
    else:
        w_crit = 0.59 * (air_speed**-0.08)
        i_cl = 0.45

    c_h_c = max(3.0 * (patm**0.53), 8.600001 * ((air_speed * patm) ** 0.53))
    c_h_r = 4.7
    c_t_c = c_h_r + c_h_c
    r_a = 1.0 / (f_a_cl * c_t_c)
    t_op = (c_h_r * tr + c_h_c * t_db_c) / c_t_c
    t_cl = t_op + (temp_skin - t_op) / (c_t_c * (r_a + r_clo))

    dry = 0.0
    p_wet = 0.06
    flag = False
    for _ in range(60):
        for _it in range(20):
            if flag:
                t_cl = (r_a * temp_skin + r_clo * t_op) / (r_a + r_clo)
            c_h_r = 4.0 * 0.72 * sbc * (((t_cl + tr) / 2.0 + 273.15) ** 3)
            c_t_c = c_h_r + c_h_c
            r_a = 1.0 / (f_a_cl * c_t_c)
            t_op = (c_h_r * tr + c_h_c * t_db_c) / c_t_c
            t_cl_new = (r_a * temp_skin + r_clo * t_op) / (r_a + r_clo)
            if abs(t_cl_new - t_cl) <= 0.01:
                t_cl = t_cl_new
                break
            t_cl = t_cl_new
            flag = True

        dry = (temp_skin - t_op) / (r_a + r_clo)
        hfcs = (temp_core - temp_skin) * (5.28 + 1.163 * skin_blood_flow)
        eres = 0.0023 * m * (44.0 - vapor_pressure)
        cres = 0.0014 * m * (34.0 - t_db_c)
        scr = m - hfcs - eres - cres
        ssk = hfcs - dry - esk

        tc_sk = 0.97 * alfa * body_weight
        tc_cr = 0.97 * (1.0 - alfa) * body_weight
        temp_skin += (ssk * body_surface_area) / (tc_sk * 60.0)
        temp_core += (scr * body_surface_area) / (tc_cr * 60.0)
        t_body = alfa * temp_skin + (1.0 - alfa) * temp_core

        sk_sig = temp_skin - temp_skin_neutral
        cold_s = max(0.0, -sk_sig)
        warm_s = max(0.0, sk_sig)
        c_sig = temp_core - temp_core_neutral
        warm_c = max(0.0, c_sig)
        b_sig = t_body - temp_body_neutral
        warm_b = max(0.0, b_sig)

        skin_blood_flow = (skin_blood_flow_neutral + c_dil * warm_c) / (1.0 + c_str * cold_s)
        skin_blood_flow = min(90.0, max(0.5, skin_blood_flow))

        reg_sw = min(500.0, c_sw * warm_b * math.exp(warm_s / 10.7))
        e_rsw = 0.68 * reg_sw

        r_ea = 1.0 / (lr * f_a_cl * c_h_c)
        r_ecl = r_clo / (lr * i_cl)
        e_max = ( _p_sat_torr(temp_skin) - vapor_pressure ) / (r_ea + r_ecl)
        if e_max <= 0.0:
            e_rsw = 0.0
            e_diff = 0.0
            p_wet = w_crit
        else:
            p_rsw = e_rsw / e_max
            p_wet = 0.06 + 0.94 * p_rsw
            e_diff = p_wet * e_max - e_rsw
            if p_wet > w_crit:
                p_wet = w_crit
                p_rsw = w_crit / 0.94
                e_rsw = p_rsw * e_max
                e_diff = 0.06 * (1.0 - p_rsw) * e_max
        esk = e_rsw + e_diff
        alfa = 0.0417737 + 0.7451833 / (skin_blood_flow + 0.585417)

    hsk = dry + esk
    c_h_c_s = 3.0 * (patm**0.53)
    if met > 0.85:
        c_h_c_s = max(c_h_c_s, 5.66 * ((met - 0.85) ** 0.39))
    c_h_r_s = c_h_r
    c_t_c_s = c_h_r_s + c_h_c_s
    r_clo_s = 1.52 / (met + 0.6944) - 0.1835
    r_cl_s = 0.155 * r_clo_s
    f_a_cl_s = 1.0 + k_clo * r_clo_s
    f_cl_s = 1.0 / (1.0 + 0.155 * f_a_cl_s * c_t_c_s * r_clo_s)
    i_m_s = 0.45
    i_cl_s = i_m_s * c_h_c_s / c_t_c_s * (1.0 - f_cl_s) / (c_h_c_s / c_t_c_s - f_cl_s * i_m_s)
    r_a_s = 1.0 / (f_a_cl_s * c_t_c_s)
    r_ea_s = 1.0 / (lr * f_a_cl_s * c_h_c_s)
    r_ecl_s = r_cl_s / (lr * i_cl_s)
    h_d_s = 1.0 / (r_a_s + r_cl_s)
    h_e_s = 1.0 / (r_ea_s + r_ecl_s)

    def balance_err(s_c: float) -> float:
        return (
            hsk
            - h_d_s * (temp_skin - s_c)
            - p_wet * h_e_s * (_p_sat_torr(temp_skin) - 0.5 * _p_sat_torr(s_c))
        )

    x1 = temp_skin - hsk / h_d_s
    y1 = balance_err(x1)
    dx = 0.001
    for _ in range(100):
        y2 = balance_err(x1 + dx)
        denom = y2 - y1
        if abs(denom) < 1e-12:
            break
        x1 = x1 - y1 * dx / denom
        y1 = balance_err(x1)
        if abs(y1) < 1e-4:
            break
    return x1


def pmv_ppd_estimate(
    t_db_c: float,
    rh_pct: float,
    v_air_m_s: float,
    met: float = 1.15,
    clo: float = 0.5,
    t_r_c: float | None = None,
) -> tuple[float, float]:
    """ISO 7730 PMV/PPD estimate (used alongside SET for elevated-air-speed comfort reporting)."""
    tr = t_db_c if t_r_c is None else t_r_c
    # Water vapor partial pressure in Pascals (Tetens formula)
    pa = (max(0.0, min(100.0, rh_pct)) / 100.0) * 610.78 * math.exp(
        17.27 * t_db_c / (t_db_c + 237.3)
    )
    icl = 0.155 * clo
    m = met * 58.15
    mw = m
    fcl = 1.0 + 1.29 * icl if icl <= 0.078 else 1.05 + 0.645 * icl
    hcf = 12.1 * math.sqrt(max(0.05, v_air_m_s))
    taa = t_db_c + 273.15
    tra = tr + 273.15
    tcla = taa + (35.5 - t_db_c) / (3.5 * icl + 0.1)
    p1 = icl * fcl
    p2 = p1 * 3.96
    p3 = p1 * 100.0
    p4 = p1 * taa
    p5 = 308.7 - 0.028 * mw + p2 * ((tra / 100.0) ** 4)
    xn = tcla / 100.0
    xf = xn
    hc = hcf
    for _ in range(150):
        xf = 0.5 * (xf + xn)
        hcn = 2.38 * (abs(100.0 * xf - taa) ** 0.25)
        hc = max(hcf, hcn)
        xn = (p5 + p4 * hc - p2 * (xf**4)) / (100.0 + p3 * hc)
        if abs(xn - xf) < 1e-5:
            break
    tcl = 100.0 * xn - 273.15
    hl1 = 3.05e-3 * (5733.0 - 6.99 * mw - pa)
    hl2 = max(0.0, 0.42 * (mw - 58.15))
    hl3 = 1.7e-5 * m * (5867.0 - pa)
    hl4 = 0.0014 * m * (34.0 - t_db_c)
    hl5 = 3.96 * fcl * ((xn**4) - ((tra / 100.0) ** 4))
    hl6 = fcl * hc * (tcl - t_db_c)
    ts = 0.303 * math.exp(-0.036 * m) + 0.028
    pmv = ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6)
    ppd = 100.0 - 95.0 * math.exp(-0.03353 * (pmv**4) - 0.2179 * (pmv**2))
    return pmv, ppd


def evaluate_dec_process(
    case_id: str,
    case_spec: ClimateCaseSpec,
    p_kpa: float = 101.325,
    effectiveness: float = 0.85,
) -> EvaporativeProcessResult:
    """Evaluate Direct Evaporative Cooling (constant-enthalpy adiabatic saturation) via CoolProp."""
    amb = moist_air_state(case_id, case_spec.t_db_c, case_spec.rh_pct, p_kpa, case_spec.name)
    t_sup_c = amb.t_db_c - effectiveness * (amb.t_db_c - amb.t_wb_c)
    t_sup_k = t_sup_c + 273.15
    p_pa = p_kpa * 1000.0
    h_amb_j_kg = amb.h_kj_kg * 1000.0

    w_sup_kg_kg = float(HAPropsSI("W", "Hda", h_amb_j_kg, "T", t_sup_k, "P", p_pa))
    sup = state_from_tdb_w(
        label=f"dec_{case_id}",
        t_db_c=t_sup_c,
        w_kg_kg=w_sup_kg_kg,
        p_kpa=p_kpa,
        name=f"DEC ({effectiveness*100:.0f}% eff) on {case_id}",
    )
    moisture_removed = amb.w_g_kg - sup.w_g_kg
    return EvaporativeProcessResult(
        process_id=f"dec_{case_id}",
        mode="DEC",
        ambient_case=case_id,
        effectiveness=effectiveness,
        leaving_t_db_c=sup.t_db_c,
        leaving_rh_pct=sup.rh_pct,
        leaving_w_g_kg=sup.w_g_kg,
        leaving_h_kj_kg=sup.h_kj_kg,
        leaving_hi_c=sup.hi_c,
        leaving_wbgt_in_c=sup.wbgt_in_c,
        moisture_removed_g_kg=moisture_removed,
        dehumidifies=moisture_removed > 0.05,
    )


def evaluate_iec_process(
    case_id: str,
    case_spec: ClimateCaseSpec,
    p_kpa: float = 101.325,
    effectiveness: float = 0.80,
) -> EvaporativeProcessResult:
    """Evaluate Dew-Point Indirect Evaporative Cooling (M-Cycle, constant W) via CoolProp."""
    amb = moist_air_state(case_id, case_spec.t_db_c, case_spec.rh_pct, p_kpa, case_spec.name)
    t_sup_c = amb.t_db_c - effectiveness * (amb.t_db_c - amb.t_dp_c)
    sup = state_from_tdb_w(
        label=f"iec_{case_id}",
        t_db_c=t_sup_c,
        w_kg_kg=amb.w_kg_kg,
        p_kpa=p_kpa,
        name=f"Dew-Point IEC ({effectiveness*100:.0f}% eff) on {case_id}",
    )
    moisture_removed = amb.w_g_kg - sup.w_g_kg
    return EvaporativeProcessResult(
        process_id=f"iec_{case_id}",
        mode="IEC",
        ambient_case=case_id,
        effectiveness=effectiveness,
        leaving_t_db_c=sup.t_db_c,
        leaving_rh_pct=sup.rh_pct,
        leaving_w_g_kg=sup.w_g_kg,
        leaving_h_kj_kg=sup.h_kj_kg,
        leaving_hi_c=sup.hi_c,
        leaving_wbgt_in_c=sup.wbgt_in_c,
        moisture_removed_g_kg=moisture_removed,
        dehumidifies=moisture_removed > 0.05,
    )


def run_psychrometrics(params: SystemParams | None = None) -> PsychrometricsResult:
    """Execute full F02 Accra psychrometric, SET air-speed sweep, and evap-failure model."""
    cfg = params if params is not None else load_system_params()
    p_kpa = cfg.climate.atm_pressure_kpa
    targets = cfg.climate.comfort_targets

    cases: dict[str, MoistAirState] = {}
    climate_cases = {
        "a1": cfg.climate.cases.a1,
        "a2": cfg.climate.cases.a2,
        "b": cfg.climate.cases.b,
        "c": cfg.climate.cases.c,
        "d_harmattan": cfg.climate.cases.d_harmattan,
    }
    for case_id, cspec in climate_cases.items():
        cases[case_id] = moist_air_state(case_id, cspec.t_db_c, cspec.rh_pct, p_kpa, cspec.name)

    cases["cabin_conventional"] = moist_air_state(
        "cabin_conventional",
        targets.conventional_ref_t_db_c,
        targets.conventional_ref_rh_pct,
        p_kpa,
        "Conventional Still-Air Cabin Reference",
    )
    cases["cabin_adaptive"] = moist_air_state(
        "cabin_adaptive",
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        p_kpa,
        "TrotroCool-48 Adaptive Microclimate Bulk Target",
    )
    cases["evap_supply"] = moist_air_state(
        "evap_supply",
        targets.evap_supply_t_db_c,
        targets.evap_supply_rh_pct,
        p_kpa,
        "Evaporator Supply Air State",
    )

    set_0_1 = gagge_set_c(
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        0.1,
        met=targets.met,
        clo=targets.clo,
        p_atm_kpa=p_kpa,
    )
    set_0_2 = gagge_set_c(
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        0.2,
        met=targets.met,
        clo=targets.clo,
        p_atm_kpa=p_kpa,
    )

    speeds = sorted(
        {
            0.1,
            0.2,
            0.4,
            0.6,
            targets.v_jet_min_m_s,
            targets.v_jet_nom_m_s,
            targets.v_jet_max_m_s,
        }
    )
    sweep: list[AirSpeedComfortPoint] = []
    for v in speeds:
        set_v = gagge_set_c(
            targets.bulk_t_db_c,
            targets.bulk_rh_pct,
            v,
            met=targets.met,
            clo=targets.clo,
            p_atm_kpa=p_kpa,
        )
        sweep.append(
            AirSpeedComfortPoint(
                v_air_m_s=v,
                set_c=set_v,
                delta_set_vs_0_2_c=set_v - set_0_2,
                delta_set_vs_0_1_c=set_v - set_0_1,
                ashrae_55_local_control_req=v > 0.8,
            )
        )

    set_jet_nom = gagge_set_c(
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        targets.v_jet_nom_m_s,
        met=targets.met,
        clo=targets.clo,
        p_atm_kpa=p_kpa,
    )
    # Effective comfort SET in cabin_adaptive compares elevated jet speed vs still air (0.2 m/s)
    pmv_jet, ppd_jet = pmv_ppd_estimate(
        targets.bulk_t_db_c,
        targets.bulk_rh_pct,
        targets.v_jet_nom_m_s,
        met=targets.met,
        clo=targets.clo,
    )
    cabin_adaptive_comfort = {
        "set_still_0_1_c": set_0_1,
        "set_still_c": set_0_2,
        "set_jet_c": set_jet_nom,
        "delta_set_c": set_jet_nom - set_0_2,
        "delta_set_vs_0_1_c": set_jet_nom - set_0_1,
        "pmv_jet": pmv_jet,
        "ppd_jet_pct": ppd_jet,
    }

    evap_failures: dict[str, EvaporativeProcessResult] = {
        "dec_a1": evaluate_dec_process("a1", cfg.climate.cases.a1, p_kpa, effectiveness=0.85),
        "dec_a2": evaluate_dec_process("a2", cfg.climate.cases.a2, p_kpa, effectiveness=0.85),
        "iec_a1": evaluate_iec_process("a1", cfg.climate.cases.a1, p_kpa, effectiveness=0.80),
        "iec_a2": evaluate_iec_process("a2", cfg.climate.cases.a2, p_kpa, effectiveness=0.80),
    }

    return PsychrometricsResult(
        atm_pressure_kpa=p_kpa,
        coolprop_version=str(CoolProp.__version__),
        cases=cases,
        cabin_adaptive_comfort=cabin_adaptive_comfort,
        air_speed_sweep=sweep,
        evaporative_failure_cases=evap_failures,
    )
