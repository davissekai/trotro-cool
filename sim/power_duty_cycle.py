"""Feature F07: 48V SELV Power, LiFePO4 Jam Endurance & 14-Hr Accra Shift Duty Cycle."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from spec.schema import SkuSpec, SystemParams, load_system_params


@dataclass(frozen=True)
class CableSizingResult:
    """Temperature-corrected 25 mm2 SAE J1128 I2R voltage drop and ampacity check."""

    wire_awg: str
    area_mm2: float
    round_trip_m: float
    temp_hot_c: float
    i_48v_nom_a: float
    dv_48v_v: float
    dv_48v_pct: float
    p_i2r_48v_w: float
    dv_24v_v: float
    dv_24v_pct: float
    p_i2r_24v_w: float
    i_12v_equiv_a: float
    dv_12v_v: float
    dv_12v_pct: float
    p_i2r_12v_equiv_w: float
    i2r_reduction_factor: float
    ampacity_derated_a: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkuPowerDutyCycleResult:
    """Complete F07 power balance, 14-hr shift SoC, and cable sizing for one SKU."""

    sku_code: str
    pack_kwh: float
    usable_dod_pct: float
    usable_pack_kwh: float
    v_nom_v: float
    v_min_v: float
    v_max_charge_v: float
    selv_compliant: bool
    engine_off_jam_endurance_min: float
    engine_off_jam_endurance_mist_min: float
    idle_net_battery_draw_w: float
    idle_continuous_endurance_hr: float
    cruise_net_recharge_w: float
    jam_60min_idle_recovery_min: float
    tier2_cruise_net_w: float
    shift_14hr: dict[str, Any]
    tier1_min_soc_pct: float
    tier1_end_soc_pct: float
    tier1_survives_shift: bool
    tier2_min_soc_pct: float
    tier2_end_soc_pct: float
    tier2_depleted_hr: float | None
    tier2_survives_shift: bool
    overcast_monsoon_min_soc_pct: float
    overcast_monsoon_end_soc_pct: float
    harmattan_stress_min_soc_pct: float
    harmattan_stress_end_soc_pct: float
    cable_sizing: CableSizingResult
    vault_shaded_max_c: float
    roof_soak_max_c: float
    v_bus_min_v: float
    v_bus_max_v: float
    eco_mode_cutoff: dict[str, Any]
    pv_mppt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cable_sizing"] = self.cable_sizing.to_dict()
        return d


@dataclass(frozen=True)
class PowerDutyCycleResult:
    """Complete F07 simulation output across all 3 SKUs."""

    skus: dict[str, SkuPowerDutyCycleResult]

    def to_dict(self) -> dict[str, Any]:
        return {"skus": {k: v.to_dict() for k, v in self.skus.items()}}


def _accra_shift_schedule(n_steps: int = 840) -> tuple[list[float], list[str], list[float]]:
    """Build deterministic 14-hr Accra corridor shift (06:00-20:00, dt = 1 min)."""
    # Segment blocks: (duration_min, mode, load_scale_factor)
    blocks: list[tuple[int, str, float]] = [
        # 06:00-07:00 Morning pull-down & depot loading
        (30, "idle_jam", 0.65),
        (30, "cruise", 0.65),
        # 07:00-09:30 Morning peak congestion (Kasoa-Mallam / Madina-Circle)
        (45, "idle_jam", 0.85),
        (15, "cruise", 0.85),
        (45, "idle_jam", 0.90),
        (45, "cruise", 0.90),
        # 09:30-12:00 Midday CBD market traffic
        (30, "cruise", 0.95),
        (60, "idle_jam", 1.00),
        (60, "idle_jam", 1.00),
        # 12:00-13:30 Extreme Noon Gridlock Test (60 min Engine-OFF jam + 30 min cruise recovery)
        (60, "engine_off_jam", 1.00),
        (30, "cruise", 1.00),
        # 13:30-16:00 Afternoon transit
        (45, "idle_jam", 1.00),
        (45, "cruise", 1.00),
        (60, "idle_jam", 1.00),
        # 16:00-19:30 Evening peak congestion (Tema Motorway / Liberation Rd)
        (30, "cruise", 0.95),
        (60, "idle_jam", 0.95),
        (30, "cruise", 0.90),
        (60, "idle_jam", 0.85),
        (30, "cruise", 0.80),
        # 19:30-20:00 Return cruise to depot
        (30, "cruise", 0.70),
    ]
    modes: list[str] = []
    load_factors: list[float] = []
    for dur, mode, lf in blocks:
        modes.extend([mode] * dur)
        load_factors.extend([lf] * dur)
    modes = modes[:n_steps]
    load_factors = load_factors[:n_steps]
    time_hr = [6.0 + i / 60.0 for i in range(n_steps)]
    return time_hr, modes, load_factors


def _diurnal_pv_w(t_hr: float, noon_w: float, daily_kwh: float) -> float:
    """Deterministic solar PV profile calibrated to exact daily_harvest_kwh and noon peak."""
    if noon_w <= 0.0 or daily_kwh <= 0.0 or t_hr <= 6.0 or t_hr >= 18.0:
        return 0.0
    s = math.sin(math.pi * (t_hr - 6.0) / 12.0)
    if s <= 0.0:
        return 0.0

    # Calibrate sin^p_exp so noon peak equals noon_w exactly and 12-hr integral equals daily_kwh
    target_area_hr = (daily_kwh * 1000.0) / noon_w
    if target_area_hr >= 11.95:
        return noon_w

    def _area_hours(p: float) -> float:
        return (
            (12.0 / math.pi)
            * math.sqrt(math.pi)
            * math.gamma(0.5 * (p + 1.0))
            / math.gamma(0.5 * p + 1.0)
        )

    lo_p, hi_p = 0.05, 25.0
    for _ in range(45):
        mid_p = 0.5 * (lo_p + hi_p)
        if _area_hours(mid_p) > target_area_hr:
            lo_p = mid_p
        else:
            hi_p = mid_p
    p_exp = 0.5 * (lo_p + hi_p)
    return noon_w * (s**p_exp)


def _lifepo4_bus_voltage_v(soc_pct: float, p_net_w: float, sku: SkuSpec) -> float:
    """Estimate 16S LiFePO4 pack terminal voltage (V) from SoC OCV curve + I*R_pack."""
    soc_frac = max(0.0, min(1.0, soc_pct / 100.0))
    # 16S EVE LF105 OCV from ~50.4 V (10% SoC) across 52.8 V flat plateau to 55.2 V (98% SoC)
    v_ocv = 50.2 + 2.8 * (soc_frac**0.35) + 2.2 * (soc_frac**3.0)
    r_pack_ohm = 0.010  # 16 cells * 0.55 mOhm + busbars/BMS MOSFETs
    i_batt_a = p_net_w / max(sku.electrical.v_min_v, v_ocv)
    v_term = v_ocv + i_batt_a * r_pack_ohm
    return max(sku.electrical.v_min_v, min(sku.electrical.v_max_charge_v, v_term))


def _integrate_shift_soc(
    sku: SkuSpec,
    time_hr: list[float],
    modes: list[str],
    load_factors: list[float],
    *,
    use_tier1_alt: bool,
    pv_scale: float,
    hvac_scale: float,
    p_hvac_idle_w: float,
    p_hvac_cruise_w: float,
    eco_trigger_soc_pct: float = 20.0,
) -> tuple[list[float], list[float], list[float], list[float], float | None, list[float]]:
    """Integrate 14-hr battery SoC with 1-min Euler steps and BMS Eco-Mode throttle."""
    pack_wh = sku.electrical.pack_kwh * 1000.0
    soc_min = 100.0 - sku.electrical.usable_dod_pct  # 15.0%
    soc_max = 98.0
    soc = 90.0
    eta_chg = 0.97
    eta_dis = 0.98
    dt_hr = 1.0 / 60.0

    soc_hist: list[float] = []
    hvac_hist: list[float] = []
    pv_hist: list[float] = []
    gen_hist: list[float] = []
    v_bus_hist: list[float] = []
    depleted_hr: float | None = None

    for t_h, mode, lf in zip(time_hr, modes, load_factors, strict=True):
        pv_w = pv_scale * _diurnal_pv_w(t_h, sku.solar_canopy.noon_harvest_w, sku.solar_canopy.daily_harvest_kwh)
        if mode == "cruise":
            p_hvac = p_hvac_cruise_w * lf * hvac_scale
            p_gen = (
                sku.electrical.alt_48v_cruise_w
                if use_tier1_alt
                else sku.electrical.dc_dc_tier2_w * 0.93
            )
        elif mode == "idle_jam":
            p_hvac = p_hvac_idle_w * lf * hvac_scale
            p_gen = (
                sku.electrical.alt_48v_idle_w
                if use_tier1_alt
                else sku.vehicle.oem_alt_idle_spare_w * 0.92
            )
        else:  # engine_off_jam
            p_hvac = p_hvac_idle_w * lf * hvac_scale
            p_gen = 0.0

        # Firmware Eco-Mode derate (50% compressor power) below eco_trigger_soc_pct
        if soc <= eco_trigger_soc_pct:
            p_hvac *= 0.50

        p_net = pv_w + p_gen - p_hvac
        if p_net >= 0.0:
            dsoc = (p_net * eta_chg * dt_hr / pack_wh) * 100.0
        else:
            dsoc = (p_net / eta_dis * dt_hr / pack_wh) * 100.0

        v_bus = _lifepo4_bus_voltage_v(soc, p_net, sku)
        soc = max(soc_min, min(soc_max, soc + dsoc))
        if soc <= soc_min + 1e-6 and depleted_hr is None:
            depleted_hr = t_h

        soc_hist.append(soc)
        hvac_hist.append(p_hvac)
        pv_hist.append(pv_w)
        gen_hist.append(p_gen)
        v_bus_hist.append(v_bus)

    return soc_hist, hvac_hist, pv_hist, gen_hist, depleted_hr, v_bus_hist


def compute_cable_sizing(sku: SkuSpec) -> CableSizingResult:
    """Compute temperature-corrected 25 mm2 (4 AWG) SAE J1128 cable I2R drop across 48V/24V/12V."""
    area_mm2 = 25.0
    area_m2 = area_mm2 * 1e-6
    round_trip_m = 5.0
    temp_hot_c = 65.0
    rho_cu_20 = 1.724e-8
    alpha_cu = 0.00393
    r_wire = (rho_cu_20 * (1.0 + alpha_cu * (temp_hot_c - 20.0)) * round_trip_m) / area_m2
    r_contacts = 0.0012  # Anderson SB120 + Littelfuse MEGA 70V SF51
    r_tot = r_wire + r_contacts

    p_load_w = sku.cooling_pod.elec_power_nom_kw * 1000.0

    i_48 = p_load_w / sku.electrical.v_nom_v
    dv_48 = i_48 * r_tot
    dv_48_pct = (dv_48 / sku.electrical.v_nom_v) * 100.0
    p_i2r_48 = (i_48**2) * r_tot

    v_24 = sku.electrical.aux_rail_v
    i_24 = p_load_w / v_24
    dv_24 = i_24 * r_tot
    dv_24_pct = (dv_24 / v_24) * 100.0
    p_i2r_24 = (i_24**2) * r_tot

    v_12 = 12.8
    i_12 = p_load_w / v_12
    dv_12 = i_12 * r_tot
    dv_12_pct = (dv_12 / v_12) * 100.0
    p_i2r_12 = (i_12**2) * r_tot

    i2r_factor = p_i2r_12 / p_i2r_48 if p_i2r_48 > 0.0 else 16.0
    # 125 C SAE J1128 TXL 4 AWG base ampacity 170 A @ 25 C ambient, derated to 65 C
    ampacity_25c = 170.0
    ampacity_derated = ampacity_25c * math.sqrt((125.0 - temp_hot_c) / (125.0 - 25.0))

    return CableSizingResult(
        wire_awg="4 AWG",
        area_mm2=area_mm2,
        round_trip_m=round_trip_m,
        temp_hot_c=temp_hot_c,
        i_48v_nom_a=i_48,
        dv_48v_v=dv_48,
        dv_48v_pct=dv_48_pct,
        p_i2r_48v_w=p_i2r_48,
        dv_24v_v=dv_24,
        dv_24v_pct=dv_24_pct,
        p_i2r_24v_w=p_i2r_24,
        i_12v_equiv_a=i_12,
        dv_12v_v=dv_12,
        dv_12v_pct=dv_12_pct,
        p_i2r_12v_equiv_w=p_i2r_12,
        i2r_reduction_factor=i2r_factor,
        ampacity_derated_a=ampacity_derated,
    )


def analyze_sku_power_duty_cycle(
    sku: SkuSpec,
    params: SystemParams | None = None,
) -> SkuPowerDutyCycleResult:
    """Run analytical benchmarks and 14-hr shift integration for one SKU."""
    cfg = params if params is not None else load_system_params()
    e_usable_wh = sku.usable_pack_kwh * 1000.0
    p_hvac_idle_w = sku.cooling_pod.elec_power_nom_kw * 1000.0
    mist_factor = 1.0 + 0.45 * (sku.cooling_pod.condensate_mist_cop_boost_pct / 100.0)
    p_hvac_idle_mist_w = p_hvac_idle_w / mist_factor
    p_hvac_cruise_w = 0.82 * p_hvac_idle_w  # Ram-air condenser cooling in moving traffic
    p_pv_noon = sku.solar_canopy.noon_harvest_w

    net_off_w = max(1.0, p_hvac_idle_w - p_pv_noon)
    engine_off_min = (e_usable_wh / net_off_w) * 60.0
    net_off_mist_w = max(1.0, p_hvac_idle_mist_w - p_pv_noon)
    engine_off_mist_min = (e_usable_wh / net_off_mist_w) * 60.0

    idle_deficit_w = max(0.0, p_hvac_idle_w - sku.electrical.alt_48v_idle_w - p_pv_noon)
    idle_endurance_hr = (
        (e_usable_wh / idle_deficit_w) if idle_deficit_w > 0.0 else 24.0
    )

    cruise_net_rec_w = sku.electrical.alt_48v_cruise_w + p_pv_noon - p_hvac_cruise_w
    jam_recovery_min = (
        (idle_deficit_w / cruise_net_rec_w) * 60.0
        if (idle_deficit_w > 0.0 and cruise_net_rec_w > 0.0)
        else 0.0
    )

    tier2_cruise_net_w = sku.electrical.dc_dc_tier2_w * 0.93 + p_pv_noon - p_hvac_cruise_w

    hard_cutoff_soc_pct = 100.0 - sku.electrical.usable_dod_pct  # 15.0%
    eco_trigger_soc_pct = min(25.0, hard_cutoff_soc_pct + 5.0)  # 20.0%

    time_hr, modes, load_factors = _accra_shift_schedule(840)

    # 1. Tier-1 48V Alternator + Clear Sky PV
    soc_t1, hvac_t1, pv_t1, alt_t1, _, v_bus_t1 = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=True,
        pv_scale=1.0,
        hvac_scale=1.0,
        p_hvac_idle_w=p_hvac_idle_mist_w,
        p_hvac_cruise_w=p_hvac_cruise_w,
        eco_trigger_soc_pct=eco_trigger_soc_pct,
    )
    # 2. Tier-2 Stock 12V/24V DC-DC + Clear Sky PV
    soc_t2, _, _, dcdc_t2, dep_t2_hr, _ = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=False,
        pv_scale=1.0,
        hvac_scale=1.0,
        p_hvac_idle_w=p_hvac_idle_mist_w,
        p_hvac_cruise_w=p_hvac_cruise_w,
        eco_trigger_soc_pct=eco_trigger_soc_pct,
    )
    # 3. Overcast Monsoon Tier-1 (150 W/m2 -> 16% PV, 24% lower solar HVAC load)
    soc_mon, _, _, _, _, _ = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=True,
        pv_scale=0.16,
        hvac_scale=0.76,
        p_hvac_idle_w=p_hvac_idle_mist_w,
        p_hvac_cruise_w=p_hvac_cruise_w,
        eco_trigger_soc_pct=eco_trigger_soc_pct,
    )
    # 4. Harmattan Dust Stress Tier-1 (80% PV haze, +6% condenser pressure penalty)
    soc_har, _, _, _, _, _ = _integrate_shift_soc(
        sku,
        time_hr,
        modes,
        load_factors,
        use_tier1_alt=True,
        pv_scale=0.80,
        hvac_scale=1.06,
        p_hvac_idle_w=p_hvac_idle_mist_w,
        p_hvac_cruise_w=p_hvac_cruise_w,
        eco_trigger_soc_pct=eco_trigger_soc_pct,
    )

    soc_floor = hard_cutoff_soc_pct + 0.1
    cable = compute_cable_sizing(sku)

    # Dynamic thermal soak calculations from Accra Case A1 ambient + solar + pack I2R
    t_amb_a1 = cfg.climate.cases.a1.t_db_c
    i_a1 = cfg.climate.cases.a1.i_horiz_w_m2
    roof_soak_max_c = t_amb_a1 + (0.55 * i_a1) / 12.0
    p_pack_i2r_w = (cable.i_48v_nom_a**2) * 0.010
    vault_shaded_max_c = t_amb_a1 + min(8.0, p_pack_i2r_w * 0.145)

    # PV MPPT Voc & current check (Victron SmartSolar MPPT 100/20-48V)
    n_series = 5 if sku.solar_canopy.n_panels == 5 else min(sku.solar_canopy.n_panels, 4)
    panel_voc_stc_v = 18.8  # 32-cell 200W monocrystalline ETFE panel
    t_cell_min_c = 18.0
    temp_coeff_voc_per_c = 0.0028
    string_voc_max_v = n_series * panel_voc_stc_v * (
        1.0 + temp_coeff_voc_per_c * (25.0 - t_cell_min_c)
    )
    pv_mppt = {
        "mppt_model": "Victron SmartSolar MPPT 100/20-48V",
        "mppt_max_voc_v": 100.0,
        "mppt_max_current_a": 20.0,
        "n_panels": sku.solar_canopy.n_panels,
        "n_series_string": n_series,
        "panel_voc_stc_v": panel_voc_stc_v,
        "string_voc_max_v": string_voc_max_v,
        "noon_harvest_w": sku.solar_canopy.noon_harvest_w,
        "daily_harvest_kwh": sku.solar_canopy.daily_harvest_kwh,
        "total_wp": sku.solar_canopy.total_wp,
        "voc_compliant": string_voc_max_v < 100.0,
    }

    eco_mode_cutoff = {
        "eco_trigger_soc_pct": eco_trigger_soc_pct,
        "hard_cutoff_soc_pct": hard_cutoff_soc_pct,
        "eco_power_scale": 0.50,
        "usable_dod_pct": sku.electrical.usable_dod_pct,
    }

    return SkuPowerDutyCycleResult(
        sku_code=sku.sku_code,
        pack_kwh=sku.electrical.pack_kwh,
        usable_dod_pct=sku.electrical.usable_dod_pct,
        usable_pack_kwh=sku.usable_pack_kwh,
        v_nom_v=sku.electrical.v_nom_v,
        v_min_v=sku.electrical.v_min_v,
        v_max_charge_v=sku.electrical.v_max_charge_v,
        selv_compliant=sku.electrical.v_max_charge_v < sku.electrical.selv_limit_v,
        engine_off_jam_endurance_min=engine_off_min,
        engine_off_jam_endurance_mist_min=engine_off_mist_min,
        idle_net_battery_draw_w=idle_deficit_w,
        idle_continuous_endurance_hr=idle_endurance_hr,
        cruise_net_recharge_w=cruise_net_rec_w,
        jam_60min_idle_recovery_min=jam_recovery_min,
        tier2_cruise_net_w=tier2_cruise_net_w,
        shift_14hr={
            "dt_min": 1.0,
            "time_hr": time_hr,
            "mode": modes,
            "hvac_load_w": hvac_t1,
            "pv_clear_w": pv_t1,
            "tier1_alt_w": alt_t1,
            "tier2_dcdc_w": dcdc_t2,
            "soc_tier1_pct": soc_t1,
            "soc_tier2_pct": soc_t2,
            "soc_overcast_tier1_pct": soc_mon,
            "soc_harmattan_tier1_pct": soc_har,
            "v_bus_tier1_v": v_bus_t1,
        },
        tier1_min_soc_pct=min(soc_t1),
        tier1_end_soc_pct=soc_t1[-1],
        tier1_survives_shift=min(soc_t1) > soc_floor,
        tier2_min_soc_pct=min(soc_t2),
        tier2_end_soc_pct=soc_t2[-1],
        tier2_depleted_hr=dep_t2_hr,
        tier2_survives_shift=dep_t2_hr is None and min(soc_t2) > soc_floor,
        overcast_monsoon_min_soc_pct=min(soc_mon),
        overcast_monsoon_end_soc_pct=soc_mon[-1],
        harmattan_stress_min_soc_pct=min(soc_har),
        harmattan_stress_end_soc_pct=soc_har[-1],
        cable_sizing=cable,
        vault_shaded_max_c=vault_shaded_max_c,
        roof_soak_max_c=roof_soak_max_c,
        v_bus_min_v=min(v_bus_t1),
        v_bus_max_v=max(v_bus_t1),
        eco_mode_cutoff=eco_mode_cutoff,
        pv_mppt=pv_mppt,
    )


def run_power_duty_cycle(params: SystemParams | None = None) -> PowerDutyCycleResult:
    """Execute F07 power, battery endurance, and 14-hr shift duty cycle across all 3 SKUs."""
    cfg = params if params is not None else load_system_params()
    sku_map = {
        "sku_m_sprinter": cfg.skus.sku_m_sprinter,
        "sku_l_coaster": cfg.skus.sku_l_coaster,
        "sku_s_hiace": cfg.skus.sku_s_hiace,
    }
    return PowerDutyCycleResult(
        skus={k: analyze_sku_power_duty_cycle(v, cfg) for k, v in sku_map.items()}
    )
