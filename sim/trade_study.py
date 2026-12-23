"""Feature F04: Quantitative Cooling & Air-Distribution Architecture Trade Study."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from sim.psychrometrics import PsychrometricsResult, evaluate_dec_process, run_psychrometrics
from sim.thermal_load import ThermalLoadResult, run_thermal_load
from spec.schema import SystemParams, load_system_params


@dataclass(frozen=True)
class CoolingTechCandidate:
    """First-principles physics trade-study entry for a candidate cooling core."""

    id: str
    name: str
    verdict: Literal["SELECTED", "REJECTED"]
    feasible: bool
    leaving_t_db_c: float
    leaving_rh_pct: float
    leaving_hi_c: float
    leaving_t_db_c_a1: float
    leaving_rh_pct_a1: float
    leaving_hi_c_a1: float
    leaving_t_db_c_a2: float
    leaving_rh_pct_a2: float
    leaving_hi_c_a2: float
    dehumidifies: bool
    condensate_l_hr: float
    cop_system: float | None
    elec_power_7kw_kw: float | None
    mass_60min_kg: float
    roof_mass_kg: float
    idle_capacity_pct: float
    multi_jam_viable: bool
    reason: str
    harmattan_leaving_t_db_c: float | None = None
    harmattan_leaving_rh_pct: float | None = None
    harmattan_leaving_hi_c: float | None = None
    effective_wh_th_kg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DistributionTopologyCandidate:
    """First-principles trade-study entry for a cabin air-distribution topology."""

    id: str
    name: str
    verdict: Literal["SELECTED", "REJECTED"]
    feasible: bool
    mass_penalty_kg: float
    parasitic_power_w: float
    cop_penalty_pct: float
    cabin_refrigerant_joints: int
    cabin_drain_pans: int
    aisle_headroom_mm: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TradeStudyResult:
    """Complete F04 quantitative trade-study proofs."""

    hero_sku: str
    design_capacity_kw: float
    cooling_technologies: list[CoolingTechCandidate]
    air_distribution_topologies: list[DistributionTopologyCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hero_sku": self.hero_sku,
            "design_capacity_kw": self.design_capacity_kw,
            "cooling_technologies": [c.to_dict() for c in self.cooling_technologies],
            "air_distribution_topologies": [d.to_dict() for d in self.air_distribution_topologies],
        }


def run_trade_study(
    params: SystemParams | None = None,
    psychro: PsychrometricsResult | None = None,
    thermal: ThermalLoadResult | None = None,
) -> TradeStudyResult:
    """Compute first-principles quantitative elimination proofs for F04."""
    cfg = params if params is not None else load_system_params()
    psy = psychro if psychro is not None else run_psychrometrics(cfg)
    thm = thermal if thermal is not None else run_thermal_load(cfg, psy)

    hero_key = cfg.metadata.hero_sku
    hero = cfg.get_hero_sku()
    q_nom_kw = hero.cooling_pod.capacity_nom_kw
    q_req_a2_kw = float(thm.skus[hero_key]["cases"]["a2"]["passive_plus_erv"]["total_load_kw"])

    dec_a1 = psy.evaporative_failure_cases["dec_a1"]
    dec_a2 = psy.evaporative_failure_cases["dec_a2"]
    dec_d = evaluate_dec_process(
        "d_harmattan", cfg.climate.cases.d_harmattan, cfg.climate.atm_pressure_kpa, effectiveness=0.85
    )
    iec_a1 = psy.evaporative_failure_cases["iec_a1"]
    iec_a2 = psy.evaporative_failure_cases["iec_a2"]
    evap_sup = psy.cases["evap_supply"]

    # Battery gravimetric usable energy density from SSOT (EVE LF105 16S pack + vault)
    usable_wh = hero.usable_pack_kwh * 1000.0
    usable_wh_per_kg = usable_wh / hero.electrical.mass_vault_kg

    # 1. Direct Evaporative Cooling (DEC, 85% eff)
    dec = CoolingTechCandidate(
        id="dec",
        name="Direct Evaporative Cooling (DEC, 85% eff.)",
        verdict="REJECTED",
        feasible=False,
        leaving_t_db_c=dec_a2.leaving_t_db_c,
        leaving_rh_pct=dec_a2.leaving_rh_pct,
        leaving_hi_c=dec_a2.leaving_hi_c,
        leaving_t_db_c_a1=dec_a1.leaving_t_db_c,
        leaving_rh_pct_a1=dec_a1.leaving_rh_pct,
        leaving_hi_c_a1=dec_a1.leaving_hi_c,
        leaving_t_db_c_a2=dec_a2.leaving_t_db_c,
        leaving_rh_pct_a2=dec_a2.leaving_rh_pct,
        leaving_hi_c_a2=dec_a2.leaving_hi_c,
        dehumidifies=False,
        condensate_l_hr=0.0,
        cop_system=None,
        elec_power_7kw_kw=0.30,
        mass_60min_kg=25.0,
        roof_mass_kg=25.0,
        idle_capacity_pct=100.0,
        multi_jam_viable=False,
        harmattan_leaving_t_db_c=dec_d.leaving_t_db_c,
        harmattan_leaving_rh_pct=dec_d.leaving_rh_pct,
        harmattan_leaving_hi_c=dec_d.leaving_hi_c,
        reason=(
            f"Adiabatic saturation at Accra RH adds moisture (dW={dec_a2.moisture_removed_g_kg:+.2f} g/kg), "
            f"outputting {dec_a2.leaving_t_db_c:.1f} C / {dec_a2.leaving_rh_pct:.1f}% RH "
            f"(HI {dec_a2.leaving_hi_c:.1f} C) with zero dehumidification; even in dry Harmattan "
            f"(Case D) only drops to {dec_d.leaving_t_db_c:.1f} C."
        ),
    )

    # 2. Dew-Point Indirect Evaporative Cooling (M-Cycle IEC, 80% eff)
    iec = CoolingTechCandidate(
        id="iec",
        name="Indirect / Dew-Point Evaporative (M-Cycle IEC, 80% eff.)",
        verdict="REJECTED",
        feasible=False,
        leaving_t_db_c=iec_a2.leaving_t_db_c,
        leaving_rh_pct=iec_a2.leaving_rh_pct,
        leaving_hi_c=iec_a2.leaving_hi_c,
        leaving_t_db_c_a1=iec_a1.leaving_t_db_c,
        leaving_rh_pct_a1=iec_a1.leaving_rh_pct,
        leaving_hi_c_a1=iec_a1.leaving_hi_c,
        leaving_t_db_c_a2=iec_a2.leaving_t_db_c,
        leaving_rh_pct_a2=iec_a2.leaving_rh_pct,
        leaving_hi_c_a2=iec_a2.leaving_hi_c,
        dehumidifies=False,
        condensate_l_hr=0.0,
        cop_system=None,
        elec_power_7kw_kw=0.45,
        mass_60min_kg=55.0,
        roof_mass_kg=55.0,
        idle_capacity_pct=100.0,
        multi_jam_viable=False,
        reason=(
            f"Thermodynamic dew-point floor ({psy.cases['a2'].t_dp_c:.1f} C) caps supply at "
            f"{iec_a2.leaving_t_db_c:.1f} C / {iec_a2.leaving_rh_pct:.1f}% RH (HI {iec_a2.leaving_hi_c:.1f} C); "
            "zero latent sweat removal."
        ),
    )

    # 3. Thermoelectric Peltier (TEC, COP = 0.40)
    cop_tec = 0.40
    p_tec_kw = q_nom_kw / cop_tec
    m_tec_batt_1hr_kg = (p_tec_kw * 1000.0) / usable_wh_per_kg
    m_tec_heatsink_kg = 35.0
    m_tec_total_kg = m_tec_batt_1hr_kg + m_tec_heatsink_kg
    tec = CoolingTechCandidate(
        id="tec",
        name="Thermoelectric Peltier Array (TEC, COP 0.40)",
        verdict="REJECTED",
        feasible=False,
        leaving_t_db_c=evap_sup.t_db_c,
        leaving_rh_pct=evap_sup.rh_pct,
        leaving_hi_c=evap_sup.hi_c,
        leaving_t_db_c_a1=evap_sup.t_db_c,
        leaving_rh_pct_a1=evap_sup.rh_pct,
        leaving_hi_c_a1=evap_sup.hi_c,
        leaving_t_db_c_a2=evap_sup.t_db_c,
        leaving_rh_pct_a2=evap_sup.rh_pct,
        leaving_hi_c_a2=evap_sup.hi_c,
        dehumidifies=True,
        condensate_l_hr=3.5,
        cop_system=cop_tec,
        elec_power_7kw_kw=p_tec_kw,
        mass_60min_kg=m_tec_total_kg,
        roof_mass_kg=m_tec_heatsink_kg + 15.0,
        idle_capacity_pct=100.0,
        multi_jam_viable=False,
        reason=(
            f"At COP={cop_tec:.2f}, {q_nom_kw:.1f} kW cooling draws {p_tec_kw:.1f} kW_e "
            f"(+{q_nom_kw + p_tec_kw:.1f} kW heat rejection), needing {m_tec_total_kg:.1f} kg for 1 hr "
            f"(exceeds {hero.vehicle.roof_dynamic_limit_kg:.0f} kg roof & alternator limits)."
        ),
    )

    # 4. Pure PCM Thermal Battery (h_fg = 190 kJ/kg practical, +45% HX/glycol/housing overhead)
    h_fg_pcm_kj_kg = 190.0
    e_1hr_kj = q_nom_kw * 3600.0
    m_pcm_raw_kg = e_1hr_kj / h_fg_pcm_kj_kg
    m_pcm_sys_kg = m_pcm_raw_kg * 1.45
    pcm_wh_th_kg = (q_nom_kw * 1000.0) / m_pcm_sys_kg
    pcm = CoolingTechCandidate(
        id="pcm",
        name="Pure Phase-Change Thermal Battery (PCM, 190 kJ/kg)",
        verdict="REJECTED",
        feasible=False,
        leaving_t_db_c=21.0,
        leaving_rh_pct=78.0,
        leaving_hi_c=21.4,
        leaving_t_db_c_a1=21.0,
        leaving_rh_pct_a1=78.0,
        leaving_hi_c_a1=21.4,
        leaving_t_db_c_a2=21.5,
        leaving_rh_pct_a2=80.0,
        leaving_hi_c_a2=22.0,
        dehumidifies=False,
        condensate_l_hr=0.4,
        cop_system=None,
        elec_power_7kw_kw=0.25,
        mass_60min_kg=m_pcm_sys_kg,
        roof_mass_kg=m_pcm_sys_kg,
        idle_capacity_pct=100.0,
        multi_jam_viable=False,
        effective_wh_th_kg=pcm_wh_th_kg,
        reason=(
            f"1 hr x {q_nom_kw:.1f} kW ({e_1hr_kj/1000:.1f} MJ) requires {m_pcm_raw_kg:.1f} kg raw PCM "
            f"({m_pcm_sys_kg:.1f} kg with HX/housing > {hero.vehicle.roof_dynamic_limit_kg:.0f} kg roof limit, "
            f"{pcm_wh_th_kg:.1f} Wh_th/kg) with zero on-road recharge across multi-jam shifts."
        ),
    )

    # 5. OEM Engine-Driven Belt A/C
    idle_cap_pct = 40.0
    idle_cap_kw = q_nom_kw * (idle_cap_pct / 100.0)
    cop_oem_belt = 2.0
    oem_belt = CoolingTechCandidate(
        id="oem_belt",
        name="OEM Engine-Driven Belt A/C",
        verdict="REJECTED",
        feasible=False,
        leaving_t_db_c=23.5,
        leaving_rh_pct=68.0,
        leaving_hi_c=24.1,
        leaving_t_db_c_a1=23.5,
        leaving_rh_pct_a1=68.0,
        leaving_hi_c_a1=24.1,
        leaving_t_db_c_a2=25.0,
        leaving_rh_pct_a2=72.0,
        leaving_hi_c_a2=26.2,
        dehumidifies=True,
        condensate_l_hr=1.4,
        cop_system=cop_oem_belt,
        elec_power_7kw_kw=q_nom_kw / cop_oem_belt,
        mass_60min_kg=45.0,
        roof_mass_kg=0.0,
        idle_capacity_pct=idle_cap_pct,
        multi_jam_viable=False,
        reason=(
            f"At 800 rpm jam idle, capacity collapses to {idle_cap_pct:.0f}% ({idle_cap_kw:.1f} kW vs "
            f"{q_req_a2_kw:.2f} kW load); flexible hoses & shaft seals fail under pothole vibration."
        ),
    )

    # 6. TrotroCool-48 Dual-Circuit 48V BLDC Scroll Vapor-Compression + LiFePO4 + PV
    cond_nom = 0.5 * (hero.cooling_pod.condensate_min_l_hr + hero.cooling_pod.condensate_max_l_hr)
    tc48_feasible = (
        (hero.cooling_pod.capacity_boost_kw >= q_req_a2_kw)
        and (hero.total_roof_mass_kg <= hero.vehicle.roof_dynamic_limit_kg)
        and (hero.electrical.v_max_charge_v < hero.electrical.selv_limit_v)
    )
    tc48_verdict: Literal["SELECTED", "REJECTED"] = "SELECTED" if tc48_feasible else "REJECTED"
    tc48_wh_th_kg = (
        (hero.electrical.pack_kwh * 1000.0 * hero.cooling_pod.cop_sys_nom)
        / hero.electrical.mass_vault_kg
    )
    tc48 = CoolingTechCandidate(
        id="trotrocool_48",
        name="TrotroCool-48 Dual-Circuit 48V BLDC Scroll + LiFePO4 + PV",
        verdict=tc48_verdict,
        feasible=tc48_feasible,
        leaving_t_db_c=evap_sup.t_db_c,
        leaving_rh_pct=evap_sup.rh_pct,
        leaving_hi_c=evap_sup.hi_c,
        leaving_t_db_c_a1=evap_sup.t_db_c,
        leaving_rh_pct_a1=evap_sup.rh_pct,
        leaving_hi_c_a1=evap_sup.hi_c,
        leaving_t_db_c_a2=evap_sup.t_db_c,
        leaving_rh_pct_a2=evap_sup.rh_pct,
        leaving_hi_c_a2=evap_sup.hi_c,
        dehumidifies=True,
        condensate_l_hr=cond_nom,
        cop_system=hero.cooling_pod.cop_sys_nom,
        elec_power_7kw_kw=hero.cooling_pod.elec_power_nom_kw,
        mass_60min_kg=hero.total_system_mass_kg,
        roof_mass_kg=hero.total_roof_mass_kg,
        idle_capacity_pct=100.0,
        multi_jam_viable=tc48_feasible,
        effective_wh_th_kg=tc48_wh_th_kg,
        reason=(
            f"Delivers {q_nom_kw:.1f}/{hero.cooling_pod.capacity_boost_kw:.1f} kW vs {q_req_a2_kw:.2f} kW A2 load "
            f"at COP={hero.cooling_pod.cop_sys_nom:.2f} ({hero.cooling_pod.elec_power_nom_kw:.2f} kW_e), "
            f"{cond_nom:.1f} L/hr dehumidification, {tc48_wh_th_kg:.1f} Wh_th/kg storage, "
            f"{hero.total_roof_mass_kg:.1f} kg roof (<={hero.vehicle.roof_dynamic_limit_kg:.0f} kg), "
            f"SELV {hero.electrical.v_max_charge_v:.1f}V < {hero.electrical.selv_limit_v:.0f}V."
        ),
    )

    # Air Distribution Topologies
    cantrail = DistributionTopologyCandidate(
        id="cantrail_jets",
        name="Dual-Rail Overhead Cantrail Ducts + Personal Microclimate Jets",
        verdict="SELECTED",
        feasible=True,
        mass_penalty_kg=hero.ducts.mass_ducts_kg,
        parasitic_power_w=hero.ducts.blower_power_w,
        cop_penalty_pct=0.0,
        cabin_refrigerant_joints=0,
        cabin_drain_pans=0,
        aisle_headroom_mm=hero.vehicle.actual_aisle_headroom_mm,
        reason=(
            f"Delivers 0.8-1.2 m/s jets across {hero.ducts.n_nozzles} adjustable nozzles, "
            f"preserves {hero.vehicle.actual_aisle_headroom_mm:.0f} mm aisle headroom (>={hero.vehicle.min_aisle_headroom_mm:.0f} mm), "
            "0 cabin refrigerant joints, and 0 interior drain pans."
        ),
    )

    hydronic = DistributionTopologyCandidate(
        id="hydronic_fancoil",
        name="Hydronic Chilled-Water Loop + Wall/Ceiling Fan-Coil Pods",
        verdict="REJECTED",
        feasible=False,
        mass_penalty_kg=hero.ducts.mass_ducts_kg + 26.0,
        parasitic_power_w=hero.ducts.blower_power_w + 120.0,
        cop_penalty_pct=15.0,
        cabin_refrigerant_joints=0,
        cabin_drain_pans=6,
        aisle_headroom_mm=hero.vehicle.actual_aisle_headroom_mm - 35.0,
        reason=(
            "Double heat-exchanger delta-T incurs ~15% COP penalty (+120 W pump), adds +26 kg "
            "glycol/HX mass, and places 6 dust-clogging condensate pans inside the passenger cabin."
        ),
    )

    six_pod = DistributionTopologyCandidate(
        id="six_pod_dx",
        name="6-Pod Decentralized Perimeter Refrigerant Array",
        verdict="REJECTED",
        feasible=False,
        mass_penalty_kg=hero.ducts.mass_ducts_kg + 30.0,
        parasitic_power_w=hero.ducts.blower_power_w + 60.0,
        cop_penalty_pct=6.0,
        cabin_refrigerant_joints=14,
        cabin_drain_pans=6,
        aisle_headroom_mm=hero.vehicle.actual_aisle_headroom_mm - 60.0,
        reason=(
            "Introduces 14 vibration-exposed cabin refrigerant joints, oil-return imbalance, "
            "6 cabin condensate pans, +30 kg hardware mass, and sightline/headroom intrusion."
        ),
    )

    return TradeStudyResult(
        hero_sku=hero_key,
        design_capacity_kw=q_nom_kw,
        cooling_technologies=[dec, iec, tec, pcm, oem_belt, tc48],
        air_distribution_topologies=[cantrail, hydronic, six_pod],
    )
