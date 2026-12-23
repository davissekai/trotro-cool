"""Pydantic v2 strict schema validator and CLI for TrotroCool-48 Master SSOT."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "system_params.json"


def _annotation_allows_bool(annotation: Any) -> bool:
    """Return True only when a field annotation explicitly accepts bool."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _annotation_allows_bool(get_args(annotation)[0])
    if origin in (Union, types.UnionType):
        return any(_annotation_allows_bool(arg) for arg in get_args(annotation))
    if origin is Literal:
        return any(type(arg) is bool for arg in get_args(annotation))
    return annotation is bool


class StrictModel(BaseModel):
    """Base model forbidding unknown keys, non-finite floats, bool coercion, and mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_coercion(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for field_name, field_info in cls.model_fields.items():
            if (
                field_name in data
                and isinstance(data[field_name], bool)
                and not _annotation_allows_bool(field_info.annotation)
            ):
                raise ValueError(
                    f"Boolean value {data[field_name]!r} is not permitted for field '{field_name}'"
                )
        return data


class MetadataSpec(StrictModel):
    project_name: str
    version: str
    schema_version: str
    hero_sku: Literal["sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"]
    units_convention: str


class ClimateCaseSpec(StrictModel):
    name: str
    t_db_c: float
    rh_pct: float = Field(gt=0.0, le=100.0)
    i_horiz_w_m2: float = Field(gt=0.0)
    t_dp_c: float
    t_wb_c: float
    w_g_kg: float = Field(gt=0.0)
    h_kj_kg: float = Field(gt=0.0)
    hi_c: float
    wbgt_in_c: float

    @model_validator(mode="after")
    def validate_psychrometrics(self) -> ClimateCaseSpec:
        if not (self.t_dp_c <= self.t_wb_c <= self.t_db_c):
            raise ValueError(
                f"Moist-air temperature ordering violated in '{self.name}': "
                f"t_dp_c ({self.t_dp_c}) <= t_wb_c ({self.t_wb_c}) <= t_db_c ({self.t_db_c}) required"
            )
        if self.t_db_c >= 30.0 and self.hi_c < self.t_db_c:
            raise ValueError(
                f"Heat index ({self.hi_c} C) cannot be below dry-bulb ({self.t_db_c} C) "
                f"for hot Accra case '{self.name}'"
            )
        return self


class HarmattanClimateCaseSpec(ClimateCaseSpec):
    pm25_ug_m3: float = Field(gt=0.0)
    pm10_ug_m3: float = Field(gt=0.0)


class ClimateCasesSpec(StrictModel):
    a1: ClimateCaseSpec
    a2: ClimateCaseSpec
    b: ClimateCaseSpec
    c: ClimateCaseSpec
    d_harmattan: HarmattanClimateCaseSpec

    @model_validator(mode="after")
    def validate_case_relationships(self) -> ClimateCasesSpec:
        if not (self.a2.rh_pct > self.a1.rh_pct):
            raise ValueError("Case A2 RH must strictly exceed Case A1 RH")
        if not (self.a2.t_dp_c > self.a1.t_dp_c):
            raise ValueError("Case A2 dew point must strictly exceed Case A1 dew point")
        if not (self.a2.h_kj_kg > self.a1.h_kj_kg):
            raise ValueError("Case A2 moist-air enthalpy must strictly exceed Case A1 enthalpy")
        if self.d_harmattan.pm10_ug_m3 < self.d_harmattan.pm25_ug_m3:
            raise ValueError("Harmattan PM10 must be >= PM2.5")
        return self


class ComfortTargetsSpec(StrictModel):
    bulk_t_db_c: float
    bulk_rh_pct: float = Field(gt=0.0, le=100.0)
    conventional_ref_t_db_c: float
    conventional_ref_rh_pct: float = Field(gt=0.0, le=100.0)
    evap_supply_t_db_c: float
    evap_supply_rh_pct: float = Field(gt=0.0, le=100.0)
    v_jet_min_m_s: float
    v_jet_nom_m_s: float
    v_jet_max_m_s: float
    delta_set_c: float
    clo: float = Field(gt=0.0)
    met: float = Field(gt=0.0)
    metabolic_sensible_w_pax: float = Field(gt=0.0)
    metabolic_latent_w_pax: float = Field(gt=0.0)
    fresh_air_l_s_pax: float = Field(gt=0.0)
    co2_ambient_ppm: float = Field(gt=0.0)
    co2_purge_trigger_ppm: float
    co2_max_ppm: float
    co2_fail_open_ppm: float
    erv_enthalpy_eff_pct: float = Field(gt=0.0, lt=100.0)

    @model_validator(mode="after")
    def validate_comfort_and_iaq(self) -> ComfortTargetsSpec:
        if self.v_jet_min_m_s < 0.8:
            raise ValueError(f"v_jet_min_m_s ({self.v_jet_min_m_s}) must be >= 0.8 m/s")
        if self.v_jet_max_m_s > 1.2:
            raise ValueError(
                f"v_jet_max_m_s ({self.v_jet_max_m_s}) must be <= 1.2 m/s (ASHRAE 55 limit)"
            )
        if not (self.v_jet_min_m_s <= self.v_jet_nom_m_s <= self.v_jet_max_m_s):
            raise ValueError(
                "Jet velocity ordering violated: v_jet_min_m_s <= v_jet_nom_m_s <= v_jet_max_m_s required"
            )
        if self.delta_set_c >= 0.0:
            raise ValueError("Elevated air speed delta_set_c must be negative (< 0.0 C)")
        if not (
            self.co2_ambient_ppm
            < self.co2_purge_trigger_ppm
            < self.co2_max_ppm
            <= 2000.0
            < self.co2_fail_open_ppm
        ):
            raise ValueError(
                "CO2 thresholds must satisfy ambient < purge_trigger < co2_max <= 2000.0 < fail_open"
            )
        if self.evap_supply_t_db_c >= self.bulk_t_db_c:
            raise ValueError("Evaporator supply dry-bulb must be strictly below bulk cabin target")
        return self


class ClimateSpec(StrictModel):
    atm_pressure_kpa: float = Field(gt=0.0)
    solar_peak_w_m2: float = Field(gt=0.0)
    cases: ClimateCasesSpec
    comfort_targets: ComfortTargetsSpec


class VehicleSpec(StrictModel):
    archetype_id: str
    model_name: str
    exterior_length_mm: float = Field(gt=0.0)
    exterior_width_mm: float = Field(gt=0.0)
    exterior_height_mm: float = Field(gt=0.0)
    cabin_length_mm: float = Field(gt=0.0)
    cabin_width_mm: float = Field(gt=0.0)
    cabin_height_mm: float = Field(gt=0.0)
    cabin_volume_m3: float = Field(gt=0.0)
    roof_area_m2: float = Field(gt=0.0)
    glazing_area_m2: float = Field(gt=0.0)
    n_pax: int = Field(gt=0)
    roof_dynamic_limit_kg: float = Field(gt=0.0)
    legal_max_height_mm: float = Field(gt=0.0)
    target_max_height_mm: float = Field(gt=0.0)
    requires_standing_headroom: bool
    min_aisle_headroom_mm: float = Field(gt=0.0)
    actual_aisle_headroom_mm: float = Field(gt=0.0)
    oem_bus_v: float = Field(gt=0.0)
    oem_alt_idle_spare_w: float = Field(ge=0.0)
    sprinter_h3_grp_roof_limit_kg: float
    roof_exception_note: str

    @model_validator(mode="after")
    def validate_vehicle_geometry(self) -> VehicleSpec:
        if not (
            self.cabin_length_mm < self.exterior_length_mm
            and self.cabin_width_mm < self.exterior_width_mm
            and self.cabin_height_mm < self.exterior_height_mm
        ):
            raise ValueError("Cabin interior dimensions must be strictly smaller than exterior")
        box_m3 = (self.cabin_length_mm * self.cabin_width_mm * self.cabin_height_mm) / 1e9
        if not (0.80 * box_m3 <= self.cabin_volume_m3 <= box_m3):
            raise ValueError(
                f"cabin_volume_m3 ({self.cabin_volume_m3}) must lie within "
                f"[0.80 * box ({0.80 * box_m3:.3f}), box ({box_m3:.3f})]"
            )
        ext_plan_m2 = (self.exterior_length_mm * self.exterior_width_mm) / 1e6
        if self.roof_area_m2 > ext_plan_m2:
            raise ValueError("roof_area_m2 cannot exceed exterior planform area")
        if self.target_max_height_mm > 2990.0:
            raise ValueError(
                f"target_max_height_mm ({self.target_max_height_mm}) must be <= 2990.0 mm"
            )
        if self.target_max_height_mm >= self.legal_max_height_mm:
            raise ValueError("target_max_height_mm must be strictly below legal_max_height_mm")
        if not (
            self.min_aisle_headroom_mm <= self.actual_aisle_headroom_mm <= self.cabin_height_mm
        ):
            raise ValueError(
                f"Headroom ordering violated: min ({self.min_aisle_headroom_mm}) "
                f"<= actual ({self.actual_aisle_headroom_mm}) <= cabin ({self.cabin_height_mm})"
            )
        if self.requires_standing_headroom and (
            self.min_aisle_headroom_mm < 1850.0 or self.actual_aisle_headroom_mm < 1850.0
        ):
            raise ValueError(
                "Standing-headroom vehicles require min and actual aisle headroom >= 1850.0 mm"
            )
        if (self.cabin_height_mm - self.actual_aisle_headroom_mm) > 50.0:
            raise ValueError("Center-aisle headroom loss must be <= 50.0 mm (no duct intrusion)")
        if self.sprinter_h3_grp_roof_limit_kg != 0.0:
            raise ValueError("sprinter_h3_grp_roof_limit_kg must remain locked at 0.0 kg")
        return self


class CoolingPodSpec(StrictModel):
    length_mm: float = Field(gt=0.0)
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    mount_stack_mm: float = Field(gt=0.0)
    n_circuits: Literal[1, 2]
    compressor_model: str
    compressor_disp_cc: float = Field(gt=0.0)
    capacity_nom_kw: float = Field(gt=0.0)
    capacity_boost_kw: float = Field(gt=0.0)
    cop_sys_nom: float = Field(gt=1.0)
    elec_power_nom_kw: float = Field(gt=0.0)
    condensate_min_l_hr: float = Field(gt=0.0)
    condensate_max_l_hr: float = Field(gt=0.0)
    condensate_mist_cop_boost_pct: float = Field(ge=0.0)
    purge_flow_l_s: float = Field(gt=0.0)
    purge_duration_s: float = Field(gt=0.0)
    mass_pod_kg: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_cooling_pod(self) -> CoolingPodSpec:
        if self.height_mm > 230.0:
            raise ValueError(f"Pod height ({self.height_mm} mm) exceeds 230.0 mm profile ceiling")
        if self.capacity_boost_kw < self.capacity_nom_kw:
            raise ValueError("capacity_boost_kw must be >= capacity_nom_kw")
        expected_elec_kw = self.capacity_nom_kw / self.cop_sys_nom
        if abs(self.elec_power_nom_kw - expected_elec_kw) > 0.02:
            raise ValueError(
                f"elec_power_nom_kw ({self.elec_power_nom_kw}) mismatches "
                f"capacity_nom_kw / cop_sys_nom ({expected_elec_kw:.4f} kW)"
            )
        if self.condensate_max_l_hr < self.condensate_min_l_hr:
            raise ValueError("condensate_max_l_hr must be >= condensate_min_l_hr")
        return self


class SolarCanopySpec(StrictModel):
    n_panels: int = Field(gt=0)
    panel_wp: int = Field(gt=0)
    total_wp: int = Field(gt=0)
    noon_harvest_w: float = Field(gt=0.0)
    daily_harvest_kwh: float = Field(gt=0.0)
    standoff_gap_mm: float = Field(gt=0.0)
    solar_interception_pct: float = Field(gt=0.0, le=100.0)
    mass_canopy_kg: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_solar_canopy(self) -> SolarCanopySpec:
        if self.total_wp != self.n_panels * self.panel_wp:
            raise ValueError(
                f"total_wp ({self.total_wp}) must equal n_panels * panel_wp "
                f"({self.n_panels * self.panel_wp})"
            )
        if self.noon_harvest_w > float(self.total_wp):
            raise ValueError("noon_harvest_w cannot exceed total_wp nameplate rating")
        if self.standoff_gap_mm < 30.0:
            raise ValueError("standoff_gap_mm must be >= 30.0 mm for ventilated shade airflow")
        return self


class DuctsSpec(StrictModel):
    n_rails: int = Field(gt=0)
    length_mm: float = Field(gt=0.0)
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    insulation_mm: float = Field(gt=0.0)
    n_nozzles: int = Field(gt=0)
    blower_power_w: float = Field(gt=0.0)
    mass_ducts_kg: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_ducts(self) -> DuctsSpec:
        if self.n_rails != 2:
            raise ValueError("Dual-rail cantrail architecture requires n_rails == 2")
        if self.n_nozzles % self.n_rails != 0:
            raise ValueError("n_nozzles must be evenly divisible across L/R cantrail rails")
        if self.insulation_mm < 10.0:
            raise ValueError("Duct closed-cell insulation must be >= 10.0 mm to prevent sweating")
        return self


class ElectricalSpec(StrictModel):
    v_nom_v: float = Field(gt=0.0)
    v_min_v: float = Field(gt=0.0)
    v_max_charge_v: float = Field(gt=0.0)
    selv_limit_v: float = Field(gt=0.0)
    pack_ah: float = Field(gt=0.0)
    pack_kwh: float = Field(gt=0.0)
    usable_dod_pct: float = Field(gt=0.0, le=95.0)
    cell_model: str
    cell_config: str
    n_cells_series: int = Field(gt=0)
    mass_vault_kg: float = Field(gt=0.0)
    alt_48v_idle_w: float = Field(gt=0.0)
    alt_48v_cruise_w: float = Field(gt=0.0)
    dc_dc_tier2_w: float = Field(gt=0.0)
    aux_rail_v: float = Field(gt=0.0)
    aux_rail_max_a: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_electrical(self) -> ElectricalSpec:
        if self.selv_limit_v != 60.0:
            raise ValueError("SELV voltage limit must be 60.0 V DC per UN ECE R100 Class A")
        if not (0.0 < self.v_min_v < self.v_nom_v < self.v_max_charge_v < self.selv_limit_v):
            raise ValueError(
                f"Voltage ordering/SELV violated: 0 < v_min ({self.v_min_v}) < v_nom ({self.v_nom_v}) "
                f"< v_max_charge ({self.v_max_charge_v}) < selv_limit ({self.selv_limit_v})"
            )
        expected_v_nom = self.n_cells_series * 3.2
        if abs(self.v_nom_v - expected_v_nom) > 0.05:
            raise ValueError(
                f"v_nom_v ({self.v_nom_v}) mismatches n_cells_series * 3.2 V ({expected_v_nom:.2f} V)"
            )
        expected_kwh = self.v_nom_v * self.pack_ah / 1000.0
        if abs(self.pack_kwh - expected_kwh) > 0.005:
            raise ValueError(
                f"pack_kwh ({self.pack_kwh}) mismatches v_nom_v * pack_ah / 1000 ({expected_kwh:.4f} kWh)"
            )
        if self.alt_48v_cruise_w < self.alt_48v_idle_w:
            raise ValueError("alt_48v_cruise_w must be >= alt_48v_idle_w")
        if self.aux_rail_v != 24.0:
            raise ValueError("Auxiliary blower/fan rail must be 24.0 V DC")
        return self


class PassiveEnvelopeSpec(StrictModel):
    roof_insulation_mm: float = Field(gt=0.0)
    roof_insulation_r_m2k_w: float = Field(gt=0.0)
    windshield_vlt_pct: float = Field(gt=0.0, le=100.0)
    windshield_shgc: float = Field(gt=0.0, lt=1.0)
    side_rear_vlt_pct: float = Field(gt=0.0, le=100.0)
    side_rear_shgc: float = Field(gt=0.0, lt=1.0)
    firewall_blanket_present: bool
    wall_insulation_mm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_passive_envelope(self) -> PassiveEnvelopeSpec:
        if self.roof_insulation_mm < 15.0 or self.roof_insulation_r_m2k_w < 0.50:
            raise ValueError("Roof insulation requires >= 15.0 mm thickness and R >= 0.50 m2K/W")
        if self.windshield_vlt_pct < 70.0:
            raise ValueError("DVLA compliance requires windshield VLT >= 70.0%")
        if not (0.0 < self.side_rear_shgc <= self.windshield_shgc < 0.65):
            raise ValueError(
                "Ceramic glazing must satisfy 0 < side_rear_shgc <= windshield_shgc < 0.65"
            )
        if not self.firewall_blanket_present:
            raise ValueError("Engine doghouse/firewall reflective thermal blanket is mandatory")
        if self.wall_insulation_mm < 10.0:
            raise ValueError("Wall trim insulation must be >= 10.0 mm")
        return self


class SkuSpec(StrictModel):
    sku_code: str
    display_name: str
    vehicle: VehicleSpec
    cooling_pod: CoolingPodSpec
    solar_canopy: SolarCanopySpec
    ducts: DuctsSpec
    electrical: ElectricalSpec
    passive_envelope: PassiveEnvelopeSpec

    @property
    def total_roof_mass_kg(self) -> float:
        return self.cooling_pod.mass_pod_kg + self.solar_canopy.mass_canopy_kg

    @property
    def total_vehicle_height_mm(self) -> float:
        return (
            self.vehicle.exterior_height_mm
            + self.cooling_pod.height_mm
            + self.cooling_pod.mount_stack_mm
        )

    @property
    def total_system_mass_kg(self) -> float:
        return (
            self.total_roof_mass_kg
            + self.ducts.mass_ducts_kg
            + self.electrical.mass_vault_kg
        )

    @property
    def usable_pack_kwh(self) -> float:
        return self.electrical.pack_kwh * self.electrical.usable_dod_pct / 100.0

    @model_validator(mode="after")
    def validate_sku_integration(self) -> SkuSpec:
        if self.total_roof_mass_kg >= self.vehicle.roof_dynamic_limit_kg:
            raise ValueError(
                f"{self.sku_code} total roof mass ({self.total_roof_mass_kg:.1f} kg) "
                f"must be strictly below roof dynamic limit ({self.vehicle.roof_dynamic_limit_kg:.1f} kg)"
            )
        if self.total_vehicle_height_mm >= self.vehicle.legal_max_height_mm:
            raise ValueError(
                f"{self.sku_code} total vehicle height ({self.total_vehicle_height_mm:.1f} mm) "
                f"must be strictly below legal max ({self.vehicle.legal_max_height_mm:.1f} mm)"
            )
        if self.total_vehicle_height_mm > 2990.0:
            raise ValueError(
                f"{self.sku_code} total vehicle height ({self.total_vehicle_height_mm:.1f} mm) "
                f"exceeds 2990.0 mm ceiling"
            )
        if self.total_vehicle_height_mm > self.vehicle.target_max_height_mm:
            raise ValueError(
                f"{self.sku_code} total vehicle height ({self.total_vehicle_height_mm:.1f} mm) "
                f"exceeds target_max_height_mm ({self.vehicle.target_max_height_mm:.1f} mm)"
            )
        if self.ducts.length_mm >= self.vehicle.cabin_length_mm:
            raise ValueError(
                f"{self.sku_code} cantrail duct length ({self.ducts.length_mm} mm) "
                f"must be shorter than cabin length ({self.vehicle.cabin_length_mm} mm)"
            )
        if self.cooling_pod.width_mm >= self.vehicle.exterior_width_mm:
            raise ValueError(f"{self.sku_code} cooling pod width exceeds vehicle exterior width")
        if self.cooling_pod.length_mm >= self.vehicle.exterior_length_mm:
            raise ValueError(f"{self.sku_code} cooling pod length exceeds vehicle exterior length")
        return self


class SkusSpec(StrictModel):
    sku_m_sprinter: SkuSpec
    sku_l_coaster: SkuSpec
    sku_s_hiace: SkuSpec

    def all_skus(self) -> tuple[SkuSpec, SkuSpec, SkuSpec]:
        return (self.sku_m_sprinter, self.sku_l_coaster, self.sku_s_hiace)


class BatteryVaultSpec(StrictModel):
    length_mm: float = Field(gt=0.0)
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    wall_thickness_mm: float = Field(gt=0.0)
    cell_length_mm: float = Field(gt=0.0)
    cell_thickness_mm: float = Field(gt=0.0)
    cell_height_mm: float = Field(gt=0.0)
    cell_rows: int = Field(gt=0)
    cell_cols: int = Field(gt=0)
    bms_bay_clearance_mm: float = Field(gt=0.0)
    cell_clamp_preload_kn: float = Field(gt=0.0)
    cell_clamp_max_kn: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_battery_vault(self) -> BatteryVaultSpec:
        if self.cell_rows * self.cell_cols != 16:
            raise ValueError("Battery vault must accommodate exactly 16 series cells (16S)")
        inner_width = self.width_mm - 2.0 * self.wall_thickness_mm
        inner_length = self.length_mm - 2.0 * self.wall_thickness_mm
        inner_height = self.height_mm - 2.0 * self.wall_thickness_mm
        if inner_width < self.cell_rows * self.cell_length_mm + 20.0:
            raise ValueError(
                f"Vault internal width ({inner_width:.1f} mm) insufficient for "
                f"{self.cell_rows} rows x {self.cell_length_mm} mm + 20 mm pads"
            )
        if inner_length < self.cell_cols * self.cell_thickness_mm + self.bms_bay_clearance_mm + 40.0:
            raise ValueError(
                f"Vault internal length ({inner_length:.1f} mm) insufficient for "
                f"{self.cell_cols} cells + endplates + {self.bms_bay_clearance_mm} mm BMS bay"
            )
        if inner_height < self.cell_height_mm + 30.0:
            raise ValueError(
                f"Vault internal height ({inner_height:.1f} mm) insufficient for "
                f"cell height ({self.cell_height_mm} mm) + 30 mm busbar/pad clearance"
            )
        if not (0.0 < self.cell_clamp_preload_kn < self.cell_clamp_max_kn <= 50.0):
            raise ValueError(
                "Cell compression must satisfy 0 < cell_clamp_preload_kn < cell_clamp_max_kn <= 50.0 kN"
            )
        return self


class MechanicalManufacturingSpec(StrictModel):
    sheet_alloy: str
    sheet_thickness_mm: float = Field(gt=0.0)
    sheet_range_min_mm: float = Field(gt=0.0)
    sheet_range_max_mm: float = Field(gt=0.0)
    bend_radius_t_ratio: float = Field(gt=0.0)
    k_factor: float = Field(gt=0.0)
    coating_standard: str
    coating_dft_min_um: float = Field(gt=0.0)
    coating_dft_max_um: float = Field(gt=0.0)
    finish_ral: str
    salt_spray_hr: int = Field(gt=0)
    condenser_fin_pitch_min_mm: float = Field(gt=0.0)
    condenser_fpi_max: int = Field(gt=0)
    drain_id_min_mm: float = Field(gt=0.0)
    drain_count: int = Field(gt=0)
    drain_capacity_min_l_hr: float = Field(gt=0.0)
    armaflex_lambda_max_w_mk: float = Field(gt=0.0)
    armaflex_mu_min: int = Field(gt=0)
    isolator_shore_a: int = Field(gt=0)
    fastener_grade: str
    battery_vault: BatteryVaultSpec
    prefilter_ppi_min: int = Field(gt=0)
    prefilter_ppi_max: int = Field(gt=0)
    filter_merv: int = Field(gt=0)
    polymer_exterior: str
    polymer_interior: str
    polymer_min_hdt_c: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_manufacturing(self) -> MechanicalManufacturingSpec:
        if self.sheet_alloy != "5052-H32":
            raise ValueError(
                f"sheet_alloy must be '5052-H32' for R=1t forming and coastal corrosion resistance "
                f"(got {self.sheet_alloy!r})"
            )
        if not (self.sheet_range_min_mm <= self.sheet_thickness_mm <= self.sheet_range_max_mm):
            raise ValueError("sheet_thickness_mm must fall within [sheet_range_min_mm, sheet_range_max_mm]")
        if self.bend_radius_t_ratio < 1.0:
            raise ValueError("5052-H32 bend radius ratio must be >= 1.0t")
        if not (0.35 <= self.k_factor <= 0.45):
            raise ValueError("Sheet-metal K-factor must lie within [0.35, 0.45]")
        if self.coating_standard not in {"AAMA 2604", "AAMA 2605"}:
            raise ValueError(
                f"coating_standard must be 'AAMA 2604' or 'AAMA 2605' (got {self.coating_standard!r})"
            )
        if self.coating_dft_min_um >= self.coating_dft_max_um:
            raise ValueError("coating_dft_min_um must be strictly less than coating_dft_max_um")
        if self.salt_spray_hr < 1000:
            raise ValueError("Coastal Accra salt spray rating must be >= 1000 hr")
        if self.condenser_fin_pitch_min_mm < 1.8 or self.condenser_fpi_max > 14:
            raise ValueError("Harmattan anti-clogging requires condenser fin pitch >= 1.8 mm and <= 14 FPI")
        if (25.4 / self.condenser_fpi_max) < self.condenser_fin_pitch_min_mm:
            raise ValueError("25.4 / condenser_fpi_max must be >= condenser_fin_pitch_min_mm")
        if self.drain_id_min_mm < 16.0 or self.drain_count < 2 or self.drain_capacity_min_l_hr < 15.0:
            raise ValueError("Condensate drainage requires >= 2 drains of >= 16.0 mm ID and >= 15.0 L/hr")
        if self.armaflex_lambda_max_w_mk > 0.034 or self.armaflex_mu_min < 10000:
            raise ValueError("Armaflex Class O requires lambda <= 0.034 W/mK and mu >= 10000")
        if self.prefilter_ppi_min >= self.prefilter_ppi_max:
            raise ValueError("prefilter_ppi_min must be < prefilter_ppi_max")
        if self.filter_merv < 8:
            raise ValueError("Harmattan cabin filter must be >= MERV 8")
        if self.polymer_min_hdt_c < 95.0:
            raise ValueError("Polymer minimum HDT must be >= 95.0 C (PLA/PETG prohibited)")
        return self


class ElectricalProtectionSpec(StrictModel):
    main_fuse_mpn: str
    fuse_voltage_rating_v: float = Field(gt=0.0)
    fuse_aic_a: int = Field(gt=0)
    fuse_rating_a: int = Field(gt=0)
    fuse_max_dist_mm: float = Field(gt=0.0)
    iso16750_pulse5a_12v_peak_v: float = Field(gt=0.0)
    iso16750_pulse5a_24v_peak_v: float = Field(gt=0.0)
    tvs_mpn: str
    tvs_power_w: float = Field(gt=0.0)
    tvs_clamp_v: float = Field(gt=0.0)
    buck_mpn: str
    buck_vin_max_v: float = Field(gt=0.0)
    current_sensor_mpn: str
    current_sensor_vcm_max_v: float = Field(gt=0.0)
    mcu_main_mpn: str
    mcu_comm_mpn: str
    mcu_comm_tmax_c: float = Field(gt=0.0)
    sensor_th_mpn: str
    sensor_co2_mpn: str
    can_mpn: str
    rs485_mpn: str
    wire_spec: str
    signal_connector: str
    power_connector_48v: str
    pcb_layers: int = Field(gt=0)
    pcb_outer_cu_oz: float = Field(gt=0.0)
    pcb_finish: str
    pcb_min_trace_2oz_mm: float = Field(gt=0.0)
    pcb_min_annular_2oz_mm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_electrical_protection(self) -> ElectricalProtectionSpec:
        if self.fuse_aic_a < 2500:
            raise ValueError(f"Main DC fuse AIC ({self.fuse_aic_a} A) must be >= 2500 A")
        if self.fuse_max_dist_mm > 150.0:
            raise ValueError("Main battery fuse must be within <= 150.0 mm of positive terminal")
        if self.buck_vin_max_v <= self.tvs_clamp_v:
            raise ValueError("buck_vin_max_v must strictly exceed tvs_clamp_v")
        if self.current_sensor_vcm_max_v <= self.tvs_clamp_v:
            raise ValueError("current_sensor_vcm_max_v must strictly exceed tvs_clamp_v")
        if self.mcu_comm_tmax_c < 105.0:
            raise ValueError("Comm co-MCU max temperature rating must be >= 105.0 C (-H4 grade)")
        if self.pcb_layers < 4:
            raise ValueError("Controller PCB requires >= 4 layers")
        if self.pcb_outer_cu_oz < 2.0:
            raise ValueError("Controller PCB requires >= 2.0 oz outer copper")
        if self.pcb_finish != "ENIG":
            raise ValueError("Controller PCB finish must be ENIG")
        if self.pcb_min_trace_2oz_mm < 0.20:
            raise ValueError("2 oz Cu minimum trace/space must be >= 0.20 mm")
        if self.pcb_min_annular_2oz_mm < 0.254:
            raise ValueError("2 oz Cu minimum PTH annular ring must be >= 0.254 mm")
        return self


class RefrigerantSpec(StrictModel):
    primary: str
    ashrae_class: str
    oil: str
    seals: str
    r1234yf_ready: bool
    prohibited_oils: tuple[str, ...]
    prohibited_refrigerants: tuple[str, ...]
    charge_per_circuit_kg: float = Field(gt=0.0)
    nameplate_text: str
    service_port_spec: str

    @model_validator(mode="after")
    def validate_refrigerant(self) -> RefrigerantSpec:
        if self.primary != "R134a":
            raise ValueError("Primary refrigerant must be R134a (ASHRAE A1)")
        if self.ashrae_class != "A1":
            raise ValueError("Refrigerant ASHRAE safety class must be A1")
        if self.oil != "POE68":
            raise ValueError("Dielectric compressor oil must be POE68 (PAG prohibited)")
        if self.seals != "HNBR":
            raise ValueError(
                f"Compressor/circuit seals must be 'HNBR' for R134a/R1234yf/POE68 compatibility "
                f"(got {self.seals!r})"
            )
        if not self.r1234yf_ready:
            raise ValueError("Hardware seals/oil must be R1234yf drop-in ready")
        if self.primary in self.prohibited_refrigerants:
            raise ValueError("Primary refrigerant cannot appear in prohibited_refrigerants")
        if self.oil in self.prohibited_oils:
            raise ValueError("Primary oil cannot appear in prohibited_oils")
        if "PAG" not in self.prohibited_oils:
            raise ValueError("PAG must be explicitly listed in prohibited_oils")
        if "R290" not in self.prohibited_refrigerants or "LPG" not in self.prohibited_refrigerants:
            raise ValueError("Both R290 and LPG must be explicitly listed in prohibited_refrigerants")
        if (
            "POE68" not in self.nameplate_text
            or "NO PAG" not in self.nameplate_text
            or "NO LPG" not in self.nameplate_text
        ):
            raise ValueError("Embossed nameplate_text must explicitly state POE68, NO PAG, and NO LPG")
        if self.charge_per_circuit_kg > 1.5:
            raise ValueError("charge_per_circuit_kg must be <= 1.5 kg")
        return self


class RegulatoryGhanaSpec(StrictModel):
    dvla_regulation: str
    max_legal_width_mm: float = Field(gt=0.0)
    max_legal_height_mm: float = Field(gt=0.0)
    practical_bridge_clearance_mm: float = Field(gt=0.0)
    epa_kigali_group: str
    kigali_freeze_year: int
    kigali_stepdown_2029_pct: float = Field(gt=0.0)
    selv_standard: str

    @model_validator(mode="after")
    def validate_regulatory(self) -> RegulatoryGhanaSpec:
        if self.max_legal_width_mm != 2500.0:
            raise ValueError("Ghana DVLA L.I. 2180 max_legal_width_mm must be 2500.0 mm")
        if self.max_legal_height_mm != 4500.0:
            raise ValueError("Ghana DVLA L.I. 2180 max_legal_height_mm must be 4500.0 mm")
        if self.practical_bridge_clearance_mm >= self.max_legal_height_mm:
            raise ValueError("practical_bridge_clearance_mm must be < max_legal_height_mm")
        return self


class EconomicsGhanaSpec(StrictModel):
    fx_date: str
    ghs_per_usd: float = Field(gt=0.0)
    diesel_ghs_l: float = Field(gt=0.0)
    diesel_min_ghs_l: float = Field(gt=0.0)
    diesel_max_ghs_l: float = Field(gt=0.0)
    petrol_ghs_l: float = Field(gt=0.0)
    gprtu_fare_min_ghs: float = Field(gt=0.0)
    gprtu_fare_max_ghs: float = Field(gt=0.0)
    gprtu_fare_circle_madina_ghs: float = Field(gt=0.0)
    fare_premium_cool_trotro_ghs: float = Field(gt=0.0)
    landed_mult_waiver_2027: float = Field(gt=1.0)
    landed_mult_conservative: float = Field(gt=1.0)
    operating_days_per_month: int = Field(ge=1, le=31)
    shuttle_days_per_year: int = Field(ge=1, le=366)
    accra_install_cost_usd: float = Field(gt=0.0)
    idle_ac_diesel_penalty_l_hr_min: float = Field(gt=0.0)
    idle_ac_diesel_penalty_l_hr_max: float = Field(gt=0.0)
    daily_congestion_idle_hr: float = Field(gt=0.0)
    caas_daily_momo_min_ghs: float = Field(gt=0.0)
    caas_daily_momo_max_ghs: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_economics(self) -> EconomicsGhanaSpec:
        if not (self.diesel_min_ghs_l <= self.diesel_ghs_l <= self.diesel_max_ghs_l):
            raise ValueError("diesel_ghs_l must lie within [diesel_min_ghs_l, diesel_max_ghs_l]")
        if not (
            self.gprtu_fare_min_ghs <= self.gprtu_fare_circle_madina_ghs <= self.gprtu_fare_max_ghs
        ):
            raise ValueError("Circle-Madina fare must lie within [gprtu_fare_min_ghs, gprtu_fare_max_ghs]")
        if self.landed_mult_waiver_2027 >= self.landed_mult_conservative:
            raise ValueError("landed_mult_waiver_2027 must be strictly less than landed_mult_conservative")
        if self.idle_ac_diesel_penalty_l_hr_min >= self.idle_ac_diesel_penalty_l_hr_max:
            raise ValueError("idle_ac_diesel_penalty_l_hr_min must be < max")
        if self.caas_daily_momo_min_ghs >= self.caas_daily_momo_max_ghs:
            raise ValueError("caas_daily_momo_min_ghs must be < max")
        return self


class SystemParams(StrictModel):
    metadata: MetadataSpec
    climate: ClimateSpec
    skus: SkusSpec
    mechanical_manufacturing: MechanicalManufacturingSpec
    electrical_protection: ElectricalProtectionSpec
    refrigerant: RefrigerantSpec
    regulatory_ghana: RegulatoryGhanaSpec
    economics_ghana: EconomicsGhanaSpec

    def get_hero_sku(self) -> SkuSpec:
        return getattr(self.skus, self.metadata.hero_sku)

    @model_validator(mode="after")
    def validate_cross_section_invariants(self) -> SystemParams:
        vault = self.mechanical_manufacturing.battery_vault
        vault_cell_count = vault.cell_rows * vault.cell_cols
        for sku in self.skus.all_skus():
            if self.electrical_protection.fuse_voltage_rating_v < sku.electrical.v_max_charge_v:
                raise ValueError(
                    f"Main fuse voltage ({self.electrical_protection.fuse_voltage_rating_v} V) "
                    f"must be >= {sku.sku_code} max charge voltage ({sku.electrical.v_max_charge_v} V)"
                )
            if self.electrical_protection.current_sensor_vcm_max_v < sku.electrical.v_max_charge_v:
                raise ValueError(
                    f"Current sensor Vcm ({self.electrical_protection.current_sensor_vcm_max_v} V) "
                    f"must be >= {sku.sku_code} max charge voltage ({sku.electrical.v_max_charge_v} V)"
                )
            if sku.vehicle.exterior_width_mm >= self.regulatory_ghana.max_legal_width_mm:
                raise ValueError(
                    f"{sku.sku_code} width ({sku.vehicle.exterior_width_mm} mm) "
                    f"must be < DVLA max ({self.regulatory_ghana.max_legal_width_mm} mm)"
                )
            if sku.vehicle.legal_max_height_mm != self.regulatory_ghana.max_legal_height_mm:
                raise ValueError(
                    f"{sku.sku_code} legal_max_height_mm must match regulatory_ghana.max_legal_height_mm"
                )
            if sku.total_vehicle_height_mm >= self.regulatory_ghana.practical_bridge_clearance_mm:
                raise ValueError(
                    f"{sku.sku_code} total height ({sku.total_vehicle_height_mm} mm) "
                    f"must be < practical bridge clearance ({self.regulatory_ghana.practical_bridge_clearance_mm} mm)"
                )
            if sku.cooling_pod.condensate_max_l_hr >= self.mechanical_manufacturing.drain_capacity_min_l_hr:
                raise ValueError(
                    f"{sku.sku_code} max condensate ({sku.cooling_pod.condensate_max_l_hr} L/hr) "
                    f"must be < drain capacity ({self.mechanical_manufacturing.drain_capacity_min_l_hr} L/hr)"
                )
            if sku.electrical.n_cells_series != vault_cell_count:
                raise ValueError(
                    f"{sku.sku_code} n_cells_series ({sku.electrical.n_cells_series}) "
                    f"must match battery vault cell count ({vault_cell_count})"
                )
        if self.skus.sku_m_sprinter.cooling_pod.n_circuits != 2:
            raise ValueError("SKU-M Sprinter hero build requires dual-circuit (n_circuits == 2) N+1 redundancy")
        if self.skus.sku_l_coaster.cooling_pod.n_circuits != 2:
            raise ValueError("SKU-L Coaster build requires dual-circuit (n_circuits == 2) N+1 redundancy")
        if not self.skus.sku_m_sprinter.vehicle.requires_standing_headroom:
            raise ValueError(
                "SKU-M Sprinter hero build requires standing aisle headroom (requires_standing_headroom == True)"
            )
        if not self.skus.sku_l_coaster.vehicle.requires_standing_headroom:
            raise ValueError(
                "SKU-L Coaster build requires standing aisle headroom (requires_standing_headroom == True)"
            )
        return self


def _reject_json_constant(val: str) -> None:
    raise ValueError(f"Non-standard JSON constant not permitted: {val}")


def load_system_params(path: Path | str | None = None) -> SystemParams:
    """Load and strictly validate the Master SSOT JSON parameter file."""
    spec_path = Path(path) if path is not None else DEFAULT_SPEC_PATH
    raw_text = spec_path.read_text(encoding="utf-8")
    data = json.loads(raw_text, parse_constant=_reject_json_constant)
    return SystemParams.model_validate(data)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`python -m spec.schema`) verifying system_params.json."""
    parser = argparse.ArgumentParser(
        description="Validate TrotroCool-48 Master SSOT parameters against strict Pydantic v2 schema."
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_SPEC_PATH,
        help="Path to system_params.json (default: spec/system_params.json)",
    )
    args = parser.parse_args(argv)

    try:
        params = load_system_params(args.spec)
    except (ValidationError, json.JSONDecodeError, UnicodeDecodeError, ValueError, OSError) as exc:
        print(f"[FAIL] Spec validation failed for {args.spec}: {exc}", file=sys.stderr)
        return 1

    print(
        f"[PASS] {params.metadata.project_name} SSOT v{params.metadata.version} "
        f"(schema v{params.metadata.schema_version}) validated from {args.spec}"
    )
    for sku in params.skus.all_skus():
        print(
            f"  {sku.sku_code:5s} ({sku.vehicle.archetype_id}): "
            f"roof={sku.total_roof_mass_kg:.1f}/{sku.vehicle.roof_dynamic_limit_kg:.1f} kg | "
            f"H={sku.total_vehicle_height_mm:.0f}/{sku.vehicle.target_max_height_mm:.0f} mm | "
            f"aisle={sku.vehicle.actual_aisle_headroom_mm:.0f} mm | "
            f"pack={sku.electrical.pack_kwh:.3f} kWh (Vmax={sku.electrical.v_max_charge_v:.1f}V<60V) | "
            f"Q={sku.cooling_pod.capacity_nom_kw:.1f}/{sku.cooling_pod.capacity_boost_kw:.1f} kW "
            f"(COP={sku.cooling_pod.cop_sys_nom:.2f}, Pe={sku.cooling_pod.elec_power_nom_kw:.3f} kW)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
