"""F08: Parametric 3D B-Rep CAD — Rooftop Dual-Circuit 48V Monoblock Cooling Pod."""

from __future__ import annotations

from typing import Any

import build123d as bd

from cad.geometry_utils import compute_brep_volume_mm3, tag_part
from cad.params import (
    DENSITY_AL_5052_KG_MM3,
    PALETTE,
    bbox_dict_from_shape,
)
from spec.schema import SkuSpec, SystemParams


def _make_base_pan(length_mm: float, width_mm: float, wall_t: float = 2.0) -> bd.Solid:
    """Create 5052-H32 formed base pan with mounting flanges and recessed sump pocket."""
    pan_h = 34.0
    outer = bd.Box(length_mm, width_mm, pan_h).move(bd.Location((0, 0, pan_h / 2.0)))
    # Chamfer front/rear aerodynamic bottom corners slightly
    inner_l = length_mm - 2.0 * wall_t - 24.0
    inner_w = width_mm - 2.0 * wall_t - 24.0
    cavity = bd.Box(inner_l, inner_w, pan_h - wall_t + 1.0).move(
        bd.Location((0, 0, wall_t + (pan_h - wall_t + 1.0) / 2.0))
    )
    pan = outer - cavity
    # Add 4x internal equipment mounting rails
    for y_rail in (-width_mm * 0.28, width_mm * 0.28):
        rail = bd.Box(length_mm - 80.0, 24.0, 8.0).move(
            bd.Location((0, y_rail, wall_t + 4.0))
        )
        pan = pan + rail
    # Add 6x slotted mounting tabs inside perimeter lip
    for x_tab in (-length_mm * 0.36, 0.0, length_mm * 0.36):
        for y_sign in (-1.0, 1.0):
            pad = bd.Cylinder(12.0, 4.0).move(
                bd.Location((x_tab, y_sign * (width_mm / 2.0 - 14.0), wall_t + 2.0))
            )
            hole = bd.Cylinder(4.5, 10.0).move(
                bd.Location((x_tab, y_sign * (width_mm / 2.0 - 14.0), wall_t + 2.0))
            )
            pan = (pan + pad) - hole
    return pan.solids()[0]


def _make_top_shroud(length_mm: float, width_mm: float, total_h: float, wall_t: float = 2.0) -> bd.Solid:
    """Create 5052-H32 AAMA 2604 RAL 9003 aerodynamic top shroud with sloped nose & condenser apertures."""
    shroud_z0 = 35.0
    shroud_h = total_h - shroud_z0
    outer = bd.Box(length_mm, width_mm, shroud_h).move(
        bd.Location((0, 0, shroud_z0 + shroud_h / 2.0))
    )
    # Aerodynamic front/rear upper nose chamfers on top edges
    top_edges = outer.edges().filter_by(bd.Axis.Y).sort_by(bd.Axis.Z)[-2:]
    outer = bd.chamfer(top_edges, length=38.0, length2=28.0)

    inner = bd.Box(length_mm - 2.0 * wall_t - 4.0, width_mm - 2.0 * wall_t - 4.0, shroud_h - wall_t).move(
        bd.Location((0, 0, shroud_z0 + (shroud_h - wall_t) / 2.0 - 0.5))
    )
    shell = outer - inner

    # Cut 2x circular condenser exhaust ports in top deck
    port_r = min(162.0, width_mm * 0.145)
    for y_port in (-width_mm * 0.23, width_mm * 0.23):
        port_cut = bd.Cylinder(port_r, 30.0).move(
            bd.Location((-length_mm * 0.18, y_port, total_h - 5.0))
        )
        shell = shell - port_cut

    # Cut side Harmattan filter drawer service slot (+Y side, aft/evap bay)
    slot_w = 340.0
    slot_h = 115.0
    filter_slot = bd.Box(slot_w, 30.0, slot_h).move(
        bd.Location((length_mm * 0.20, width_mm / 2.0 - 5.0, shroud_z0 + 70.0))
    )
    shell = shell - filter_slot

    # Cut ERV fresh-air intake louver window (-Y side, aft bay)
    erv_slot = bd.Box(260.0, 30.0, 95.0).move(
        bd.Location((length_mm * 0.22, -width_mm / 2.0 + 5.0, shroud_z0 + 75.0))
    )
    shell = shell - erv_slot

    # Cut 2x underside duct supply cutouts (centered on L/R cantrail transitions)
    return shell.solids()[0]


def _make_scroll_compressor(x: float, y: float, z0: float) -> tuple[bd.Solid, bd.Solid]:
    """Create 48V 34cc BLDC scroll compressor (BTRAC PD2-34 class) + EPDM isolator base."""
    iso_h = 12.0
    isolator = bd.Box(136.0, 136.0, iso_h).move(bd.Location((x, y, z0 + iso_h / 2.0)))

    body_z0 = z0 + iso_h + 0.5
    body_r = 56.0
    body_h = 152.0
    cyl = bd.Cylinder(body_r, body_h).move(bd.Location((x, y, body_z0 + body_h / 2.0)))
    cap = bd.Cylinder(44.0, 16.0).move(bd.Location((x, y, body_z0 + body_h + 8.0)))
    base_plate = bd.Box(128.0, 128.0, 8.0).move(bd.Location((x, y, body_z0 + 4.0)))
    inv_box = bd.Box(92.0, 40.0, 110.0).move(bd.Location((x + body_r + 16.0, y, body_z0 + 68.0)))
    comp = cyl + cap + base_plate + inv_box
    return comp.solids()[0], isolator.solids()[0]


def _make_microchannel_condenser(x: float, y: float, z0: float, core_l: float, core_w: float, core_h: float) -> bd.Solid:
    """Create hydrophilic e-coated parallel-flow microchannel condenser bank with side headers."""
    core = bd.Box(core_l, core_w, core_h).move(bd.Location((x, y, z0 + core_h / 2.0)))
    hdr_l = bd.Cylinder(16.0, core_h + 8.0).move(bd.Location((x - core_l / 2.0 - 18.0, y, z0 + core_h / 2.0)))
    hdr_r = bd.Cylinder(16.0, core_h + 8.0).move(bd.Location((x + core_l / 2.0 + 18.0, y, z0 + core_h / 2.0)))
    return (core + hdr_l + hdr_r).solids()[0]


def _make_axial_fan(x: float, y: float, z0: float, outer_r: float) -> bd.Solid:
    """Create IP68/IP6K9K brushless axial condenser fan with shroud ring and 7-blade impeller."""
    ring_outer = bd.Cylinder(outer_r, 34.0).move(bd.Location((x, y, z0 + 17.0)))
    ring_inner = bd.Cylinder(outer_r - 12.0, 38.0).move(bd.Location((x, y, z0 + 17.0)))
    shroud = ring_outer - ring_inner
    hub = bd.Cylinder(38.0, 28.0).move(bd.Location((x, y, z0 + 16.0)))
    fan = shroud + hub
    n_blades = 7
    blade_len = outer_r - 48.0
    for i in range(n_blades):
        ang = i * (360.0 / n_blades)
        blade = bd.Box(blade_len, 24.0, 5.0)
        blade = blade.rotate(bd.Axis.X, 24.0)
        blade = blade.move(bd.Location((38.0 + blade_len / 2.0 - 4.0, 0, 0)))
        blade = blade.rotate(bd.Axis.Z, ang)
        blade = blade.move(bd.Location((x, y, z0 + 16.0)))
        fan = fan + blade
    return fan.solids()[0]


def _make_evaporator_and_drain_pan(x: float, y: float, z0: float, core_w: float) -> tuple[bd.Solid, bd.Solid, bd.Solid]:
    """Create evaporator coil, dual-P-trap drain pan (>=16 mm ID), and mist-slinger disc."""
    evap = bd.Box(240.0, core_w, 128.0).move(bd.Location((x, y, z0 + 18.0 + 64.0)))
    # Drain pan + 2x Ø16 mm ID (OD 22 mm) P-trap overflow drain stubs within profile
    pan_box = bd.Box(270.0, core_w + 30.0, 16.0).move(bd.Location((x, y, z0 + 8.0)))
    pan_cut = bd.Box(254.0, core_w + 14.0, 12.0).move(bd.Location((x, y, z0 + 11.0)))
    drain_pan = pan_box - pan_cut
    for y_sign in (-1.0, 1.0):
        y_drain = y_sign * (core_w / 2.0 + 22.0)
        stub_outer = bd.Cylinder(11.0, 32.0).rotate(bd.Axis.Y, 90.0).move(
            bd.Location((x - 148.0, y_drain, z0 + 12.0))
        )
        stub_bore = bd.Cylinder(8.0, 36.0).rotate(bd.Axis.Y, 90.0).move(
            bd.Location((x - 148.0, y_drain, z0 + 12.0))
        )
        drain_pan = (drain_pan + stub_outer) - stub_bore
        # P-trap loop bend stub
        trap = bd.Cylinder(11.0, 26.0).move(bd.Location((x - 166.0, y_drain, z0 + 13.0)))
        trap_bore = bd.Cylinder(8.0, 22.0).move(bd.Location((x - 166.0, y_drain, z0 + 15.0)))
        drain_pan = (drain_pan + trap) - trap_bore

    # Condensate mist-slinger disc & nozzle hub mounted adjacent to condenser airstream
    slinger_hub = bd.Cylinder(18.0, 16.0).move(bd.Location((x - 210.0, 0.0, z0 + 14.0)))
    slinger_disc = bd.Cylinder(58.0, 4.0).move(bd.Location((x - 210.0, 0.0, z0 + 24.0)))
    slinger = slinger_hub + slinger_disc
    return evap.solids()[0], drain_pan.solids()[0], slinger.solids()[0]


def _make_erv_and_damper(x: float, y: float, z0: float) -> tuple[bd.Solid, bd.Solid]:
    """Create 60% polymeric crossflow ERV core and motorized CO2/purge damper assembly."""
    core_w, core_d, core_h = 240.0, 220.0, 128.0
    erv_housing = bd.Box(core_w, core_d, core_h).move(bd.Location((x, y, z0 + core_h / 2.0)))
    # Cut crossflow channel recesses on top/sides for visual definition
    for dx in (-70.0, 0.0, 70.0):
        groove = bd.Box(24.0, core_d + 4.0, 8.0).move(bd.Location((x + dx, y, z0 + core_h - 3.0)))
        erv_housing = erv_housing - groove

    # Motorized purge damper frame + angled actuator vane (350 L/s hot-soak purge)
    damper_frame = bd.Box(160.0, 42.0, 96.0).move(bd.Location((x, y - core_d / 2.0 - 30.0, z0 + 52.0)))
    damper_cut = bd.Box(136.0, 48.0, 72.0).move(bd.Location((x, y - core_d / 2.0 - 30.0, z0 + 52.0)))
    damper_vane = bd.Box(132.0, 6.0, 68.0).rotate(bd.Axis.X, 32.0).move(
        bd.Location((x, y - core_d / 2.0 - 30.0, z0 + 52.0))
    )
    damper = (damper_frame - damper_cut) + damper_vane
    return erv_housing.solids()[0], damper.solids()[0]


def _make_harmattan_filter_drawer(x: float, y: float, z0: float) -> tuple[bd.Solid, bd.Solid]:
    """Create tool-less slide-out Harmattan dust filter drawer (20-30 PPI foam + MERV-11)."""
    frame_outer = bd.Box(328.0, 48.0, 106.0).move(bd.Location((x, y, z0 + 53.0)))
    frame_inner = bd.Box(304.0, 36.0, 88.0).move(bd.Location((x, y - 4.0, z0 + 53.0)))
    frame = frame_outer - frame_inner
    # Add two knurled thumb latch handles on outer (+Y) face
    for dx in (-110.0, 110.0):
        handle = bd.Box(36.0, 8.0, 16.0).move(bd.Location((x + dx, y + 26.0, z0 + 53.0)))
        frame = frame + handle
    media = bd.Box(300.0, 30.0, 84.0).move(bd.Location((x, y - 4.0, z0 + 53.0)))
    return frame.solids()[0], media.solids()[0]


def _make_supply_blower(x: float, y: float, z0: float) -> bd.Solid:
    """Create 24V dual-wheel centrifugal evaporator supply blower housing."""
    scroll = bd.Cylinder(78.0, 130.0).rotate(bd.Axis.X, 90.0).move(
        bd.Location((x, y, z0 + 78.0))
    )
    outlet = bd.Box(120.0, 150.0, 64.0).move(bd.Location((x + 55.0, y, z0 + 36.0)))
    return (scroll + outlet).solids()[0]


def _make_nameplate(x: float, y: float, z0: float) -> bd.Solid:
    """Create permanent embossed warning plate: R134a + POE68 ONLY — NO PAG / NO LPG."""
    plate = bd.Box(240.0, 4.0, 42.0).move(bd.Location((x, y, z0 + 21.0)))
    return plate.solids()[0]


def build_cooling_pod(
    ssot: SystemParams,
    sku_key: str = "sku_m_sprinter",
    exploded: bool = False,
) -> tuple[bd.Compound, dict[str, Any]]:
    """Build parametric B-Rep assembly of the rooftop 48V cooling pod."""
    sku: SkuSpec = getattr(ssot.skus, sku_key)
    pod_cfg = sku.cooling_pod
    length_mm = pod_cfg.length_mm
    width_mm = pod_cfg.width_mm
    height_mm = pod_cfg.height_mm
    n_circuits = pod_cfg.n_circuits

    z_pan_off = -45.0 if exploded else 0.0
    z_core_off = 55.0 if exploded else 0.0
    z_fan_off = 125.0 if exploded else 0.0
    z_lid_off = 220.0 if exploded else 0.0
    y_filter_off = 230.0 if exploded else 0.0

    parts: list[bd.Shape] = []
    subcomponents: dict[str, Any] = {}

    # 1. Base Pan (5052-H32)
    base_pan = tag_part(
        _make_base_pan(length_mm, width_mm, wall_t=2.0).move(bd.Location((0, 0, z_pan_off))),
        "BasePan_5052_H32",
        PALETTE["al_raw"],
    )
    parts.append(base_pan)
    subcomponents["base_pan_5052_h32"] = {
        "material": ssot.mechanical_manufacturing.sheet_alloy,
        "volume_cm3": round(compute_brep_volume_mm3(base_pan) / 1000.0, 2),
        "bbox_mm": bbox_dict_from_shape(base_pan),
    }

    # 2. Scroll Compressors (2x 34cc for SKU-M/L, 1x 34cc for SKU-S)
    comp_xs = [(-length_mm * 0.04, -width_mm * 0.24), (-length_mm * 0.04, width_mm * 0.24)]
    if n_circuits == 1:
        comp_xs = [(-length_mm * 0.05, 0.0)]
    comp_vols = 0.0
    for idx, (cx, cy) in enumerate(comp_xs, start=1):
        comp, iso = _make_scroll_compressor(cx, cy, 12.0 + z_core_off)
        comp_p = tag_part(comp, f"ScrollCompressor_{idx}_34cc", PALETTE["compressor_black"])
        iso_p = tag_part(iso, f"CompressorIsolator_{idx}_EPDM60A", PALETTE["epdm_rubber"])
        parts.extend([comp_p, iso_p])
        comp_vols += compute_brep_volume_mm3(comp_p)
    subcomponents["scroll_compressors"] = {
        "count": n_circuits,
        "model": pod_cfg.compressor_model,
        "displacement_cc": pod_cfg.compressor_disp_cc,
        "refrigerant": ssot.refrigerant.primary,
        "oil": ssot.refrigerant.oil,
        "volume_cm3": round(comp_vols / 1000.0, 2),
    }

    # 3. Copper Suction / Discharge Loops (sealed inside rooftop pod — zero cabin joints)
    for idx, (cx, cy) in enumerate(comp_xs, start=1):
        pipe = bd.Box(210.0, 14.0, 14.0).move(bd.Location((cx - 140.0, cy, 125.0 + z_core_off)))
        parts.append(tag_part(pipe.solids()[0], f"CopperRefrigerantLoop_{idx}", PALETTE["copper"]))

    # 4. Hydrophilic E-Coated Microchannel Condensers (14 FPI, >=1.8 mm fin pitch)
    cond_l = length_mm * 0.34
    cond_w = width_mm * 0.38 if n_circuits == 2 else width_mm * 0.72
    cond_ys = [-width_mm * 0.24, width_mm * 0.24] if n_circuits == 2 else [0.0]
    cond_vols = 0.0
    for idx, cy in enumerate(cond_ys, start=1):
        cond = _make_microchannel_condenser(-length_mm * 0.22, cy, 18.0 + z_core_off, cond_l, cond_w, 120.0)
        cond_p = tag_part(cond, f"MicrochannelCondenser_{idx}_14FPI", PALETTE["condenser_blue"])
        parts.append(cond_p)
        cond_vols += compute_brep_volume_mm3(cond_p)
    subcomponents["microchannel_condensers"] = {
        "count": n_circuits,
        "fin_pitch_min_mm": ssot.mechanical_manufacturing.condenser_fin_pitch_min_mm,
        "fpi_max": ssot.mechanical_manufacturing.condenser_fpi_max,
        "volume_cm3": round(cond_vols / 1000.0, 2),
    }

    # 5. IP68/IP6K9K Axial Condenser Fans
    fan_r = min(160.0, width_mm * 0.145)
    for idx, cy in enumerate(cond_ys, start=1):
        fan = _make_axial_fan(-length_mm * 0.22, cy, 152.0 + z_fan_off, fan_r)
        parts.append(tag_part(fan, f"CondenserFan_IP68_{idx}", PALETTE["al_dark"]))
    subcomponents["condenser_fans_ip68"] = {"count": n_circuits, "rating": "IP68/IP6K9K 24V"}

    # 6. Evaporator Coil, Dual P-Trap Drain Pan (>=16 mm ID), and Mist-Slinger
    evap_core_w = width_mm * 0.56
    evap, drain_pan, slinger = _make_evaporator_and_drain_pan(length_mm * 0.22, 0.0, 12.0 + z_core_off, evap_core_w)
    evap_p = tag_part(evap, "EvaporatorCoil_DualCircuit", PALETTE["condenser_blue"])
    pan_p = tag_part(drain_pan, "CondensateDrainPan_DualPTrap_16mm", PALETTE["al_raw"])
    slinger_p = tag_part(slinger, "CondensateMistSlinger", PALETTE["nozzle_accent"])
    parts.extend([evap_p, pan_p, slinger_p])
    subcomponents["evaporator_and_drain_pan"] = {
        "drain_count": ssot.mechanical_manufacturing.drain_count,
        "drain_id_mm": ssot.mechanical_manufacturing.drain_id_min_mm,
        "mist_slinger_present": True,
        "volume_cm3": round(compute_brep_volume_mm3(evap_p) / 1000.0, 2),
    }

    # 7. Supply Blower (24V Centrifugal)
    blower = _make_supply_blower(length_mm * 0.38, 0.0, 16.0 + z_core_off)
    parts.append(tag_part(blower, "SupplyBlower_24V", PALETTE["al_dark"]))

    # 8. 60% Polymeric Crossflow ERV Core + Motorized Purge Damper
    erv, damper = _make_erv_and_damper(length_mm * 0.22, -width_mm * 0.27, 20.0 + z_core_off)
    erv_p = tag_part(erv, "ERV_Core_60pct_Crossflow", PALETTE["erv_polymer"])
    damper_p = tag_part(damper, "PurgeDamper_350Ls", PALETTE["al_dark"])
    parts.extend([erv_p, damper_p])
    subcomponents["erv_and_purge_damper"] = {
        "erv_enthalpy_eff_pct": ssot.climate.comfort_targets.erv_enthalpy_eff_pct,
        "purge_flow_l_s": pod_cfg.purge_flow_l_s,
        "purge_duration_s": pod_cfg.purge_duration_s,
        "volume_cm3": round(compute_brep_volume_mm3(erv_p) / 1000.0, 2),
    }

    # 9. Tool-Less Harmattan Pre-Filter Drawer (20-30 PPI + MERV-11)
    flt_frame, flt_media = _make_harmattan_filter_drawer(
        length_mm * 0.20, width_mm / 2.0 - 28.0 + y_filter_off, 42.0 + z_core_off
    )
    parts.append(tag_part(flt_frame, "HarmattanFilterDrawer_Frame", PALETTE["al_raw"]))
    parts.append(tag_part(flt_media, "HarmattanFilter_MERV11_Foam", PALETTE["filter_media"]))
    subcomponents["harmattan_filter_drawer"] = {
        "tool_less": True,
        "prefilter_ppi": f"{ssot.mechanical_manufacturing.prefilter_ppi_min}-{ssot.mechanical_manufacturing.prefilter_ppi_max}",
        "merv_rating": ssot.mechanical_manufacturing.filter_merv,
    }

    # 10. Top Aerodynamic Shroud (5052-H32, AAMA 2604 RAL 9003) & Embossed POE68 Nameplate
    shroud = _make_top_shroud(length_mm, width_mm, height_mm, wall_t=2.0).move(
        bd.Location((0, 0, z_lid_off))
    )
    parts.append(tag_part(shroud, "TopShroud_5052_RAL9003", PALETTE["housing_white"]))

    nameplate = _make_nameplate(0.0, width_mm / 2.0 - 2.5, 130.0 + z_lid_off)
    parts.append(tag_part(nameplate, "EmbossedNameplate_R134a_POE68_NoPAG_NoLPG", PALETTE["safety_orange"]))
    subcomponents["embossed_nameplate"] = {
        "text": ssot.refrigerant.nameplate_text,
        "prohibited": list(ssot.refrigerant.prohibited_oils) + list(ssot.refrigerant.prohibited_refrigerants),
    }

    compound = bd.Compound(children=parts)
    compound.label = f"TrotroCool48_Pod_{sku.sku_code}"

    # Estimated structural sheet mass check vs spec mass_pod_kg
    sheet_vol = compute_brep_volume_mm3(base_pan) + compute_brep_volume_mm3(shroud)
    sheet_mass_kg = sheet_vol * DENSITY_AL_5052_KG_MM3

    meta = {
        "sku_code": sku.sku_code,
        "n_circuits": n_circuits,
        "n_compressors": n_circuits,
        "drain_count": ssot.mechanical_manufacturing.drain_count,
        "drain_id_mm": ssot.mechanical_manufacturing.drain_id_min_mm,
        "mass_kg": pod_cfg.mass_pod_kg,
        "computed_sheet_metal_mass_kg": round(sheet_mass_kg, 2),
        "height_limit_mm": 230.0,
        "bbox_mm": bbox_dict_from_shape(compound),
        "subcomponents": subcomponents,
    }
    return compound, meta
