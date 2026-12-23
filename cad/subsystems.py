"""F09: Parametric 3D B-Rep CAD — Solar Canopy, Cantrail Ducts, Jet Nozzle & Under-Seat Battery Vault."""

from __future__ import annotations

import math
from typing import Any

import build123d as bd

from cad.geometry_utils import compute_brep_volume_mm3, tag_part
from cad.params import (
    DENSITY_AL_5052_KG_MM3,
    PALETTE,
    bbox_dict_from_shape,
)
from spec.schema import SkuSpec, SystemParams


def _make_single_jet_nozzle_solid(bezel_r: float = 34.0) -> tuple[bd.Solid, bd.Solid]:
    """Create detailed PC-ABS/ASA adjustable eyeball jet nozzle (housing + gimbal louver core)."""
    # Outer bezel flange + spherical socket collar
    flange = bd.Cylinder(bezel_r, 8.0).move(bd.Location((0, 0, 4.0)))
    collar = bd.Cylinder(bezel_r - 6.0, 22.0).move(bd.Location((0, 0, 15.0)))
    bore = bd.Cylinder(bezel_r - 11.0, 32.0).move(bd.Location((0, 0, 14.0)))
    housing = (flange + collar) - bore

    # 4x M4 mounting ear tabs around flange perimeter
    for i in range(4):
        ang = i * 90.0 + 45.0
        ear = bd.Cylinder(5.5, 6.0).move(bd.Location((bezel_r - 2.0, 0, 3.0))).rotate(bd.Axis.Z, ang)
        hole = bd.Cylinder(2.2, 10.0).move(bd.Location((bezel_r - 2.0, 0, 3.0))).rotate(bd.Axis.Z, ang)
        housing = (housing + ear) - hole

    # Inner spherical gimbal ball with directional louver vanes
    ball_r = bezel_r - 11.8
    ball = bd.Sphere(ball_r).move(bd.Location((0, 0, 16.0)))
    jet_bore = bd.Cylinder(ball_r - 4.0, ball_r * 2.4).move(bd.Location((0, 0, 16.0)))
    gimbal = ball - jet_bore
    # Directional vanes & throttle ring
    for y_vane in (-9.0, 0.0, 9.0):
        vane = bd.Box(ball_r * 1.4, 2.5, 16.0).move(bd.Location((0, y_vane, 16.0)))
        gimbal = gimbal + vane
    thumb_ring = bd.Cylinder(ball_r - 3.5, 4.0).move(bd.Location((0, 0, 24.0)))
    thumb_cut = bd.Cylinder(ball_r - 6.5, 6.0).move(bd.Location((0, 0, 24.0)))
    gimbal = gimbal + (thumb_ring - thumb_cut)

    return housing.solids()[0], gimbal.solids()[0]


def build_jet_nozzle_standalone() -> tuple[bd.Compound, dict[str, Any]]:
    """Build standalone detailed PC-ABS/ASA personal microclimate jet nozzle."""
    housing, gimbal = _make_single_jet_nozzle_solid(bezel_r=34.0)
    parts = [
        tag_part(housing, "NozzleBezel_ASA_PCABS", PALETTE["nozzle_asa"]),
        tag_part(gimbal, "NozzleGimbalVanes_Accent", PALETTE["nozzle_accent"]),
    ]
    comp = bd.Compound(children=parts)
    comp.label = "TrotroCool48_PersonalJetNozzle"
    return comp, {
        "material": "PC-ABS / ASA (HDT >= 95 C)",
        "bbox_mm": bbox_dict_from_shape(comp),
    }


def build_solar_canopy(
    ssot: SystemParams,
    sku_key: str = "sku_m_sprinter",
) -> tuple[bd.Compound, dict[str, Any]]:
    """Build 5x 200W ETFE double-roof ventilated solar shade canopy on 45 mm standoff rails."""
    sku: SkuSpec = getattr(ssot.skus, sku_key)
    can_cfg = sku.solar_canopy
    pod_cfg = sku.cooling_pod
    n_panels = can_cfg.n_panels
    gap_mm = can_cfg.standoff_gap_mm

    # Panel dimensions scaled appropriately per SKU (670 x 1520 mm for Sprinter/Coaster, 640 x 1420 for HiAce)
    panel_l = 670.0 if sku.sku_code != "SKU-S" else 640.0
    panel_w = 1520.0 if sku.sku_code != "SKU-S" else 1420.0
    panel_t = 4.5
    panel_pitch = panel_l + 30.0

    # Arrange panels into forward group and aft group leaving open bay for cooling pod
    n_fwd = math.ceil(n_panels / 2)
    n_aft = n_panels - n_fwd
    pod_clear_l = pod_cfg.length_mm + 90.0

    fwd_total = n_fwd * panel_pitch - 30.0
    aft_total = n_aft * panel_pitch - 30.0 if n_aft > 0 else 0.0
    total_span = fwd_total + pod_clear_l + aft_total
    x_start = -total_span / 2.0

    panel_x_centers: list[float] = []
    for i in range(n_fwd):
        panel_x_centers.append(x_start + panel_l / 2.0 + i * panel_pitch)
    aft_start = x_start + fwd_total + pod_clear_l
    for j in range(n_aft):
        panel_x_centers.append(aft_start + panel_l / 2.0 + j * panel_pitch)

    rail_y = max(pod_cfg.width_mm / 2.0 + 75.0, panel_w * 0.40)
    rail_len = total_span + 60.0
    rail_h = gap_mm - 5.0
    rail_w = 38.0

    parts: list[bd.Shape] = []

    # 2x Longitudinal 5052-H32 Roof-Bow Load-Spreader Rails + EPDM Shore 60A isolator pads
    for idx, y_sign in enumerate((-1.0, 1.0), start=1):
        yc = y_sign * rail_y
        epdm = bd.Box(rail_len, rail_w + 6.0, 5.0).move(bd.Location((0, yc, 2.5)))
        rail = bd.Box(rail_len, rail_w, rail_h).move(bd.Location((0, yc, 5.0 + rail_h / 2.0)))
        parts.append(tag_part(epdm.solids()[0], f"RoofRail_EPDM60A_Isolator_{idx}", PALETTE["epdm_rubber"]))
        parts.append(tag_part(rail.solids()[0], f"RoofBowLoadSpreaderRail_{idx}_5052", PALETTE["solar_frame"]))

    # Crossbars & 5x 200W ETFE Semi-Flexible Solar Panels at standoff_gap_mm = 45.0 mm
    for idx, px in enumerate(panel_x_centers, start=1):
        for bar_dx in (-panel_l * 0.34, panel_l * 0.34):
            crossbar = bd.Box(28.0, rail_y * 2.0 - rail_w - 2.0, 16.0).move(
                bd.Location((px + bar_dx, 0.0, gap_mm - 9.0))
            )
            parts.append(tag_part(crossbar.solids()[0], f"CanopyCrossbar_{idx}_{int(bar_dx)}", PALETTE["al_raw"]))

        backing = bd.Box(panel_l, panel_w, 2.0).move(bd.Location((px, 0.0, gap_mm + 1.0)))
        etfe = bd.Box(panel_l - 16.0, panel_w - 16.0, panel_t).move(
            bd.Location((px, 0.0, gap_mm + 2.2 + panel_t / 2.0))
        )
        jbox = bd.Box(54.0, 46.0, 10.0).move(
            bd.Location((px + panel_l * 0.35, 0.0, gap_mm + 2.2 + panel_t + 5.2))
        )
        parts.append(tag_part(backing.solids()[0], f"PV_AlBacking_{idx}", PALETTE["solar_frame"]))
        parts.append(tag_part(etfe.solids()[0], f"PV_200W_ETFE_Panel_{idx}", PALETTE["solar_etfe"]))
        parts.append(tag_part(jbox.solids()[0], f"PV_JBox_IP68_{idx}", PALETTE["compressor_black"]))

    comp = bd.Compound(children=parts)
    comp.label = f"TrotroCool48_SolarCanopy_{sku.sku_code}"
    meta = {
        "sku_code": sku.sku_code,
        "n_panels": n_panels,
        "panel_wp": can_cfg.panel_wp,
        "total_wp": can_cfg.total_wp,
        "standoff_gap_mm": gap_mm,
        "solar_interception_pct": can_cfg.solar_interception_pct,
        "mass_kg": can_cfg.mass_canopy_kg,
        "pod_clear_bay_x_mm": [round(x_start + fwd_total, 2), round(aft_start, 2)],
        "rail_y_mm": round(rail_y, 2),
        "bbox_mm": bbox_dict_from_shape(comp),
    }
    return comp, meta


def build_cantrail_ducts(
    ssot: SystemParams,
    sku_key: str = "sku_m_sprinter",
) -> tuple[bd.Compound, dict[str, Any]]:
    """Build dual L/R cantrail perimeter ducts with 13 mm Armaflex Class O insulation and jet nozzles."""
    sku: SkuSpec = getattr(ssot.skus, sku_key)
    duct_cfg = sku.ducts
    veh_cfg = sku.vehicle

    length_mm = duct_cfg.length_mm
    width_mm = duct_cfg.width_mm
    height_mm = duct_cfg.height_mm
    ins_t = duct_cfg.insulation_mm
    n_nozzles = duct_cfg.n_nozzles
    per_rail = n_nozzles // 2

    # Position left & right rails symmetrically along interior cabin cantrail width
    rail_y_center = veh_cfg.cabin_width_mm / 2.0 - width_mm / 2.0 - 4.0

    parts: list[bd.Shape] = []
    nozzle_housing_proto, nozzle_gimbal_proto = _make_single_jet_nozzle_solid(bezel_r=28.0)

    inner_w = width_mm - 2.0 * ins_t
    inner_h = height_mm - 2.0 * ins_t
    inner_l = length_mm - 2.0 * ins_t

    for r_idx, y_sign in enumerate((-1.0, 1.0), start=1):
        yc = y_sign * rail_y_center
        # 13 mm Armaflex Class O outer jacket (hollow rectangular sleeve)
        ins_outer = bd.Box(length_mm, width_mm, height_mm).move(bd.Location((0, yc, 0)))
        ins_inner = bd.Box(inner_l + 2.0, inner_w + 0.4, inner_h + 0.4).move(bd.Location((0, yc, 0)))
        armaflex_sleeve = ins_outer - ins_inner
        parts.append(
            tag_part(armaflex_sleeve.solids()[0], f"Armaflex_13mm_ClassO_Rail_{r_idx}", PALETTE["armaflex"])
        )

        # 5052-H32 internal aluminum plenum liner (1.5 mm wall)
        al_outer = bd.Box(inner_l, inner_w, inner_h).move(bd.Location((0, yc, 0)))
        al_inner = bd.Box(inner_l - 6.0, inner_w - 3.0, inner_h - 3.0).move(bd.Location((0, yc, 0)))
        al_duct = al_outer - al_inner
        parts.append(
            tag_part(al_duct.solids()[0], f"CantrailPlenum_5052_Rail_{r_idx}", PALETTE["al_raw"])
        )

        # Upper transition collar connecting to rooftop pod supply plenum
        collar = bd.Box(220.0, inner_w - 10.0, 28.0).move(
            bd.Location((0.0, yc, height_mm / 2.0 + 14.5))
        )
        parts.append(tag_part(collar.solids()[0], f"PodSupplyTransitionCollar_{r_idx}", PALETTE["armaflex"]))

        # Array of adjustable PC-ABS/ASA personal microclimate jet nozzles along inboard bottom edge
        x_margin = 340.0
        span = length_mm - 2.0 * x_margin
        for n_i in range(per_rail):
            nx = -span / 2.0 + (span * n_i / max(1, per_rail - 1))
            # Orient nozzle pointing inward and downward toward passenger head/chest
            rot_x = -135.0 if y_sign > 0 else 135.0
            ny = yc - y_sign * (width_mm / 2.0 - 14.0)
            nz = -height_mm / 2.0 - 4.0
            nh = nozzle_housing_proto.rotate(bd.Axis.X, rot_x).move(bd.Location((nx, ny, nz)))
            ng = nozzle_gimbal_proto.rotate(bd.Axis.X, rot_x).move(bd.Location((nx, ny, nz)))
            parts.append(tag_part(nh.solids()[0], f"JetNozzle_{r_idx}_{n_i + 1}_Bezel", PALETTE["nozzle_asa"]))
            parts.append(tag_part(ng.solids()[0], f"JetNozzle_{r_idx}_{n_i + 1}_Gimbal", PALETTE["nozzle_accent"]))

    comp = bd.Compound(children=parts)
    comp.label = f"TrotroCool48_CantrailDucts_{sku.sku_code}"
    aisle_clear_w = veh_cfg.cabin_width_mm - 2.0 * width_mm - 8.0
    meta = {
        "sku_code": sku.sku_code,
        "n_rails": duct_cfg.n_rails,
        "n_nozzles": n_nozzles,
        "length_mm": length_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "insulation_mm": ins_t,
        "center_aisle_clear_width_mm": round(aisle_clear_w, 2),
        "mass_kg": duct_cfg.mass_ducts_kg,
        "bbox_mm": bbox_dict_from_shape(comp),
    }
    return comp, meta


def build_battery_vault(
    ssot: SystemParams,
    sku_key: str = "sku_m_sprinter",
) -> tuple[bd.Compound, dict[str, Any]]:
    """Build shaded under-seat lockable 16S EVE LF105 LiFePO4 battery vault (580 x 340 x 260 mm)."""
    sku: SkuSpec = getattr(ssot.skus, sku_key)
    v_cfg = ssot.mechanical_manufacturing.battery_vault
    e_cfg = sku.electrical

    L = v_cfg.length_mm
    W = v_cfg.width_mm
    H = v_cfg.height_mm
    t = v_cfg.wall_thickness_mm

    inner_l = L - 2.0 * t
    inner_w = W - 2.0 * t
    inner_h = H - 2.0 * t

    parts: list[bd.Shape] = []

    # 1. 5052-H32 Welded/Formed Lower Enclosure Tub (580 x 340 x 238 mm)
    tub_h = H - 22.0
    tub_outer = bd.Box(L, W, tub_h).move(bd.Location((0, 0, tub_h / 2.0)))
    tub_inner = bd.Box(inner_l, inner_w, tub_h - t + 1.0).move(
        bd.Location((0, 0, t + (tub_h - t + 1.0) / 2.0))
    )
    tub = tub_outer - tub_inner

    # Cut front recessed Anderson SB120 socket aperture (+X end wall)
    sb_cut = bd.Box(12.0, 56.0, 28.0).move(bd.Location((L / 2.0 - t / 2.0, -70.0, 95.0)))
    tub = tub - sb_cut
    parts.append(tag_part(tub.solids()[0], "BatteryVault_Enclosure_5052", PALETTE["al_raw"]))

    # 2. Removable Lockable Top Lid (580 x 340 x 21.5 mm) with cam lock cylinder
    lid_z0 = tub_h + 0.5
    lid_h = H - lid_z0
    lid_outer = bd.Box(L, W, lid_h).move(bd.Location((0, 0, lid_z0 + lid_h / 2.0)))
    lid_inner = bd.Box(inner_l - 2.0, inner_w - 2.0, lid_h - t).move(
        bd.Location((0, 0, lid_z0 + (lid_h - t) / 2.0 - 0.5))
    )
    lid = lid_outer - lid_inner
    parts.append(tag_part(lid.solids()[0], "BatteryVault_LockableLid_5052", PALETTE["housing_white"]))

    cam_lock = bd.Cylinder(11.0, 14.0).move(bd.Location((L / 2.0 - 38.0, 0.0, H - 5.0)))
    parts.append(tag_part(cam_lock.solids()[0], "Vault_SecurityCamLock", PALETTE["al_dark"]))

    # 3. 16x EVE LF105 Prismatic LiFePO4 Cells (2 rows x 8 cols)
    cell_l = v_cfg.cell_length_mm   # 130.3 mm (along Y)
    cell_t = v_cfg.cell_thickness_mm # 36.7 mm (along X)
    cell_h = v_cfg.cell_height_mm   # 200.5 mm (along Z)
    row_gap = 12.0
    col_pitch = cell_t + 2.0        # 38.7 mm with 2 mm FR4 insulator

    x_cells_start = -inner_l / 2.0 + 18.0 + cell_t / 2.0
    for r in range(v_cfg.cell_rows):
        yc = (-1.0 if r == 0 else 1.0) * (cell_l / 2.0 + row_gap / 2.0)
        for c in range(v_cfg.cell_cols):
            xc = x_cells_start + c * col_pitch
            cell = bd.Box(cell_t, cell_l, cell_h).move(bd.Location((xc, yc, t + 6.0 + cell_h / 2.0)))
            parts.append(
                tag_part(cell.solids()[0], f"Cell_EVE_LF105_R{r + 1}C{c + 1}", PALETTE["lfp_cell"])
            )
            # Aluminum/copper inter-cell busbar bridges on top terminals
            if c < v_cfg.cell_cols - 1 and c % 2 == 0:
                bus = bd.Box(col_pitch + 16.0, 18.0, 4.0).move(
                    bd.Location((xc + col_pitch / 2.0, yc, t + 6.0 + cell_h + 4.0))
                )
                parts.append(tag_part(bus.solids()[0], f"CellBusbar_Cu_R{r + 1}C{c + 1}", PALETTE["copper"]))

    # 4. Compression End-Plates & Tie-Rods (<50 kN structural fixture)
    x_comp_min = x_cells_start - cell_t / 2.0 - 9.0
    x_comp_max = x_cells_start + (v_cfg.cell_cols - 1) * col_pitch + cell_t / 2.0 + 9.0
    for idx, xp in enumerate((x_comp_min, x_comp_max), start=1):
        plate = bd.Box(10.0, 2.0 * cell_l + row_gap + 10.0, cell_h - 10.0).move(
            bd.Location((xp, 0.0, t + 6.0 + cell_h / 2.0))
        )
        parts.append(tag_part(plate.solids()[0], f"CompressionEndPlate_{idx}", PALETTE["al_dark"]))
    for y_rod in (-inner_w / 2.0 + 14.0, inner_w / 2.0 - 14.0):
        for z_rod in (t + 45.0, t + 165.0):
            rod = bd.Cylinder(4.0, x_comp_max - x_comp_min + 16.0).rotate(bd.Axis.Y, 90.0).move(
                bd.Location(((x_comp_min + x_comp_max) / 2.0, y_rod, z_rod))
            )
            parts.append(tag_part(rod.solids()[0], f"CompressionTieRod_{int(y_rod)}_{int(z_rod)}", PALETTE["al_raw"]))

    # 5. BMS & Protection Bay (160 mm clearance zone at +X end)
    bms_x = x_comp_max + 24.0 + 60.0
    bms = bd.Box(115.0, 175.0, 24.0).move(bd.Location((bms_x, 30.0, t + 18.0)))
    parts.append(tag_part(bms.solids()[0], "JK_PB2A16S20P_200A_BMS", PALETTE["bms_pcb"]))

    fuse_blk = bd.Box(68.0, 38.0, 32.0).move(bd.Location((bms_x - 10.0, -90.0, t + 22.0)))
    parts.append(tag_part(fuse_blk.solids()[0], "Littelfuse_MEGA_70V_SF51_150A", PALETTE["safety_orange"]))

    sb120 = bd.Box(38.0, 52.0, 24.0).move(bd.Location((L / 2.0 - 20.0, -70.0, 95.0)))
    parts.append(tag_part(sb120.solids()[0], "Anderson_SB120_Gray_48V", PALETTE["anderson_gray"]))

    comp = bd.Compound(children=parts)
    comp.label = "TrotroCool48_BatteryVault_16S_LF105"

    struct_vol = compute_brep_volume_mm3(tub) + compute_brep_volume_mm3(lid)
    meta = {
        "sku_code": sku.sku_code,
        "cell_model": e_cfg.cell_model,
        "n_cells": v_cfg.cell_rows * v_cfg.cell_cols,
        "pack_kwh": e_cfg.pack_kwh,
        "v_max_charge_v": e_cfg.v_max_charge_v,
        "selv_limit_v": e_cfg.selv_limit_v,
        "inner_width_mm": round(inner_w, 2),
        "inner_length_mm": round(inner_l, 2),
        "inner_height_mm": round(inner_h, 2),
        "bms_bay_clearance_mm": v_cfg.bms_bay_clearance_mm,
        "enclosure_mass_5052_kg": round(struct_vol * DENSITY_AL_5052_KG_MM3, 2),
        "mass_kg": e_cfg.mass_vault_kg,
        "bbox_mm": bbox_dict_from_shape(comp),
    }
    return comp, meta
