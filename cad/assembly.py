"""F10: Parametric 3D Vehicle Integration Assembly & Clearance Proof (Mercedes-Benz Sprinter L3H2)."""

from __future__ import annotations

from typing import Any

import build123d as bd

from cad.geometry_utils import check_subsystem_collisions, tag_part
from cad.params import PALETTE, bbox_dict_from_shape
from cad.pod import build_cooling_pod
from cad.subsystems import (
    build_battery_vault,
    build_cantrail_ducts,
    build_solar_canopy,
)
from spec.schema import SystemParams


def _build_sprinter_l3h2_shell(ssot: SystemParams) -> tuple[list[bd.Shape], dict[str, Any]]:
    """Build parametric Mercedes-Benz Sprinter L3H2 body, glazing, roof bows, seats & wheels."""
    veh = ssot.skus.sku_m_sprinter.vehicle
    L = veh.exterior_length_mm   # 6967.0
    W = veh.exterior_width_mm    # 2020.0
    H = veh.exterior_height_mm   # 2718.0

    parts: list[bd.Shape] = []

    # 1. 4x Wheels (ground Z = 0.0 mm)
    wheel_r = 355.0
    wheel_w = 235.0
    for idx, (wx, wy) in enumerate(
        [
            (1320.0, -W / 2.0 + wheel_w / 2.0 + 20.0),
            (1320.0, W / 2.0 - wheel_w / 2.0 - 20.0),
            (5120.0, -W / 2.0 + wheel_w / 2.0 + 20.0),
            (5120.0, W / 2.0 - wheel_w / 2.0 - 20.0),
        ],
        start=1,
    ):
        tire = bd.Cylinder(wheel_r, wheel_w).rotate(bd.Axis.X, 90.0).move(
            bd.Location((wx, wy, wheel_r))
        )
        parts.append(tag_part(tire.solids()[0], f"Sprinter_Wheel_{idx}", PALETTE["sprinter_chassis"]))

    # 2. Lower Chassis / Floor Deck (X = 0..6967, Z = 360..600)
    # Front cab nose hood (X = 0..1450, Z = 400..1580)
    hood = bd.Box(1148.0, W - 40.0, 960.0).move(bd.Location((574.0, 0.0, 400.0 + 480.0)))
    top_front_edge = hood.edges().filter_by(bd.Axis.Y).sort_by(bd.Axis.Z)[-1:]
    hood = bd.chamfer(top_front_edge, length=260.0, length2=180.0)
    parts.append(tag_part(hood.solids()[0], "Sprinter_FrontCabHood", PALETTE["sprinter_body"]))

    # Main coach body shell (X = 1150..6967, Y = +/-1010, Z = 400..2718) hollowed for cabin
    body_l = L - 1150.0
    body_x0 = 1150.0
    body_h = H - 400.0
    outer_box = bd.Box(body_l, W, body_h).move(
        bd.Location((body_x0 + body_l / 2.0, 0.0, 400.0 + body_h / 2.0))
    )
    # Taper windshield front upper face
    front_top_edge = outer_box.edges().filter_by(bd.Axis.Y).sort_by(bd.Axis.X)[0:4]
    front_top_edge = sorted(front_top_edge, key=lambda e: e.center().Z)[-1]
    outer_box = bd.chamfer([front_top_edge], length=420.0, length2=780.0)

    # Hollow interior cabin (floor Z=600, ceiling Z=2580, walls Y=+/-893.5)
    cab_l = veh.cabin_length_mm + 240.0
    cab_w = veh.cabin_width_mm
    cab_h = veh.cabin_height_mm
    cab_cut = bd.Box(cab_l, cab_w, cab_h).move(
        bd.Location((1680.0 + cab_l / 2.0, 0.0, 600.0 + cab_h / 2.0))
    )
    # Cut side window bays along both sides (X = 1750..6150, Z = 1350..2150) for glazing/visibility
    win_cut = bd.Box(4350.0, W + 20.0, 760.0).move(bd.Location((3925.0, 0.0, 1740.0)))
    body_shell = (outer_box - cab_cut) - win_cut
    parts.append(tag_part(body_shell.solids()[0], "Sprinter_L3H2_BodyShell", PALETTE["sprinter_body"]))

    # 3. Ceramic IR Tinted Side Glazing Panes (DVLA 50% VLT / SHGC 0.38)
    for idx, y_sign in enumerate((-1.0, 1.0), start=1):
        pane = bd.Box(4300.0, 6.0, 730.0).move(
            bd.Location((3925.0, y_sign * (W / 2.0 - 25.0), 1740.0))
        )
        parts.append(tag_part(pane.solids()[0], f"CeramicIR_Glazing_Side_{idx}", PALETTE["sprinter_glass"]))

    # 4. 6x Uncut Structural Steel Roof Bows inside roof structure (Z = 2582..2635)
    bow_xs = [2100.0, 2900.0, 3700.0, 4450.0, 5200.0, 6000.0]
    for idx, bx in enumerate(bow_xs, start=1):
        bow = bd.Box(48.0, veh.cabin_width_mm - 10.0, 38.0).move(
            bd.Location((bx, 0.0, 2605.0))
        )
        parts.append(tag_part(bow.solids()[0], f"Uncut_SteelRoofBow_{idx}", PALETTE["sprinter_chassis"]))

    # 5. Closed-Cell Roof Insulation Layer (19 mm at Z = 2560..2579 mm -> aisle ceiling = 2545 mm)
    insul = bd.Box(veh.cabin_length_mm - 40.0, veh.cabin_width_mm - 30.0, 19.0).move(
        bd.Location((3950.0, 0.0, 2554.5))
    )
    parts.append(tag_part(insul.solids()[0], "RoofInsulation_19mm_Elastomeric", PALETTE["epdm_rubber"]))

    # 6. Simplified Passenger Bench Rows (leaving clear center aisle >= 800 mm)
    # Place seats on left/right edges leaving center aisle Y in [-450, +450] (900 mm clear)
    for r_i, sx in enumerate([2300.0, 3150.0, 4000.0, 4850.0, 5700.0], start=1):
        for s_side, sy in [("L", 620.0), ("R", -660.0)]:
            # Skip seat under-cushion space on row 1 left where Battery Vault sits (sx=2300, sy=620)
            if r_i == 1 and s_side == "L":
                # Seat cushion raised above vault (Z = 885..965 mm)
                cushion = bd.Box(440.0, 420.0, 80.0).move(bd.Location((sx + 250.0, sy, 925.0)))
                backrest = bd.Box(80.0, 420.0, 460.0).move(bd.Location((sx + 60.0, sy, 1197.0)))
            else:
                cushion = bd.Box(440.0, 420.0, 120.0).move(bd.Location((sx, sy, 880.0)))
                backrest = bd.Box(80.0, 420.0, 480.0).move(bd.Location((sx - 180.0, sy, 1182.0)))
            parts.append(tag_part(cushion.solids()[0], f"SeatCushion_{r_i}_{s_side}", PALETTE["seat_vinyl"]))
            parts.append(tag_part(backrest.solids()[0], f"SeatBack_{r_i}_{s_side}", PALETTE["seat_vinyl"]))

    return parts, {"bow_xs": bow_xs, "aisle_ceiling_z_mm": 2545.0, "floor_z_mm": 600.0}


def _move_compound(comp: bd.Compound, loc: bd.Location) -> bd.Compound:
    """Return a new Compound with every child translated/rotated into loc."""
    moved = [child.move(loc) for child in comp.children]
    out = bd.Compound(children=moved)
    out.label = comp.label
    return out


def build_vehicle_integration_assembly(
    ssot: SystemParams,
) -> tuple[bd.Compound, dict[str, Any]]:
    """Build full Sprinter L3H2 + TrotroCool-48 integration assembly and verify clearances."""
    sku = ssot.skus.sku_m_sprinter
    veh = sku.vehicle
    pod_cfg = sku.cooling_pod

    vehicle_parts, veh_meta = _build_sprinter_l3h2_shell(ssot)

    # Mount stack: 40 mm EPDM + aluminum spreader rails over roof bows (Z = 2718.5..2757.5)
    pod_x_center = 4450.0
    pod_z_min = veh.exterior_height_mm + pod_cfg.mount_stack_mm  # 2718 + 40 = 2758.0 mm
    mount_parts: list[bd.Shape] = []
    for idx, mx in enumerate((pod_x_center - 520.0, pod_x_center + 520.0), start=1):
        bracket = bd.Box(80.0, pod_cfg.width_mm + 40.0, pod_cfg.mount_stack_mm - 1.5).move(
            bd.Location((mx, 0.0, veh.exterior_height_mm + 0.5 + (pod_cfg.mount_stack_mm - 1.5) / 2.0))
        )
        mount_parts.append(
            tag_part(bracket.solids()[0], f"PodMountStack_RoofSpreader_{idx}", PALETTE["al_dark"])
        )

    # Rooftop Cooling Pod at Z = 2758.0 .. 2983.0 mm
    pod_raw, pod_meta = build_cooling_pod(ssot, "sku_m_sprinter", exploded=False)
    pod_placed = _move_compound(pod_raw, bd.Location((pod_x_center, 0.0, pod_z_min)))
    pod_placed.label = "Subsystem_RooftopPod"

    # Solar PV Canopy placed so open bay centers over pod (X_shift = 4100.0 mm, Z = 2718.5 mm)
    canopy_raw, canopy_meta = build_solar_canopy(ssot, "sku_m_sprinter")
    canopy_placed = _move_compound(canopy_raw, bd.Location((4100.0, 0.0, veh.exterior_height_mm + 0.5)))
    canopy_placed.label = "Subsystem_SolarCanopy"

    # Dual Cantrail Ducts + 14 Nozzles inside upper cabin cantrails (Z_center = 2472.0 mm, clear of 2545 mm roof insulation)
    ducts_raw, ducts_meta = build_cantrail_ducts(ssot, "sku_m_sprinter")
    ducts_placed = _move_compound(ducts_raw, bd.Location((3950.0, 0.0, 2468.0)))
    ducts_placed.label = "Subsystem_CantrailDucts"

    # Shaded Under-Seat LiFePO4 Battery Vault (X=2550, Y=620, Z=602 mm)
    vault_raw, vault_meta = build_battery_vault(ssot, "sku_m_sprinter")
    vault_placed = _move_compound(vault_raw, bd.Location((2550.0, 620.0, 602.0)))
    vault_placed.label = "Subsystem_BatteryVault"

    # Run real collision check across subsystems & vehicle shell
    veh_group = bd.Compound(children=vehicle_parts)
    mount_group = bd.Compound(children=mount_parts)
    collisions = check_subsystem_collisions(
        {
            "vehicle_shell": veh_group,
            "mount_stack": mount_group,
            "rooftop_pod": pod_placed,
            "solar_canopy": canopy_placed,
            "cantrail_ducts": ducts_placed,
            "battery_vault": vault_placed,
        },
        clearance_tol_mm=0.2,
    )

    all_children: list[bd.Shape] = (
        vehicle_parts
        + mount_parts
        + list(pod_placed.children)
        + list(canopy_placed.children)
        + list(ducts_placed.children)
        + list(vault_placed.children)
    )
    assembly = bd.Compound(children=all_children)
    assembly.label = "TrotroCool48_Sprinter_L3H2_Integration"

    bb = bbox_dict_from_shape(assembly)
    total_height_mm = round(bb["z_max_mm"] - bb["z_min_mm"], 2)
    aisle_headroom_mm = round(veh_meta["aisle_ceiling_z_mm"] - veh_meta["floor_z_mm"], 2)

    clearance_proof = {
        "hero_sku": sku.sku_code,
        "vehicle_model": veh.model_name,
        "total_vehicle_height_mm": total_height_mm,
        "target_max_height_mm": veh.target_max_height_mm,
        "practical_bridge_clearance_mm": ssot.regulatory_ghana.practical_bridge_clearance_mm,
        "legal_max_height_mm": ssot.regulatory_ghana.max_legal_height_mm,
        "total_width_mm": bb["y_mm"],
        "max_legal_width_mm": ssot.regulatory_ghana.max_legal_width_mm,
        "total_length_mm": bb["x_mm"],
        "aisle_headroom_mm": aisle_headroom_mm,
        "min_aisle_headroom_mm": veh.min_aisle_headroom_mm,
        "center_aisle_clear_width_mm": ducts_meta["center_aisle_clear_width_mm"],
        "pod_z_min_mm": round(pod_z_min, 2),
        "mounted_on_roof_rails": True,
        "roof_bow_cuts": 0,
        "collision_count": len(collisions),
        "collisions": collisions,
        "sprinter_h3_grp_roof_limit_kg": veh.sprinter_h3_grp_roof_limit_kg,
        "roof_exception_note": veh.roof_exception_note,
        "bbox_mm": bb,
    }
    return assembly, clearance_proof
