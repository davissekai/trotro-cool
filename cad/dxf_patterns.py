"""F11 (Part 1): 1:1 Sheet-Metal Flat Patterns (DXF) for 5052-H32 (R=1t, K=0.40)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezdxf
from shapely.geometry import LineString, Point, Polygon

from cad.geometry_utils import bend_allowance_mm
from spec.schema import SystemParams


def _add_rect_notch_flat_outline(
    base_w: float,
    base_h: float,
    flange_x: float,
    flange_y: float,
) -> list[tuple[float, float]]:
    """Build closed counter-clockwise 12-vertex cross-shaped blank outline with corner reliefs."""
    hx = base_w / 2.0
    hy = base_h / 2.0
    ox = hx + flange_x
    oy = hy + flange_y
    return [
        (-hx, -oy),
        (hx, -oy),
        (hx, -hy),
        (ox, -hy),
        (ox, hy),
        (hx, hy),
        (hx, oy),
        (-hx, oy),
        (-hx, hy),
        (-ox, hy),
        (-ox, -hy),
        (-hx, -hy),
    ]


def _create_flat_dxf(
    out_path: Path,
    part_name: str,
    thickness_mm: float,
    r_t_ratio: float,
    k_factor: float,
    outer_pts: list[tuple[float, float]],
    bend_lines: list[tuple[tuple[float, float], tuple[float, float], str]],
    circle_holes: list[tuple[float, float, float]],
    rect_cutouts: list[tuple[float, float, float, float]],
    extra_etch_notes: list[str],
) -> dict[str, Any]:
    """Generate a single 1:1 DXF with CUT, BEND, and ETCH layers and verify DFM constraints."""
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = 4  # Millimeters

    doc.layers.add("CUT", color=7)     # White/black laser cut contour
    doc.layers.add("BEND", color=1)    # Red bend centerlines
    doc.layers.add("ETCH", color=3)    # Green laser-etched part/DFM metadata

    msp = doc.modelspace()

    # Outer perimeter on CUT
    msp.add_lwpolyline(outer_pts, close=True, dxfattribs={"layer": "CUT"})

    # Interior rectangular cutouts on CUT
    for cx, cy, cw, ch in rect_cutouts:
        pts = [
            (cx - cw / 2.0, cy - ch / 2.0),
            (cx + cw / 2.0, cy - ch / 2.0),
            (cx + cw / 2.0, cy + ch / 2.0),
            (cx - cw / 2.0, cy + ch / 2.0),
        ]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "CUT"})

    # Circular holes on CUT
    for hx, hy, hr in circle_holes:
        msp.add_circle((hx, hy), radius=hr, dxfattribs={"layer": "CUT"})

    # Bend centerlines on BEND + bend direction label on ETCH
    for p0, p1, bend_note in bend_lines:
        msp.add_line(p0, p1, dxfattribs={"layer": "BEND"})
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        msp.add_text(
            bend_note,
            height=4.0,
            dxfattribs={"layer": "ETCH", "insert": (mx + 2.0, my + 2.0)},
        )

    # Material, bend-allowance, and coating etch block placed safely inside blank
    r_mm = r_t_ratio * thickness_mm
    ba_90 = bend_allowance_mm(90.0, thickness_mm, r_t_ratio, k_factor)
    etch_lines = [
        f"{part_name} | 5052-H32 AL | T={thickness_mm:.1f}MM",
        f"R=1T ({r_mm:.1f}MM) | K={k_factor:.2f} | BA90={ba_90:.2f}MM | AAMA 2604 RAL 9003",
        *extra_etch_notes,
    ]
    for idx, line in enumerate(etch_lines):
        msp.add_text(
            line,
            height=5.0,
            dxfattribs={"layer": "ETCH", "insert": (-110.0, -idx * 9.0 + 10.0)},
        )

    # Self-audit DXF + DFM geometry
    auditor = doc.audit()
    if auditor.errors:
        raise ValueError(f"DXF audit errors in {out_path.name}: {auditor.errors}")

    outer_poly = Polygon(outer_pts)
    if not outer_poly.is_valid or outer_poly.area <= 1000.0:
        raise ValueError(f"Invalid outer contour in {out_path.name}")

    bend_geoms = [LineString([p0, p1]) for p0, p1, _ in bend_lines]
    hole_geoms: list[Any] = [Point(hx, hy).buffer(hr) for hx, hy, hr in circle_holes]
    for cx, cy, cw, ch in rect_cutouts:
        hole_geoms.append(
            Polygon(
                [
                    (cx - cw / 2.0, cy - ch / 2.0),
                    (cx + cw / 2.0, cy - ch / 2.0),
                    (cx + cw / 2.0, cy + ch / 2.0),
                    (cx - cw / 2.0, cy + ch / 2.0),
                ]
            )
        )

    min_clear = 2.5 * thickness_mm + r_mm
    for hg in hole_geoms:
        if not outer_poly.contains(hg):
            raise ValueError(f"Hole/cutout breaches outer contour in {out_path.name}")
        for bg in bend_geoms:
            d = hg.distance(bg)
            if d < min_clear:
                raise ValueError(
                    f"Hole-to-bend violation in {out_path.name}: {d:.2f} < {min_clear:.2f} mm"
                )

    min_flange = 4.0 * thickness_mm + r_mm
    for bg in bend_geoms:
        for frac in (0.25, 0.5, 0.75):
            d_pt = bg.interpolate(frac, normalized=True).distance(outer_poly.boundary)
            if d_pt < min_flange:
                raise ValueError(
                    f"Min flange violation in {out_path.name}: {d_pt:.2f} < {min_flange:.2f} mm"
                )

    doc.saveas(str(out_path))
    minx, miny, maxx, maxy = outer_poly.bounds
    return {
        "file": out_path.name,
        "part_name": part_name,
        "alloy": "5052-H32",
        "thickness_mm": thickness_mm,
        "bend_radius_mm": r_mm,
        "k_factor": k_factor,
        "ba_90_mm": round(ba_90, 3),
        "flat_width_mm": round(maxx - minx, 2),
        "flat_height_mm": round(maxy - miny, 2),
        "n_bends": len(bend_lines),
        "n_holes": len(circle_holes) + len(rect_cutouts),
    }


def build_all_dxf_patterns(ssot: SystemParams, dxf_dir: Path) -> list[dict[str, Any]]:
    """Build all 5 manufacturing 1:1 DXF flat patterns in outputs/cad/dxf/."""
    mfg = ssot.mechanical_manufacturing
    pod = ssot.skus.sku_m_sprinter.cooling_pod
    vault = mfg.battery_vault
    r_ratio = mfg.bend_radius_t_ratio
    k = mfg.k_factor

    patterns: list[dict[str, Any]] = []

    # 1. Pod Base Pan Flat Pattern (t = 2.0 mm, folded 1560 x 1120 x 34 mm)
    t_pan = 2.0
    ba_pan = bend_allowance_mm(90.0, t_pan, r_ratio, k)
    flange_pan = 34.0 - t_pan + 0.5 * ba_pan
    bw_pan = pod.length_mm - 2.0 * flange_pan + ba_pan
    bh_pan = pod.width_mm - 2.0 * flange_pan + ba_pan
    # Ensure flat blank stays nicely within 1650 x 1210 mm
    pan_pts = _add_rect_notch_flat_outline(bw_pan, bh_pan, flange_pan, flange_pan)
    pan_bends = [
        ((-bw_pan / 2.0, -bh_pan / 2.0), (bw_pan / 2.0, -bh_pan / 2.0), "UP 90 DEG R=2.0MM"),
        ((-bw_pan / 2.0, bh_pan / 2.0), (bw_pan / 2.0, bh_pan / 2.0), "UP 90 DEG R=2.0MM"),
        ((-bw_pan / 2.0, -bh_pan / 2.0), (-bw_pan / 2.0, bh_pan / 2.0), "UP 90 DEG R=2.0MM"),
        ((bw_pan / 2.0, -bh_pan / 2.0), (bw_pan / 2.0, bh_pan / 2.0), "UP 90 DEG R=2.0MM"),
    ]
    pan_holes = [
        (-540.0, -bh_pan / 2.0 + 35.0, 4.5),
        (0.0, -bh_pan / 2.0 + 35.0, 4.5),
        (540.0, -bh_pan / 2.0 + 35.0, 4.5),
        (-540.0, bh_pan / 2.0 - 35.0, 4.5),
        (0.0, bh_pan / 2.0 - 35.0, 4.5),
        (540.0, bh_pan / 2.0 - 35.0, 4.5),
        # Dual >=16 mm ID P-trap drain grommet cutouts (OD 22 mm -> R=11 mm)
        (260.0, -280.0, 11.0),
        (260.0, 280.0, 11.0),
    ]
    patterns.append(
        _create_flat_dxf(
            dxf_dir / "pod_base_pan_flat.dxf",
            "TC48-POD-PAN-01",
            t_pan,
            r_ratio,
            k,
            pan_pts,
            pan_bends,
            pan_holes,
            [],
            ["DUAL 16MM ID P-TRAP DRAIN GROMMETS", "6X M8 RIVNUT MOUNT SLOTS"],
        )
    )

    # 2. Pod Top Shroud / Lid Flat Pattern (t = 2.0 mm, folded 1560 x 1120 x 190 mm)
    t_lid = 2.0
    ba_lid = bend_allowance_mm(90.0, t_lid, r_ratio, k)
    flange_lid = 190.0 - t_lid + 0.5 * ba_lid
    bw_lid = pod.length_mm - 2.0 * t_lid
    bh_lid = pod.width_mm - 2.0 * t_lid
    lid_pts = _add_rect_notch_flat_outline(bw_lid, bh_lid, flange_lid, flange_lid)
    lid_bends = [
        ((-bw_lid / 2.0, -bh_lid / 2.0), (bw_lid / 2.0, -bh_lid / 2.0), "DOWN 90 DEG R=2.0MM"),
        ((-bw_lid / 2.0, bh_lid / 2.0), (bw_lid / 2.0, bh_lid / 2.0), "DOWN 90 DEG R=2.0MM"),
        ((-bw_lid / 2.0, -bh_lid / 2.0), (-bw_lid / 2.0, bh_lid / 2.0), "DOWN 90 DEG R=2.0MM"),
        ((bw_lid / 2.0, -bh_lid / 2.0), (bw_lid / 2.0, bh_lid / 2.0), "DOWN 90 DEG R=2.0MM"),
    ]
    lid_holes = [
        # 2x IP68 Condenser fan exhaust ports (R=158 mm)
        (-280.0, -255.0, 158.0),
        (-280.0, 255.0, 158.0),
        # M5 PEM fastener holes along outer skirts (>= 25 mm from bend lines)
        (-560.0, -bh_lid / 2.0 - 95.0, 2.75),
        (560.0, -bh_lid / 2.0 - 95.0, 2.75),
        (-560.0, bh_lid / 2.0 + 95.0, 2.75),
        (560.0, bh_lid / 2.0 + 95.0, 2.75),
    ]
    lid_cutouts = [
        # Harmattan filter drawer service slot on +Y skirt (>= 30 mm from bend line)
        (310.0, bh_lid / 2.0 + 95.0, 340.0, 110.0),
        # ERV purge damper louver window on -Y skirt
        (340.0, -bh_lid / 2.0 - 95.0, 260.0, 95.0),
    ]
    patterns.append(
        _create_flat_dxf(
            dxf_dir / "pod_lid_shroud_flat.dxf",
            "TC48-POD-LID-02",
            t_lid,
            r_ratio,
            k,
            lid_pts,
            lid_bends,
            lid_holes,
            lid_cutouts,
            ["NAMEPLATE: R134a + POE68 ONLY — NO PAG / NO LPG"],
        )
    )

    # 3. Tool-Less Harmattan Filter Drawer Flat Pattern (t = 1.5 mm)
    t_flt = mfg.sheet_range_min_mm  # 1.5 mm
    flt_w, flt_h = 328.0, 106.0
    flt_flange = 48.0
    flt_pts = _add_rect_notch_flat_outline(flt_w, flt_h, flt_flange, flt_flange)
    flt_bends = [
        ((-flt_w / 2.0, -flt_h / 2.0), (flt_w / 2.0, -flt_h / 2.0), "UP 90 DEG R=1.5MM"),
        ((-flt_w / 2.0, flt_h / 2.0), (flt_w / 2.0, flt_h / 2.0), "UP 90 DEG R=1.5MM"),
        ((-flt_w / 2.0, -flt_h / 2.0), (-flt_w / 2.0, flt_h / 2.0), "UP 90 DEG R=1.5MM"),
        ((flt_w / 2.0, -flt_h / 2.0), (flt_w / 2.0, flt_h / 2.0), "UP 90 DEG R=1.5MM"),
    ]
    flt_holes = [
        (-110.0, flt_h / 2.0 + 24.0, 3.25),
        (110.0, flt_h / 2.0 + 24.0, 3.25),
    ]
    flt_cutouts = [(0.0, 0.0, 280.0, 72.0)]
    patterns.append(
        _create_flat_dxf(
            dxf_dir / "harmattan_filter_drawer_flat.dxf",
            "TC48-FLT-DRW-03",
            t_flt,
            r_ratio,
            k,
            flt_pts,
            flt_bends,
            flt_holes,
            flt_cutouts,
            ["TOOL-LESS HARMATTAN 20-30 PPI + MERV-11 CASSETTE"],
        )
    )

    # 4. Battery Vault Lower Enclosure Flat Pattern (t = 2.5 mm, folded 580 x 340 x 238 mm)
    t_bv = vault.wall_thickness_mm  # 2.5 mm
    bv_bw = vault.length_mm - 2.0 * t_bv
    bv_bh = vault.width_mm - 2.0 * t_bv
    bv_flange = 238.0 - t_bv
    bv_pts = _add_rect_notch_flat_outline(bv_bw, bv_bh, bv_flange, bv_flange)
    bv_bends = [
        ((-bv_bw / 2.0, -bv_bh / 2.0), (bv_bw / 2.0, -bv_bh / 2.0), "UP 90 DEG R=2.5MM"),
        ((-bv_bw / 2.0, bv_bh / 2.0), (bv_bw / 2.0, bv_bh / 2.0), "UP 90 DEG R=2.5MM"),
        ((-bv_bw / 2.0, -bv_bh / 2.0), (-bv_bw / 2.0, bv_bh / 2.0), "UP 90 DEG R=2.5MM"),
        ((bv_bw / 2.0, -bv_bh / 2.0), (bv_bw / 2.0, bv_bh / 2.0), "UP 90 DEG R=2.5MM"),
    ]
    bv_holes = [
        (-220.0, -110.0, 4.5),
        (220.0, -110.0, 4.5),
        (-220.0, 110.0, 4.5),
        (220.0, 110.0, 4.5),
    ]
    bv_cutouts = [
        # Anderson SB120 keyed gray 48V disconnect cutout on +X bulkhead
        (bv_bw / 2.0 + 95.0, -70.0, 28.0, 56.0),
    ]
    patterns.append(
        _create_flat_dxf(
            dxf_dir / "battery_vault_enclosure_flat.dxf",
            "TC48-BATT-VLT-04",
            t_bv,
            r_ratio,
            k,
            bv_pts,
            bv_bends,
            bv_holes,
            bv_cutouts,
            ["16S EVE LF105 SELV <60V VAULT | ANDERSON SB120 PORT"],
        )
    )

    # 5. Roof-Bow Load-Spreader Saddle Bracket Flat Pattern (t = 3.0 mm)
    t_brk = mfg.sheet_range_max_mm  # 3.0 mm
    brk_w = 240.0
    brk_h = 80.0
    brk_flange = 40.0
    brk_pts = [
        (-brk_w / 2.0, -brk_h / 2.0 - brk_flange),
        (brk_w / 2.0, -brk_h / 2.0 - brk_flange),
        (brk_w / 2.0, brk_h / 2.0 + brk_flange),
        (-brk_w / 2.0, brk_h / 2.0 + brk_flange),
    ]
    brk_bends = [
        ((-brk_w / 2.0, -brk_h / 2.0), (brk_w / 2.0, -brk_h / 2.0), "UP 90 DEG R=3.0MM"),
        ((-brk_w / 2.0, brk_h / 2.0), (brk_w / 2.0, brk_h / 2.0), "UP 90 DEG R=3.0MM"),
    ]
    brk_holes = [
        (-85.0, 0.0, 4.5),
        (85.0, 0.0, 4.5),
        (-85.0, -brk_h / 2.0 - 20.0, 4.5),
        (85.0, -brk_h / 2.0 - 20.0, 4.5),
        (-85.0, brk_h / 2.0 + 20.0, 4.5),
        (85.0, brk_h / 2.0 + 20.0, 4.5),
    ]
    patterns.append(
        _create_flat_dxf(
            dxf_dir / "roof_bow_load_spreader_bracket_flat.dxf",
            "TC48-ROOF-BRK-05",
            t_brk,
            r_ratio,
            k,
            brk_pts,
            brk_bends,
            brk_holes,
            [],
            ["ZERO ROOF-BOW CUTS | SHORE 60A EPDM ISOLATOR MOUNT"],
        )
    )

    return patterns
