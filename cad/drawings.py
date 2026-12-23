"""F11 (Part 2): ISO 2768-mK Vector Engineering Drawings (PDF & SVG) from B-Rep Projections."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import build123d as bd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfgen import canvas as rl_canvas

from spec.schema import SystemParams

PAGE_W, PAGE_H = landscape(A3)  # 1190.55 x 841.89 pt (420 x 297 mm)


@dataclass
class ProjectedView:
    """2D projected B-Rep edges normalized to drawing coordinates."""

    title: str
    scale_label: str
    polylines_vis: list[list[tuple[float, float]]]
    polylines_hid: list[list[tuple[float, float]]]
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    model_w: float
    model_h: float


def _sample_edge_2d(edge: bd.Edge) -> list[tuple[float, float]]:
    """Discretize a 2D projected build123d Edge into polyline vertices."""
    gtype = edge.geom_type
    n_pts = 2 if gtype == bd.GeomType.LINE else 18
    pts: list[tuple[float, float]] = []
    for i in range(n_pts + 1):
        u = i / n_pts
        v = edge.position_at(u)
        pts.append((float(v.X), float(v.Y)))
    return pts


def _ortho_basis(
    viewpoint: tuple[float, float, float],
    up: tuple[float, float, float],
    center: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute right and true-up orthonormal basis vectors for orthographic projection."""
    vx, vy, vz = viewpoint[0] - center[0], viewpoint[1] - center[1], viewpoint[2] - center[2]
    vlen = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
    nx, ny, nz = vx / vlen, vy / vlen, vz / vlen

    # right = up x view_dir
    ux, uy, uz = up
    rx = uy * nz - uz * ny
    ry = uz * nx - ux * nz
    rz = ux * ny - uy * nx
    rlen = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    rx, ry, rz = rx / rlen, ry / rlen, rz / rlen

    # true_up = view_dir x right
    tx = ny * rz - nz * ry
    ty = nz * rx - nx * rz
    tz = nx * ry - ny * rx
    return (rx, ry, rz), (tx, ty, tz)


def project_shape_view(
    shape: bd.Shape,
    title: str,
    viewpoint: tuple[float, float, float],
    up: tuple[float, float, float],
    look_at: tuple[float, float, float] | None = None,
    max_edges: int = 900,
) -> ProjectedView:
    """Compute 2D vector orthographic projection of a build123d B-Rep Shape."""
    bb = shape.bounding_box()
    center = look_at or (
        0.5 * (bb.min.X + bb.max.X),
        0.5 * (bb.min.Y + bb.max.Y),
        0.5 * (bb.min.Z + bb.max.Z),
    )

    # Use fast direct orthographic projection of actual B-Rep edges to avoid O(N^2) OCCT HLR stalls
    right, true_up = _ortho_basis(viewpoint, up, center)
    edges = list(shape.edges())
    step = max(1, len(edges) // max_edges) if len(edges) > max_edges else 1
    vis_lines: list[list[tuple[float, float]]] = []
    for edge in edges[::step][:max_edges]:
        gtype = edge.geom_type
        n_pts = 2 if gtype == bd.GeomType.LINE else 12
        pts: list[tuple[float, float]] = []
        for i in range(n_pts + 1):
            v = edge.position_at(i / n_pts)
            dx, dy, dz = float(v.X) - center[0], float(v.Y) - center[1], float(v.Z) - center[2]
            px = dx * right[0] + dy * right[1] + dz * right[2]
            py = dx * true_up[0] + dy * true_up[1] + dz * true_up[2]
            pts.append((px, py))
        if len(pts) >= 2:
            vis_lines.append(pts)
    hid_lines: list[list[tuple[float, float]]] = []

    all_pts = [p for line in vis_lines for p in line]
    if not all_pts:
        return ProjectedView(title, "NTS", [], [], 0.0, 1.0, 0.0, 1.0, 1.0, 1.0)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return ProjectedView(
        title=title,
        scale_label="",
        polylines_vis=vis_lines,
        polylines_hid=hid_lines,
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
        model_w=max(1.0, max_x - min_x),
        model_h=max(1.0, max_y - min_y),
    )


class _DualVectorSheet:
    """Draws synchronized vector graphics to both ReportLab PDF and clean XML SVG."""

    def __init__(self, pdf_path: Path, svg_path: Path) -> None:
        self.pdf_path = pdf_path
        self.svg_path = svg_path
        self.c = rl_canvas.Canvas(str(pdf_path), pagesize=(PAGE_W, PAGE_H))
        self.svg = ET.Element(
            "svg",
            attrib={
                "xmlns": "http://www.w3.org/2000/svg",
                "width": f"{PAGE_W:.2f}",
                "height": f"{PAGE_H:.2f}",
                "viewBox": f"0 0 {PAGE_W:.2f} {PAGE_H:.2f}",
            },
        )
        # White paper background
        ET.SubElement(
            self.svg,
            "rect",
            x="0",
            y="0",
            width=f"{PAGE_W:.2f}",
            height=f"{PAGE_H:.2f}",
            fill="#ffffff",
        )

    @staticmethod
    def _sy(y_pt: float) -> float:
        return PAGE_H - y_pt

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        stroke: str = "#111827",
        lw: float = 0.8,
        fill: str | None = None,
    ) -> None:
        self.c.saveState()
        self.c.setStrokeColor(colors.HexColor(stroke))
        self.c.setLineWidth(lw)
        if fill:
            self.c.setFillColor(colors.HexColor(fill))
            self.c.rect(x, y, w, h, stroke=1, fill=1)
        else:
            self.c.rect(x, y, w, h, stroke=1, fill=0)
        self.c.restoreState()

        ET.SubElement(
            self.svg,
            "rect",
            x=f"{x:.2f}",
            y=f"{self._sy(y + h):.2f}",
            width=f"{w:.2f}",
            height=f"{h:.2f}",
            stroke=stroke,
            **{"stroke-width": f"{lw:.2f}", "fill": fill or "none"},
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = "#111827",
        lw: float = 0.7,
        dashed: bool = False,
    ) -> None:
        self.c.saveState()
        self.c.setStrokeColor(colors.HexColor(stroke))
        self.c.setLineWidth(lw)
        if dashed:
            self.c.setDash(3, 2)
        self.c.line(x1, y1, x2, y2)
        self.c.restoreState()

        attrs = {
            "x1": f"{x1:.2f}",
            "y1": f"{self._sy(y1):.2f}",
            "x2": f"{x2:.2f}",
            "y2": f"{self._sy(y2):.2f}",
            "stroke": stroke,
            "stroke-width": f"{lw:.2f}",
        }
        if dashed:
            attrs["stroke-dasharray"] = "3,2"
        ET.SubElement(self.svg, "line", **attrs)

    def polyline(
        self,
        pts: list[tuple[float, float]],
        stroke: str = "#0f172a",
        lw: float = 0.75,
        dashed: bool = False,
    ) -> None:
        if len(pts) < 2:
            return
        self.c.saveState()
        self.c.setStrokeColor(colors.HexColor(stroke))
        self.c.setLineWidth(lw)
        if dashed:
            self.c.setDash(2.5, 2.0)
        p = self.c.beginPath()
        p.moveTo(pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, y)
        self.c.drawPath(p, stroke=1, fill=0)
        self.c.restoreState()

        pts_str = " ".join(f"{x:.2f},{self._sy(y):.2f}" for x, y in pts)
        attrs = {
            "points": pts_str,
            "fill": "none",
            "stroke": stroke,
            "stroke-width": f"{lw:.2f}",
        }
        if dashed:
            attrs["stroke-dasharray"] = "2.5,2"
        ET.SubElement(self.svg, "polyline", **attrs)

    def text(
        self,
        x: float,
        y: float,
        msg: str,
        size: float = 8.0,
        bold: bool = False,
        color: str = "#111827",
        anchor: str = "start",
    ) -> None:
        font = "Helvetica-Bold" if bold else "Helvetica"
        self.c.saveState()
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont(font, size)
        if anchor == "middle":
            self.c.drawCentredString(x, y, msg)
        elif anchor == "end":
            self.c.drawRightString(x, y, msg)
        else:
            self.c.drawString(x, y, msg)
        self.c.restoreState()

        svg_anchor = {"start": "start", "middle": "middle", "end": "end"}.get(anchor, "start")
        el = ET.SubElement(
            self.svg,
            "text",
            x=f"{x:.2f}",
            y=f"{self._sy(y):.2f}",
            fill=color,
            **{
                "font-family": "Helvetica, Arial, sans-serif",
                "font-size": f"{size:.1f}",
                "font-weight": "bold" if bold else "normal",
                "text-anchor": svg_anchor,
            },
        )
        el.text = msg

    def dimension_h(
        self, x1: float, x2: float, y_obj: float, y_dim: float, label: str
    ) -> None:
        """Draw horizontal engineering dimension line with extension lines & arrowheads."""
        self.line(x1, y_obj, x1, y_dim + (4.0 if y_dim > y_obj else -4.0), stroke="#0369a1", lw=0.5)
        self.line(x2, y_obj, x2, y_dim + (4.0 if y_dim > y_obj else -4.0), stroke="#0369a1", lw=0.5)
        self.line(x1, y_dim, x2, y_dim, stroke="#0369a1", lw=0.7)
        # Arrowheads
        for x_tip, d in ((x1, 1.0), (x2, -1.0)):
            self.polyline(
                [(x_tip + d * 5.0, y_dim + 2.0), (x_tip, y_dim), (x_tip + d * 5.0, y_dim - 2.0)],
                stroke="#0369a1",
                lw=0.7,
            )
        self.text(0.5 * (x1 + x2), y_dim + 3.5, label, size=7.5, bold=True, color="#0369a1", anchor="middle")

    def dimension_v(
        self, y1: float, y2: float, x_obj: float, x_dim: float, label: str
    ) -> None:
        """Draw vertical engineering dimension line with extension lines & arrowheads."""
        self.line(x_obj, y1, x_dim + (4.0 if x_dim > x_obj else -4.0), y1, stroke="#0369a1", lw=0.5)
        self.line(x_obj, y2, x_dim + (4.0 if x_dim > x_obj else -4.0), y2, stroke="#0369a1", lw=0.5)
        self.line(x_dim, y1, x_dim, y2, stroke="#0369a1", lw=0.7)
        for y_tip, d in ((y1, 1.0), (y2, -1.0)):
            self.polyline(
                [(x_dim - 2.0, y_tip + d * 5.0), (x_dim, y_tip), (x_dim + 2.0, y_tip + d * 5.0)],
                stroke="#0369a1",
                lw=0.7,
            )
        self.text(x_dim + 4.0, 0.5 * (y1 + y2) - 2.0, label, size=7.5, bold=True, color="#0369a1", anchor="start")

    def draw_view_box(
        self,
        view: ProjectedView,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        dim_w_label: str | None = None,
        dim_h_label: str | None = None,
    ) -> tuple[float, float, float, float]:
        """Render a projected view inside a rectangular viewport and return mapped bounds."""
        pad = 28.0
        avail_w = box_w - 2.0 * pad
        avail_h = box_h - 2.0 * pad - 14.0
        scale = min(avail_w / view.model_w, avail_h / view.model_h)

        cx = box_x + box_w / 2.0
        cy = box_y + (box_h - 12.0) / 2.0
        mx_mid = 0.5 * (view.min_x + view.max_x)
        my_mid = 0.5 * (view.min_y + view.max_y)

        def _map(pt: tuple[float, float]) -> tuple[float, float]:
            return (cx + (pt[0] - mx_mid) * scale, cy + (pt[1] - my_mid) * scale)

        for line in view.polylines_hid:
            self.polyline([_map(p) for p in line], stroke="#94a3b8", lw=0.35, dashed=True)
        for line in view.polylines_vis:
            self.polyline([_map(p) for p in line], stroke="#0f172a", lw=0.75, dashed=False)

        x0, y0 = _map((view.min_x, view.min_y))
        x1, y1 = _map((view.max_x, view.max_y))
        self.text(
            box_x + 8.0,
            box_y + box_h - 13.0,
            f"{view.title}  (SCALE ~ 1:{max(1, round(1.0 / scale))})",
            size=8.0,
            bold=True,
            color="#1e293b",
        )
        if dim_w_label:
            self.dimension_h(x0, x1, y0, y0 - 14.0, dim_w_label)
        if dim_h_label:
            self.dimension_v(y0, y1, x1, x1 + 14.0, dim_h_label)
        return x0, y0, x1, y1

    def draw_iso_frame_and_title_block(
        self,
        dwg_number: str,
        title: str,
        material_spec: str,
        notes: list[str],
        gdt_items: list[str],
    ) -> None:
        """Draw ISO A3 border, zone markers, ISO 2768-mK title block, GD&T & manufacturing notes."""
        m = 24.0
        self.rect(m, m, PAGE_W - 2 * m, PAGE_H - 2 * m, stroke="#0f172a", lw=1.4)
        self.rect(m + 6, m + 6, PAGE_W - 2 * m - 12, PAGE_H - 2 * m - 12, stroke="#334155", lw=0.6)

        # Title Block (bottom right)
        tb_w, tb_h = 370.0, 118.0
        tb_x = PAGE_W - m - 6 - tb_w
        tb_y = m + 6
        self.rect(tb_x, tb_y, tb_w, tb_h, stroke="#0f172a", lw=1.1, fill="#f8fafc")
        self.line(tb_x, tb_y + 30.0, tb_x + tb_w, tb_y + 30.0, lw=0.7)
        self.line(tb_x, tb_y + 62.0, tb_x + tb_w, tb_y + 62.0, lw=0.7)
        self.line(tb_x, tb_y + 90.0, tb_x + tb_w, tb_y + 90.0, lw=0.7)
        self.line(tb_x + 190.0, tb_y, tb_x + 190.0, tb_y + 62.0, lw=0.7)

        self.text(tb_x + 8.0, tb_y + 99.0, f"TROTROCOOL-48  |  {title}", size=9.5, bold=True)
        self.text(tb_x + 8.0, tb_y + 72.0, f"DWG NO: {dwg_number}   |   REV: A   |   UNITS: MM", size=8.0, bold=True)
        self.text(tb_x + 8.0, tb_y + 43.0, "GEN TOL: ISO 2768-mK", size=7.5, bold=True)
        self.text(tb_x + 198.0, tb_y + 43.0, f"MAT: {material_spec}", size=7.0)
        self.text(tb_x + 8.0, tb_y + 12.0, "FINISH: AAMA 2604 RAL 9003 (60-90 um)", size=7.0)
        self.text(tb_x + 198.0, tb_y + 12.0, "SCALE: AS NOTED  |  3RD ANGLE", size=7.0)

        # Notes + GD&T Box (bottom left)
        nb_x = m + 12.0
        nb_y = m + 6.0
        nb_w = tb_x - nb_x - 10.0
        nb_h = 118.0
        self.rect(nb_x, nb_y, nb_w, nb_h, stroke="#334155", lw=0.8, fill="#ffffff")
        self.text(nb_x + 8.0, nb_y + nb_h - 14.0, "MANUFACTURING, FASTENER, WELD & GD&T NOTES (ISO 2768-mK):", size=7.5, bold=True)
        y_cur = nb_y + nb_h - 26.0
        for line in notes:
            self.text(nb_x + 10.0, y_cur, f"• {line}", size=6.8, color="#1e293b")
            y_cur -= 11.5

        # GD&T callout table on right edge of notes box
        gdt_x = nb_x + nb_w - 220.0
        self.line(gdt_x, nb_y, gdt_x, nb_y + nb_h - 18.0, stroke="#64748b", lw=0.6)
        self.text(gdt_x + 6.0, nb_y + nb_h - 14.0, "GD&T FEATURE CONTROL:", size=7.2, bold=True)
        gy = nb_y + nb_h - 28.0
        for item in gdt_items:
            self.rect(gdt_x + 6.0, gy - 4.0, 206.0, 14.0, stroke="#475569", lw=0.5)
            self.text(gdt_x + 10.0, gy, item, size=6.7, color="#0f172a")
            gy -= 17.0

    def save(self) -> None:
        self.c.showPage()
        self.c.save()
        tree = ET.ElementTree(self.svg)
        ET.indent(tree, space="  ")
        tree.write(str(self.svg_path), encoding="utf-8", xml_declaration=True)


def build_all_engineering_drawings(
    ssot: SystemParams,
    drawings_dir: Path,
    shapes: dict[str, bd.Shape],
) -> list[dict[str, Any]]:
    """Generate 4 ISO 2768-mK multi-view engineering drawings (PDF + SVG)."""
    mfg = ssot.mechanical_manufacturing
    pod = ssot.skus.sku_m_sprinter.cooling_pod
    veh = ssot.skus.sku_m_sprinter.vehicle
    vault = mfg.battery_vault
    ducts = ssot.skus.sku_m_sprinter.ducts
    canopy = ssot.skus.sku_m_sprinter.solar_canopy
    ref = ssot.refrigerant

    common_notes = [
        f"SHEET METAL: {mfg.sheet_alloy} ALUMINUM ({mfg.sheet_range_min_mm:.1f}-{mfg.sheet_range_max_mm:.1f} MM), R=1t, K={mfg.k_factor:.2f}.",
        f"COATING: {mfg.coating_standard} SUPER-DURABLE POWDER COAT, {mfg.finish_ral} ({mfg.coating_dft_min_um:.0f}-{mfg.coating_dft_max_um:.0f} UM DFT), {mfg.salt_spray_hr} HR SALT SPRAY.",
        f"FASTENERS & TORQUE: {mfg.fastener_grade} | M8: 25 Nm | M6: 12 Nm | M5 PEM/RIVNUT: 8.5 Nm.",
        "JOINING: TIG ER5356 CONTINUOUS WATER-SEAL WELDS ON PAN CORNERS; PEM STUDS & M8 RIVNUTS.",
        f"NAMEPLATE (EMBOSSED): {ref.nameplate_text}.",
    ]

    results: list[dict[str, Any]] = []

    specs = [
        (
            "dwg_01_rooftop_pod_assembly",
            "TC48-DWG-001",
            "ROOFTOP DUAL-CIRCUIT 48V COOLING POD (SKU-M 7.0 KW)",
            f"{mfg.sheet_alloy} / {mfg.polymer_exterior}",
            shapes["rooftop_pod"],
            [
                ("TOP PLAN VIEW", (0, 0, 5000), (0, 1, 0), f"{pod.length_mm:.0f} mm", f"{pod.width_mm:.0f} mm"),
                ("SIDE ELEVATION (PROFILE <= 230 MM)", (0, -5000, 0), (0, 0, 1), f"{pod.length_mm:.0f} mm", f"{pod.height_mm:.0f} mm"),
                ("END ELEVATION (FILTER / ERV)", (5000, 0, 0), (0, 0, 1), f"{pod.width_mm:.0f} mm", f"{pod.height_mm:.0f} mm"),
                ("ISOMETRIC 3D VIEW", (3500, -3500, 2200), (0, 0, 1), None, None),
            ],
            common_notes + [
                f"CONDENSATE PAN: {mfg.drain_count}X DIA >= {mfg.drain_id_min_mm:.0f} MM P-TRAP DRAINS (>= {mfg.drain_capacity_min_l_hr:.0f} L/HR) + MIST SLINGER.",
                f"CONDENSER FIN PITCH >= {mfg.condenser_fin_pitch_min_mm:.1f} MM (<= {mfg.condenser_fpi_max} FPI); HARMATTAN MERV-{mfg.filter_merv} DRAWER.",
            ],
            [
                "[FLATNESS | 0.5 | A] BASE MOUNTING SURFACE",
                "[PERP | 0.5 | A] FAN & COMPRESSOR DECK",
                "[POS | DIA 0.4 | A|B|C] 6X M8 RIVNUT SLOTS",
                "[PROFILE | <= 230.0 MM] ROOF ENVELOPE CAP",
            ],
        ),
        (
            "dwg_02_solar_canopy_and_ducts",
            "TC48-DWG-002",
            "SOLAR PV DOUBLE-ROOF CANOPY & CANTRAIL DUCTS",
            f"{mfg.sheet_alloy} / {mfg.polymer_interior} / ARMAFLEX",
            shapes["cantrail_ducts"],
            [
                ("CANTRAIL DUCTS PLAN (2X RAILS, 14 NOZZLES)", (0, 0, 9000), (0, 1, 0), f"{ducts.length_mm:.0f} mm", "1779 mm"),
                ("DUCT SIDE ELEVATION", (0, -9000, 0), (0, 0, 1), f"{ducts.length_mm:.0f} mm", f"{ducts.height_mm:.0f} mm (+COLLAR)"),
                ("DUCT END CROSS-SECTION", (9000, 0, 0), (0, 0, 1), "1779 mm", None),
                ("ISOMETRIC VIEW", (6000, -6000, 3500), (0, 0, 1), None, None),
            ],
            common_notes + [
                f"PV CANOPY: {canopy.n_panels}X {canopy.panel_wp}W ETFE ({canopy.total_wp} WP) ON {canopy.standoff_gap_mm:.0f} MM AIR-GAP STANDOFF RAILS.",
                f"DUCT INSULATION: {ducts.insulation_mm:.0f} MM ARMAFLEX CLASS O (LAMBDA <= {mfg.armaflex_lambda_max_w_mk} W/MK, MU >= {mfg.armaflex_mu_min}).",
                f"NOZZLES: {ducts.n_nozzles}X AIMABLE {mfg.polymer_interior}/{mfg.polymer_exterior} JETS (HDT >= {mfg.polymer_min_hdt_c:.0f} C); 0.8-1.2 M/S.",
            ],
            [
                "[PARALLEL | 1.0 | A] L/R CANTRAIL RAILS",
                "[POS | DIA 0.8 | A|B] NOZZLE GIMBAL BORES",
                "[CLEARANCE | >= 800 MM] CENTER AISLE WIDTH",
                "[STANDOFF | >= 45.0 MM] PV THERMAL GAP",
            ],
        ),
        (
            "dwg_03_battery_vault_assembly",
            "TC48-DWG-003",
            "SHADED UNDER-SEAT 16S LIFEPO4 BATTERY VAULT (5.38 KWH)",
            f"{mfg.sheet_alloy} T={vault.wall_thickness_mm:.1f} MM",
            shapes["battery_vault"],
            [
                ("TOP PLAN VIEW (LOCKABLE LID)", (0, 0, 2500), (0, 1, 0), f"{vault.length_mm:.0f} mm", f"{vault.width_mm:.0f} mm"),
                ("FRONT ELEVATION (16S CELL BAY)", (0, -2500, 0), (0, 0, 1), f"{vault.length_mm:.0f} mm", f"{vault.height_mm:.0f} mm"),
                ("END ELEVATION (ANDERSON SB120)", (2500, 0, 0), (0, 0, 1), f"{vault.width_mm:.0f} mm", f"{vault.height_mm:.0f} mm"),
                ("ISOMETRIC VIEW", (1800, -1800, 1400), (0, 0, 1), None, None),
            ],
            common_notes + [
                f"CELLS: {vault.cell_rows}X{vault.cell_cols} (16S) EVE LF105 (51.2V NOM, 58.4V MAX < 60V SELV); {vault.bms_bay_clearance_mm:.0f} MM BMS BAY.",
                f"COMPRESSION FIXTURE: {vault.cell_clamp_preload_kn:.1f} KN PRELOAD (MAX < {vault.cell_clamp_max_kn:.0f} KN) VIA M8 TIE-RODS (18 Nm).",
                "PROTECTION: JK-PB2A16S20P 200A BMS + LITTELFUSE MEGA 70V SF51 (<= 150 MM) + KEYED ANDERSON SB120.",
            ],
            [
                "[FLATNESS | 0.3 | A] CELL COMPRESSION PLATES",
                "[PERP | 0.3 | A] END BULKHEAD WALLS",
                "[POS | DIA 0.4 | A|B] M8 FLOOR ANCHOR HOLES",
                "[SELV | < 60.0 V DC] UN ECE R100 CLASS A",
            ],
        ),
        (
            "dwg_04_sprinter_vehicle_integration",
            "TC48-DWG-004",
            "MERCEDES SPRINTER L3H2 FULL VEHICLE INTEGRATION",
            f"{mfg.sheet_alloy} / EPDM 60A",
            shapes["sprinter_vehicle_assembly"],
            [
                ("SIDE ELEVATION (TOTAL H = 2983 MM <= 2990 MM)", (0, -18000, 0), (0, 0, 1), f"{veh.exterior_length_mm:.0f} mm", "2983 mm"),
                ("ROOF PLAN VIEW (86 KG < 150 KG LIMIT)", (0, 0, 18000), (0, 1, 0), f"{veh.exterior_length_mm:.0f} mm", f"{veh.exterior_width_mm:.0f} mm"),
                ("REAR END ELEVATION (AISLE >= 1850 MM)", (18000, 0, 0), (0, 0, 1), f"{veh.exterior_width_mm:.0f} mm", "2983 mm"),
                ("ISOMETRIC VEHICLE VIEW", (12000, -12000, 7500), (0, 0, 1), None, None),
            ],
            common_notes + [
                f"VEHICLE CLEARANCE: TOTAL H = 2983 MM <= {veh.target_max_height_mm:.0f} MM (< {ssot.regulatory_ghana.practical_bridge_clearance_mm:.0f} MM BRIDGE / {veh.legal_max_height_mm:.0f} MM L.I. 2180).",
                f"STRUCTURAL: ZERO ROOF-BOW CUTS; 86.0 KG ROOF LOAD < {veh.roof_dynamic_limit_kg:.0f} KG LIMIT; AISLE HEADROOM = {veh.actual_aisle_headroom_mm:.0f} MM.",
                f"WARNING: {veh.roof_exception_note}",
            ],
            [
                "[HEIGHT | <= 2990 MM] OVERALL ENVELOPE",
                "[WIDTH | <= 2500 MM] DVLA L.I. 2180 LIMIT",
                "[HEADROOM | >= 1850 MM] CENTER AISLE",
                "[TORQUE | 25 Nm] M8 ROOF-BOW SPREADERS",
            ],
        ),
    ]

    for stem, dwg_no, title, mat_spec, shape, view_defs, notes, gdt in specs:
        pdf_path = drawings_dir / f"{stem}.pdf"
        svg_path = drawings_dir / f"{stem}.svg"
        sheet = _DualVectorSheet(pdf_path, svg_path)

        # 2x2 Grid of views above title block
        top_y = 152.0
        usable_h = PAGE_H - 36.0 - top_y
        usable_w = PAGE_W - 60.0
        cell_w = usable_w / 2.0 - 8.0
        cell_h = usable_h / 2.0 - 8.0

        positions = [
            (32.0, top_y + cell_h + 14.0),
            (32.0 + cell_w + 14.0, top_y + cell_h + 14.0),
            (32.0, top_y),
            (32.0 + cell_w + 14.0, top_y),
        ]

        for (vx, vy), (vtitle, vp, up_vec, dw, dh) in zip(positions, view_defs, strict=False):
            sheet.rect(vx, vy, cell_w, cell_h, stroke="#cbd5e1", lw=0.5)
            proj = project_shape_view(shape, vtitle, vp, up_vec)
            sheet.draw_view_box(proj, vx, vy, cell_w, cell_h, dim_w_label=dw, dim_h_label=dh)

        sheet.draw_iso_frame_and_title_block(dwg_no, title, mat_spec, notes, gdt)
        sheet.save()
        results.append(
            {
                "drawing_no": dwg_no,
                "pdf_file": pdf_path.name,
                "svg_file": svg_path.name,
                "title": title,
            }
        )

    return results
