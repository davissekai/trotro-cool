"""Shared B-Rep geometry helpers, mesh watertightness validator, and export utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import build123d as bd
import trimesh
from pygltflib import GLTF2

from cad.params import bbox_dict_from_shape


def tag_part(shape: bd.Shape, label: str, color: bd.Color) -> bd.Shape:
    """Attach semantic label and PBR color to a build123d Shape."""
    shape.label = label
    shape.color = color
    return shape


def compute_brep_volume_mm3(shape: bd.Shape) -> float:
    """Compute exact B-Rep solid volume in mm^3 across all contained solids."""
    solids = shape.solids() if hasattr(shape, "solids") else []
    if solids:
        return float(sum(s.volume for s in solids))
    return float(getattr(shape, "volume", 0.0))


def validate_stl_mesh(stl_path: Path) -> dict[str, Any]:
    """Load an exported STL with trimesh and verify watertightness, winding, and non-zero volume."""
    mesh = trimesh.load(str(stl_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{stl_path.name} did not load as a single Trimesh")
    if not mesh.is_watertight:
        raise ValueError(f"{stl_path.name} failed watertight check")
    if not mesh.is_winding_consistent:
        raise ValueError(f"{stl_path.name} failed consistent winding check")
    vol = float(mesh.volume)
    if vol <= 0.0 or not math.isfinite(vol):
        raise ValueError(f"{stl_path.name} has invalid volume: {vol}")
    zero_area_faces = int((mesh.area_faces <= 1e-9).sum())
    n_faces = int(len(mesh.faces))
    if zero_area_faces / max(1, n_faces) >= 0.002:
        raise ValueError(
            f"{stl_path.name} has excessive zero-area faces: {zero_area_faces}/{n_faces}"
        )
    return {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "faces": n_faces,
        "zero_area_faces": zero_area_faces,
        "mesh_volume_mm3": round(vol, 2),
        "surface_area_mm2": round(float(mesh.area), 2),
        "extents_mm": [round(float(x), 3) for x in mesh.extents],
    }


def validate_glb_file(glb_path: Path) -> dict[str, Any]:
    """Validate exported binary GLB integrity via pygltflib."""
    gltf = GLTF2().load(str(glb_path))
    if not gltf.meshes or not gltf.nodes:
        raise ValueError(f"{glb_path.name} missing meshes or nodes")
    return {
        "n_meshes": len(gltf.meshes),
        "n_nodes": len(gltf.nodes),
        "n_materials": len(gltf.materials or []),
        "size_bytes": glb_path.stat().st_size,
    }


def export_cad_artifact(
    shape: bd.Shape,
    stem: str,
    step_dir: Path,
    stl_dir: Path,
    glb_dir: Path,
    export_stl: bool = True,
    stl_tolerance: float = 0.25,
    stl_angular_tolerance: float = 0.2,
) -> dict[str, Any]:
    """Export STEP, watertight binary STL, and PBR-colored GLB for a CAD assembly."""
    step_path = step_dir / f"{stem}.step"
    glb_path = glb_dir / f"{stem}.glb"

    bd.export_step(shape, str(step_path))
    bd.export_gltf(shape, str(glb_path), binary=True, linear_deflection=0.5, angular_deflection=0.25)
    glb_info = validate_glb_file(glb_path)

    stl_info: dict[str, Any] = {}
    stl_path = stl_dir / f"{stem}.stl"
    if export_stl:
        bd.export_stl(
            shape,
            str(stl_path),
            tolerance=stl_tolerance,
            angular_tolerance=stl_angular_tolerance,
            ascii_format=False,
        )
        probe = trimesh.load(str(stl_path), force="mesh")
        if not (isinstance(probe, trimesh.Trimesh) and probe.is_watertight and probe.is_winding_consistent):
            import tempfile

            solids = shape.solids() if hasattr(shape, "solids") else [shape]
            meshes: list[trimesh.Trimesh] = []
            with tempfile.TemporaryDirectory() as tmpd:
                tmp_root = Path(tmpd)
                for idx, sol in enumerate(solids):
                    part_stl = tmp_root / f"part_{idx}.stl"
                    bd.export_stl(
                        sol,
                        str(part_stl),
                        tolerance=stl_tolerance,
                        angular_tolerance=stl_angular_tolerance,
                        ascii_format=False,
                    )
                    m = trimesh.load(str(part_stl), force="mesh")
                    if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0:
                        meshes.append(m)
            combined = trimesh.util.concatenate(meshes)
            combined.export(str(stl_path))
        stl_info = validate_stl_mesh(stl_path)

    brep_vol = compute_brep_volume_mm3(shape)
    return {
        "step_file": str(step_path.name),
        "stl_file": str(stl_path.name) if export_stl else None,
        "glb_file": str(glb_path.name),
        "brep_volume_mm3": round(brep_vol, 2),
        "brep_volume_cm3": round(brep_vol / 1000.0, 3),
        "bbox_mm": bbox_dict_from_shape(shape),
        "stl_validation": stl_info,
        "glb_validation": glb_info,
    }


def check_subsystem_collisions(
    named_groups: dict[str, bd.Shape],
    clearance_tol_mm: float = 0.0,
) -> list[dict[str, Any]]:
    """Check pairwise AABB and exact OCCT B-Rep solid intersections between subsystem groups."""
    names = list(named_groups.keys())
    collisions: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            sa, sb = named_groups[na], named_groups[nb]
            ba, bb = sa.bounding_box(), sb.bounding_box()
            overlap_x = (bb.max.X - clearance_tol_mm > ba.min.X) and (ba.max.X - clearance_tol_mm > bb.min.X)
            overlap_y = (bb.max.Y - clearance_tol_mm > ba.min.Y) and (ba.max.Y - clearance_tol_mm > bb.min.Y)
            overlap_z = (bb.max.Z - clearance_tol_mm > ba.min.Z) and (ba.max.Z - clearance_tol_mm > bb.min.Z)
            if not (overlap_x and overlap_y and overlap_z):
                continue
            # AABBs overlap: check exact solid-to-solid intersection volume
            inter_vol = 0.0
            for solid_a in sa.solids():
                sba = solid_a.bounding_box()
                for solid_b in sb.solids():
                    sbb = solid_b.bounding_box()
                    if (
                        sba.min.X < sbb.max.X - 0.05
                        and sbb.min.X < sba.max.X - 0.05
                        and sba.min.Y < sbb.max.Y - 0.05
                        and sbb.min.Y < sba.max.Y - 0.05
                        and sba.min.Z < sbb.max.Z - 0.05
                        and sbb.min.Z < sba.max.Z - 0.05
                    ):
                        common = solid_a.intersect(solid_b)
                        if common is not None:
                            for cs in common.solids():
                                inter_vol += float(cs.volume)
            if inter_vol > 1.0:
                collisions.append(
                    {
                        "pair": [na, nb],
                        "intersection_volume_mm3": round(inter_vol, 3),
                    }
                )
    return collisions


def bend_allowance_mm(
    angle_deg: float,
    thickness_mm: float,
    bend_radius_t_ratio: float = 1.0,
    k_factor: float = 0.40,
) -> float:
    """Compute exact sheet-metal bend allowance BA = theta * (R + K * t)."""
    r_inner = bend_radius_t_ratio * thickness_mm
    return math.radians(angle_deg) * (r_inner + k_factor * thickness_mm)
