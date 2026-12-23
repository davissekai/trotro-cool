"""Master CAD orchestrator (`python -m cad.build_all`) generating STEP/STL/GLB, DXF, PDF/SVG, and manifest."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import build123d as bd

from cad.assembly import build_vehicle_integration_assembly
from cad.drawings import build_all_engineering_drawings
from cad.dxf_patterns import build_all_dxf_patterns
from cad.geometry_utils import export_cad_artifact, validate_glb_file
from cad.params import WEB_MODELS_DIR, ensure_output_dirs, load_ssot_params
from cad.pod import build_cooling_pod
from cad.subsystems import (
    build_battery_vault,
    build_cantrail_ducts,
    build_jet_nozzle_standalone,
    build_solar_canopy,
)


def _export_web_sku_variants(ssot: Any, glb_dir: Path) -> None:
    """Copy hero SKU-M GLBs and export SKU-L / SKU-S GLBs strictly into web/public/models/."""
    WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for glb_file in glb_dir.glob("*.glb"):
        shutil.copy2(glb_file, WEB_MODELS_DIR / glb_file.name)

    for sku_key, prefix in (("sku_l_coaster", "sku_l"), ("sku_s_hiace", "sku_s")):
        pod_c, _ = build_cooling_pod(ssot, sku_key=sku_key, exploded=False)
        pod_exp, _ = build_cooling_pod(ssot, sku_key=sku_key, exploded=True)
        can_c, _ = build_solar_canopy(ssot, sku_key=sku_key)
        duct_c, _ = build_cantrail_ducts(ssot, sku_key=sku_key)
        for suffix, shp in (
            ("pod", pod_c),
            ("pod_exploded", pod_exp),
            ("canopy", can_c),
            ("ducts", duct_c),
        ):
            out_p = WEB_MODELS_DIR / f"{prefix}_{suffix}.glb"
            bd.export_gltf(shp, str(out_p), binary=True, linear_deflection=0.6, angular_deflection=0.3)
            validate_glb_file(out_p)


def build_all() -> dict[str, Any]:
    """Execute complete deterministic M3 CAD pipeline from spec/system_params.json."""
    ssot = load_ssot_params()
    dirs = ensure_output_dirs()

    step_dir = dirs["step"]
    stl_dir = dirs["stl"]
    glb_dir = dirs["glb"]
    dxf_dir = dirs["dxf"]
    drawings_dir = dirs["drawings"]

    # 1. F08: Rooftop Dual-Circuit Cooling Pod (Assembled + Exploded)
    pod_shape, pod_meta = build_cooling_pod(ssot, "sku_m_sprinter", exploded=False)
    pod_export = export_cad_artifact(pod_shape, "rooftop_pod", step_dir, stl_dir, glb_dir)
    pod_meta.update(pod_export)

    pod_exp_shape, _ = build_cooling_pod(ssot, "sku_m_sprinter", exploded=True)
    pod_exp_export = export_cad_artifact(
        pod_exp_shape, "rooftop_pod_exploded", step_dir, stl_dir, glb_dir, export_stl=False
    )

    # 2. F09: Subsystems (Solar Canopy, Cantrail Ducts, Jet Nozzle, Battery Vault)
    canopy_shape, canopy_meta = build_solar_canopy(ssot, "sku_m_sprinter")
    canopy_meta.update(export_cad_artifact(canopy_shape, "solar_canopy", step_dir, stl_dir, glb_dir))

    ducts_shape, ducts_meta = build_cantrail_ducts(ssot, "sku_m_sprinter")
    ducts_meta.update(export_cad_artifact(ducts_shape, "cantrail_ducts", step_dir, stl_dir, glb_dir))

    nozzle_shape, nozzle_meta = build_jet_nozzle_standalone()
    nozzle_meta.update(
        export_cad_artifact(nozzle_shape, "jet_nozzle", step_dir, stl_dir, glb_dir, stl_tolerance=0.1)
    )

    vault_shape, vault_meta = build_battery_vault(ssot, "sku_m_sprinter")
    vault_meta.update(export_cad_artifact(vault_shape, "battery_vault", step_dir, stl_dir, glb_dir))

    # 3. F10: Full Sprinter L3H2 Vehicle Integration Assembly & Clearance Proof
    assy_shape, clearance_proof = build_vehicle_integration_assembly(ssot)
    assy_export = export_cad_artifact(
        assy_shape,
        "sprinter_vehicle_assembly",
        step_dir,
        stl_dir,
        glb_dir,
        stl_tolerance=0.5,
        stl_angular_tolerance=0.3,
    )
    clearance_proof.update(assy_export)

    # 4. F11 (Part 1): 1:1 5052-H32 Sheet-Metal DXF Flat Patterns
    dxf_list = build_all_dxf_patterns(ssot, dxf_dir)

    # 5. F11 (Part 2): ISO 2768-mK Vector Engineering Drawings (PDF + SVG)
    dwg_list = build_all_engineering_drawings(
        ssot,
        drawings_dir,
        shapes={
            "rooftop_pod": pod_shape,
            "cantrail_ducts": ducts_shape,
            "battery_vault": vault_shape,
            "sprinter_vehicle_assembly": assy_shape,
        },
    )

    # 6. Copy/Build GLBs for Interactive Web Viewer
    _export_web_sku_variants(ssot, glb_dir)

    hero = ssot.get_hero_sku()
    sku_variants = {}
    for sku_key in ("sku_m_sprinter", "sku_l_coaster", "sku_s_hiace"):
        s = getattr(ssot.skus, sku_key)
        sku_variants[sku_key] = {
            "sku_code": s.sku_code,
            "display_name": s.display_name,
            "vehicle_model": s.vehicle.model_name,
            "n_pax": s.vehicle.n_pax,
            "total_roof_mass_kg": s.total_roof_mass_kg,
            "roof_dynamic_limit_kg": s.vehicle.roof_dynamic_limit_kg,
            "total_vehicle_height_mm": s.total_vehicle_height_mm,
            "aisle_headroom_mm": s.vehicle.actual_aisle_headroom_mm,
            "pod_dimensions_mm": [
                s.cooling_pod.length_mm,
                s.cooling_pod.width_mm,
                s.cooling_pod.height_mm,
            ],
            "capacity_nom_kw": s.cooling_pod.capacity_nom_kw,
            "capacity_boost_kw": s.cooling_pod.capacity_boost_kw,
            "solar_total_wp": s.solar_canopy.total_wp,
            "n_nozzles": s.ducts.n_nozzles,
        }

    manifest: dict[str, Any] = {
        "metadata": {
            "project_name": ssot.metadata.project_name,
            "ssot_version": ssot.metadata.version,
            "schema_version": ssot.metadata.schema_version,
            "hero_sku": ssot.metadata.hero_sku,
            "sheet_alloy": ssot.mechanical_manufacturing.sheet_alloy,
            "coating": f"{ssot.mechanical_manufacturing.coating_standard} {ssot.mechanical_manufacturing.finish_ral}",
            "generated_by": "cad.build_all",
        },
        "parts": {
            "rooftop_pod": pod_meta,
            "rooftop_pod_exploded": pod_exp_export,
            "solar_canopy": canopy_meta,
            "cantrail_ducts": ducts_meta,
            "jet_nozzle": nozzle_meta,
            "battery_vault": vault_meta,
        },
        "mass_rollup_kg": {
            "pod_mass_kg": hero.cooling_pod.mass_pod_kg,
            "canopy_mass_kg": hero.solar_canopy.mass_canopy_kg,
            "total_roof_mass_kg": hero.total_roof_mass_kg,
            "roof_dynamic_limit_kg": hero.vehicle.roof_dynamic_limit_kg,
            "ducts_mass_kg": hero.ducts.mass_ducts_kg,
            "vault_mass_kg": hero.electrical.mass_vault_kg,
            "total_system_mass_kg": hero.total_system_mass_kg,
        },
        "clearance_proof": clearance_proof,
        "assembly": clearance_proof,
        "sku_variants": sku_variants,
        "dxf_patterns": dxf_list,
        "engineering_drawings": dwg_list,
    }

    manifest_path = dirs["root"] / "cad_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PASS] CAD build complete -> {manifest_path}")
    print(
        f"  Height: {clearance_proof['total_vehicle_height_mm']} mm <= 2990 mm | "
        f"Roof Load: {hero.total_roof_mass_kg} kg < {hero.vehicle.roof_dynamic_limit_kg} kg | "
        f"Aisle: {clearance_proof['aisle_headroom_mm']} mm | Collisions: {clearance_proof['collision_count']}"
    )
    return manifest


if __name__ == "__main__":
    build_all()
