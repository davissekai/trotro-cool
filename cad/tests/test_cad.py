"""Unit tests verifying parametric CAD outputs, manifest invariants, and Three.js web build."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "outputs" / "cad" / "cad_manifest.json"


def test_cad_manifest_exists_and_passes_clearances() -> None:
    assert MANIFEST_PATH.is_file(), "Run `make cad` first"
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assy = data["clearance_proof"]
    assert assy["total_vehicle_height_mm"] <= assy["target_max_height_mm"]
    assert assy["total_vehicle_height_mm"] < assy["legal_max_height_mm"]
    assert assy["aisle_headroom_mm"] >= assy["min_aisle_headroom_mm"]
    assert assy["roof_bow_cuts"] == 0
    assert assy["collision_count"] == 0
    assert assy["stl_validation"]["watertight"] is True
    assert assy["stl_validation"]["winding_consistent"] is True


def test_all_primary_cad_artifacts_watertight_and_present() -> None:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    parts = data["parts"]
    for key in (
        "rooftop_pod",
        "solar_canopy",
        "cantrail_ducts",
        "jet_nozzle",
        "battery_vault",
    ):
        assert key in parts
        part = parts[key]
        assert (ROOT / "outputs" / "cad" / "step" / part["step_file"]).is_file()
        assert (ROOT / "outputs" / "cad" / "glb" / part["glb_file"]).is_file()
        assert (ROOT / "outputs" / "cad" / "stl" / part["stl_file"]).is_file()
        assert part["stl_validation"]["watertight"] is True
        assert part["stl_validation"]["winding_consistent"] is True


def test_dxf_drawings_and_web_bundle_present() -> None:
    dxf_files = list((ROOT / "outputs" / "cad" / "dxf").glob("*.dxf"))
    assert len(dxf_files) >= 5
    pdf_files = list((ROOT / "outputs" / "cad" / "drawings").glob("*.pdf"))
    assert len(pdf_files) >= 4
    assert (ROOT / "web" / "dist" / "index.html").is_file()
    assert (ROOT / "web" / "public" / "models" / "sprinter_vehicle_assembly.glb").is_file()
