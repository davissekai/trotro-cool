"""SSOT parameter loader, material properties, and PBR palette for TrotroCool-48 CAD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from build123d import Color

from spec.schema import SystemParams, load_system_params

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "spec" / "system_params.json"
OUTPUTS_CAD_DIR = REPO_ROOT / "outputs" / "cad"
OUTPUTS_RENDERS_DIR = REPO_ROOT / "outputs" / "renders"
OUTPUTS_SIM_SUMMARY = REPO_ROOT / "outputs" / "sim" / "simulation_summary.json"
WEB_MODELS_DIR = REPO_ROOT / "web" / "public" / "models"

# Material densities (kg / mm^3)
DENSITY_AL_5052_KG_MM3 = 2.68e-6
DENSITY_COPPER_KG_MM3 = 8.96e-6
DENSITY_STEEL_KG_MM3 = 7.85e-6
DENSITY_ARMAFLEX_KG_MM3 = 0.055e-6
DENSITY_POLYMER_ASA_KG_MM3 = 1.07e-6
DENSITY_LFP_CELL_KG_MM3 = 2.08e-6

# PBR material palette (RGBA in [0, 1])
PALETTE: dict[str, Color] = {
    "housing_white": Color(0.94, 0.95, 0.96, 1.0),       # AAMA 2604 RAL 9003 Signal White
    "al_raw": Color(0.75, 0.78, 0.81, 1.0),              # 5052-H32 Brushed Aluminum
    "al_dark": Color(0.24, 0.27, 0.31, 1.0),             # Dark anodized / frame rails
    "condenser_blue": Color(0.18, 0.42, 0.62, 1.0),      # Hydrophilic e-coated fin stock
    "copper": Color(0.82, 0.46, 0.24, 1.0),              # Refrigerant / busbar copper
    "compressor_black": Color(0.12, 0.13, 0.15, 1.0),    # BTRAC 48V BLDC Scroll body
    "erv_polymer": Color(0.20, 0.52, 0.48, 1.0),         # Crossflow polymeric ERV core
    "filter_media": Color(0.86, 0.72, 0.36, 1.0),        # Harmattan MERV-11 + foam cassette
    "epdm_rubber": Color(0.10, 0.10, 0.11, 1.0),         # Shore 60A EPDM isolator / Armaflex
    "armaflex": Color(0.15, 0.16, 0.18, 1.0),            # 13 mm AF/Armaflex Class O
    "solar_etfe": Color(0.08, 0.14, 0.28, 1.0),          # ETFE monocrystalline PV cell surface
    "solar_frame": Color(0.72, 0.75, 0.78, 1.0),         # Canopy rail & standoff aluminum
    "nozzle_asa": Color(0.22, 0.25, 0.29, 1.0),          # PC-ABS / ASA jet nozzle
    "nozzle_accent": Color(0.06, 0.55, 0.65, 1.0),       # Air-jet vane accent ring
    "lfp_cell": Color(0.10, 0.36, 0.72, 1.0),            # EVE LF105 prismatic blue wrap
    "bms_pcb": Color(0.06, 0.42, 0.22, 1.0),             # BMS / controller PCB green
    "safety_orange": Color(0.92, 0.38, 0.08, 1.0),       # Warning nameplate / fuse accent
    "anderson_gray": Color(0.45, 0.47, 0.50, 1.0),       # Anderson SB120 keyed gray housing
    "sprinter_body": Color(0.82, 0.85, 0.88, 0.35),      # Translucent silver-white coach shell
    "sprinter_glass": Color(0.18, 0.30, 0.40, 0.55),     # Ceramic IR tinted glazing
    "sprinter_chassis": Color(0.16, 0.17, 0.19, 1.0),    # Chassis / wheels / roof bows
    "seat_vinyl": Color(0.28, 0.30, 0.34, 1.0),          # Passenger bench seats
}


def load_ssot_params(spec_path: Path = SPEC_PATH) -> SystemParams:
    """Load and validate the Master SSOT via Pydantic schema."""
    return load_system_params(spec_path)


def ensure_output_dirs() -> dict[str, Path]:
    """Create all required outputs/cad subdirectories and return their paths."""
    dirs = {
        "root": OUTPUTS_CAD_DIR,
        "step": OUTPUTS_CAD_DIR / "step",
        "stl": OUTPUTS_CAD_DIR / "stl",
        "glb": OUTPUTS_CAD_DIR / "glb",
        "dxf": OUTPUTS_CAD_DIR / "dxf",
        "drawings": OUTPUTS_CAD_DIR / "drawings",
        "renders": OUTPUTS_RENDERS_DIR,
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def bbox_dict_from_shape(shape: Any) -> dict[str, float]:
    """Extract sorted/axis-aligned bounding box summary in mm from a build123d Shape."""
    bb = shape.bounding_box()
    dx = float(bb.max.X - bb.min.X)
    dy = float(bb.max.Y - bb.min.Y)
    dz = float(bb.max.Z - bb.min.Z)
    return {
        "x_min_mm": round(float(bb.min.X), 3),
        "x_max_mm": round(float(bb.max.X), 3),
        "y_min_mm": round(float(bb.min.Y), 3),
        "y_max_mm": round(float(bb.max.Y), 3),
        "z_min_mm": round(float(bb.min.Z), 3),
        "z_max_mm": round(float(bb.max.Z), 3),
        "x_mm": round(dx, 3),
        "y_mm": round(dy, 3),
        "z_mm": round(dz, 3),
    }
