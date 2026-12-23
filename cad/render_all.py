"""F12 (Part 1): Blender 4.0.2 Cycles headless render orchestrator (`python -m cad.render_all`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from cad.params import OUTPUTS_CAD_DIR, OUTPUTS_RENDERS_DIR

SCENES = (
    ("hero_pod", 24),
    ("exploded_pod", 24),
    ("vehicle_integration", 24),
    ("battery_vault", 24),
    ("thermal_airflow_overlay", 24),
)


def render_all() -> list[Path]:
    """Invoke Blender 4.0.2 Cycles CPU rendering for all 5 required PNG scenes."""
    glb_dir = OUTPUTS_CAD_DIR / "glb"
    if not (glb_dir / "rooftop_pod.glb").is_file():
        raise FileNotFoundError(
            f"Missing GLB models in {glb_dir} — run `make cad` before `make renders`"
        )

    OUTPUTS_RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve().parent / "blender_scene.py"

    generated: list[Path] = []
    for scene_name, samples in SCENES:
        out_png = OUTPUTS_RENDERS_DIR / f"{scene_name}.png"
        cmd = [
            "blender",
            "--background",
            "--python",
            str(script_path),
            "--",
            "--scene",
            scene_name,
            "--glb-dir",
            str(glb_dir),
            "--out",
            str(out_png),
            "--samples",
            str(samples),
        ]
        print(f"[Blender Cycles] Rendering {scene_name}.png ({samples} samples)...")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_png.is_file():
            raise RuntimeError(
                f"Blender render failed for {scene_name} (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-1000:]}\nSTDERR: {proc.stderr[-1000:]}"
            )
        print(f"  -> {out_png} ({out_png.stat().st_size // 1024} KB)")
        generated.append(out_png)
    return generated


if __name__ == "__main__":
    render_all()
