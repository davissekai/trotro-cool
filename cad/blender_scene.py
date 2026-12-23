"""Blender 4.0.2 headless Cycles rendering script invoked by cad/render_all.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_VENV_SITE = Path(__file__).resolve().parents[1] / ".venv" / "lib" / "python3.12" / "site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.append(str(_VENV_SITE))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _setup_cycles(samples: int = 48, width: int = 1600, height: int = 900) -> bpy.types.Scene:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    try:
        enum_items = [i.identifier for i in scene.cycles.bl_rna.properties["denoiser"].enum_items]
        if "OPENIMAGEDENOISE" in enum_items:
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    return scene


def _set_world_background(scene: bpy.types.Scene, top_rgb: tuple[float, float, float], strength: float = 0.9) -> None:
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*top_rgb, 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _add_area_light(
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    size: float,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name, ldata)
    bpy.context.collection.objects.link(lobj)
    lobj.location = location
    direction = Vector(target) - Vector(location)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lobj


def _add_camera(
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    lens_mm: float = 42.0,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name=name)
    cdata.lens = lens_mm
    cdata.clip_start = 0.01
    cdata.clip_end = 200.0
    cobj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(cobj)
    cobj.location = location
    direction = Vector(target) - Vector(location)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cobj
    return cobj


def _add_ground_plane(
    z: float,
    size: float,
    base_color: tuple[float, float, float],
    roughness: float = 0.45,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z))
    plane = bpy.context.active_object
    mat = bpy.data.materials.new("GroundMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    plane.data.materials.append(mat)
    return plane


def _import_glb_meters(glb_path: Path) -> list[bpy.types.Object]:
    """Import GLB (build123d export_gltf already writes meters in glTF Y-up -> Blender Z-up)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    return imported


def _scene_mesh_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """Compute world-space AABB across imported mesh objects."""
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in objs:
        if obj.type != "MESH":
            continue
        mw = obj.matrix_world
        for corner in obj.bound_box:
            wc = mw @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
    return mins, maxs


def _tweak_material(
    obj: bpy.types.Object,
    alpha: float | None = None,
    metallic: float | None = None,
    roughness: float | None = None,
    emission_rgb: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    override_rgb: tuple[float, float, float] | None = None,
) -> None:
    if obj.type != "MESH":
        return
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if not bsdf:
            continue
        if override_rgb is not None:
            bsdf.inputs["Base Color"].default_value = (*override_rgb, 1.0)
        if alpha is not None:
            bsdf.inputs["Alpha"].default_value = alpha
            mat.blend_method = "BLEND" if alpha < 0.99 else "OPAQUE"
        if metallic is not None:
            bsdf.inputs["Metallic"].default_value = metallic
        if roughness is not None:
            bsdf.inputs["Roughness"].default_value = roughness
        if emission_rgb is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission_rgb, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength


def _polish_imported_materials(objs: list[bpy.types.Object]) -> None:
    """Assign realistic PBR metallic/roughness finishes based on CAD part labels."""
    for obj in objs:
        name = obj.name.lower()
        if "copper" in name or "busbar" in name:
            _tweak_material(obj, metallic=0.92, roughness=0.22)
        elif "5052" in name or "rail" in name or "pan" in name or "crossbar" in name or "plate" in name:
            if "ral9003" in name or "lid" in name:
                _tweak_material(obj, metallic=0.15, roughness=0.28)
            else:
                _tweak_material(obj, metallic=0.82, roughness=0.32)
        elif "etfe" in name:
            _tweak_material(obj, metallic=0.35, roughness=0.16)
        elif "glass" in name or "glazing" in name:
            _tweak_material(obj, alpha=0.35, metallic=0.1, roughness=0.08)
        elif "bodyshell" in name or "cabhood" in name:
            _tweak_material(obj, alpha=0.38, metallic=0.25, roughness=0.26)
        elif "epdm" in name or "armaflex" in name or "wheel" in name:
            _tweak_material(obj, metallic=0.0, roughness=0.78)
        elif "lfp" in name or "lf105" in name:
            _tweak_material(obj, metallic=0.1, roughness=0.32)


def _add_emissive_streamline(
    name: str,
    points: list[tuple[float, float, float]],
    radius: float,
    color_rgb: tuple[float, float, float],
    emission_strength: float = 4.0,
) -> bpy.types.Object:
    curve_data = bpy.data.curves.new(name=name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 16
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 4

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for i, (x, y, z) in enumerate(points):
        spline.points[i].co = (x, y, z, 1.0)
    spline.use_endpoint_u = True

    cobj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(cobj)

    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color_rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.25
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*color_rgb, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    cobj.data.materials.append(mat)
    return cobj


def render_hero_pod(glb_dir: Path, out_path: Path, samples: int) -> None:
    _clear_scene()
    scene = _setup_cycles(samples=samples)
    _set_world_background(scene, (0.08, 0.10, 0.14), strength=0.75)

    objs = _import_glb_meters(glb_dir / "rooftop_pod.glb")
    _polish_imported_materials(objs)
    # Make top shroud semi-translucent cutaway so dual scrolls, condensers, ERV & filter shine through
    for obj in objs:
        if "topshroud" in obj.name.lower():
            _tweak_material(obj, alpha=0.22, metallic=0.1, roughness=0.22)

    mins, maxs = _scene_mesh_bounds(objs)
    center = 0.5 * (mins + maxs)
    _add_ground_plane(mins.z - 0.005, 16.0, (0.12, 0.14, 0.18), roughness=0.35)

    _add_area_light("KeyLight", (center.x + 1.8, center.y - 2.1, center.z + 2.2), tuple(center), 260.0, 2.0, (1.0, 0.98, 0.95))
    _add_area_light("FillLight", (center.x - 2.0, center.y + 1.8, center.z + 1.4), tuple(center), 130.0, 2.4, (0.82, 0.90, 1.0))
    _add_area_light("RimLight", (center.x - 1.5, center.y - 1.5, center.z + 2.4), tuple(center), 180.0, 1.6, (0.95, 0.98, 1.0))

    _add_camera("HeroCam", (center.x + 1.45, center.y - 1.38, center.z + 0.88), (center.x, center.y, center.z), lens_mm=42.0)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def render_exploded_pod(glb_dir: Path, out_path: Path, samples: int) -> None:
    _clear_scene()
    scene = _setup_cycles(samples=samples)
    _set_world_background(scene, (0.90, 0.92, 0.95), strength=0.85)

    objs = _import_glb_meters(glb_dir / "rooftop_pod_exploded.glb")
    _polish_imported_materials(objs)
    mins, maxs = _scene_mesh_bounds(objs)
    center = 0.5 * (mins + maxs)
    _add_ground_plane(mins.z - 0.02, 20.0, (0.82, 0.85, 0.89), roughness=0.50)

    _add_area_light("KeyLight", (center.x + 2.2, center.y - 2.2, center.z + 2.6), tuple(center), 320.0, 2.4)
    _add_area_light("FillLight", (center.x - 2.4, center.y + 2.0, center.z + 1.6), tuple(center), 160.0, 2.8, (0.88, 0.94, 1.0))

    _add_camera("ExplodedCam", (center.x + 1.65, center.y - 1.75, center.z + 0.95), (center.x, center.y, center.z + 0.04), lens_mm=40.0)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def render_vehicle_integration(glb_dir: Path, out_path: Path, samples: int) -> None:
    _clear_scene()
    scene = _setup_cycles(samples=samples)
    _set_world_background(scene, (0.55, 0.68, 0.82), strength=0.85)

    objs = _import_glb_meters(glb_dir / "sprinter_vehicle_assembly.glb")
    _polish_imported_materials(objs)
    mins, maxs = _scene_mesh_bounds(objs)
    center = 0.5 * (mins + maxs)
    _add_ground_plane(mins.z - 0.002, 40.0, (0.16, 0.17, 0.19), roughness=0.65)

    _add_area_light("SunKey", (center.x + 4.5, center.y - 6.0, center.z + 7.0), tuple(center), 3200.0, 4.5, (1.0, 0.96, 0.90))
    _add_area_light("SkyFill", (center.x - 5.0, center.y + 5.0, center.z + 4.5), tuple(center), 1400.0, 6.0, (0.78, 0.88, 1.0))

    _add_camera("VehicleCam", (center.x - 4.8, center.y - 5.6, center.z + 2.25), (center.x + 0.2, center.y, center.z + 0.15), lens_mm=34.0)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def render_battery_vault(glb_dir: Path, out_path: Path, samples: int) -> None:
    _clear_scene()
    scene = _setup_cycles(samples=samples)
    _set_world_background(scene, (0.10, 0.12, 0.16), strength=0.80)

    objs = _import_glb_meters(glb_dir / "battery_vault.glb")
    _polish_imported_materials(objs)
    # Lift lid + make semi-translucent so 16S EVE LF105 cells, busbars, BMS & MEGA fuse show clearly
    for obj in objs:
        nl = obj.name.lower()
        if "lid" in nl or "camlock" in nl:
            obj.location.z += 0.13
            _tweak_material(obj, alpha=0.25, metallic=0.2, roughness=0.25)

    bpy.context.view_layer.update()
    mins, maxs = _scene_mesh_bounds(objs)
    center = 0.5 * (mins + maxs)
    _add_ground_plane(mins.z - 0.004, 10.0, (0.15, 0.17, 0.21), roughness=0.40)

    _add_area_light("KeyLight", (center.x + 0.9, center.y - 1.1, center.z + 1.2), tuple(center), 120.0, 1.2)
    _add_area_light("FillLight", (center.x - 1.0, center.y + 0.9, center.z + 0.8), tuple(center), 65.0, 1.4, (0.82, 0.90, 1.0))

    _add_camera("VaultCam", (center.x + 0.65, center.y - 0.68, center.z + 0.42), (center.x, center.y, center.z - 0.02), lens_mm=44.0)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def render_thermal_airflow_overlay(glb_dir: Path, out_path: Path, samples: int) -> None:
    _clear_scene()
    scene = _setup_cycles(samples=samples)
    _set_world_background(scene, (0.04, 0.06, 0.10), strength=0.65)

    objs = _import_glb_meters(glb_dir / "sprinter_vehicle_assembly.glb")
    _polish_imported_materials(objs)
    for obj in objs:
        nl = obj.name.lower()
        if "bodyshell" in nl or "cabhood" in nl or "glazing" in nl:
            _tweak_material(obj, alpha=0.18, metallic=0.1, roughness=0.3)
        elif "etfe" in nl:
            # Solar canopy intercepting 900 W/m2 -> warm amber-orange thermal signature
            _tweak_material(obj, override_rgb=(0.85, 0.34, 0.08), emission_rgb=(0.95, 0.35, 0.05), emission_strength=0.65)
        elif "batteryvault" in nl or "lf105" in nl:
            # Shaded cool vault (<40 C)
            _tweak_material(obj, override_rgb=(0.08, 0.48, 0.88), emission_rgb=(0.08, 0.48, 0.88), emission_strength=0.8)

    mins, maxs = _scene_mesh_bounds(objs)
    center = 0.5 * (mins + maxs)
    _add_ground_plane(mins.z - 0.002, 40.0, (0.06, 0.07, 0.09), roughness=0.55)

    # 3D Chromatic Thermal & Airflow Streamlines (meters)
    # 1. Hot 34-42 C condenser exhaust / roof purge plumes (Red-Orange)
    for y_off in (-0.28, 0.28):
        _add_emissive_streamline(
            f"HotPurgePlume_{y_off}",
            [(4.15, y_off, 2.98), (4.10, y_off * 1.1, 3.18), (4.35, y_off * 1.25, 3.45), (4.85, y_off * 1.35, 3.68)],
            radius=0.032,
            color_rgb=(0.96, 0.24, 0.06),
            emission_strength=5.5,
        )
    # 2. Solar heat rejection plumes off canopy standoff air gap (Amber-Orange)
    for x_s in (2.2, 3.0, 5.7, 6.3):
        _add_emissive_streamline(
            f"SolarCanopyConvection_{x_s}",
            [(x_s, -0.65, 2.74), (x_s, -0.82, 2.86), (x_s, -0.95, 3.05)],
            radius=0.020,
            color_rgb=(0.98, 0.56, 0.08),
            emission_strength=3.8,
        )

    # 3. Chilled 13.5 C supply streams along L/R cantrail ducts + 14 personal jet plumes (Cyan-Blue -> Teal)
    for y_sign in (-1.0, 1.0):
        y_duct = y_sign * 0.82
        _add_emissive_streamline(
            f"CantrailSupplyStream_{y_sign}",
            [(4.60, y_duct, 2.68), (4.55, y_duct, 2.50), (3.60, y_duct, 2.47), (2.20, y_duct, 2.47)],
            radius=0.028,
            color_rgb=(0.04, 0.72, 0.96),
            emission_strength=5.0,
        )
        for j_idx in range(7):
            jx = 2.25 + j_idx * 0.58
            _add_emissive_streamline(
                f"NozzleJet_{y_sign}_{j_idx}",
                [(jx, y_duct - y_sign * 0.05, 2.40), (jx, y_duct - y_sign * 0.20, 2.05), (jx, y_duct - y_sign * 0.28, 1.58)],
                radius=0.016,
                color_rgb=(0.08, 0.85, 0.75) if j_idx % 2 == 0 else (0.04, 0.65, 0.98),
                emission_strength=4.2,
            )

    # 4. Warm cabin return air rising back to pod ERV/evaporator intake (Yellow-Green -> Amber)
    for rx in (2.8, 3.8, 4.9):
        _add_emissive_streamline(
            f"CabinReturn_{rx}",
            [(rx, 0.0, 1.35), (rx + 0.15, 0.0, 1.95), (rx + 0.35, 0.0, 2.48), (4.65, 0.0, 2.75)],
            radius=0.022,
            color_rgb=(0.45, 0.88, 0.22),
            emission_strength=3.5,
        )

    _add_area_light("MainLight", (center.x + 4.0, center.y - 6.0, center.z + 6.0), tuple(center), 1800.0, 4.5, (0.90, 0.95, 1.0))
    _add_area_light("BackLight", (center.x - 4.0, center.y + 5.0, center.z + 4.0), tuple(center), 900.0, 5.0, (0.65, 0.82, 1.0))

    _add_camera("ThermalCam", (center.x - 4.4, center.y - 5.2, center.z + 2.30), (center.x + 0.15, center.y, center.z + 0.25), lens_mm=34.0)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=["hero_pod", "exploded_pod", "vehicle_integration", "battery_vault", "thermal_airflow_overlay"])
    parser.add_argument("--glb-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    args = parser.parse_args(argv)

    dispatch = {
        "hero_pod": render_hero_pod,
        "exploded_pod": render_exploded_pod,
        "vehicle_integration": render_vehicle_integration,
        "battery_vault": render_battery_vault,
        "thermal_airflow_overlay": render_thermal_airflow_overlay,
    }
    dispatch[args.scene](args.glb_dir, args.out, args.samples)


if __name__ == "__main__":
    main()
