"""
fern_library.py — Reusable, High-Speed Fern-Style 3D Documentary Library for Blender
=====================================================================================

Compatible with Blender 3.6 LTS, 4.2–4.5 LTS, and 5.0–5.3+.

Library Architecture (DRY & Decoupled):
  1. BlenderCompat & SceneConfig   — Version-safe engine (Auto/EEVEE/Cycles), MetalRT-safe GPU,
                                     CPU-safe compositor glow, persistent BVH & AgX setup
  2. MaterialLibrary               — Cached fast PBR shaders (matte clay, wool, wet tarmac, clearcoat, glass, LEDs)
  3. MeshBuilder                   — Outward-normal-verified lofting, parallel-transport tube sweeps & bevel helpers
  4. MannequinRig & OutfitSpec     — HD 1.80m sculpted anatomical mannequin, 5-finger hands, continuous skinned
                                     clothing, modular outfits & zero-foot-slip procedural walk/gesture animation
  5. JetBuilder & CarBuilder       — Lofted private jet w/ flush cockpit, curved glowing cabin doorway & airstairs
                                     + sculpted luxury fastback sedan
  6. EnvironmentBuilder            — Procedural wet/satin tarmac, taxiway markings, hangar backdrop & apron bollards
  7. LightingStudio                — Moody Fern 3-point + cool steel-cyan rim + warm practical accent lighting
  8. CameraRig                     — Catmull-Rom position/target/focal splines + dynamic shallow-DOF focus tracking
  9. StoryboardRenderer            — Renders evenly spaced storyboard PNGs + zero-copy anti-aliased contact-sheet PNG
 10. build_fern_tarmac_demo()      — 16-second (384 frames @ 24fps) hero-framed tarmac narrative scene
 11. build_fern_character_showcase() — Studio portrait/full-body lineup showcase of all mannequin outfits

Usage:
  Fast Storyboard PNGs + Contact Sheet (Auto chooses fast EEVEE on desktop, <10s total):
    blender --background --python fern_library.py -- --mode storyboard --out ./fern_out

  Path-Traced Cycles Storyboard (fast Metal/CPU-OIDN optimized):
    blender --background --python fern_library.py -- --mode storyboard --engine cycles --quality balanced --out ./fern_out

  Character Lineup Showcase PNGs:
    blender --background --python fern_library.py -- --mode showcase --out ./fern_out

  Save .blend for manual inspection in Blender GUI:
    blender --background --python fern_library.py -- --mode blend --out ./fern_out
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


# ==============================================================================
# 1. BLENDER COMPATIBILITY & SCENE CONFIGURATION
# ==============================================================================


@dataclass
class SceneConfig:
    fps: int = 24
    duration_sec: float = 16.0
    res_x: int = 1920
    res_y: int = 1080
    engine: str = "AUTO"  # "AUTO" | "EEVEE" | "CYCLES"
    quality: str = "balanced"  # "fast" | "balanced" | "high"
    samples: int = 24
    device: str = "AUTO"  # "AUTO" | "GPU" | "CPU"
    use_denoising: bool = True
    gpu_denoise: bool = False  # CPU OIDN avoids macOS MPS hang & compiles zero extra GPU shaders
    use_metalrt: bool = False  # Disabled by default to prevent macOS MetalRT command-buffer hangs
    use_motion_blur: bool = False
    use_compositor_glow: bool = True
    use_dof: bool = True
    use_persistent_data: bool = True
    use_volumetrics: bool = False
    volumetric_density: float = 0.004
    skin_subsurface: bool = False  # Off by default: avoids heavy Random Walk SSS Cycles kernel
    enable_micro_bump: bool = True
    subsurf_render_boost: int = 0
    adaptive_threshold: float = 0.035
    exposure: float = 0.0

    @property
    def frame_end(self) -> int:
        return max(2, int(round(self.fps * self.duration_sec)))


class BlenderCompat:
    """Centralizes Blender 3.6 / 4.x / 5.x API differences & anti-freeze performance guards."""

    @staticmethod
    def reset_empty_scene() -> bpy.types.Scene:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        return bpy.context.scene

    @staticmethod
    def get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
        if name in bpy.data.collections:
            return bpy.data.collections[name]
        col = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(col)
        return col

    @staticmethod
    def enable_nodes(datablock) -> bpy.types.NodeTree:
        """Version-safe node tree initialization (avoids Blender 5.x/6.0 use_nodes deprecation)."""
        if bpy.app.version < (5, 0, 0) and hasattr(datablock, "use_nodes"):
            datablock.use_nodes = True
        return datablock.node_tree

    @staticmethod
    def set_bsdf_input(bsdf: bpy.types.Node, names: Sequence[str], value) -> None:
        for name in names:
            if name in bsdf.inputs:
                bsdf.inputs[name].default_value = value
                return

    @staticmethod
    def has_display_context() -> bool:
        """True when EEVEE can open an offscreen GPU context in --background."""
        if sys.platform in ("darwin", "win32"):
            return True
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    @staticmethod
    def _resolve_engine(scene: bpy.types.Scene, want_engine: str, prefer_fast: bool = True) -> str:
        available = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
        want = want_engine.upper()
        if want == "AUTO":
            want = "EEVEE" if (prefer_fast and BlenderCompat.has_display_context()) else "CYCLES"

        if want in ("EEVEE", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
                if candidate in available:
                    return candidate
        if want in available:
            return want
        return "CYCLES" if "CYCLES" in available else available[0]

    @staticmethod
    def configure_render(scene: bpy.types.Scene, cfg: SceneConfig, prefer_fast_auto: bool = True) -> str:
        scene.render.fps = cfg.fps
        scene.frame_start = 1
        scene.frame_end = cfg.frame_end
        scene.render.resolution_x = cfg.res_x
        scene.render.resolution_y = cfg.res_y
        scene.render.resolution_percentage = 100
        scene.render.use_lock_interface = True

        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
        if hasattr(scene.render.image_settings, "color_mode"):
            scene.render.image_settings.color_mode = "RGBA"

        if hasattr(scene.render, "compositor_device"):
            # Critical in Blender 5.x --background: CPU compositor prevents headless GPU context hangs
            scene.render.compositor_device = "CPU"
        scene.render.use_compositing = cfg.use_compositor_glow

        chosen = BlenderCompat._resolve_engine(scene, cfg.engine, prefer_fast=prefer_fast_auto)
        scene.render.engine = chosen

        if chosen == "CYCLES":
            c = scene.cycles
            c.samples = cfg.samples
            c.use_adaptive_sampling = True
            c.adaptive_threshold = cfg.adaptive_threshold
            if hasattr(c, "adaptive_min_samples"):
                c.adaptive_min_samples = min(8, max(1, cfg.samples // 3))

            c.use_denoising = cfg.use_denoising
            if cfg.use_denoising:
                if hasattr(c, "denoiser"):
                    try:
                        c.denoiser = "OPENIMAGEDENOISE"
                    except TypeError:
                        pass
                if hasattr(c, "denoising_input_passes"):
                    try:
                        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                    except TypeError:
                        pass
                if hasattr(c, "denoising_prefilter"):
                    try:
                        c.denoising_prefilter = "FAST"
                    except TypeError:
                        pass
                if hasattr(c, "denoising_use_gpu"):
                    c.denoising_use_gpu = cfg.gpu_denoise

            # Fast, noise-free path-tracing bounds
            c.max_bounces = 4
            c.diffuse_bounces = 2
            c.glossy_bounces = 2
            c.transmission_bounces = 2
            c.transparent_max_bounces = 4
            c.volume_bounces = 1 if cfg.use_volumetrics else 0
            if hasattr(c, "caustics_reflective"):
                c.caustics_reflective = False
            if hasattr(c, "caustics_refractive"):
                c.caustics_refractive = False
            if hasattr(c, "sample_clamp_direct"):
                c.sample_clamp_direct = 10.0
            if hasattr(c, "sample_clamp_indirect"):
                c.sample_clamp_indirect = 4.0
            if hasattr(c, "blur_glossy"):
                c.blur_glossy = 1.0
            if hasattr(c, "use_light_tree"):
                c.use_light_tree = False
            if hasattr(c, "use_auto_tile"):
                c.use_auto_tile = True
            if hasattr(c, "tile_size"):
                c.tile_size = 2048
            if hasattr(c, "use_persistent_data"):
                c.use_persistent_data = cfg.use_persistent_data

            # Safe GPU/CPU device selection with explicit reporting
            want_dev = cfg.device.upper()
            active_dev_desc = "CPU"
            c.device = "CPU"
            if want_dev in ("AUTO", "GPU"):
                try:
                    prefs = bpy.context.preferences.addons["cycles"].preferences
                    backends = ("METAL",) if sys.platform == "darwin" else ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")
                    for backend in backends:
                        try:
                            prefs.compute_device_type = backend
                            if backend == "METAL" and hasattr(prefs, "metalrt"):
                                try:
                                    prefs.metalrt = "ON" if cfg.use_metalrt else "OFF"
                                except TypeError:
                                    pass
                            prefs.get_devices()
                            gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
                            if gpu_devs:
                                for d in prefs.devices:
                                    d.use = d.type != "CPU"
                                c.device = "GPU"
                                active_dev_desc = f"GPU ({backend}: {gpu_devs[0].name})"
                                break
                        except Exception:
                            continue
                except Exception:
                    c.device = "CPU"
                    active_dev_desc = "CPU"
            if c.device == "CPU":
                active_dev_desc = f"CPU ({os.cpu_count() or 4} threads)"
            print(f"[FernStudio] Cycles compute device: {active_dev_desc} | persistent_data={getattr(c, 'use_persistent_data', False)}", flush=True)
        else:
            ee = getattr(scene, "eevee", None)
            if ee is not None:
                if hasattr(ee, "taa_render_samples"):
                    ee.taa_render_samples = cfg.samples
                elif hasattr(ee, "taa_samples"):
                    ee.taa_samples = cfg.samples
                if hasattr(ee, "use_raytracing"):
                    ee.use_raytracing = True
                if hasattr(ee, "use_shadows"):
                    ee.use_shadows = True
                if hasattr(ee, "shadow_ray_count"):
                    ee.shadow_ray_count = 2
                if hasattr(ee, "shadow_step_count"):
                    ee.shadow_step_count = 6
                if hasattr(ee, "use_volumetric_shadows"):
                    ee.use_volumetric_shadows = False

        scene.render.use_motion_blur = cfg.use_motion_blur
        if cfg.use_motion_blur:
            scene.render.motion_blur_shutter = 0.45

        for vt in ("AgX", "Filmic", "Standard"):
            try:
                scene.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        for look in ("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast", "None"):
            try:
                scene.view_settings.look = look
                break
            except TypeError:
                continue
        scene.view_settings.exposure = cfg.exposure
        return chosen

    @staticmethod
    def setup_compositor_glow(scene: bpy.types.Scene, threshold: float = 1.15, mix_strength: float = 0.25) -> None:
        """Sets up fast CPU-safe Fog Glow bloom across Blender 3.6, 4.x, and 5.0–5.3+."""
        try:
            if hasattr(scene.render, "compositor_device"):
                scene.render.compositor_device = "CPU"
            scene.render.use_compositing = True

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                use_group_api = hasattr(scene, "compositor_effects") or hasattr(scene, "compositing_node_group")

            if use_group_api:
                ng = bpy.data.node_groups.new("FernCompositor", "CompositorNodeTree")
                ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
                nodes, links = ng.nodes, ng.links

                rl = nodes.new("CompositorNodeRLayers")
                rl.location = (-300, 0)
                glare = nodes.new("CompositorNodeGlare")
                glare.location = (50, 0)

                if "Type" in glare.inputs:
                    for val in ("Fog Glow", "Bloom", "FOG_GLOW"):
                        try:
                            glare.inputs["Type"].default_value = val
                            break
                        except TypeError:
                            continue
                elif hasattr(glare, "glare_type"):
                    glare.glare_type = "FOG_GLOW"

                if "Quality" in glare.inputs:
                    for qval in ("Medium", "High", "MEDIUM", "HIGH"):
                        try:
                            glare.inputs["Quality"].default_value = qval
                            break
                        except TypeError:
                            continue
                elif hasattr(glare, "quality"):
                    glare.quality = "MEDIUM"

                if "Threshold" in glare.inputs:
                    glare.inputs["Threshold"].default_value = threshold
                elif hasattr(glare, "threshold"):
                    glare.threshold = threshold

                if "Size" in glare.inputs:
                    sz_sock = glare.inputs["Size"]
                    try:
                        if getattr(sz_sock, "type", "") == "INT":
                            sz_sock.default_value = 7
                        else:
                            sz_sock.default_value = 0.65
                    except Exception:
                        pass
                elif hasattr(glare, "size"):
                    glare.size = 7

                # Blender 4.4–5.3 uses "Strength" (0..1); older builds used "Mix"
                if "Strength" in glare.inputs:
                    glare.inputs["Strength"].default_value = mix_strength
                elif "Mix" in glare.inputs:
                    glare.inputs["Mix"].default_value = mix_strength
                elif hasattr(glare, "mix"):
                    glare.mix = -0.55

                out = nodes.new("NodeGroupOutput")
                out.location = (350, 0)
                links.new(rl.outputs["Image"], glare.inputs["Image"])
                links.new(glare.outputs["Image"], out.inputs[0])

                assigned = False
                if hasattr(scene, "compositor_effects"):
                    try:
                        if len(scene.compositor_effects) == 0 and hasattr(scene.compositor_effects, "new"):
                            try:
                                eff = scene.compositor_effects.new("FernGlow")
                            except TypeError:
                                eff = scene.compositor_effects.new()
                        elif len(scene.compositor_effects) > 0:
                            eff = scene.compositor_effects[0]
                        else:
                            eff = None
                        if eff is not None and hasattr(eff, "node_group"):
                            eff.node_group = ng
                            if hasattr(eff, "enable_for_render"):
                                eff.enable_for_render = True
                            assigned = True
                    except Exception:
                        assigned = False

                if not assigned:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        if hasattr(scene, "compositing_node_group"):
                            scene.compositing_node_group = ng
            else:
                scene.use_nodes = True
                tree = scene.node_tree
                tree.nodes.clear()
                rl = tree.nodes.new("CompositorNodeRLayers")
                rl.location = (-300, 0)
                glare = tree.nodes.new("CompositorNodeGlare")
                glare.location = (50, 0)
                glare.glare_type = "FOG_GLOW"
                glare.quality = "MEDIUM"
                glare.threshold = threshold
                glare.size = 7
                glare.mix = -0.60
                comp = tree.nodes.new("CompositorNodeComposite")
                comp.location = (350, 0)
                tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
                tree.links.new(glare.outputs["Image"], comp.inputs["Image"])
        except Exception as exc:
            print(f"[FernStudio] Compositor glow skipped ({exc})", flush=True)


# ==============================================================================
# 2. MATERIAL & SHADER FACTORY (HIGH-CONTRAST FERN PBR PALETTE)
# ==============================================================================


class MaterialLibrary:
    """Cached, physically plausible Fern-style PBR shaders with crisp tonal separation."""

    def __init__(self, enable_micro_bump: bool = True, skin_subsurface: bool = False) -> None:
        self._cache: Dict[str, bpy.types.Material] = {}
        self.enable_micro_bump = enable_micro_bump
        self.skin_subsurface = skin_subsurface

    def get_pbr(
        self,
        name: str,
        color: Tuple[float, float, float, float],
        roughness: float = 0.45,
        metallic: float = 0.0,
        coat: float = 0.0,
        coat_roughness: float = 0.08,
        sheen: float = 0.0,
        subsurface: float = 0.0,
        specular: float = 0.5,
        transmission: float = 0.0,
        ior: float = 1.45,
        emission: Optional[Tuple[float, float, float, float]] = None,
        emission_strength: float = 0.0,
        micro_bump: float = 0.0,
        bump_scale: float = 80.0,
    ) -> bpy.types.Material:
        if name in self._cache:
            return self._cache[name]

        mat = bpy.data.materials.new(name=name)
        nt = BlenderCompat.enable_nodes(mat)
        nt.nodes.clear()

        if transmission > 0.0 and hasattr(mat, "use_raytrace_refraction"):
            mat.use_raytrace_refraction = True

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (450, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (100, 0)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        C = BlenderCompat
        C.set_bsdf_input(bsdf, ("Base Color",), color)
        C.set_bsdf_input(bsdf, ("Metallic",), metallic)
        C.set_bsdf_input(bsdf, ("Roughness",), roughness)
        C.set_bsdf_input(bsdf, ("IOR",), ior)
        C.set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), specular)
        C.set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), coat)
        C.set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), coat_roughness)
        C.set_bsdf_input(bsdf, ("Sheen Weight", "Sheen"), sheen)
        C.set_bsdf_input(bsdf, ("Subsurface Weight", "Subsurface"), subsurface)
        C.set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), transmission)

        if emission is not None and emission_strength > 0.0:
            C.set_bsdf_input(bsdf, ("Emission Color", "Emission"), emission)
            C.set_bsdf_input(bsdf, ("Emission Strength",), emission_strength)

        if self.enable_micro_bump and micro_bump > 0.0:
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            tex_coord.location = (-600, -180)
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.location = (-380, -180)
            noise.inputs["Scale"].default_value = bump_scale
            noise.inputs["Detail"].default_value = 2.5
            noise.inputs["Roughness"].default_value = 0.55
            bump = nt.nodes.new("ShaderNodeBump")
            bump.location = (-150, -180)
            bump.inputs["Strength"].default_value = micro_bump
            bump.inputs["Distance"].default_value = 0.004
            nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        self._cache[name] = mat
        return mat

    def get_wet_tarmac(self, name: str = "FernWetTarmac") -> bpy.types.Material:
        if name in self._cache:
            return self._cache[name]

        mat = bpy.data.materials.new(name=name)
        nt = BlenderCompat.enable_nodes(mat)
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (650, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (320, 0)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        BlenderCompat.set_bsdf_input(bsdf, ("Base Color",), (0.032, 0.038, 0.048, 1.0))
        BlenderCompat.set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.65)

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-750, 0)

        puddle_noise = nt.nodes.new("ShaderNodeTexNoise")
        puddle_noise.location = (-480, 140)
        puddle_noise.inputs["Scale"].default_value = 0.25
        puddle_noise.inputs["Detail"].default_value = 3.0
        puddle_noise.inputs["Roughness"].default_value = 0.55

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-220, 140)
        ramp.color_ramp.elements[0].position = 0.36
        ramp.color_ramp.elements[0].color = (0.07, 0.07, 0.07, 1.0)
        ramp.color_ramp.elements[1].position = 0.66
        ramp.color_ramp.elements[1].color = (0.46, 0.46, 0.46, 1.0)

        nt.links.new(tc.outputs["Object"], puddle_noise.inputs["Vector"])
        nt.links.new(puddle_noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

        if self.enable_micro_bump:
            grit_noise = nt.nodes.new("ShaderNodeTexNoise")
            grit_noise.location = (-480, -160)
            grit_noise.inputs["Scale"].default_value = 58.0
            grit_noise.inputs["Detail"].default_value = 3.0
            grit_noise.inputs["Roughness"].default_value = 0.65

            bump = nt.nodes.new("ShaderNodeBump")
            bump.location = (-100, -160)
            bump.inputs["Strength"].default_value = 0.14
            bump.inputs["Distance"].default_value = 0.005

            nt.links.new(tc.outputs["Object"], grit_noise.inputs["Vector"])
            nt.links.new(grit_noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        self._cache[name] = mat
        return mat

    def mannequin_skin(self, tint: Tuple[float, float, float] = (0.83, 0.79, 0.73)) -> bpy.types.Material:
        key = f"MannequinSkin_{tint[0]:.2f}_{tint[1]:.2f}_{tint[2]:.2f}_{int(self.skin_subsurface)}"
        return self.get_pbr(
            key,
            (*tint, 1.0),
            roughness=0.38,
            coat=0.06,
            coat_roughness=0.22,
            sheen=0.10 if not self.skin_subsurface else 0.0,
            subsurface=0.06 if self.skin_subsurface else 0.0,
            specular=0.45,
        )

    def gunmetal_joint(self) -> bpy.types.Material:
        return self.get_pbr("GunmetalJoint", (0.12, 0.14, 0.17, 1.0), roughness=0.26, metallic=0.88)

    def fabric(self, name: str, rgb: Tuple[float, float, float], roughness: float = 0.76, sheen: float = 0.58) -> bpy.types.Material:
        return self.get_pbr(name, (*rgb, 1.0), roughness=roughness, sheen=sheen, specular=0.28, micro_bump=0.035, bump_scale=120.0)

    def leather(self, name: str, rgb: Tuple[float, float, float] = (0.06, 0.045, 0.04)) -> bpy.types.Material:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.28, coat=0.20, coat_roughness=0.18, micro_bump=0.04, bump_scale=95.0)

    def chrome(self, name: str = "PolishedChrome") -> bpy.types.Material:
        return self.get_pbr(name, (0.82, 0.85, 0.90, 1.0), roughness=0.14, metallic=1.0)

    def gold_trim(self, name: str = "BrushedGold") -> bpy.types.Material:
        return self.get_pbr(name, (0.88, 0.68, 0.24, 1.0), roughness=0.20, metallic=0.95)

    def car_paint(self, name: str, rgb: Tuple[float, float, float]) -> bpy.types.Material:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.20, metallic=0.35, coat=0.90, coat_roughness=0.05, specular=0.62)

    def tinted_glass(self, name: str = "TintedGlass", tint: Tuple[float, float, float] = (0.02, 0.035, 0.06)) -> bpy.types.Material:
        return self.get_pbr(name, (*tint, 1.0), roughness=0.04, metallic=0.12, coat=0.85, coat_roughness=0.02, specular=0.90, ior=1.52)

    def rubber_tire(self) -> bpy.types.Material:
        return self.get_pbr("RubberTire", (0.04, 0.042, 0.046, 1.0), roughness=0.72, specular=0.30, micro_bump=0.05, bump_scale=110.0)

    def emissive(self, name: str, rgb: Tuple[float, float, float], strength: float = 5.0) -> bpy.types.Material:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.2, emission=(*rgb, 1.0), emission_strength=strength)


# ==============================================================================
# 3. PROCEDURAL MESH & GEOMETRY BUILDER
# ==============================================================================


class MeshBuilder:
    """Context-free bmesh construction utilities with guaranteed outward normals."""

    SUBSURF_RENDER_BOOST: int = 0

    @staticmethod
    def link_object(
        name: str,
        bm: bmesh.types.BMesh,
        collection: bpy.types.Collection,
        material: Optional[bpy.types.Material] = None,
        smooth: bool = True,
        bevel_width: float = 0.0,
        bevel_segments: int = 2,
        subsurf_levels: int = 0,
        recalc_normals: bool = True,
    ) -> bpy.types.Object:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        if recalc_normals:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()

        if smooth and len(mesh.polygons) > 0:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()

        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        if material is not None:
            obj.data.materials.append(material)

        if bevel_width > 0.0:
            bev = obj.modifiers.new("Bevel", "BEVEL")
            bev.width = bevel_width
            bev.segments = bevel_segments
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(32.0)
            bev.use_clamp_overlap = True
            bev.harden_normals = False

        if subsurf_levels > 0:
            sub = obj.modifiers.new("Subsurf", "SUBSURF")
            sub.levels = subsurf_levels
            sub.render_levels = subsurf_levels + max(0, MeshBuilder.SUBSURF_RENDER_BOOST)

        return obj

    @staticmethod
    def add_loft(
        bm: bmesh.types.BMesh,
        rings: Sequence[Sequence[Tuple[float, float, float]]],
        cap_start: bool = True,
        cap_end: bool = True,
        closed_ring: bool = True,
    ) -> List[bmesh.types.BMVert]:
        bm_rings: List[List[bmesh.types.BMVert]] = []
        for ring in rings:
            bm_rings.append([bm.verts.new(pt) for pt in ring])

        n_pts = len(bm_rings[0])
        seg_count = n_pts if closed_ring else n_pts - 1
        for i in range(len(bm_rings) - 1):
            r0 = bm_rings[i]
            r1 = bm_rings[i + 1]
            for j in range(seg_count):
                jn = (j + 1) % n_pts
                try:
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                except ValueError:
                    pass

        if cap_start and len(bm_rings[0]) >= 3:
            try:
                bm.faces.new(list(reversed(bm_rings[0])))
            except ValueError:
                pass
        if cap_end and len(bm_rings[-1]) >= 3:
            try:
                bm.faces.new(bm_rings[-1])
            except ValueError:
                pass

        return [v for r in bm_rings for v in r]

    @staticmethod
    def make_superellipse_ring(
        center: Tuple[float, float, float],
        rx: float,
        ry: float,
        n_segs: int = 24,
        power: float = 2.0,
        axis: str = "Z",
        tilt_x_deg: float = 0.0,
        pinch_front: float = 0.0,
    ) -> List[Tuple[float, float, float]]:
        cx, cy, cz = center
        pts = []
        tx = math.radians(tilt_x_deg)
        ct, st = math.cos(tx), math.sin(tx)
        for k in range(n_segs):
            ang = 2.0 * math.pi * k / n_segs
            ca, sa = math.cos(ang), math.sin(ang)
            exp = 2.0 / power
            u = math.copysign(abs(ca) ** exp, ca) * rx
            v = math.copysign(abs(sa) ** exp, sa) * ry
            if pinch_front > 0.0 and sa > 0.15:
                ang_f = abs(math.atan2(ca, max(1e-5, sa)))
                dent = math.exp(-((ang_f - 0.55) / 0.24) ** 2) * pinch_front
                u *= (1.0 - dent)
                v *= (1.0 - dent * 0.45)
            if axis == "Z":
                pts.append((cx + u, cy + v * ct, cz + v * st))
            elif axis == "Y":
                pts.append((cx + u, cy, cz + v))
            else:
                pts.append((cx, cy + u, cz + v))
        return pts

    @staticmethod
    def add_box(
        bm: bmesh.types.BMesh,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        rot_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> List[bmesh.types.BMVert]:
        sx, sy, sz = size
        mat = Matrix.Translation(center) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
        return ret["verts"]

    @staticmethod
    def add_uv_sphere(
        bm: bmesh.types.BMesh,
        center: Tuple[float, float, float],
        radii: Tuple[float, float, float],
        u_segments: int = 24,
        v_segments: int = 16,
    ) -> List[bmesh.types.BMVert]:
        mat = Matrix.Translation(center) @ Matrix.Diagonal((*radii, 1.0))
        ret = bmesh.ops.create_uvsphere(bm, u_segments=u_segments, v_segments=v_segments, radius=1.0, matrix=mat)
        return ret["verts"]

    @staticmethod
    def add_curved_tube(
        bm: bmesh.types.BMesh,
        points: Sequence[Tuple[float, float, float]],
        radii: Sequence[Tuple[float, float]],
        n_segs: int = 12,
        cap_start: bool = True,
        cap_end: bool = True,
        up_hint: Optional[Tuple[float, float, float]] = None,
    ) -> List[bmesh.types.BMVert]:
        """
        Sweeps a smooth elliptical cross-section along an arbitrary 3D polyline using
        rotation-minimizing parallel transport (or explicit up_hint alignment) with zero twist flips.
        rx scales along `side`, ry scales along `up_n`.
        """
        pts = [Vector(p) for p in points]
        hint_vec = Vector(up_hint).normalized() if up_hint is not None else None
        rings = []
        prev_tangent: Optional[Vector] = None
        prev_side: Optional[Vector] = None

        for i, p in enumerate(pts):
            if i == 0:
                tangent = (pts[1] - pts[0]).normalized()
            elif i == len(pts) - 1:
                tangent = (pts[-1] - pts[-2]).normalized()
            else:
                tangent = (pts[i + 1] - pts[i - 1]).normalized()

            if hint_vec is not None and abs(tangent.dot(hint_vec)) < 0.995:
                side = tangent.cross(hint_vec).normalized()
            elif prev_side is not None and prev_tangent is not None:
                rot = prev_tangent.rotation_difference(tangent)
                side = rot @ prev_side
                side = (side - tangent * side.dot(tangent)).normalized()
            else:
                ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                side = tangent.cross(ref).normalized()

            up_n = side.cross(tangent).normalized()
            prev_tangent = tangent
            prev_side = side

            rx, ry = radii[i]
            ring = []
            for k in range(n_segs):
                a = 2.0 * math.pi * k / n_segs
                off = side * (math.cos(a) * rx) + up_n * (math.sin(a) * ry)
                v = p + off
                ring.append((v.x, v.y, v.z))
            rings.append(ring)

        return MeshBuilder.add_loft(bm, rings, cap_start=cap_start, cap_end=cap_end)


# ==============================================================================
# 4. HD SCULPTED ANATOMICAL MANNEQUIN RIG & MODULAR OUTFIT SYSTEM
# ==============================================================================


@dataclass
class OutfitSpec:
    preset: str = "executive_suit"  # executive_suit | detective_trench | pilot_uniform | turtleneck
    jacket_color: Tuple[float, float, float] = (0.14, 0.19, 0.29)
    trouser_color: Tuple[float, float, float] = (0.09, 0.12, 0.18)
    shirt_color: Tuple[float, float, float] = (0.88, 0.90, 0.93)
    tie_color: Tuple[float, float, float] = (0.62, 0.07, 0.09)
    shoe_color: Tuple[float, float, float] = (0.05, 0.035, 0.03)
    skin_tint: Tuple[float, float, float] = (0.82, 0.78, 0.72)
    hat: str = "none"  # "none" | "fedora" | "pilot_cap"
    hat_color: Tuple[float, float, float] = (0.18, 0.13, 0.10)
    sunglasses: bool = False
    briefcase: bool = False
    pocket_square: bool = False
    wristwatch: bool = False

    @classmethod
    def executive_suit(cls) -> "OutfitSpec":
        return cls(
            preset="executive_suit",
            jacket_color=(0.14, 0.19, 0.29),
            trouser_color=(0.09, 0.12, 0.18),
            shirt_color=(0.88, 0.90, 0.93),
            tie_color=(0.64, 0.07, 0.09),
            sunglasses=False,
            briefcase=True,
            pocket_square=True,
            wristwatch=True,
        )

    @classmethod
    def detective_trench(cls) -> "OutfitSpec":
        return cls(
            preset="detective_trench",
            jacket_color=(0.52, 0.38, 0.23),
            trouser_color=(0.09, 0.10, 0.13),
            shirt_color=(0.84, 0.84, 0.82),
            tie_color=(0.14, 0.16, 0.22),
            hat="fedora",
            hat_color=(0.18, 0.13, 0.10),
            sunglasses=True,
            briefcase=False,
            wristwatch=True,
        )

    @classmethod
    def pilot_uniform(cls) -> "OutfitSpec":
        return cls(
            preset="pilot_uniform",
            jacket_color=(0.86, 0.88, 0.92),
            trouser_color=(0.07, 0.10, 0.19),
            shirt_color=(0.88, 0.90, 0.93),
            tie_color=(0.06, 0.09, 0.17),
            hat="pilot_cap",
            hat_color=(0.86, 0.88, 0.92),
            sunglasses=True,
            briefcase=False,
            wristwatch=True,
        )

    @classmethod
    def turtleneck(cls) -> "OutfitSpec":
        return cls(
            preset="turtleneck",
            jacket_color=(0.24, 0.28, 0.33),
            trouser_color=(0.11, 0.12, 0.15),
            shirt_color=(0.08, 0.09, 0.11),
            sunglasses=False,
            briefcase=False,
            pocket_square=True,
        )


class MannequinRig:
    """
    HD 1.80m sculpted anatomical lay-figure mannequin with continuous skinned
    clothing, contoured facial planes (brow/orbit/nose/jaw/ears), 5-finger
    articulated hands, tailored lapels/pocket-square/pockets, and zero-slip
    stride kinematics.

    Character Space:
      +Z = Up (soles rest strictly at Z = 0.000m)
      +Y = Forward
      +X = Character's Right (.R) | -X = Character's Left (.L)
    """

    Z_SOLE = 0.0
    Z_ANKLE = 0.09
    Z_KNEE = 0.50
    Z_HIP = 0.93
    Z_WAIST = 1.08
    Z_CHEST = 1.34
    Z_SHOULDER = 1.46
    Z_NECK = 1.54
    Z_HEAD = 1.68
    X_HIP = 0.094
    X_SHOULDER = 0.205
    L_UPPER_ARM = 0.285
    L_FOREARM = 0.255

    def __init__(
        self,
        name: str,
        outfit: OutfitSpec,
        mats: MaterialLibrary,
        collection: bpy.types.Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> None:
        self.name = name
        self.outfit = outfit
        self.mats = mats
        self.col = collection
        self.armature_obj = self._build_armature(location, yaw_deg)
        self._build_body_and_clothes()

    def _build_armature(self, location: Tuple[float, float, float], yaw_deg: float) -> bpy.types.Object:
        if bpy.context.active_object is not None and bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        arm_data = bpy.data.armatures.new(f"{self.name}_ArmatureData")
        arm_obj = bpy.data.objects.new(f"{self.name}_Rig", arm_data)
        self.col.objects.link(arm_obj)
        arm_obj.location = location
        arm_obj.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))

        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm_data.edit_bones

        def add_bone(bname: str, head: Tuple[float, float, float], tail: Tuple[float, float, float], parent_name: Optional[str], align_vec=(0.0, 1.0, 0.0)):
            b = eb.new(bname)
            b.head = Vector(head)
            b.tail = Vector(tail)
            b.align_roll(Vector(align_vec))
            if parent_name:
                b.parent = eb[parent_name]
            return b

        add_bone("Root", (0.0, 0.0, 0.0), (0.0, 0.22, 0.0), None, align_vec=(0.0, 0.0, 1.0))
        add_bone("Pelvis", (0.0, 0.0, self.Z_HIP), (0.0, 0.0, self.Z_WAIST), "Root")
        add_bone("Spine", (0.0, 0.0, self.Z_WAIST), (0.0, 0.0, self.Z_CHEST), "Pelvis")
        add_bone("Chest", (0.0, 0.0, self.Z_CHEST), (0.0, 0.0, self.Z_NECK), "Spine")
        add_bone("Neck", (0.0, 0.0, self.Z_NECK), (0.0, 0.0, 1.61), "Chest")
        add_bone("Head", (0.0, 0.0, 1.61), (0.0, 0.0, 1.806), "Neck")

        for side, sx in (("L", -1.0), ("R", 1.0)):
            sh_x = sx * self.X_SHOULDER
            el_z = self.Z_SHOULDER - self.L_UPPER_ARM
            wr_z = el_z - self.L_FOREARM
            add_bone(f"UpperArm.{side}", (sh_x, 0.0, self.Z_SHOULDER), (sh_x, 0.0, el_z), "Chest")
            add_bone(f"Forearm.{side}", (sh_x, 0.0, el_z), (sh_x, 0.0, wr_z), f"UpperArm.{side}")
            add_bone(f"Hand.{side}", (sh_x, 0.0, wr_z), (sh_x, 0.0, wr_z - 0.16), f"Forearm.{side}")

            hp_x = sx * self.X_HIP
            add_bone(f"Thigh.{side}", (hp_x, 0.0, self.Z_HIP), (hp_x, 0.0, self.Z_KNEE), "Pelvis")
            add_bone(f"Shin.{side}", (hp_x, 0.0, self.Z_KNEE), (hp_x, 0.0, self.Z_ANKLE), f"Thigh.{side}")
            add_bone(f"Foot.{side}", (hp_x, 0.0, self.Z_ANKLE), (hp_x, 0.16, self.Z_ANKLE), f"Shin.{side}", align_vec=(0.0, 0.0, 1.0))

        bpy.ops.object.mode_set(mode="OBJECT")
        return arm_obj

    def _bind_object(self, obj: bpy.types.Object, bone_weights: Sequence[Tuple[str, List[Tuple[int, float]]]]) -> bpy.types.Object:
        obj.parent = self.armature_obj
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = self.armature_obj
        for bname, pairs in bone_weights:
            if not pairs:
                continue
            vg = obj.vertex_groups.get(bname) or obj.vertex_groups.new(name=bname)
            for idx, w in pairs:
                vg.add([idx], w, "REPLACE")
        return obj

    def _make_rigid_part(
        self,
        suffix: str,
        bm: bmesh.types.BMesh,
        bone_name: str,
        material: bpy.types.Material,
        bevel_width: float = 0.0,
        subsurf: int = 0,
    ) -> bpy.types.Object:
        obj = MeshBuilder.link_object(
            f"{self.name}_{suffix}",
            bm,
            self.col,
            material=material,
            smooth=True,
            bevel_width=bevel_width,
            subsurf_levels=subsurf,
        )
        pairs = [(v.index, 1.0) for v in obj.data.vertices]
        self._bind_object(obj, [(bone_name, pairs)])
        return obj

    @staticmethod
    def _sculpted_head_rings() -> List[List[Tuple[float, float, float]]]:
        """Sculpted Fern-style cranium: crisp brow overhang, deep eye sockets, nose bridge, cheeks & chiseled jaw."""
        z_levels = [1.595, 1.610, 1.628, 1.650, 1.674, 1.698, 1.722, 1.748, 1.774, 1.795, 1.806]
        n_segs = 32
        rings = []
        for z in z_levels:
            u = (z - 1.595) / (1.806 - 1.595)
            if u < 0.16:
                t = u / 0.16
                rx = 0.054 + 0.024 * math.sin(0.5 * math.pi * t)
                ry = 0.060 + 0.032 * math.sin(0.5 * math.pi * t)
            elif u < 0.72:
                t = (u - 0.16) / 0.56
                rx = 0.078 + 0.008 * math.sin(math.pi * t)
                ry = 0.092 + 0.009 * math.sin(math.pi * t)
            else:
                t = (u - 0.72) / 0.28
                rx = 0.078 * math.cos(0.45 * math.pi * t)
                ry = 0.092 * math.cos(0.45 * math.pi * t)

            ring = []
            for k in range(n_segs):
                theta = 2.0 * math.pi * k / n_segs
                ct, st = math.cos(theta), math.sin(theta)
                x = rx * ct
                y = ry * st + 0.010

                if st > 0.05:
                    ang_f = math.atan2(ct, max(1e-5, st))
                    chin = math.exp(-((u - 0.16) / 0.080) ** 2) * math.exp(-(ang_f / 0.40) ** 2) * 0.025
                    jaw_corner = math.exp(-((u - 0.20) / 0.08) ** 2) * math.exp(-((abs(ang_f) - 0.92) / 0.24) ** 2) * 0.011
                    cheek = math.exp(-((u - 0.39) / 0.100) ** 2) * math.exp(-((abs(ang_f) - 0.52) / 0.22) ** 2) * 0.015
                    orbit = -math.exp(-((u - 0.50) / 0.060) ** 2) * math.exp(-((abs(ang_f) - 0.31) / 0.150) ** 2) * 0.025
                    brow = math.exp(-((u - 0.61) / 0.048) ** 2) * math.exp(-(ang_f / 0.52) ** 2) * 0.020
                    nose_prof = math.exp(-((u - 0.40) / 0.080) ** 2) * (1.0 if u > 0.28 else 0.18)
                    nose = nose_prof * math.exp(-(ang_f / 0.130) ** 2) * 0.032
                    x += math.copysign(jaw_corner, ct)
                    y += chin + cheek + orbit + brow + nose
                ring.append((x, y, z))
            rings.append(ring)
        return rings

    @staticmethod
    def _anatomical_torso_ring(
        z: float,
        rx: float,
        ry_front: float,
        ry_back: float,
        y_off: float = 0.0,
        pec_sculpt: float = 0.0,
        coat_slit_open: float = 0.0,
        v_notch: float = 0.0,
        n_segs: int = 32,
    ) -> List[Tuple[float, float, float]]:
        ring = []
        for k in range(n_segs):
            th = 2.0 * math.pi * k / n_segs
            ct, st = math.cos(th), math.sin(th)
            x = rx * math.copysign(abs(ct) ** 0.88, ct)
            ry = ry_front if st >= 0.0 else ry_back
            y = ry * math.copysign(abs(st) ** 0.88, st) + y_off
            if st > 0.2 and pec_sculpt > 0.0:
                ang_f = abs(math.atan2(ct, max(1e-5, st)))
                pec = pec_sculpt * math.exp(-((ang_f - 0.45) / 0.35) ** 2)
                sternum = -pec_sculpt * 0.45 * math.exp(-(ang_f / 0.16) ** 2)
                y += pec + sternum
            if st > 0.2 and v_notch > 0.0:
                ang_f = abs(math.atan2(ct, max(1e-5, st)))
                y -= v_notch * math.exp(-(ang_f / 0.22) ** 2)
            if st < -0.25:
                ang_b = abs(math.atan2(ct, max(1e-5, -st)))
                y += 0.008 * math.exp(-(ang_b / 0.18) ** 2)
            if coat_slit_open > 0.0 and st > 0.3:
                ang_f = abs(math.atan2(ct, max(1e-5, st)))
                if ang_f < 0.24:
                    y -= coat_slit_open * (1.0 - ang_f / 0.24)
            ring.append((x, y, z))
        return ring

    def _build_body_and_clothes(self) -> None:
        skin_mat = self.mats.mannequin_skin(self.outfit.skin_tint)
        joint_mat = self.mats.gunmetal_joint()
        jacket_mat = self.mats.fabric(f"{self.name}_Jacket", self.outfit.jacket_color, roughness=0.76, sheen=0.58)
        trouser_mat = self.mats.fabric(f"{self.name}_Trousers", self.outfit.trouser_color, roughness=0.80, sheen=0.45)
        shirt_mat = self.mats.fabric(f"{self.name}_Shirt", self.outfit.shirt_color, roughness=0.66, sheen=0.36)
        tie_mat = self.mats.fabric(f"{self.name}_Tie", self.outfit.tie_color, roughness=0.42, sheen=0.65)
        shoe_mat = self.mats.leather(f"{self.name}_Shoes", self.outfit.shoe_color)

        is_trench = self.outfit.preset == "detective_trench"
        is_pilot = self.outfit.preset == "pilot_uniform"
        is_turtle = self.outfit.preset == "turtleneck"

        # 1. Sculpted Head & Neck
        bm_head = bmesh.new()
        MeshBuilder.add_loft(bm_head, self._sculpted_head_rings())
        for sx in (-1.0, 1.0):
            MeshBuilder.add_uv_sphere(bm_head, (sx * 0.081, 0.001, 1.686), (0.013, 0.021, 0.031), 14, 10)
        self._make_rigid_part("Head", bm_head, "Head", skin_mat, subsurf=1)

        bm_neck = bmesh.new()
        neck_rings = [
            MeshBuilder.make_superellipse_ring((0.0, 0.002, 1.495), 0.056, 0.058, 24),
            MeshBuilder.make_superellipse_ring((0.0, 0.007, 1.560), 0.048, 0.050, 24),
            MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.615), 0.047, 0.050, 24),
        ]
        MeshBuilder.add_loft(bm_neck, neck_rings)
        self._make_rigid_part("Neck", bm_neck, "Neck", skin_mat, subsurf=1)

        # 2. Continuous Skinned Sculpted Torso / Coat / Shirt
        bm_coat = bmesh.new()
        if is_trench:
            stations = [
                (0.580, 0.244, 0.168, 0.168, -0.006, 0.000, 0.036, 0.000),
                (0.594, 0.248, 0.170, 0.170, -0.006, 0.000, 0.036, 0.000),
                (0.750, 0.228, 0.154, 0.156, -0.002, 0.000, 0.024, 0.000),
                (0.920, 0.205, 0.138, 0.140,  0.000, 0.000, 0.010, 0.000),
                (1.080, 0.154, 0.110, 0.110,  0.000, 0.004, 0.000, 0.000),
                (1.220, 0.178, 0.122, 0.118,  0.004, 0.010, 0.000, 0.006),
                (1.360, 0.206, 0.130, 0.122,  0.006, 0.014, 0.000, 0.022),
                (1.440, 0.202, 0.114, 0.112,  0.004, 0.008, 0.000, 0.026),
                (1.500, 0.152, 0.094, 0.094,  0.004, 0.002, 0.000, 0.022),
                (1.535, 0.088, 0.076, 0.076,  0.004, 0.000, 0.000, 0.010),
            ]
        elif is_pilot:
            stations = [
                (0.940, 0.162, 0.112, 0.114,  0.000, 0.000, 0.000, 0.000),
                (1.080, 0.142, 0.104, 0.102,  0.000, 0.004, 0.000, 0.000),
                (1.220, 0.174, 0.118, 0.114,  0.004, 0.014, 0.000, 0.000),
                (1.360, 0.204, 0.126, 0.118,  0.006, 0.016, 0.000, 0.000),
                (1.440, 0.196, 0.110, 0.108,  0.004, 0.008, 0.000, 0.000),
                (1.500, 0.148, 0.090, 0.090,  0.004, 0.002, 0.000, 0.000),
                (1.535, 0.082, 0.072, 0.072,  0.004, 0.000, 0.000, 0.000),
            ]
        else:
            stations = [
                (0.750, 0.200, 0.133, 0.137, -0.003, 0.000, 0.022, 0.000),
                (0.764, 0.204, 0.135, 0.139, -0.003, 0.000, 0.022, 0.000),
                (0.920, 0.194, 0.128, 0.132,  0.000, 0.002, 0.010, 0.000),
                (1.080, 0.150, 0.108, 0.106,  0.000, 0.005, 0.000, 0.000),
                (1.220, 0.178, 0.122, 0.116,  0.004, 0.014, 0.000, 0.008),
                (1.360, 0.206, 0.130, 0.120,  0.006, 0.018, 0.000, 0.024),
                (1.440, 0.200, 0.112, 0.110,  0.004, 0.008, 0.000, 0.026),
                (1.500, 0.152, 0.092, 0.092,  0.004, 0.002, 0.000, 0.022),
                (1.535, 0.086, 0.074, 0.074,  0.004, 0.000, 0.000, 0.010),
            ]

        coat_rings = [self._anatomical_torso_ring(*st) for st in stations]
        MeshBuilder.add_loft(bm_coat, coat_rings)
        coat_obj = MeshBuilder.link_object(
            f"{self.name}_TorsoShell", bm_coat, self.col, material=jacket_mat, smooth=True, subsurf_levels=1
        )

        pelvis_v, spine_v, chest_v, thl_v, thr_v = [], [], [], [], []
        for v in coat_obj.data.vertices:
            z, x = v.co.z, v.co.x
            if z < 0.88:
                if is_trench and z < 0.80:
                    if x < -0.025:
                        thl_v.append((v.index, 0.60))
                        pelvis_v.append((v.index, 0.40))
                    elif x > 0.025:
                        thr_v.append((v.index, 0.60))
                        pelvis_v.append((v.index, 0.40))
                    else:
                        pelvis_v.append((v.index, 1.0))
                else:
                    pelvis_v.append((v.index, 1.0))
            elif z < 1.15:
                w = (z - 0.88) / 0.27
                pelvis_v.append((v.index, 1.0 - w))
                spine_v.append((v.index, w))
            elif z < 1.35:
                w = (z - 1.15) / 0.20
                spine_v.append((v.index, 1.0 - w))
                chest_v.append((v.index, w))
            else:
                chest_v.append((v.index, 1.0))
        self._bind_object(
            coat_obj,
            [("Pelvis", pelvis_v), ("Spine", spine_v), ("Chest", chest_v), ("Thigh.L", thl_v), ("Thigh.R", thr_v)],
        )

        # Tailored Shirt V-Placket + Folded Collar (or Ribbed Turtleneck)
        if not is_pilot:
            bm_shirt = bmesh.new()
            if is_turtle:
                t_rings = [
                    MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.44), 0.076, 0.086, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.54), 0.064, 0.068, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.592), 0.060, 0.062, 24),
                ]
                MeshBuilder.add_loft(bm_shirt, t_rings)
            else:
                placket_rings = [
                    [(-0.010, 0.114, 1.210), (0.010, 0.114, 1.210), (0.010, 0.138, 1.210), (-0.010, 0.138, 1.210)],
                    [(-0.033, 0.116, 1.375), (0.033, 0.116, 1.375), (0.033, 0.151, 1.375), (-0.033, 0.151, 1.375)],
                    [(-0.030, 0.078, 1.508), (0.030, 0.078, 1.508), (0.030, 0.098, 1.508), (-0.030, 0.098, 1.508)],
                ]
                MeshBuilder.add_loft(bm_shirt, placket_rings)
                col_rings = [
                    MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.505), 0.066, 0.070, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.009, 1.556), 0.056, 0.060, 24),
                ]
                MeshBuilder.add_loft(bm_shirt, col_rings)
            self._make_rigid_part("ShirtFront", bm_shirt, "Chest", shirt_mat, bevel_width=0.003)

            if self.outfit.pocket_square:
                bm_ps = bmesh.new()
                MeshBuilder.add_box(bm_ps, (-0.095, 0.128, 1.345), (0.056, 0.010, 0.020), rot_euler=(math.radians(-6), math.radians(-10), math.radians(-18)))
                self._make_rigid_part("PocketSquare", bm_ps, "Chest", shirt_mat, bevel_width=0.002)
        else:
            bm_pcol = bmesh.new()
            col_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.505), 0.064, 0.068, 24),
                MeshBuilder.make_superellipse_ring((0.0, 0.009, 1.558), 0.055, 0.059, 24),
            ]
            MeshBuilder.add_loft(bm_pcol, col_rings)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_pcol, (sx * 0.082, 0.120, 1.326), (0.072, 0.014, 0.084), rot_euler=(math.radians(-4), 0, sx * math.radians(-16)))
                MeshBuilder.add_box(bm_pcol, (sx * 0.082, 0.124, 1.362), (0.074, 0.018, 0.024), rot_euler=(math.radians(-4), 0, sx * math.radians(-16)))
            self._make_rigid_part("PilotShirtDetails", bm_pcol, "Chest", shirt_mat, bevel_width=0.003)

        if not is_turtle:
            bm_tie = bmesh.new()
            MeshBuilder.add_uv_sphere(bm_tie, (0.0, 0.104, 1.500), (0.017, 0.014, 0.017), 14, 10)
            tie_pts = [(0.0, 0.112, 1.490), (0.0, 0.162, 1.380), (0.0, 0.148, 1.240), (0.0, 0.130, 1.135)]
            tie_rads = [(0.012, 0.005), (0.021, 0.006), (0.026, 0.006), (0.004, 0.004)]
            MeshBuilder.add_curved_tube(bm_tie, tie_pts, tie_rads, n_segs=8, up_hint=(0.0, 1.0, 0.0))
            self._make_rigid_part("Tie", bm_tie, "Chest", tie_mat, bevel_width=0.002)

        if not is_pilot:
            bm_lap = bmesh.new()
            for sx in (-1.0, 1.0):
                lap_rings = [
                    [(sx*0.008, 0.126, 1.195), (sx*0.032, 0.126, 1.195), (sx*0.032, 0.148, 1.195), (sx*0.008, 0.148, 1.195)],
                    [(sx*0.034, 0.136, 1.355), (sx*0.086, 0.126, 1.355), (sx*0.086, 0.156, 1.355), (sx*0.034, 0.164, 1.355)],
                    [(sx*0.040, 0.114, 1.448), (sx*0.084, 0.100, 1.448), (sx*0.084, 0.128, 1.448), (sx*0.040, 0.140, 1.448)],
                    [(sx*0.036, 0.076, 1.515), (sx*0.068, 0.064, 1.515), (sx*0.068, 0.090, 1.515), (sx*0.036, 0.106, 1.515)],
                ]
                MeshBuilder.add_loft(bm_lap, lap_rings)
            MeshBuilder.add_curved_tube(
                bm_lap,
                [(-0.060, 0.056, 1.525), (-0.048, -0.060, 1.535), (0.0, -0.072, 1.538), (0.048, -0.060, 1.535), (0.060, 0.056, 1.525)],
                [(0.015, 0.012)] * 5,
                n_segs=8,
                up_hint=(0.0, 0.0, 1.0),
            )
            self._make_rigid_part("Lapels", bm_lap, "Chest", jacket_mat, bevel_width=0.002)

            bm_pk = bmesh.new()
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_pk, (sx * 0.105, 0.112, 0.960), (0.090, 0.012, 0.022), rot_euler=(0, 0, sx * math.radians(14)))
            self._make_rigid_part("JacketPockets", bm_pk, "Pelvis", jacket_mat, bevel_width=0.002)

        if is_pilot:
            bm_ep = bmesh.new()
            navy_mat = self.mats.fabric(f"{self.name}_EpauletteNavy", (0.04, 0.07, 0.16), roughness=0.55)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_ep, (sx * 0.140, 0.004, 1.495), (0.098, 0.042, 0.010), rot_euler=(0, sx * math.radians(-14), 0))
            self._make_rigid_part("Epaulettes", bm_ep, "Chest", navy_mat, bevel_width=0.002)

            bm_gold = bmesh.new()
            for sx in (-1.0, 1.0):
                for k in range(4):
                    MeshBuilder.add_box(bm_gold, (sx * (0.108 + k * 0.017), 0.004, 1.505 - k * 0.0045), (0.007, 0.044, 0.004), rot_euler=(0, sx * math.radians(-14), 0))
            MeshBuilder.add_box(bm_gold, (-0.088, 0.128, 1.402), (0.068, 0.008, 0.015), rot_euler=(math.radians(-6), 0, math.radians(-8)))
            self._make_rigid_part("PilotGoldStripes", bm_gold, "Chest", self.mats.gold_trim(), bevel_width=0.001)

            bm_belt = bmesh.new()
            belt_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.942), 0.163, 0.116, 28, power=2.3),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.982), 0.163, 0.116, 28, power=2.3),
            ]
            MeshBuilder.add_loft(bm_belt, belt_rings)
            self._make_rigid_part("PilotBelt", bm_belt, "Pelvis", shoe_mat)
            bm_bkl = bmesh.new()
            MeshBuilder.add_box(bm_bkl, (0.0, 0.119, 0.962), (0.048, 0.012, 0.040))
            self._make_rigid_part("PilotBuckle", bm_bkl, "Pelvis", self.mats.chrome(), bevel_width=0.002)
        elif is_trench:
            bm_tb = bmesh.new()
            belt_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.060), 0.166, 0.122, 28, power=2.3),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.110), 0.166, 0.122, 28, power=2.3),
            ]
            MeshBuilder.add_loft(bm_tb, belt_rings)
            self._make_rigid_part("TrenchBelt", bm_tb, "Spine", self.mats.leather(f"{self.name}_BeltLeather", (0.20, 0.14, 0.10)))
            bm_bkl = bmesh.new()
            MeshBuilder.add_box(bm_bkl, (0.0, 0.124, 1.085), (0.056, 0.014, 0.054))
            self._make_rigid_part("TrenchBuckle", bm_bkl, "Spine", self.mats.gold_trim(), bevel_width=0.003)
        else:
            bm_btn = bmesh.new()
            for bz in (1.13, 1.22):
                MeshBuilder.add_uv_sphere(bm_btn, (0.0, 0.118, bz), (0.011, 0.006, 0.011), 12, 8)
            self._make_rigid_part("SuitButtons", bm_btn, "Spine", joint_mat)

        # 3. Continuous Skinned Arms + Shirt Cuffs + Wristwatch + 5-Finger Hands
        for side, sx in (("L", -1.0), ("R", 1.0)):
            sh_x = sx * self.X_SHOULDER
            el_z = self.Z_SHOULDER - self.L_UPPER_ARM
            wr_z = el_z - self.L_FOREARM

            sleeve_mat = shirt_mat if is_pilot else jacket_mat
            sleeve_end_z = wr_z + (0.014 if is_pilot else 0.026)

            arm_stations = [
                (sx * 0.142, self.Z_SHOULDER + 0.020, 0.038, 0.044),
                (sx * 0.168, self.Z_SHOULDER - 0.006, 0.048, 0.056),
                (sx * 0.192, self.Z_SHOULDER - 0.042, 0.053, 0.058),
                (sx * 0.203, self.Z_SHOULDER - 0.090, 0.054, 0.056),
                (sh_x,       self.Z_SHOULDER - 0.160, 0.051, 0.053),
                (sh_x,       el_z + 0.04,             0.048, 0.050),
                (sh_x,       el_z,                    0.046, 0.048),
                (sh_x,       el_z - 0.04,             0.047, 0.049),
                (sh_x,       el_z - 0.11,             0.044, 0.046),
                (sh_x,       el_z - 0.18,             0.039, 0.040),
                (sh_x,       sleeve_end_z,            0.036, 0.037),
            ]
            bm_arm = bmesh.new()
            arm_rings = [MeshBuilder.make_superellipse_ring((ax_c, 0.0, az), rx, ry, 22) for (ax_c, az, rx, ry) in arm_stations]
            MeshBuilder.add_loft(bm_arm, arm_rings)
            arm_obj = MeshBuilder.link_object(f"{self.name}_Arm.{side}", bm_arm, self.col, material=sleeve_mat, smooth=True, subsurf_levels=1)

            ch_w, ua_w, fa_w = [], [], []
            for v in arm_obj.data.vertices:
                z = v.co.z
                if z > self.Z_SHOULDER - 0.015:
                    t = min(1.0, max(0.0, (self.Z_SHOULDER + 0.018 - z) / 0.033))
                    ch_w.append((v.index, 1.0 - t))
                    ua_w.append((v.index, t))
                elif z > el_z + 0.05:
                    ua_w.append((v.index, 1.0))
                elif z > el_z - 0.05:
                    t = (el_z + 0.05 - z) / 0.10
                    ua_w.append((v.index, 1.0 - t))
                    fa_w.append((v.index, t))
                else:
                    fa_w.append((v.index, 1.0))
            self._bind_object(arm_obj, [("Chest", ch_w), (f"UpperArm.{side}", ua_w), (f"Forearm.{side}", fa_w)])

            if not is_turtle and not is_pilot:
                bm_cuff = bmesh.new()
                cuff_rings = [
                    MeshBuilder.make_superellipse_ring((sh_x, 0.0, wr_z + 0.008), 0.032, 0.033, 20),
                    MeshBuilder.make_superellipse_ring((sh_x, 0.0, wr_z + 0.030), 0.034, 0.035, 20),
                ]
                MeshBuilder.add_loft(bm_cuff, cuff_rings)
                self._make_rigid_part(f"Cuff.{side}", bm_cuff, f"Forearm.{side}", shirt_mat)

            if self.outfit.wristwatch and side == "L":
                bm_watch = bmesh.new()
                w_rings = [
                    MeshBuilder.make_superellipse_ring((sh_x, 0.0, wr_z + 0.002), 0.029, 0.030, 18),
                    MeshBuilder.make_superellipse_ring((sh_x, 0.0, wr_z + 0.013), 0.029, 0.030, 18),
                ]
                MeshBuilder.add_loft(bm_watch, w_rings)
                MeshBuilder.add_uv_sphere(bm_watch, (sh_x - 0.027, 0.004, wr_z + 0.008), (0.006, 0.016, 0.016), 14, 10)
                self._make_rigid_part("Wristwatch", bm_watch, "Forearm.L", self.mats.chrome())

            bm_wr = bmesh.new()
            MeshBuilder.add_uv_sphere(bm_wr, (sh_x, 0.0, wr_z), (0.023, 0.024, 0.023), 16, 12)
            self._make_rigid_part(f"Wrist.{side}", bm_wr, f"Hand.{side}", joint_mat)

            bm_hand = bmesh.new()
            palm_rings = [
                MeshBuilder.make_superellipse_ring((sh_x, 0.000, wr_z - 0.010), 0.014, 0.027, 16, power=2.2),
                MeshBuilder.make_superellipse_ring((sh_x, 0.002, wr_z - 0.048), 0.014, 0.037, 16, power=2.4),
                MeshBuilder.make_superellipse_ring((sh_x, 0.004, wr_z - 0.088), 0.012, 0.039, 16, power=2.4),
            ]
            MeshBuilder.add_loft(bm_hand, palm_rings)
            MeshBuilder.add_curved_tube(
                bm_hand,
                [
                    (sh_x - sx * 0.004, 0.028, wr_z - 0.034),
                    (sh_x - sx * 0.014, 0.048, wr_z - 0.062),
                    (sh_x - sx * 0.016, 0.056, wr_z - 0.092),
                ],
                [(0.010, 0.011), (0.009, 0.009), (0.007, 0.007)],
                n_segs=10,
            )
            grip_curl = 0.022 if (side == "R" and self.outfit.briefcase) else 0.012
            for fy_off, f_len, f_rad in (
                ( 0.030, 0.074, 0.0085),
                ( 0.010, 0.080, 0.0088),
                (-0.010, 0.074, 0.0082),
                (-0.029, 0.060, 0.0072),
            ):
                MeshBuilder.add_curved_tube(
                    bm_hand,
                    [
                        (sh_x, fy_off, wr_z - 0.084),
                        (sh_x - sx * 0.006, fy_off, wr_z - 0.084 - f_len * 0.45),
                        (sh_x - sx * (0.014 + grip_curl), fy_off, wr_z - 0.084 - f_len * 0.90),
                    ],
                    [(f_rad, f_rad), (f_rad * 0.9, f_rad * 0.9), (f_rad * 0.72, f_rad * 0.72)],
                    n_segs=8,
                )
            self._make_rigid_part(f"Hand.{side}", bm_hand, f"Hand.{side}", skin_mat, subsurf=1)

        # 4. Tailored Pelvis Seat + Continuous Skinned Trousers + Oxford Shoes (Z=0.000m)
        bm_pelv = bmesh.new()
        pelv_rings = [
            MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.855), 0.162, 0.110, 28, power=2.2),
            MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.925), 0.166, 0.114, 28, power=2.2),
            MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.985), 0.160, 0.112, 28, power=2.2),
        ]
        MeshBuilder.add_loft(bm_pelv, pelv_rings)
        self._make_rigid_part("PelvisTrousers", bm_pelv, "Pelvis", trouser_mat, subsurf=1)

        for side, sx in (("L", -1.0), ("R", 1.0)):
            hp_x = sx * self.X_HIP
            leg_stations = [
                (self.Z_HIP + 0.02, 0.072, 0.084),
                (self.Z_HIP - 0.05, 0.076, 0.088),
                (0.76,              0.074, 0.084),
                (0.62,              0.067, 0.074),
                (self.Z_KNEE + 0.04, 0.062, 0.066),
                (self.Z_KNEE,       0.060, 0.064),
                (self.Z_KNEE - 0.04, 0.061, 0.065),
                (0.34,              0.062, 0.066),
                (0.20,              0.054, 0.058),
                (self.Z_ANKLE - 0.012, 0.049, 0.052),
            ]
            bm_leg = bmesh.new()
            leg_rings = [MeshBuilder.make_superellipse_ring((hp_x, 0.0, lz), rx, ry, 24, power=2.1) for (lz, rx, ry) in leg_stations]
            MeshBuilder.add_loft(bm_leg, leg_rings)
            leg_obj = MeshBuilder.link_object(f"{self.name}_Leg.{side}", bm_leg, self.col, material=trouser_mat, smooth=True, subsurf_levels=1)

            pl_w, th_w, sh_w = [], [], []
            for v in leg_obj.data.vertices:
                z = v.co.z
                if z > self.Z_HIP - 0.01:
                    t = min(1.0, max(0.0, (self.Z_HIP + 0.03 - z) / 0.04))
                    pl_w.append((v.index, 1.0 - t))
                    th_w.append((v.index, t))
                elif z > self.Z_KNEE + 0.05:
                    th_w.append((v.index, 1.0))
                elif z > self.Z_KNEE - 0.05:
                    t = (self.Z_KNEE + 0.05 - z) / 0.10
                    th_w.append((v.index, 1.0 - t))
                    sh_w.append((v.index, t))
                else:
                    sh_w.append((v.index, 1.0))
            self._bind_object(leg_obj, [("Pelvis", pl_w), (f"Thigh.{side}", th_w), (f"Shin.{side}", sh_w)])

            bm_ank = bmesh.new()
            MeshBuilder.add_uv_sphere(bm_ank, (hp_x, 0.0, self.Z_ANKLE - 0.015), (0.032, 0.035, 0.025), 16, 10)
            self._make_rigid_part(f"Ankle.{side}", bm_ank, f"Foot.{side}", joint_mat)

            bm_shoe = bmesh.new()
            sole_pts = [
                (hp_x, -0.045, 0.011), (hp_x, 0.015, 0.011), (hp_x, 0.085, 0.009),
                (hp_x, 0.165, 0.009), (hp_x, 0.215, 0.012),
            ]
            sole_rads = [(0.042, 0.011), (0.043, 0.011), (0.040, 0.008), (0.045, 0.008), (0.026, 0.006)]
            MeshBuilder.add_curved_tube(bm_shoe, sole_pts, sole_rads, n_segs=14, up_hint=(0.0, 0.0, 1.0))
            upper_pts = [
                (hp_x, -0.040, 0.048), (hp_x, 0.005, 0.054), (hp_x, 0.065, 0.044),
                (hp_x, 0.135, 0.031), (hp_x, 0.195, 0.022), (hp_x, 0.214, 0.016),
            ]
            upper_rads = [(0.038, 0.033), (0.042, 0.040), (0.042, 0.031), (0.043, 0.022), (0.028, 0.014), (0.014, 0.008)]
            MeshBuilder.add_curved_tube(bm_shoe, upper_pts, upper_rads, n_segs=18, up_hint=(0.0, 0.0, 1.0))
            self._make_rigid_part(f"Shoe.{side}", bm_shoe, f"Foot.{side}", shoe_mat, subsurf=1)

        # 5. Accessories
        if self.outfit.sunglasses:
            bm_sg = bmesh.new()
            sg_mat = self.mats.tinted_glass("MannequinAviators", (0.01, 0.015, 0.02))
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_sg, (sx * 0.034, 0.106, 1.700), (0.052, 0.008, 0.032), rot_euler=(math.radians(6), sx * math.radians(-5), sx * math.radians(-8)))
                MeshBuilder.add_curved_tube(
                    bm_sg,
                    [(sx * 0.060, 0.102, 1.710), (sx * 0.080, 0.062, 1.710), (sx * 0.081, 0.005, 1.706)],
                    [(0.003, 0.003)] * 3,
                    n_segs=6,
                    up_hint=(0.0, 0.0, 1.0),
                )
            MeshBuilder.add_box(bm_sg, (0.0, 0.111, 1.714), (0.078, 0.006, 0.004))
            MeshBuilder.add_box(bm_sg, (0.0, 0.110, 1.705), (0.026, 0.006, 0.003))
            self._make_rigid_part("Sunglasses", bm_sg, "Head", sg_mat, bevel_width=0.003)

        if self.outfit.hat == "fedora":
            bm_hat = bmesh.new()
            hat_mat = self.mats.fabric(f"{self.name}_Fedora", self.outfit.hat_color, roughness=0.80)
            fed_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.750), 0.155, 0.184, 32, tilt_x_deg=-5),
                MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.758), 0.152, 0.180, 32, tilt_x_deg=-5),
                MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.764), 0.084, 0.102, 32, tilt_x_deg=-5),
                MeshBuilder.make_superellipse_ring((0.0, 0.006, 1.816), 0.078, 0.095, 32, tilt_x_deg=-5, pinch_front=0.22),
                MeshBuilder.make_superellipse_ring((0.0, 0.004, 1.852), 0.062, 0.082, 32, tilt_x_deg=-5, pinch_front=0.28),
            ]
            MeshBuilder.add_loft(bm_hat, fed_rings)
            self._make_rigid_part("Fedora", bm_hat, "Head", hat_mat, subsurf=1)
            bm_band = bmesh.new()
            band_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.763), 0.086, 0.104, 32, tilt_x_deg=-5),
                MeshBuilder.make_superellipse_ring((0.0, 0.007, 1.785), 0.085, 0.103, 32, tilt_x_deg=-5),
            ]
            MeshBuilder.add_loft(bm_band, band_rings)
            self._make_rigid_part("FedoraBand", bm_band, "Head", joint_mat)

        elif self.outfit.hat == "pilot_cap":
            bm_cap = bmesh.new()
            cap_mat = self.mats.fabric(f"{self.name}_PilotCapWhite", self.outfit.hat_color, roughness=0.55)
            cap_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.006, 1.748), 0.085, 0.102, 32, tilt_x_deg=-6),
                MeshBuilder.make_superellipse_ring((0.0, 0.012, 1.785), 0.088, 0.105, 32, tilt_x_deg=-6),
                MeshBuilder.make_superellipse_ring((0.0, 0.020, 1.828), 0.108, 0.125, 32, tilt_x_deg=-6),
                MeshBuilder.make_superellipse_ring((0.0, 0.022, 1.848), 0.086, 0.104, 32, tilt_x_deg=-6),
            ]
            MeshBuilder.add_loft(bm_cap, cap_rings)
            self._make_rigid_part("PilotCap", bm_cap, "Head", cap_mat, subsurf=1)

            bm_pband = bmesh.new()
            pb_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.007, 1.750), 0.087, 0.104, 32, tilt_x_deg=-6),
                MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.780), 0.089, 0.106, 32, tilt_x_deg=-6),
            ]
            MeshBuilder.add_loft(bm_pband, pb_rings)
            self._make_rigid_part("PilotCapBand", bm_pband, "Head", self.mats.fabric(f"{self.name}_CapBandNavy", (0.04, 0.06, 0.14)))

            bm_vis = bmesh.new()
            vis_pts = []
            for k in range(11):
                a = math.radians(-68 + k * 13.6)
                vx = 0.086 * math.sin(a)
                vy = 0.010 + 0.118 * math.cos(a)
                vis_pts.append((vx, vy, 1.742))
            vis_rads = [(0.026, 0.005) if 2 <= k <= 8 else (0.012, 0.004) for k in range(11)]
            MeshBuilder.add_curved_tube(bm_vis, vis_pts, vis_rads, n_segs=8, up_hint=(0.0, 0.0, 1.0))
            self._make_rigid_part("PilotVisor", bm_vis, "Head", self.mats.leather("PatentVisor", (0.02, 0.02, 0.025)), subsurf=1)

            bm_emb = bmesh.new()
            MeshBuilder.add_uv_sphere(bm_emb, (0.0, 0.112, 1.798), (0.024, 0.007, 0.016), 14, 10)
            self._make_rigid_part("PilotEmblem", bm_emb, "Head", self.mats.gold_trim())

        if self.outfit.briefcase:
            sh_x = self.X_SHOULDER
            hand_z = self.Z_SHOULDER - self.L_UPPER_ARM - self.L_FOREARM - 0.105
            bm_bc = bmesh.new()
            MeshBuilder.add_box(bm_bc, (sh_x - 0.010, 0.005, hand_z - 0.185), (0.095, 0.43, 0.30))
            self._make_rigid_part(
                "Briefcase",
                bm_bc,
                "Hand.R",
                self.mats.get_pbr("BrushedSilverCase", (0.64, 0.68, 0.74, 1.0), roughness=0.24, metallic=0.88),
                bevel_width=0.010,
            )
            bm_bch = bmesh.new()
            MeshBuilder.add_curved_tube(
                bm_bch,
                [(sh_x - 0.010, -0.065, hand_z - 0.036), (sh_x - 0.010, -0.045, hand_z - 0.002), (sh_x - 0.010, 0.055, hand_z - 0.002), (sh_x - 0.010, 0.075, hand_z - 0.036)],
                [(0.010, 0.010)] * 4,
                n_segs=8,
            )
            for sy in (-0.11, 0.12):
                MeshBuilder.add_box(bm_bch, (sh_x - 0.010, sy, hand_z - 0.034), (0.102, 0.028, 0.018))
            self._make_rigid_part("BriefcaseTrim", bm_bch, "Hand.R", self.mats.chrome(), bevel_width=0.002)

    @staticmethod
    def _walk_leg_kinematics(phase: float, amp: float = 0.35, max_amp: float = 0.35) -> Tuple[float, float, float]:
        """C0-continuous swing/stance leg kinematics with heel-strike & toe-off roll."""
        ph = phase % (2.0 * math.pi)
        scale = amp / max(1e-6, max_amp)
        if ph < math.pi:
            u = ph / math.pi
            s = u * u * (3.0 - 2.0 * u)
            th = -amp + 2.0 * amp * s
            kn = 0.72 * scale * math.sin(math.pi * u)
            target_world = (0.26 * (1.0 - s) - 0.20 * s) * scale
            fp = target_world - (th - kn)
        else:
            u = (ph - math.pi) / math.pi
            th = math.asin(max(-0.99, min(0.99, math.sin(amp) * (1.0 - 2.0 * u))))
            kn = 0.04 * scale * math.sin(math.pi * u)
            if u < 0.20:
                t_f = u / 0.20
                t_s = t_f * t_f * (3.0 - 2.0 * t_f)
                target_world = -0.20 * (1.0 - t_s) * scale
            elif u < 0.72:
                target_world = 0.0
            else:
                t_f = (u - 0.72) / 0.28
                t_s = t_f * t_f * (3.0 - 2.0 * t_f)
                target_world = 0.26 * t_s * scale
            fp = target_world - (th - kn)
        return th, kn, fp

    @classmethod
    def _foot_sole_min_z(cls, th: float, kn: float, fp: float) -> float:
        thigh_len = cls.Z_HIP - cls.Z_KNEE
        shin_len = cls.Z_KNEE - cls.Z_ANKLE
        ank_z = cls.Z_HIP - thigh_len * math.cos(th) - shin_len * math.cos(th - kn)
        world_pitch = th - kn + fp
        heel_z = ank_z - (-0.045) * math.sin(world_pitch) - cls.Z_ANKLE * math.cos(world_pitch)
        toe_z = ank_z - 0.215 * math.sin(world_pitch) - cls.Z_ANKLE * math.cos(world_pitch)
        return min(heel_z, toe_z)

    def animate_walk_then_talk(
        self,
        start_pos: Tuple[float, float, float],
        end_pos: Tuple[float, float, float],
        walk_frames: Tuple[int, int],
        total_frames: int,
        talk_yaw_deg: Optional[float] = None,
        head_look_yaw_deg: float = 0.0,
        step_sample: int = 3,
    ) -> None:
        p0 = Vector(start_pos)
        p1 = Vector(end_pos)
        delta = p1 - p0
        total_dist = delta.length
        walk_yaw = math.atan2(-delta.x, delta.y)
        final_yaw = math.radians(talk_yaw_deg) if talk_yaw_deg is not None else walk_yaw

        f_start, f_end = walk_frames
        thigh_len = self.Z_HIP - self.Z_KNEE
        shin_len = self.Z_KNEE - self.Z_ANKLE
        amp = 0.35
        step_len = 2.0 * (thigh_len + shin_len) * math.sin(amp)
        rad_per_meter = math.pi / step_len

        pb = self.armature_obj.pose.bones
        for b in pb:
            b.rotation_mode = "XYZ"

        frames = list(range(1, total_frames + 1, step_sample))
        if frames[-1] != total_frames:
            frames.append(total_frames)

        for f in frames:
            if f <= f_start:
                wu = 0.0
            elif f >= f_end:
                wu = 1.0
            else:
                t = (f - f_start) / max(1, (f_end - f_start))
                wu = t * t * (3.0 - 2.0 * t)

            dist_traveled = wu * total_dist
            blend_start = max(0.0, min(1.0, (f - f_start) / 16.0))
            blend_start = blend_start * blend_start * (3.0 - 2.0 * blend_start)
            blend_stop = 1.0
            if f > f_end - 22:
                blend_stop = max(0.0, min(1.0, (f_end - f) / 22.0))
                blend_stop = blend_stop * blend_stop * (3.0 - 2.0 * blend_stop)
            stride_env = blend_start * blend_stop

            cur_pos = p0.lerp(p1, wu)
            yaw_blend = max(0.0, min(1.0, (f - (f_end - 20)) / 36.0))
            yaw_blend = yaw_blend * yaw_blend * (3.0 - 2.0 * yaw_blend)
            dyaw = (final_yaw - walk_yaw + math.pi) % (2.0 * math.pi) - math.pi
            cur_yaw = walk_yaw + dyaw * yaw_blend

            self.armature_obj.location = cur_pos
            self.armature_obj.rotation_euler = (0.0, 0.0, cur_yaw)
            self.armature_obj.keyframe_insert("location", frame=f)
            self.armature_obj.keyframe_insert("rotation_euler", frame=f)

            phase = dist_traveled * rad_per_meter
            th_l, kn_l, fp_l = self._walk_leg_kinematics(phase, amp * stride_env, amp)
            th_r, kn_r, fp_r = self._walk_leg_kinematics(phase + math.pi, amp * stride_env, amp)

            min_l = self._foot_sole_min_z(th_l, kn_l, fp_l)
            min_r = self._foot_sole_min_z(th_r, kn_r, fp_r)
            dz = -min(min_l, min_r)

            pb["Root"].location = (0.0, 0.0, dz)
            pb["Root"].keyframe_insert("location", frame=f)

            sway = math.sin(phase) * 0.04 * stride_env
            pb["Pelvis"].rotation_euler = (0.0, sway, 0.0)
            pb["Spine"].rotation_euler = (0.04 * stride_env, -sway * 0.8, 0.0)
            pb["Chest"].rotation_euler = (0.03 * stride_env, -sway * 0.6, 0.0)

            talk_t = max(0.0, (f - f_end) / 24.0)
            nod = 0.05 * math.sin(talk_t * 2.1) * (1.0 - blend_stop)
            glance = math.radians(head_look_yaw_deg) * (0.4 + 0.6 * (1.0 - blend_stop))
            pb["Head"].rotation_euler = (nod, glance, 0.0)

            pb["Thigh.L"].rotation_euler = (th_l, 0.0, 0.0)
            pb["Shin.L"].rotation_euler = (-kn_l, 0.0, 0.0)
            pb["Foot.L"].rotation_euler = (fp_l, 0.0, 0.0)

            pb["Thigh.R"].rotation_euler = (th_r, 0.0, 0.0)
            pb["Shin.R"].rotation_euler = (-kn_r, 0.0, 0.0)
            pb["Foot.R"].rotation_euler = (fp_r, 0.0, 0.0)

            arm_swing_l = -0.28 * math.sin(phase) * stride_env
            gesture_l = (0.30 + 0.15 * math.sin(talk_t * 1.8)) * (1.0 - blend_stop)
            pb["UpperArm.L"].rotation_euler = (arm_swing_l + gesture_l * 0.45, 0.0, 0.07)
            pb["Forearm.L"].rotation_euler = (0.20 + gesture_l * 1.35, 0.0, 0.0)
            pb["Hand.L"].rotation_euler = (0.0, 0.0, -0.14 * (1.0 - blend_stop))

            abduct_r = -0.11 if self.outfit.briefcase else -0.07
            pb["UpperArm.R"].rotation_euler = (0.06 if self.outfit.briefcase else -arm_swing_l, 0.0, abduct_r)
            pb["Forearm.R"].rotation_euler = (0.14, 0.0, 0.0)
            pb["Hand.R"].rotation_euler = (-0.06, 0.0, 0.0)

            for bname in (
                "Pelvis", "Spine", "Chest", "Head", "Thigh.L", "Shin.L", "Foot.L",
                "Thigh.R", "Shin.R", "Foot.R", "UpperArm.L", "Forearm.L", "Hand.L",
                "UpperArm.R", "Forearm.R", "Hand.R",
            ):
                pb[bname].keyframe_insert("rotation_euler", frame=f)

    def animate_idle_converse(
        self,
        total_frames: int,
        phase_offset: float = 0.0,
        gesture_arm: str = "R",
        head_turn_deg: float = 0.0,
        step_sample: int = 4,
    ) -> None:
        pb = self.armature_obj.pose.bones
        for b in pb:
            b.rotation_mode = "XYZ"

        frames = list(range(1, total_frames + 1, step_sample))
        if frames[-1] != total_frames:
            frames.append(total_frames)

        for f in frames:
            t = (f - 1) / 24.0 + phase_offset
            breath = math.sin(t * 1.4)
            sway = math.sin(t * 0.65)

            pb["Root"].location = (0.0, 0.0, 0.0)
            pb["Root"].keyframe_insert("location", frame=f)

            pb["Pelvis"].rotation_euler = (0.0, 0.025 * sway, 0.02 * sway)
            pb["Spine"].rotation_euler = (0.02 * breath, -0.02 * sway, 0.0)
            pb["Chest"].rotation_euler = (0.025 * breath, 0.0, 0.0)
            pb["Head"].rotation_euler = (
                0.04 * math.sin(t * 1.1),
                math.radians(head_turn_deg) + 0.08 * math.sin(t * 0.55),
                0.03 * sway,
            )

            pb["Thigh.L"].rotation_euler = (-0.02, 0.0, 0.03)
            pb["Thigh.R"].rotation_euler = (0.02, 0.0, -0.03)
            pb["Shin.L"].rotation_euler = (-0.02, 0.0, 0.0)
            pb["Shin.R"].rotation_euler = (-0.02, 0.0, 0.0)

            g_wave = 0.5 + 0.5 * math.sin(t * 1.6)
            for side, sx in (("L", -1.0), ("R", 1.0)):
                abduct = -sx * (0.11 if (side == "R" and self.outfit.briefcase) else 0.08)
                if side == gesture_arm:
                    pb[f"UpperArm.{side}"].rotation_euler = (0.18 + 0.16 * g_wave, 0.0, abduct)
                    pb[f"Forearm.{side}"].rotation_euler = (0.55 + 0.35 * math.sin(t * 2.1), 0.0, 0.0)
                    pb[f"Hand.{side}"].rotation_euler = (0.0, -sx * 0.25, 0.12 * math.sin(t * 2.1))
                else:
                    pb[f"UpperArm.{side}"].rotation_euler = (0.04 * sway, 0.0, abduct)
                    pb[f"Forearm.{side}"].rotation_euler = (0.20 + 0.04 * breath, 0.0, 0.0)
                    pb[f"Hand.{side}"].rotation_euler = (0.0, 0.0, 0.0)

            for bname in (
                "Pelvis", "Spine", "Chest", "Head", "Thigh.L", "Thigh.R", "Shin.L", "Shin.R",
                "UpperArm.L", "Forearm.L", "Hand.L", "UpperArm.R", "Forearm.R", "Hand.R",
            ):
                pb[bname].keyframe_insert("rotation_euler", frame=f)


# ==============================================================================
# 5. VEHICLE ASSET BUILDERS (PRIVATE JET W/ AIRSTAIRS & LUXURY FASTBACK SEDAN)
# ==============================================================================


@dataclass
class JetSpec:
    livery_primary: Tuple[float, float, float] = (0.86, 0.88, 0.92)
    livery_stripe: Tuple[float, float, float] = (0.06, 0.14, 0.28)
    interior_glow: Tuple[float, float, float] = (1.0, 0.68, 0.32)
    wing_span: float = 15.0
    fuselage_radius: float = 1.08
    cabin_glow_strength: float = 5.5


class JetBuilder:
    """
    Sleek Executive Private Jet with flush 4-pane Gulfstream cockpit windshield,
    conforming livery cheatline, warm-lit curved cabin doorway, aligned
    deployed airstairs + chrome handrails, cambered wings & turbofans.
    """

    @staticmethod
    def _interp_fuselage(stations: Sequence[Tuple[float, float, float]], y: float) -> Tuple[float, float]:
        if y <= stations[0][0]:
            return stations[0][1], stations[0][2]
        if y >= stations[-1][0]:
            return stations[-1][1], stations[-1][2]
        for i in range(len(stations) - 1):
            y0, r0, z0 = stations[i]
            y1, r1, z1 = stations[i + 1]
            if y0 <= y <= y1:
                t = (y - y0) / max(1e-6, (y1 - y0))
                return r0 * (1.0 - t) + r1 * t, z0 * (1.0 - t) + z1 * t
        return stations[-1][1], stations[-1][2]

    @staticmethod
    def build(
        name: str,
        spec: JetSpec,
        mats: MaterialLibrary,
        collection: bpy.types.Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> bpy.types.Object:
        root = bpy.data.objects.new(name, None)
        collection.objects.link(root)
        root.location = location
        root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))

        hull_mat = mats.car_paint(f"{name}_Hull", spec.livery_primary)
        stripe_mat = mats.car_paint(f"{name}_Stripe", spec.livery_stripe)
        glass_mat = mats.tinted_glass(f"{name}_CockpitGlass", (0.015, 0.028, 0.048))
        glow_mat = mats.emissive(f"{name}_CabinGlow", spec.interior_glow, strength=spec.cabin_glow_strength)
        chrome_mat = mats.chrome()
        dark_metal = mats.gunmetal_joint()
        tire_mat = mats.rubber_tire()

        def attach(obj: bpy.types.Object) -> bpy.types.Object:
            obj.parent = root
            return obj

        zc = 1.74
        r = spec.fuselage_radius
        fus_stations = [
            (-7.3, 0.06, zc + 0.38),
            (-6.2, 0.32, zc + 0.24),
            (-4.2, 0.72, zc + 0.10),
            (-1.8, 1.03, zc + 0.02),
            ( 1.2, r,    zc),
            ( 4.2, r,    zc),
            ( 5.4, 0.96, zc - 0.03),
            ( 6.3, 0.72, zc - 0.10),
            ( 7.2, 0.38, zc - 0.22),
            ( 8.1, 0.06, zc - 0.34),
        ]
        bm_fus = bmesh.new()
        rings = [MeshBuilder.make_superellipse_ring((0.0, y, z), rad, rad * 1.03, 36, power=2.05, axis="Y") for (y, rad, z) in fus_stations]
        MeshBuilder.add_loft(bm_fus, rings)
        attach(MeshBuilder.link_object(f"{name}_Fuselage", bm_fus, collection, material=hull_mat, smooth=True, subsurf_levels=1))

        # Conforming Livery Cheatline hugging exact interpolated hull radius
        bm_str = bmesh.new()
        cheat_ys = (-5.2, -3.6, -1.8, 0.2, 2.2, 4.2, 5.4, 6.3, 7.1)
        for sx in (-1.0, 1.0):
            pts = []
            for cy in cheat_ys:
                cr, cz = JetBuilder._interp_fuselage(fus_stations, cy)
                pts.append((sx * cr * 0.992, cy, cz - cr * 0.16))
            MeshBuilder.add_curved_tube(bm_str, pts, [(0.018, 0.055)] * len(pts), n_segs=8, up_hint=(0.0, 0.0, 1.0))
        attach(MeshBuilder.link_object(f"{name}_Cheatline", bm_str, collection, material=stripe_mat))

        # Flush 4-Pane Gulfstream Cockpit Windshield conforming tightly onto nose curve
        bm_cockpit = bmesh.new()
        bm_ck_frame = bmesh.new()
        pane_arcs = ((42.0, 64.0), (67.0, 88.0), (92.0, 113.0), (116.0, 138.0))
        y_ck_front, y_ck_rear = 6.28, 5.48
        for a0, a1 in pane_arcs:
            pane_rings = []
            for y_ck in (y_ck_rear, 5.88, y_ck_front):
                r_ck, z_ck = JetBuilder._interp_fuselage(fus_stations, y_ck)
                r_fit = r_ck * 1.008
                arc = []
                for s in range(6):
                    ang = math.radians(a0 + (a1 - a0) * (s / 5.0))
                    arc.append((r_fit * math.cos(ang), y_ck, z_ck + r_fit * 1.03 * math.sin(ang)))
                pane_rings.append(arc)
            MeshBuilder.add_loft(bm_cockpit, pane_rings, cap_start=False, cap_end=False, closed_ring=False)

        for face in bm_cockpit.faces:
            fc = face.calc_center_median()
            _, z_c = JetBuilder._interp_fuselage(fus_stations, fc.y)
            radial = Vector((fc.x, 0.0, fc.z - z_c))
            if radial.length > 1e-5 and face.normal.dot(radial) < 0.0:
                face.normal_flip()

        for a_m in (40.5, 65.5, 90.0, 114.5, 139.5):
            m_pts = []
            for y_ck in (5.45, 5.88, 6.32):
                r_ck, z_ck = JetBuilder._interp_fuselage(fus_stations, y_ck)
                r_fit = r_ck * 1.004
                ang = math.radians(a_m)
                m_pts.append((r_fit * math.cos(ang), y_ck, z_ck + r_fit * 1.03 * math.sin(ang)))
            MeshBuilder.add_curved_tube(bm_ck_frame, m_pts, [(0.015, 0.015)] * 3, n_segs=6)
        for y_ck in (5.45, 6.32):
            r_ck, z_ck = JetBuilder._interp_fuselage(fus_stations, y_ck)
            r_fit = r_ck * 1.004
            rim_pts = []
            for s in range(11):
                ang = math.radians(40.5 + s * 9.9)
                rim_pts.append((r_fit * math.cos(ang), y_ck, z_ck + r_fit * 1.03 * math.sin(ang)))
            MeshBuilder.add_curved_tube(bm_ck_frame, rim_pts, [(0.015, 0.015)] * 11, n_segs=6)
        attach(MeshBuilder.link_object(f"{name}_CockpitWindows", bm_cockpit, collection, material=glass_mat, smooth=True, recalc_normals=False))
        attach(MeshBuilder.link_object(f"{name}_CockpitMullions", bm_ck_frame, collection, material=dark_metal))

        # Warm-lit Cabin Oval Windows (6 per side)
        bm_win_frame = bmesh.new()
        bm_win_glow = bmesh.new()
        for sx in (-1.0, 1.0):
            for wy in (3.55, 2.68, 1.81, 0.94, 0.07, -0.80):
                MeshBuilder.add_uv_sphere(bm_win_frame, (sx * (r - 0.01), wy, zc + 0.12), (0.035, 0.20, 0.14), 16, 10)
                MeshBuilder.add_uv_sphere(bm_win_glow, (sx * (r + 0.012), wy, zc + 0.12), (0.020, 0.16, 0.105), 16, 10)
        attach(MeshBuilder.link_object(f"{name}_WindowFrames", bm_win_frame, collection, material=dark_metal))
        attach(MeshBuilder.link_object(f"{name}_CabinWindows", bm_win_glow, collection, material=glow_mat))

        # Warm-Lit Curved Cabin Entry Doorway conforming cleanly to port hull surface
        bm_door_frame = bmesh.new()
        bm_door_glow = bmesh.new()
        door_ys = (4.10, 4.45, 4.80)
        door_angs = (162.0, 178.0, 195.0, 212.0)

        door_rings = []
        for dy in door_ys:
            dr, dz = JetBuilder._interp_fuselage(fus_stations, dy)
            dr_fit = dr * 1.008
            arc = []
            for da in door_angs:
                rad_a = math.radians(da)
                arc.append((dr_fit * math.cos(rad_a), dy, dz + dr_fit * 1.03 * math.sin(rad_a)))
            door_rings.append(arc)
        MeshBuilder.add_loft(bm_door_glow, door_rings, cap_start=False, cap_end=False, closed_ring=False)
        for face in bm_door_glow.faces:
            fc = face.calc_center_median()
            _, z_c = JetBuilder._interp_fuselage(fus_stations, fc.y)
            radial = Vector((fc.x, 0.0, fc.z - z_c))
            if radial.length > 1e-5 and face.normal.dot(radial) < 0.0:
                face.normal_flip()
        attach(MeshBuilder.link_object(f"{name}_CabinDoorGlow", bm_door_glow, collection, material=glow_mat, smooth=True, recalc_normals=False))

        for dy in (4.09, 4.81):
            dr, dz = JetBuilder._interp_fuselage(fus_stations, dy)
            dr_fit = dr * 1.012
            jamb_pts = []
            for s in range(5):
                rad_a = math.radians(161.0 + s * (52.0 / 4.0))
                jamb_pts.append((dr_fit * math.cos(rad_a), dy, dz + dr_fit * 1.03 * math.sin(rad_a)))
            MeshBuilder.add_curved_tube(bm_door_frame, jamb_pts, [(0.022, 0.022)] * 5, n_segs=8)
        for da in (161.0, 213.0):
            hdr_pts = []
            for dy in (4.09, 4.45, 4.81):
                dr, dz = JetBuilder._interp_fuselage(fus_stations, dy)
                dr_fit = dr * 1.012
                rad_a = math.radians(da)
                hdr_pts.append((dr_fit * math.cos(rad_a), dy, dz + dr_fit * 1.03 * math.sin(rad_a)))
            MeshBuilder.add_curved_tube(bm_door_frame, hdr_pts, [(0.022, 0.022)] * 3, n_segs=8)
        attach(MeshBuilder.link_object(f"{name}_DoorFrame", bm_door_frame, collection, material=dark_metal))

        # Deployed Airstairs + Chrome Handrails
        bm_stairs = bmesh.new()
        bm_rails = bmesh.new()
        for s_idx in range(6):
            u = s_idx / 5.0
            sx_pos = -1.12 - u * 1.14
            sz_pos = 1.02 - u * 0.99
            MeshBuilder.add_box(bm_stairs, (sx_pos, 4.45, sz_pos), (0.26, 0.64, 0.05))
        for sy in (4.11, 4.79):
            MeshBuilder.add_curved_tube(
                bm_stairs,
                [(-1.06, sy, 1.08), (-2.26, sy, 0.04)],
                [(0.050, 0.024), (0.050, 0.024)],
                n_segs=8,
                up_hint=(0.0, 1.0, 0.0),
            )
            MeshBuilder.add_curved_tube(
                bm_rails,
                [(-1.04, sy, 1.72), (-2.26, sy, 0.72), (-2.26, sy, 0.05)],
                [(0.017, 0.017)] * 3,
                n_segs=8,
            )
        attach(MeshBuilder.link_object(f"{name}_Airstairs", bm_stairs, collection, material=hull_mat, bevel_width=0.006))
        attach(MeshBuilder.link_object(f"{name}_AirstairRails", bm_rails, collection, material=chrome_mat))

        # Cambered Swept Wings + Winglets
        bm_wing = bmesh.new()
        half_span = spec.wing_span * 0.5
        for sx in (-1.0, 1.0):
            def airfoil_ring(x: float, y_le: float, chord: float, thick: float, z: float, cant_deg: float = 0.0):
                pts = []
                for u, zc_u in ((0.0, 0.0), (0.15, 0.55), (0.38, 0.65), (0.68, 0.42), (1.0, 0.04)):
                    pts.append((0.0, -u * chord, zc_u * thick))
                for u, zc_l in ((0.68, -0.22), (0.38, -0.32), (0.15, -0.28)):
                    pts.append((0.0, -u * chord, zc_l * thick))
                ca, sa = math.cos(math.radians(cant_deg)), math.sin(math.radians(cant_deg))
                return [(x - lz * sa * sx, y_le + ly, z + lz * ca) for (_, ly, lz) in pts]

            w_rings = [
                airfoil_ring(sx * 0.72, 1.35, 3.05, 0.44, 0.96),
                airfoil_ring(sx * 2.80, 0.35, 2.25, 0.32, 1.12),
                airfoil_ring(sx * (half_span - 0.35), -1.85, 1.15, 0.16, 1.46),
                airfoil_ring(sx * half_span, -2.18, 0.95, 0.12, 1.60, cant_deg=35.0),
                airfoil_ring(sx * (half_span + 0.18), -2.65, 0.56, 0.08, 2.38, cant_deg=76.0),
            ]
            MeshBuilder.add_loft(bm_wing, w_rings)
            for fx, fy, fz in ((2.4, -1.25, 0.95), (4.2, -1.85, 1.08)):
                MeshBuilder.add_box(bm_wing, (sx * fx, fy, fz), (0.16, 1.15, 0.16), rot_euler=(0, 0, sx * math.radians(-12)))
        attach(MeshBuilder.link_object(f"{name}_Wings", bm_wing, collection, material=hull_mat, smooth=True, bevel_width=0.01))

        for l_name, lx, ly, lz, l_rgb in (
            ("NavPort", -half_span - 0.18, -2.65, 2.38, (1.0, 0.08, 0.08)),
            ("NavStbd",  half_span + 0.18, -2.65, 2.38, (0.08, 1.0, 0.25)),
            ("TaxiLight", 0.0, 5.33, 0.56, (1.0, 0.95, 0.85)),
        ):
            bm_nav = bmesh.new()
            MeshBuilder.add_uv_sphere(bm_nav, (lx, ly, lz), (0.06, 0.09, 0.05), 12, 8)
            attach(MeshBuilder.link_object(f"{name}_{l_name}", bm_nav, collection, material=mats.emissive(f"{name}_{l_name}Mat", l_rgb, 8.0)))

        # Swept T-Tail
        bm_tail = bmesh.new()
        vfin = [
            [(0.0, -3.5, zc + 0.72), (-0.16, -5.6, zc + 0.62), (0.0, -6.5, zc + 0.60), (0.16, -5.6, zc + 0.62)],
            [(0.0, -5.8, zc + 2.95), (-0.11, -6.9, zc + 2.95), (0.0, -7.5, zc + 2.95), (0.11, -6.9, zc + 2.95)],
        ]
        MeshBuilder.add_loft(bm_tail, vfin)
        for sx in (-1.0, 1.0):
            htail = [
                [(0.0, -5.9, zc + 2.94), (0.0, -6.6, zc + 3.04), (0.0, -7.45, zc + 2.94), (0.0, -6.6, zc + 2.86)],
                [(sx * 2.45, -7.05, zc + 2.88), (sx * 2.45, -7.40, zc + 2.94), (sx * 2.45, -7.75, zc + 2.88), (sx * 2.45, -7.40, zc + 2.83)],
            ]
            MeshBuilder.add_loft(bm_tail, htail)
        attach(MeshBuilder.link_object(f"{name}_Tail", bm_tail, collection, material=stripe_mat, smooth=True, bevel_width=0.015))

        # Twin Rear-Mounted Turbofan Engines
        bm_eng, bm_lip, bm_fan = bmesh.new(), bmesh.new(), bmesh.new()
        for sx in (-1.0, 1.0):
            ex, ez = sx * 1.48, zc + 0.28
            MeshBuilder.add_box(bm_eng, (sx * 1.05, -3.55, zc + 0.16), (0.85, 1.65, 0.16), rot_euler=(0, sx * math.radians(-12), 0))
            nac_rings = [
                MeshBuilder.make_superellipse_ring((ex, -5.15, ez), 0.24, 0.24, 28, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -4.40, ez), 0.44, 0.44, 28, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -3.20, ez), 0.48, 0.48, 28, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -2.35, ez), 0.44, 0.44, 28, axis="Y"),
            ]
            MeshBuilder.add_loft(bm_eng, nac_rings)
            lip_rings = [
                MeshBuilder.make_superellipse_ring((ex, -2.38, ez), 0.445, 0.445, 28, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -2.20, ez), 0.420, 0.420, 28, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -2.35, ez), 0.365, 0.365, 28, axis="Y"),
            ]
            MeshBuilder.add_loft(bm_lip, lip_rings, cap_start=False, cap_end=False)
            MeshBuilder.add_uv_sphere(bm_fan, (ex, -2.46, ez), (0.36, 0.06, 0.36), 24, 10)
            MeshBuilder.add_uv_sphere(bm_lip, (ex, -2.34, ez), (0.11, 0.18, 0.11), 18, 10)
        attach(MeshBuilder.link_object(f"{name}_EngineNacelles", bm_eng, collection, material=hull_mat, smooth=True, subsurf_levels=1))
        attach(MeshBuilder.link_object(f"{name}_EngineChrome", bm_lip, collection, material=chrome_mat, smooth=True))
        attach(MeshBuilder.link_object(f"{name}_EngineFans", bm_fan, collection, material=dark_metal, smooth=True))

        # Grounded Landing Gear (Z = 0.000m)
        bm_struts, bm_tires, bm_hubs = bmesh.new(), bmesh.new(), bmesh.new()

        def add_wheel(wx: float, wy: float, radius: float, width: float):
            t_rings = [
                MeshBuilder.make_superellipse_ring((wx - width * 0.5, wy, radius), radius, radius, 24, axis="X"),
                MeshBuilder.make_superellipse_ring((wx + width * 0.5, wy, radius), radius, radius, 24, axis="X"),
            ]
            MeshBuilder.add_loft(bm_tires, t_rings)
            h_rings = [
                MeshBuilder.make_superellipse_ring((wx - width * 0.52, wy, radius), radius * 0.52, radius * 0.52, 18, axis="X"),
                MeshBuilder.make_superellipse_ring((wx + width * 0.52, wy, radius), radius * 0.52, radius * 0.52, 18, axis="X"),
            ]
            MeshBuilder.add_loft(bm_hubs, h_rings)

        MeshBuilder.add_box(bm_struts, (0.0, 5.4, 0.58), (0.10, 0.10, 0.72), rot_euler=(math.radians(8), 0, 0))
        MeshBuilder.add_box(bm_struts, (0.0, 5.4, 0.21), (0.34, 0.06, 0.06))
        for sx in (-1.0, 1.0):
            add_wheel(sx * 0.14, 5.4, 0.21, 0.13)
        for sx in (-1.0, 1.0):
            gx = sx * 1.48
            MeshBuilder.add_box(bm_struts, (gx, -0.65, 0.70), (0.12, 0.12, 0.78))
            MeshBuilder.add_box(bm_struts, (gx, -0.65, 0.31), (0.48, 0.08, 0.08))
            for w_off in (-0.18, 0.18):
                add_wheel(gx + w_off, -0.65, 0.31, 0.18)

        attach(MeshBuilder.link_object(f"{name}_GearStruts", bm_struts, collection, material=chrome_mat, bevel_width=0.008))
        attach(MeshBuilder.link_object(f"{name}_GearTires", bm_tires, collection, material=tire_mat, smooth=True, bevel_width=0.015))
        attach(MeshBuilder.link_object(f"{name}_GearHubs", bm_hubs, collection, material=chrome_mat, smooth=True))

        return root


@dataclass
class CarSpec:
    paint_color: Tuple[float, float, float] = (0.18, 0.22, 0.29)
    headlight_color: Tuple[float, float, float] = (0.92, 0.96, 1.0)
    taillight_color: Tuple[float, float, float] = (1.0, 0.10, 0.08)
    headlight_strength: float = 9.0


class CarBuilder:
    """
    4.85m Sculpted Executive Fastback Coupe-Sedan with continuous fastback profile,
    wheel-arch cutouts, 10-spoke alloys, LED blades, and tires grounded at Z = 0.000m.
    """

    @staticmethod
    def build(
        name: str,
        spec: CarSpec,
        mats: MaterialLibrary,
        collection: bpy.types.Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> bpy.types.Object:
        root = bpy.data.objects.new(name, None)
        collection.objects.link(root)
        root.location = location
        root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))

        paint_mat = mats.car_paint(f"{name}_Paint", spec.paint_color)
        glass_mat = mats.tinted_glass(f"{name}_CabinGlass", (0.015, 0.024, 0.036))
        trim_mat = mats.gunmetal_joint()
        chrome_mat = mats.chrome()
        tire_mat = mats.rubber_tire()
        hl_mat = mats.emissive(f"{name}_Headlight", spec.headlight_color, spec.headlight_strength)
        tl_mat = mats.emissive(f"{name}_Taillight", spec.taillight_color, 7.0)

        def attach(obj: bpy.types.Object) -> bpy.types.Object:
            obj.parent = root
            return obj

        def arch_lift(y: float) -> float:
            for ay in (1.42, -1.42):
                d = abs(y - ay)
                if d < 0.42:
                    return 0.25 * math.cos(0.5 * math.pi * (d / 0.42))
            return 0.0

        body_stations = [
            (-2.40, 0.80, 0.78, 0.86, 0.28),
            (-2.10, 0.90, 0.91, 0.96, 0.24),
            (-1.42, 0.94, 0.95, 0.98, 0.23),
            (-0.75, 0.93, 0.94, 0.96, 0.21),
            ( 0.20, 0.93, 0.94, 0.94, 0.20),
            ( 0.88, 0.93, 0.94, 0.92, 0.21),
            ( 1.42, 0.92, 0.93, 0.84, 0.23),
            ( 2.15, 0.86, 0.87, 0.68, 0.21),
            ( 2.42, 0.72, 0.74, 0.56, 0.20),
        ]
        bm_body = bmesh.new()
        body_rings = []
        for y, wt, wb, zt, zb in body_stations:
            zb_outer = zb + arch_lift(y)
            body_rings.append([
                (-wb * 0.86, y, zb), (wb * 0.86, y, zb), (wb, y, zb_outer + 0.14),
                (wt, y, zt - 0.05), (wt * 0.82, y, zt), (-wt * 0.82, y, zt),
                (-wt, y, zt - 0.05), (-wb, y, zb_outer + 0.14),
            ])
        MeshBuilder.add_loft(bm_body, body_rings)

        roof_stations = [
            (-1.90, 0.78, 0.94), (-1.15, 0.74, 1.33), (-0.15, 0.75, 1.40), (0.35, 0.76, 1.36), (0.95, 0.82, 0.92),
        ]
        bm_glass = bmesh.new()
        glass_rings = [
            [(-w, y, 0.90), (w, y, 0.90), (w * 0.84, y, zc), (-w * 0.84, y, zc)]
            for (y, w, zc) in roof_stations
        ]
        MeshBuilder.add_loft(bm_glass, glass_rings)
        attach(MeshBuilder.link_object(f"{name}_Glasshouse", bm_glass, collection, material=glass_mat, smooth=True, bevel_width=0.015))

        MeshBuilder.add_box(bm_body, (0.0, -0.35, 1.385), (1.26, 1.48, 0.045), rot_euler=(math.radians(-2), 0, 0))
        for sx in (-1.0, 1.0):
            MeshBuilder.add_box(bm_body, (sx * 1.03, 0.62, 0.98), (0.18, 0.12, 0.09), rot_euler=(0, 0, sx * math.radians(-14)))
        attach(MeshBuilder.link_object(f"{name}_Body", bm_body, collection, material=paint_mat, smooth=True, bevel_width=0.016, subsurf_levels=1))

        bm_trim = bmesh.new()
        MeshBuilder.add_box(bm_trim, (0.0, 2.39, 0.36), (0.98, 0.06, 0.16))
        MeshBuilder.add_box(bm_trim, (0.0, 2.32, 0.20), (1.30, 0.14, 0.03))
        MeshBuilder.add_box(bm_trim, (0.0, -2.34, 0.26), (1.40, 0.10, 0.12))
        for sx in (-1.0, 1.0):
            for ay in (1.42, -1.42):
                MeshBuilder.add_uv_sphere(bm_trim, (sx * 0.72, ay, 0.36), (0.22, 0.40, 0.38), 16, 10)
        attach(MeshBuilder.link_object(f"{name}_Trim", bm_trim, collection, material=trim_mat, bevel_width=0.005))

        bm_hl = bmesh.new()
        for sx in (-1.0, 1.0):
            MeshBuilder.add_box(bm_hl, (sx * 0.54, 2.34, 0.56), (0.26, 0.07, 0.040), rot_euler=(0, sx * math.radians(-6), sx * math.radians(-16)))
        attach(MeshBuilder.link_object(f"{name}_Headlights", bm_hl, collection, material=hl_mat, bevel_width=0.006))

        bm_tl = bmesh.new()
        MeshBuilder.add_box(bm_tl, (0.0, -2.41, 0.76), (1.56, 0.06, 0.042))
        attach(MeshBuilder.link_object(f"{name}_Taillights", bm_tl, collection, material=tl_mat, bevel_width=0.005))

        bm_tires, bm_rims = bmesh.new(), bmesh.new()
        r_tire, w_tire = 0.34, 0.24
        for sx in (-1.0, 1.0):
            for ay in (1.42, -1.42):
                wx = sx * 0.84
                t_rings = [
                    MeshBuilder.make_superellipse_ring((wx - w_tire * 0.5, ay, r_tire), r_tire, r_tire, 28, axis="X"),
                    MeshBuilder.make_superellipse_ring((wx + w_tire * 0.5, ay, r_tire), r_tire, r_tire, 28, axis="X"),
                ]
                MeshBuilder.add_loft(bm_tires, t_rings)
                rim_x = wx + sx * (w_tire * 0.51)
                h_rings = [
                    MeshBuilder.make_superellipse_ring((wx - w_tire * 0.48, ay, r_tire), r_tire * 0.68, r_tire * 0.68, 24, axis="X"),
                    MeshBuilder.make_superellipse_ring((rim_x, ay, r_tire), r_tire * 0.68, r_tire * 0.68, 24, axis="X"),
                ]
                MeshBuilder.add_loft(bm_rims, h_rings)
                for sp in range(10):
                    ang = 2.0 * math.pi * sp / 10.0
                    sy = ay + 0.105 * math.cos(ang)
                    sz = r_tire + 0.105 * math.sin(ang)
                    MeshBuilder.add_box(bm_rims, (rim_x + sx * 0.012, sy, sz), (0.022, 0.21, 0.019), rot_euler=(ang, 0, 0))

        attach(MeshBuilder.link_object(f"{name}_Tires", bm_tires, collection, material=tire_mat, smooth=True, bevel_width=0.02))
        attach(MeshBuilder.link_object(f"{name}_AlloyRims", bm_rims, collection, material=chrome_mat, smooth=True, bevel_width=0.004))
        return root


# ==============================================================================
# 6. ENVIRONMENT BUILDER (WET TARMAC, MARKINGS, HANGAR & BOLLARDS)
# ==============================================================================


class EnvironmentBuilder:
    @staticmethod
    def build_tarmac_apron(mats: MaterialLibrary, collection: bpy.types.Collection) -> None:
        bm_floor = bmesh.new()
        bmesh.ops.create_grid(bm_floor, x_segments=4, y_segments=4, size=120.0)
        MeshBuilder.link_object("TarmacFloor", bm_floor, collection, material=mats.get_wet_tarmac(), smooth=False)

        yellow_paint = mats.fabric("TaxiwayYellow", (0.68, 0.48, 0.06), roughness=0.65, sheen=0.1)
        white_paint = mats.fabric("ApronWhite", (0.64, 0.66, 0.68), roughness=0.65, sheen=0.1)

        bm_yel = bmesh.new()
        for seg in range(-4, 7):
            cx = seg * 2.4
            cy = 1.6 + seg * 0.30
            MeshBuilder.add_box(bm_yel, (cx, cy, 0.002), (1.6, 0.16, 0.003), rot_euler=(0, 0, math.radians(7.0)))
        MeshBuilder.link_object("TaxiwayStripes", bm_yel, collection, material=yellow_paint)

        bm_wht = bmesh.new()
        for sx in (-6.8, -3.4, 0.0, 3.4):
            MeshBuilder.add_box(bm_wht, (sx, -2.4, 0.002), (0.12, 1.3, 0.003))
        MeshBuilder.link_object("ApronHashMarks", bm_wht, collection, material=white_paint)

        hangar_mat = mats.get_pbr("HangarSteel", (0.045, 0.052, 0.065, 1.0), roughness=0.55, metallic=0.65)
        bm_han = bmesh.new()
        for hx in (-16.0, -6.0, 4.0, 14.0):
            MeshBuilder.add_box(bm_han, (hx, 21.5, 4.5), (0.9, 1.1, 9.0))
        MeshBuilder.add_box(bm_han, (-1.0, 21.5, 9.2), (34.0, 1.6, 1.2))
        MeshBuilder.add_box(bm_han, (-1.0, 25.0, 4.5), (36.0, 0.6, 9.5))
        MeshBuilder.link_object("HangarStructure", bm_han, collection, material=hangar_mat, bevel_width=0.04)

        bm_hlight = bmesh.new()
        for hx in (-11.0, -1.0, 9.0):
            MeshBuilder.add_box(bm_hlight, (hx, 22.5, 8.2), (5.5, 0.25, 0.14))
        MeshBuilder.link_object("HangarLightStrips", bm_hlight, collection, material=mats.emissive("HangarStripGlow", (1.0, 0.72, 0.40), 7.5))

        bollard_body = mats.gunmetal_joint()
        blue_led = mats.emissive("ApronBlueLED", (0.18, 0.62, 1.0), 10.0)
        bm_bol, bm_bled = bmesh.new(), bmesh.new()
        for bx, by in ((-12.0, 6.5), (-8.5, 10.0), (-3.0, 12.0), (6.0, 13.0), (15.0, 9.5)):
            MeshBuilder.add_box(bm_bol, (bx, by, 0.22), (0.12, 0.12, 0.44))
            MeshBuilder.add_uv_sphere(bm_bled, (bx, by, 0.47), (0.06, 0.06, 0.06), 12, 8)
        MeshBuilder.link_object("ApronBollards", bm_bol, collection, material=bollard_body, bevel_width=0.01)
        MeshBuilder.link_object("ApronBollardLEDs", bm_bled, collection, material=blue_led)


# ==============================================================================
# 7. FERN CINEMATIC LIGHTING STUDIO (MOODY HIGH-CONTRAST 3-POINT + CYAN RIM)
# ==============================================================================


class LightingStudio:
    """
    Calibrated Fern documentary twilight lighting:
      - Deep slate-navy horizon gradient world
      - Directional sculptural 45deg key light so brow, nose, jaw, lapels & folds
        hold rich modeling shadows (never flat-lit!)
      - Cool steel-cyan rear edge rim separating characters cleanly from backdrop
      - Warm amber practical spill from jet doorway & apron lights
    """

    @staticmethod
    def _add_area_light(
        name: str,
        location: Tuple[float, float, float],
        look_at: Tuple[float, float, float],
        energy: float,
        color: Tuple[float, float, float],
        size_x: float,
        size_y: float,
        collection: bpy.types.Collection,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y

        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        collection.objects.link(lobj)
        lobj.location = location
        direction = Vector(look_at) - Vector(location)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    @classmethod
    def apply_fern_twilight_rig(
        cls,
        scene: bpy.types.Scene,
        collection: bpy.types.Collection,
        use_volumetrics: bool = False,
        volumetric_density: float = 0.004,
        key_energy: float = 190.0,
        fill_energy: float = 42.0,
        rim_energy: float = 280.0,
        amber_energy: float = 48.0,
        sky_energy: float = 150.0,
        practical_lights: bool = True,
    ) -> None:
        world = bpy.data.worlds.new("FernTwilightWorld")
        scene.world = world
        nt = BlenderCompat.enable_nodes(world)
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputWorld")
        out.location = (550, 0)
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.location = (280, 0)
        bg.inputs["Strength"].default_value = 0.65

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-450, 0)
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-230, 0)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (0, 0)
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.025, 0.042, 0.080, 1.0)
        ramp.color_ramp.elements[1].position = 0.45
        ramp.color_ramp.elements[1].color = (0.006, 0.010, 0.020, 1.0)

        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

        # 1. Sculptural 45deg Cool-White Key Light (camera-left)
        cls._add_area_light(
            "Key_SoftCool",
            location=(-5.4, -5.8, 4.4),
            look_at=(0.0, 0.5, 1.15),
            energy=key_energy,
            color=(0.86, 0.92, 1.0),
            size_x=4.0,
            size_y=2.8,
            collection=collection,
        )

        # 2. Low-Ratio Warm Portrait Fill
        cls._add_area_light(
            "Key_CharacterFill",
            location=(2.8, -4.6, 2.0),
            look_at=(0.0, 0.5, 1.15),
            energy=fill_energy,
            color=(1.0, 0.92, 0.84),
            size_x=3.0,
            size_y=2.0,
            collection=collection,
        )

        # 3. Signature Fern Steel-Cyan Rim Backlight
        cls._add_area_light(
            "Rim_SteelCyan",
            location=(2.8, 6.2, 4.2),
            look_at=(-0.2, 0.4, 1.2),
            energy=rim_energy,
            color=(0.30, 0.74, 1.0),
            size_x=5.0,
            size_y=2.2,
            collection=collection,
        )

        # 4. Warm Amber Practical Spill (jet airstair & cabin doorway)
        cls._add_area_light(
            "Fill_WarmAmber",
            location=(3.5, 2.2, 2.1),
            look_at=(0.0, 0.5, 1.1),
            energy=amber_energy,
            color=(1.0, 0.65, 0.30),
            size_x=2.2,
            size_y=1.6,
            collection=collection,
        )

        # 5. Overhead Hangar Apron Skylight
        cls._add_area_light(
            "Top_ApronSkylight",
            location=(0.0, 1.5, 11.5),
            look_at=(0.0, 1.5, 0.0),
            energy=sky_energy,
            color=(0.70, 0.82, 0.98),
            size_x=13.0,
            size_y=13.0,
            collection=collection,
        )

        if practical_lights:
            spot_data = bpy.data.lights.new(name="SedanHeadlightWash", type="SPOT")
            spot_data.energy = 140.0
            spot_data.color = (0.90, 0.96, 1.0)
            spot_data.spot_size = math.radians(52.0)
            spot_data.spot_blend = 0.45
            spot_obj = bpy.data.objects.new(name="SedanHeadlightWash", object_data=spot_data)
            collection.objects.link(spot_obj)
            spot_obj.location = (-2.65, -0.02, 0.60)
            spot_dir = Vector((2.5, -1.8, 0.0)) - spot_obj.location
            spot_obj.rotation_euler = spot_dir.to_track_quat("-Z", "Y").to_euler()

        if use_volumetrics:
            bm_vol = bmesh.new()
            MeshBuilder.add_box(bm_vol, (0.0, 6.0, 5.5), (48.0, 48.0, 12.0))
            vol_mat = bpy.data.materials.new("FernHazeVolume")
            vnt = BlenderCompat.enable_nodes(vol_mat)
            vnt.nodes.clear()
            v_out = vnt.nodes.new("ShaderNodeOutputMaterial")
            v_pv = vnt.nodes.new("ShaderNodeVolumePrincipled")
            v_pv.inputs["Color"].default_value = (0.62, 0.74, 0.92, 1.0)
            v_pv.inputs["Density"].default_value = volumetric_density
            v_pv.inputs["Anisotropy"].default_value = 0.55
            vnt.links.new(v_pv.outputs["Volume"], v_out.inputs["Volume"])
            MeshBuilder.link_object("AtmosphereHazeBox", bm_vol, collection, material=vol_mat, smooth=False)


# ==============================================================================
# 8. CATMULL-ROM SPLINE CAMERA & DYNAMIC FOCUS RIG
# ==============================================================================


@dataclass
class CameraWaypoint:
    frame: int
    pos: Tuple[float, float, float]
    target: Tuple[float, float, float]
    lens_mm: float = 45.0
    fstop: float = 2.8
    focus_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class CameraRig:
    """Smooth Catmull-Rom camera trajectory with TRACK_TO constraint & shallow DOF tracking."""

    @staticmethod
    def _catmull_rom_vec(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    @staticmethod
    def _catmull_rom_scalar(v0: float, v1: float, v2: float, v3: float, t: float) -> float:
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            (2.0 * v1)
            + (-v0 + v2) * t
            + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2
            + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * t3
        )

    @classmethod
    def build_and_animate(
        cls,
        scene: bpy.types.Scene,
        waypoints: Sequence[CameraWaypoint],
        collection: bpy.types.Collection,
        sample_step: int = 2,
        use_dof: bool = True,
    ) -> bpy.types.Object:
        assert len(waypoints) >= 2, "Need at least 2 CameraWaypoints"
        wps = sorted(waypoints, key=lambda w: w.frame)

        cam_data = bpy.data.cameras.new("FernMainCamera")
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.1
        cam_data.clip_end = 400.0

        cam_obj = bpy.data.objects.new("FernMainCamera", cam_data)
        collection.objects.link(cam_obj)
        scene.camera = cam_obj

        target_empty = bpy.data.objects.new("CamLookTarget", None)
        target_empty.empty_display_type = "PLAIN_AXES"
        target_empty.empty_display_size = 0.4
        collection.objects.link(target_empty)

        focus_empty = bpy.data.objects.new("CamFocusPoint", None)
        focus_empty.empty_display_type = "SPHERE"
        focus_empty.empty_display_size = 0.2
        collection.objects.link(focus_empty)

        track = cam_obj.constraints.new("TRACK_TO")
        track.target = target_empty
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"

        cam_data.dof.use_dof = use_dof
        cam_data.dof.focus_object = focus_empty

        padded = [wps[0], *wps, wps[-1]]
        f_min, f_max = wps[0].frame, wps[-1].frame
        frames_to_key = list(range(f_min, f_max + 1, sample_step))
        if frames_to_key[-1] != f_max:
            frames_to_key.append(f_max)

        seg_idx = 0
        for f in frames_to_key:
            while seg_idx < len(wps) - 2 and f > wps[seg_idx + 1].frame:
                seg_idx += 1
            w0, w1, w2, w3 = padded[seg_idx], padded[seg_idx + 1], padded[seg_idx + 2], padded[seg_idx + 3]
            span = max(1, w2.frame - w1.frame)
            t = max(0.0, min(1.0, (f - w1.frame) / span))

            pos = cls._catmull_rom_vec(Vector(w0.pos), Vector(w1.pos), Vector(w2.pos), Vector(w3.pos), t)
            tgt = cls._catmull_rom_vec(Vector(w0.target), Vector(w1.target), Vector(w2.target), Vector(w3.target), t)
            foff = cls._catmull_rom_vec(
                Vector(w0.focus_offset), Vector(w1.focus_offset), Vector(w2.focus_offset), Vector(w3.focus_offset), t
            )
            lens = max(16.0, cls._catmull_rom_scalar(w0.lens_mm, w1.lens_mm, w2.lens_mm, w3.lens_mm, t))
            fstop = max(1.4, cls._catmull_rom_scalar(w0.fstop, w1.fstop, w2.fstop, w3.fstop, t))

            cam_obj.location = pos
            cam_obj.keyframe_insert("location", frame=f)

            target_empty.location = tgt
            target_empty.keyframe_insert("location", frame=f)

            focus_empty.location = tgt + foff
            focus_empty.keyframe_insert("location", frame=f)

            cam_data.lens = lens
            cam_data.keyframe_insert("lens", frame=f)

            cam_data.dof.aperture_fstop = fstop
            cam_data.dof.keyframe_insert("aperture_fstop", frame=f)

        return cam_obj


# ==============================================================================
# 9. STORYBOARD & LABELED CONTACT-SHEET RENDERER (PURE NUMPY — NO MP4!)
# ==============================================================================


class StoryboardRenderer:
    """Renders evenly spaced storyboard PNG frames and composites a crisp anti-aliased contact-sheet PNG."""

    _FONT_5X7: Dict[str, Tuple[str, ...]] = {
        "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
        "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
        "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
        "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
        "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
        "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
        "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
        "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
        "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
        "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
        "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
        "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
        "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
        "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
        "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
        "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
        "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
        "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
        "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
        "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
        "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
        "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
        "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
        "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
        "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
        "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
        "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
        "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
        "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
        "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
        "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
        "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
        "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
        "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
        "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
        "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
        ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
        ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
        "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
        "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
        "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
        "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
        ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
        "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
        " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    }

    @classmethod
    def _draw_text(cls, canvas: np.ndarray, x: int, y: int, text: str, scale: int = 2, color=(0.94, 0.96, 1.0, 1.0)) -> None:
        h, w, _ = canvas.shape
        cx = x
        for ch in text.upper():
            glyph = cls._FONT_5X7.get(ch, cls._FONT_5X7[" "])
            for r_idx, row in enumerate(glyph):
                for c_idx, bit in enumerate(row):
                    if bit == "1":
                        y0, y1 = y + r_idx * scale, y + (r_idx + 1) * scale
                        x0, x1 = cx + c_idx * scale, cx + (c_idx + 1) * scale
                        if 0 <= y0 < h and 0 <= x0 < w:
                            canvas[y0:min(y1, h), x0:min(x1, w)] = color
            cx += 6 * scale

    @staticmethod
    def _downsample_area(arr: np.ndarray, target_w: int) -> np.ndarray:
        """Crisp area-averaged NumPy downsampling without aliasing."""
        ih, iw, c = arr.shape
        if iw == target_w:
            return arr
        th = max(1, int(round(ih * (target_w / iw))))
        if iw >= target_w * 2 and ih >= th * 2:
            bx = iw // target_w
            by = ih // th
            cw, ch = target_w * bx, th * by
            ys = np.linspace(0, ih - 1, ch).astype(int)
            xs = np.linspace(0, iw - 1, cw).astype(int)
            cropped = arr[np.ix_(ys, xs)]
            return cropped.reshape(th, by, target_w, bx, c).mean(axis=(1, 3))
        ys = np.linspace(0, ih - 1, th).astype(int)
        xs = np.linspace(0, iw - 1, target_w).astype(int)
        return arr[np.ix_(ys, xs)]

    @classmethod
    def render_storyboard(
        cls,
        scene: bpy.types.Scene,
        out_dir: str,
        num_frames: int = 9,
        grid_cols: int = 3,
        thumb_width: int = 640,
    ) -> Tuple[List[str], str]:
        os.makedirs(out_dir, exist_ok=True)
        f_start, f_end = scene.frame_start, scene.frame_end
        frames = [int(round(v)) for v in np.linspace(f_start, f_end, num_frames)]
        fps = max(1, scene.render.fps)

        frame_paths: List[str] = []
        loaded_tiles: List[Tuple[int, float, float, np.ndarray]] = []
        t_all = time.perf_counter()

        for idx, frame_num in enumerate(frames, start=1):
            t0 = time.perf_counter()
            scene.frame_set(frame_num)
            out_path = os.path.abspath(os.path.join(out_dir, f"storyboard_{idx:02d}_f{frame_num:04d}.png"))
            scene.render.filepath = out_path
            print(f"[FernStudio] Rendering frame {idx}/{num_frames} (f{frame_num:04d}) ...", flush=True)
            bpy.ops.render.render(write_still=True)
            dt = time.perf_counter() - t0
            print(f"[FernStudio]   -> {out_path} ({dt:.2f}s)", flush=True)
            frame_paths.append(out_path)

            lens_mm = scene.camera.data.lens if scene.camera else 45.0
            img = bpy.data.images.load(out_path, check_existing=False)
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
            iw, ih = img.size
            buf = np.empty(iw * ih * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            bpy.data.images.remove(img)

            arr = buf.reshape((ih, iw, 4))[::-1, :, :]
            tile = cls._downsample_area(arr, thumb_width)
            loaded_tiles.append((frame_num, (frame_num - 1) / fps, lens_mm, tile))

        rows = math.ceil(len(loaded_tiles) / grid_cols)
        th, tw, _ = loaded_tiles[0][3].shape
        pad = 22
        header_h = 56
        label_h = 30
        sheet_w = grid_cols * tw + (grid_cols + 1) * pad
        sheet_h = header_h + rows * (th + label_h) + (rows + 1) * pad

        sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)
        sheet[:, :, :3] = np.array([0.045, 0.055, 0.075], dtype=np.float32)
        sheet[:, :, 3] = 1.0

        eng_label = scene.render.engine.replace("BLENDER_", "")
        cls._draw_text(
            sheet,
            pad,
            18,
            f"FERN STUDIO STORYBOARD - {num_frames} FRAMES | {fps}FPS | {eng_label}",
            scale=3,
            color=(0.86, 0.92, 1.0, 1.0),
        )

        for i, (fnum, sec, lens, tile) in enumerate(loaded_tiles):
            r = i // grid_cols
            c = i % grid_cols
            x0 = pad + c * (tw + pad)
            y0 = header_h + pad + r * (th + label_h + pad)
            sheet[y0 - 2:y0 + th + 2, x0 - 2:x0 + tw + 2] = (0.16, 0.21, 0.30, 1.0)
            sheet[y0:y0 + th, x0:x0 + tw] = tile
            label = f"F{fnum:04d} | T:{sec:04.1f}S | {lens:02.0f}MM"
            cls._draw_text(sheet, x0 + 6, y0 + th + 8, label, scale=2, color=(0.82, 0.90, 1.0, 1.0))

        contact_path = os.path.abspath(os.path.join(out_dir, "storyboard_contact_sheet.png"))
        sheet_img = bpy.data.images.new("StoryboardSheet", width=sheet_w, height=sheet_h, alpha=True)
        try:
            sheet_img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        sheet_img.pixels.foreach_set(np.ascontiguousarray(sheet[::-1, :, :]).ravel())
        sheet_img.filepath_raw = contact_path
        sheet_img.file_format = "PNG"
        sheet_img.save()
        bpy.data.images.remove(sheet_img)
        total_dt = time.perf_counter() - t_all
        print(f"[FernStudio] Saved contact sheet -> {contact_path} (total {total_dt:.2f}s)", flush=True)
        return frame_paths, contact_path


# ==============================================================================
# 10. EXAMPLE 16-SECOND FERN TARMAC SCENE (HERO 3/4 FRONT FRAMING)
# ==============================================================================


def build_fern_tarmac_demo(cfg: SceneConfig) -> bpy.types.Scene:
    """
    16-second (384 frames @ 24fps) hero-framed tarmac narrative:
      - Private Jet at (7.2, 6.8, 0.0), yaw +118 deg
      - Fastback Luxury Sedan at (-4.9, 0.8, 0.0), yaw -110 deg
      - Detective (camel trench + fedora + aviators) at (-2.15, 0.35, 0.0), yaw -160 deg
      - Pilot (white pilot shirt + gold epaulettes + cap + aviators) at (2.45, 1.35, 0.0), yaw +155 deg
      - Executive (slate-navy suit + crimson tie + pocket square + briefcase) striding
        in unobstructed 3/4 front view from (-1.10, 2.05, 0.0) toward (-0.15, -0.25, 0.0)
    """
    t_build = time.perf_counter()
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = BlenderCompat.reset_empty_scene()
    chosen_engine = BlenderCompat.configure_render(scene, cfg, prefer_fast_auto=True)
    print(
        f"[FernStudio] Active engine: {chosen_engine} | quality={cfg.quality} | "
        f"{cfg.res_x}x{cfg.res_y} @ {cfg.samples} spp | {cfg.fps}fps ({cfg.frame_end} frames)",
        flush=True,
    )

    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = BlenderCompat.get_or_create_collection("01_Environment")
    col_veh = BlenderCompat.get_or_create_collection("02_Vehicles")
    col_chr = BlenderCompat.get_or_create_collection("03_Characters")
    col_lit = BlenderCompat.get_or_create_collection("04_Lighting")
    col_cam = BlenderCompat.get_or_create_collection("05_Camera")

    EnvironmentBuilder.build_tarmac_apron(mats, col_env)

    JetBuilder.build(
        "GulfstreamJet",
        JetSpec(),
        mats,
        col_veh,
        location=(7.2, 6.8, 0.0),
        yaw_deg=118.0,
    )
    CarBuilder.build(
        "ExecutiveSedan",
        CarSpec(),
        mats,
        col_veh,
        location=(-4.9, 0.8, 0.0),
        yaw_deg=-110.0,
    )

    exec_man = MannequinRig(
        "Executive",
        OutfitSpec.executive_suit(),
        mats,
        col_chr,
        location=(-1.10, 2.05, 0.0),
        yaw_deg=-158.0,
    )
    exec_man.animate_walk_then_talk(
        start_pos=(-1.10, 2.05, 0.0),
        end_pos=(-0.15, -0.25, 0.0),
        walk_frames=(10, 185),
        total_frames=cfg.frame_end,
        talk_yaw_deg=-158.0,
        head_look_yaw_deg=-16.0,
    )

    detective = MannequinRig(
        "Detective",
        OutfitSpec.detective_trench(),
        mats,
        col_chr,
        location=(-2.15, 0.35, 0.0),
        yaw_deg=-160.0,
    )
    detective.animate_idle_converse(
        total_frames=cfg.frame_end,
        phase_offset=0.4,
        gesture_arm="L",
        head_turn_deg=-15.0,
    )

    pilot = MannequinRig(
        "Pilot",
        OutfitSpec.pilot_uniform(),
        mats,
        col_chr,
        location=(2.45, 1.35, 0.0),
        yaw_deg=155.0,
    )
    pilot.animate_idle_converse(
        total_frames=cfg.frame_end,
        phase_offset=1.6,
        gesture_arm="R",
        head_turn_deg=18.0,
    )

    LightingStudio.apply_fern_twilight_rig(
        scene,
        col_lit,
        use_volumetrics=cfg.use_volumetrics,
        volumetric_density=cfg.volumetric_density,
    )
    if cfg.use_compositor_glow:
        BlenderCompat.setup_compositor_glow(scene)

    waypoints = [
        CameraWaypoint(frame=1,   pos=(-1.6, -4.8, 1.05), target=(-1.4,  1.2, 0.96), lens_mm=34.0, fstop=2.8),
        CameraWaypoint(frame=96,  pos=(-0.8, -5.0, 1.12), target=(-0.9,  0.8, 0.96), lens_mm=35.0, fstop=2.4),
        CameraWaypoint(frame=192, pos=( 0.4, -5.8, 1.18), target=( 0.1,  0.5, 0.98), lens_mm=36.0, fstop=2.4),
        CameraWaypoint(frame=288, pos=( 2.0, -5.5, 1.28), target=( 0.8,  0.7, 1.02), lens_mm=34.0, fstop=2.4),
        CameraWaypoint(frame=384, pos=( 1.4, -13.2, 4.40), target=( 1.5,  3.0, 1.35), lens_mm=24.0, fstop=3.5),
    ]
    CameraRig.build_and_animate(scene, waypoints, col_cam, sample_step=2, use_dof=cfg.use_dof)
    print(f"[FernStudio] Scene built in {time.perf_counter() - t_build:.2f}s", flush=True)
    return scene


# ==============================================================================
# 11. STUDIO CHARACTER LINEUP SHOWCASE (FULL-BODY & PORTRAIT INSPECTION)
# ==============================================================================


def build_fern_character_showcase(cfg: SceneConfig, closeup: bool = False) -> bpy.types.Scene:
    """
    Studio lineup showcase of all 3 dressed Fern mannequins side-by-side
    under crisp 3-point + steel-cyan rim studio lighting.
    """
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = BlenderCompat.reset_empty_scene()
    chosen_engine = BlenderCompat.configure_render(scene, cfg, prefer_fast_auto=True)
    print(f"[FernStudio] Showcase engine: {chosen_engine} | {cfg.res_x}x{cfg.res_y} @ {cfg.samples} spp", flush=True)

    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = BlenderCompat.get_or_create_collection("01_Environment")
    col_chr = BlenderCompat.get_or_create_collection("02_Characters")
    col_lit = BlenderCompat.get_or_create_collection("03_Lighting")
    col_cam = BlenderCompat.get_or_create_collection("04_Camera")

    bm_floor = bmesh.new()
    bmesh.ops.create_grid(bm_floor, x_segments=4, y_segments=4, size=40.0)
    MeshBuilder.link_object("ShowcaseFloor", bm_floor, col_env, material=mats.get_wet_tarmac(), smooth=False)

    det = MannequinRig("Detective", OutfitSpec.detective_trench(), mats, col_chr, location=(-1.10, 0.0, 0.0), yaw_deg=162.0)
    det.animate_idle_converse(total_frames=24, phase_offset=0.6, gesture_arm="L", head_turn_deg=-10.0)

    exe = MannequinRig("Executive", OutfitSpec.executive_suit(), mats, col_chr, location=(0.0, -0.15, 0.0), yaw_deg=-175.0)
    exe.animate_idle_converse(total_frames=24, phase_offset=1.8, gesture_arm="L", head_turn_deg=6.0)

    pil = MannequinRig("Pilot", OutfitSpec.pilot_uniform(), mats, col_chr, location=(1.10, 0.0, 0.0), yaw_deg=-160.0)
    pil.animate_idle_converse(total_frames=24, phase_offset=2.9, gesture_arm="R", head_turn_deg=12.0)

    LightingStudio.apply_fern_twilight_rig(
        scene,
        col_lit,
        key_energy=180.0,
        fill_energy=45.0,
        rim_energy=260.0,
        amber_energy=30.0,
        sky_energy=110.0,
        practical_lights=False,
    )
    if cfg.use_compositor_glow:
        BlenderCompat.setup_compositor_glow(scene)

    if closeup:
        wps = [
            CameraWaypoint(frame=1,  pos=(0.0, -3.55, 1.38), target=(0.0, 0.0, 1.34), lens_mm=38.0, fstop=2.8),
            CameraWaypoint(frame=24, pos=(0.0, -3.55, 1.38), target=(0.0, 0.0, 1.34), lens_mm=38.0, fstop=2.8),
        ]
    else:
        wps = [
            CameraWaypoint(frame=1,  pos=(0.0, -4.60, 1.04), target=(0.0, 0.0, 0.92), lens_mm=38.0, fstop=3.2),
            CameraWaypoint(frame=24, pos=(0.0, -4.60, 1.04), target=(0.0, 0.0, 0.92), lens_mm=38.0, fstop=3.2),
        ]
    CameraRig.build_and_animate(scene, wps, col_cam, sample_step=12, use_dof=cfg.use_dof)
    return scene


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Fern Studio 3D Library & Storyboard Renderer")
    parser.add_argument("--mode", choices=("storyboard", "showcase", "blend", "animation"), default="storyboard")
    parser.add_argument("--engine", choices=("auto", "eevee", "cycles"), default="auto")
    parser.add_argument("--quality", choices=("fast", "balanced", "high"), default="balanced")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--res-x", type=int, default=None)
    parser.add_argument("--res-y", type=int, default=None)
    parser.add_argument("--frames", type=int, default=9, help="Number of storyboard frames to render")
    parser.add_argument("--volumetrics", action="store_true", help="Enable subtle atmospheric haze box")
    parser.add_argument("--sss", action="store_true", help="Enable skin Random Walk SSS (slower in Cycles)")
    parser.add_argument("--metalrt", action="store_true", help="Enable macOS MetalRT hardware raytracing")
    parser.add_argument("--gpu-denoise", action="store_true", help="Run OIDN on GPU instead of CPU")
    parser.add_argument("--no-glow", action="store_true", help="Disable compositor glare/bloom")
    parser.add_argument("--no-dof", action="store_true", help="Disable camera depth-of-field")
    parser.add_argument("--no-persistent", action="store_true", help="Disable Cycles persistent BVH cache")
    parser.add_argument("--out", default="./fern_out", help="Output directory")
    return parser.parse_args(argv)


def _build_config_from_args(args: argparse.Namespace) -> SceneConfig:
    presets = {
        "fast":     dict(res_x=1280, res_y=720,  samples=12, adaptive=0.050, bump=False, boost=0),
        "balanced": dict(res_x=1280 if args.mode == "storyboard" else 1920,
                         res_y=720  if args.mode == "storyboard" else 1080,
                         samples=24, adaptive=0.030, bump=True,  boost=0),
        "high":     dict(res_x=1920, res_y=1080, samples=64, adaptive=0.015, bump=True,  boost=1),
    }
    p = presets[args.quality]
    return SceneConfig(
        engine=args.engine.upper(),
        quality=args.quality,
        device=args.device.upper(),
        samples=args.samples if args.samples is not None else p["samples"],
        res_x=args.res_x if args.res_x is not None else p["res_x"],
        res_y=args.res_y if args.res_y is not None else p["res_y"],
        adaptive_threshold=p["adaptive"],
        enable_micro_bump=p["bump"],
        subsurf_render_boost=p["boost"],
        use_volumetrics=args.volumetrics,
        skin_subsurface=args.sss,
        use_metalrt=args.metalrt,
        gpu_denoise=args.gpu_denoise,
        use_compositor_glow=not args.no_glow,
        use_dof=not args.no_dof,
        use_persistent_data=not args.no_persistent,
    )


def main() -> None:
    args = _parse_args()
    cfg = _build_config_from_args(args)
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "showcase":
        for closeup, fname in ((False, "character_showcase_fullbody.png"), (True, "character_showcase_portraits.png")):
            scene = build_fern_character_showcase(cfg, closeup=closeup)
            scene.frame_set(12)
            out_path = os.path.abspath(os.path.join(args.out, fname))
            scene.render.filepath = out_path
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            print(f"[FernStudio] Rendered character showcase -> {out_path} ({time.perf_counter() - t0:.2f}s)", flush=True)
        return

    scene = build_fern_tarmac_demo(cfg)
    if args.mode == "blend":
        blend_path = os.path.abspath(os.path.join(args.out, "fern_tarmac_demo.blend"))
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"[FernStudio] Saved .blend -> {blend_path}", flush=True)
    elif args.mode == "storyboard":
        StoryboardRenderer.render_storyboard(scene, args.out, num_frames=args.frames, grid_cols=3)
    elif args.mode == "animation":
        scene.render.filepath = os.path.abspath(os.path.join(args.out, "frame_"))
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()

