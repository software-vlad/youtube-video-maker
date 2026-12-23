fern_cv_library.py — Pure Python + NumPy + OpenCV Fern-Style 3D Documentary Library
====================================================================================

Zero-Blender Recreation of fern_library.py using pure Python, NumPy, and OpenCV:
  0. Pure-NumPy 3D Scene Graph, Skeletal Armature (LBS), Keyframe Animation,
     Catmull-Clark Subdivision Surface Engine
  1. SceneConfig                     — Resolution, FPS, quality presets, DOF, glow, haze
  2. MaterialLibrary & MaterialSpec  — Cached PBR shaders (matte clay, wool, wet tarmac, clearcoat, glass, LEDs, wood, foliage, clouds)
  3. MeshBuilder & PolyBuffer        — Outward-normal-verified lofting, parallel-transport tube sweeps,
                                       Catmull-Clark subsurf & angle-aware auto-smooth
  4. MannequinRig & OutfitSpec       — Sculpted 1.80m anatomical mannequin, 5-finger hands, continuous skinned
                                       clothing, modular outfits & zero-foot-slip walk/idle/seated animation
  5. JetBuilder & CarBuilder         — Lofted private jet w/ flush cockpit, glowing cabin doorway & airstairs
                                       + multi-body CarBuilder (sedan, suv, coupe, van + presets)
  5B. Furniture & Interior Props     — TableBuilder, ChairBuilder & InteriorPropBuilder
  5C. Nature & Sky Builders          — TreeBuilder, ShrubBuilder & CloudBuilder
  5D. Urban & Industrial Props       — StreetLampBuilder & ShippingContainerBuilder
  6. EnvironmentBuilder              — Wet tarmac apron + hangar & modern slate courtyard plaza + city skyline
  7. LightingStudio                  — Moody Fern 3-point + cool steel-cyan rim + warm practical accent lighting
  8. CameraRig                       — Catmull-Rom position/target/focal splines + dynamic shallow-DOF focus tracking
  9. SoftwareRenderer & Storyboard   — Vectorized NumPy+OpenCV Deferred PBR Rasterizer (PCF Shadows, Wet Tarmac
                                       Planar Reflections, Cook-Torrance GGX, DOF, Fog Glow, AgX Tonemap)
                                       + Storyboard PNGs, Contact Sheet & MP4 Video Export
 10. build_fern_tarmac_demo()        — 16-second (384 frames @ 24fps) hero-framed tarmac narrative scene
 11. build_fern_character_showcase() — Full-body & portrait studio lineup
 12. build_fern_asset_catalog() & build_fern_courtyard_demo()
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ==============================================================================
# 0. PURE-NUMPY 3D MATH, SCENE GRAPH, SKELETAL ARMATURE (LBS) & KEYFRAMES
# ==============================================================================


def vec3(v: Sequence[float]) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(3)


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def euler_xyz_to_mat3(euler: Sequence[float]) -> np.ndarray:
    rx, ry, rz = float(euler[0]), float(euler[1]), float(euler[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def euler_xyz_to_mat4(loc: Sequence[float], euler: Sequence[float], scale: Optional[Sequence[float]] = None) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    r = euler_xyz_to_mat3(euler)
    if scale is not None:
        r = r * np.asarray(scale, dtype=np.float64)[None, :]
    m[:3, :3] = r
    m[:3, 3] = np.asarray(loc, dtype=np.float64)
    return m


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    u = normalize(axis)
    half = 0.5 * angle
    s = math.sin(half)
    return np.array([math.cos(half), u[0] * s, u[1] * s, u[2] * s], dtype=np.float64)


def rotation_between_vectors_mat3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    va = normalize(a)
    vb = normalize(b)
    v = np.cross(va, vb)
    c = float(np.dot(va, vb))
    if c < -0.99999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(va[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = normalize(np.cross(va, ortho))
        return 2.0 * np.outer(u, u) - np.eye(3, dtype=np.float64)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / max(1e-8, 1.0 + c)


class KeyframeTrack:
    def __init__(self) -> None:
        self.keys: Dict[int, Any] = {}
        self._sorted_frames: Optional[List[int]] = None

    def insert(self, frame: int, value: Any) -> None:
        f = int(frame)
        self.keys[f] = value.copy() if isinstance(value, np.ndarray) else float(value)
        self._sorted_frames = None

    def evaluate(self, frame: float, default: Any) -> Any:
        if not self.keys:
            return default
        if self._sorted_frames is None:
            self._sorted_frames = sorted(self.keys.keys())
        fs = self._sorted_frames
        if frame <= fs[0]:
            val = self.keys[fs[0]]
            return val.copy() if isinstance(val, np.ndarray) else val
        if frame >= fs[-1]:
            val = self.keys[fs[-1]]
            return val.copy() if isinstance(val, np.ndarray) else val

        # Binary search
        lo, hi = 0, len(fs) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if fs[mid] <= frame:
                lo = mid
            else:
                hi = mid
        f0, f1 = fs[lo], fs[hi]
        t = (frame - f0) / max(1e-8, float(f1 - f0))
        v0, v1 = self.keys[f0], self.keys[f1]
        return v0 * (1.0 - t) + v1 * t


@dataclass
class BoneDef:
    name: str
    head: np.ndarray
    tail: np.ndarray
    parent_name: Optional[str] = None


class PoseBone:
    def __init__(self, bone_def: BoneDef) -> None:
        self.bone_def = bone_def
        self.location = np.zeros(3, dtype=np.float64)
        self.rotation_euler = np.zeros(3, dtype=np.float64)
        self.tracks: Dict[str, KeyframeTrack] = {
            "location": KeyframeTrack(),
            "rotation_euler": KeyframeTrack(),
        }

    def keyframe_insert(self, prop: str, frame: int) -> None:
        val = getattr(self, prop)
        self.tracks[prop].insert(frame, val)

    def evaluate(self, frame: float) -> None:
        if self.tracks["location"].keys:
            self.location = self.tracks["location"].evaluate(frame, self.location)
        if self.tracks["rotation_euler"].keys:
            self.rotation_euler = self.tracks["rotation_euler"].evaluate(frame, self.rotation_euler)


class Collection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.objects: List["SceneObject"] = []


class SceneObject:
    def __init__(self, name: str) -> None:
        self.name = name
        self.location = np.zeros(3, dtype=np.float64)
        self.rotation_euler = np.zeros(3, dtype=np.float64)
        self.scale = np.ones(3, dtype=np.float64)
        self.parent: Optional["SceneObject"] = None
        self.tracks: Dict[str, KeyframeTrack] = {
            "location": KeyframeTrack(),
            "rotation_euler": KeyframeTrack(),
            "scale": KeyframeTrack(),
        }

    def set_parent(self, parent: Optional["SceneObject"]) -> None:
        self.parent = parent

    def keyframe_insert(self, prop: str, frame: int) -> None:
        if prop not in self.tracks:
            self.tracks[prop] = KeyframeTrack()
        self.tracks[prop].insert(frame, getattr(self, prop))

    def evaluate_tracks(self, frame: float) -> None:
        for prop, tr in self.tracks.items():
            if tr.keys:
                setattr(self, prop, tr.evaluate(frame, getattr(self, prop)))

    def evaluate_local_matrix(self) -> np.ndarray:
        return euler_xyz_to_mat4(self.location, self.rotation_euler, self.scale)

    def evaluate_world_matrix(self) -> np.ndarray:
        local = self.evaluate_local_matrix()
        if self.parent is not None:
            return self.parent.evaluate_world_matrix() @ local
        return local


class ArmatureObject(SceneObject):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.bones: Dict[str, BoneDef] = {}
        self.bone_order: List[str] = []
        self.pose_bones: Dict[str, PoseBone] = {}
        self._skin_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None

    def add_bone(
        self,
        name: str,
        head: Sequence[float],
        tail: Sequence[float],
        parent_name: Optional[str] = None,
    ) -> BoneDef:
        b = BoneDef(name=name, head=vec3(head), tail=vec3(tail), parent_name=parent_name)
        self.bones[name] = b
        self.bone_order.append(name)
        self.pose_bones[name] = PoseBone(b)
        self._skin_cache = None
        return b

    def evaluate_tracks(self, frame: float) -> None:
        super().evaluate_tracks(frame)
        for pb in self.pose_bones.values():
            pb.evaluate(frame)
        self._skin_cache = None

    def get_skin_deltas(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        if self._skin_cache is not None:
            return self._skin_cache
        posed_mats: Dict[str, np.ndarray] = {}
        deltas: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for bname in self.bone_order:
            b = self.bones[bname]
            pb = self.pose_bones[bname]
            if b.parent_name and b.parent_name in posed_mats:
                rel_head = b.head - self.bones[b.parent_name].head
                p_mat = posed_mats[b.parent_name]
            else:
                rel_head = b.head
                p_mat = np.eye(4, dtype=np.float64)
            local_m = euler_xyz_to_mat4(rel_head + pb.location, pb.rotation_euler)
            m_pose = p_mat @ local_m
            posed_mats[bname] = m_pose

            # Rest matrix is pure translation T(b.head); inverse is T(-b.head)
            m_inv_rest = np.eye(4, dtype=np.float64)
            m_inv_rest[:3, 3] = -b.head
            m_delta = m_pose @ m_inv_rest
            deltas[bname] = (
                m_delta[:3, :3].astype(np.float32),
                m_delta[:3, 3].astype(np.float32),
                m_delta[:3, :3].astype(np.float32),
            )
        self._skin_cache = deltas
        return deltas


class MeshData:
    def __init__(self, verts: np.ndarray, tris: np.ndarray, normals: np.ndarray) -> None:
        self.verts = np.asarray(verts, dtype=np.float32)
        self.tris = np.asarray(tris, dtype=np.int32)
        self.normals = np.asarray(normals, dtype=np.float32)
        self.vertex_groups: Dict[str, np.ndarray] = {}


class MeshObject(SceneObject):
    def __init__(self, name: str, mesh: MeshData, material: "MaterialSpec", is_floor: bool = False) -> None:
        super().__init__(name)
        self.mesh = mesh
        self.material = material
        self.is_floor = is_floor
        self.armature_ref: Optional[ArmatureObject] = None

    def get_deformed_world_verts_and_normals(self) -> Tuple[np.ndarray, np.ndarray]:
        v = self.mesh.verts
        n = self.mesh.normals
        if len(v) == 0:
            return v, n

        if self.armature_ref is not None and self.mesh.vertex_groups:
            deltas = self.armature_ref.get_skin_deltas()
            v_def = np.zeros_like(v, dtype=np.float32)
            n_def = np.zeros_like(n, dtype=np.float32)
            w_total = np.zeros(len(v), dtype=np.float32)

            for bname, w in self.mesh.vertex_groups.items():
                if bname not in deltas:
                    continue
                mask = w > 1e-6
                if not np.any(mask):
                    continue
                r_m, t_v, _ = deltas[bname]
                wm = w[mask][:, None]
                v_def[mask] += wm * (v[mask] @ r_m.T + t_v[None, :])
                n_def[mask] += wm * (n[mask] @ r_m.T)
                w_total[mask] += w[mask]

            unweighted = w_total < 1e-4
            if np.any(unweighted):
                v_def[unweighted] = v[unweighted]
                n_def[unweighted] = n[unweighted]
        else:
            v_def = v
            n_def = n

        wmat = self.evaluate_world_matrix()
        rw = wmat[:3, :3].astype(np.float32)
        tw = wmat[:3, 3].astype(np.float32)
        vw = v_def @ rw.T + tw[None, :]

        # Normal matrix (inverse-transpose of upper 3x3 for uniform/non-uniform scale)
        try:
            n_mat = np.linalg.inv(wmat[:3, :3]).T.astype(np.float32)
        except np.linalg.LinAlgError:
            n_mat = rw
        nw = n_def @ n_mat.T
        nlen = np.sqrt(np.maximum(np.float32(1e-12), np.sum(nw * nw, axis=1, keepdims=True)))
        nw = nw / nlen
        return vw, nw


class CameraObject(SceneObject):
    def __init__(self, name: str = "MainCamera") -> None:
        super().__init__(name)
        self.target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.lens_mm: float = 35.0
        self.sensor_width: float = 36.0
        self.fstop: float = 2.8
        self.focus_distance: float = 6.0
        self.tracks["target"] = KeyframeTrack()
        self.tracks["lens_mm"] = KeyframeTrack()
        self.tracks["fstop"] = KeyframeTrack()
        self.tracks["focus_distance"] = KeyframeTrack()


@dataclass
class LightObject:
    name: str
    location: np.ndarray
    direction: np.ndarray
    color: Tuple[float, float, float]
    energy: float
    light_type: str = "AREA"  # "AREA" | "SPOT"
    size_x: float = 2.0
    size_y: float = 2.0
    spot_size_rad: float = math.radians(55.0)
    spot_blend: float = 0.35


class Scene:
    def __init__(self, fps: int = 24, frame_start: int = 1, frame_end: int = 384) -> None:
        self.fps = fps
        self.frame_start = frame_start
        self.frame_end = frame_end
        self.collections: Dict[str, Collection] = {}
        self.objects: List[SceneObject] = []
        self.lights: List[LightObject] = []
        self.camera: Optional[CameraObject] = None
        self.world_horizon: Tuple[float, float, float] = (0.045, 0.075, 0.135)
        self.world_zenith: Tuple[float, float, float] = (0.008, 0.015, 0.036)
        self.world_strength: float = 1.0
        self.use_volumetrics: bool = True
        self.volumetric_density: float = 0.006

    def get_or_create_collection(self, name: str) -> Collection:
        if name not in self.collections:
            self.collections[name] = Collection(name)
        return self.collections[name]

    def add_object(self, obj: SceneObject, collection: Optional[Collection] = None) -> SceneObject:
        self.objects.append(obj)
        if collection is not None:
            collection.objects.append(obj)
        if isinstance(obj, CameraObject) and self.camera is None:
            self.camera = obj
        return obj

    def add_light(self, light: LightObject, collection: Optional[Collection] = None) -> LightObject:
        self.lights.append(light)
        return light

    def frame_set(self, frame_num: float) -> None:
        for obj in self.objects:
            obj.evaluate_tracks(frame_num)


# ==============================================================================
# 1. SCENE CONFIG
# ==============================================================================


@dataclass
class SceneConfig:
    res_x: int = 1280
    res_y: int = 720
    fps: int = 24
    frame_end: int = 384
    quality: str = "balanced"  # "fast" | "balanced" | "high"
    use_dof: bool = True
    use_compositor_glow: bool = True
    use_volumetrics: bool = True
    volumetric_density: float = 0.0055
    exposure: float = 0.0
    enable_micro_bump: bool = True
    skin_subsurface: bool = True
    subsurf_render_boost: int = 0


# ==============================================================================
# 2. MATERIAL LIBRARY & SHADERS
# ==============================================================================


@dataclass
class MaterialSpec:
    mat_id: int
    name: str
    base_color: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    coat: float = 0.0
    coat_roughness: float = 0.1
    sheen: float = 0.0
    specular: float = 0.5
    emission: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    emission_strength: float = 0.0
    is_wet_tarmac: bool = False
    micro_bump: float = 0.0
    bump_scale: float = 40.0


class MaterialLibrary:
    def __init__(self, enable_micro_bump: bool = True, skin_subsurface: bool = True) -> None:
        self.enable_micro_bump = enable_micro_bump
        self.skin_subsurface = skin_subsurface
        self._materials: Dict[str, MaterialSpec] = {}
        self._list: List[MaterialSpec] = []
        self._table_cache: Optional[Dict[str, np.ndarray]] = None
        # Ensure mat_id=0 exists
        self.get_pbr("Default", (0.5, 0.5, 0.5, 1.0))

    def get_pbr(
        self,
        name: str,
        rgba: Tuple[float, float, float, float],
        roughness: float = 0.5,
        metallic: float = 0.0,
        coat: float = 0.0,
        coat_roughness: float = 0.1,
        sheen: float = 0.0,
        specular: float = 0.5,
        emission: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        emission_strength: float = 0.0,
        is_wet_tarmac: bool = False,
        micro_bump: float = 0.0,
        bump_scale: float = 40.0,
    ) -> MaterialSpec:
        if name in self._materials:
            return self._materials[name]
        spec = MaterialSpec(
            mat_id=len(self._list),
            name=name,
            base_color=rgba,
            roughness=roughness,
            metallic=metallic,
            coat=coat,
            coat_roughness=coat_roughness,
            sheen=sheen,
            specular=specular,
            emission=emission,
            emission_strength=emission_strength,
            is_wet_tarmac=is_wet_tarmac,
            micro_bump=micro_bump if self.enable_micro_bump else 0.0,
            bump_scale=bump_scale,
        )
        self._materials[name] = spec
        self._list.append(spec)
        self._table_cache = None
        return spec

    def as_lookup_tables(self) -> Dict[str, np.ndarray]:
        if self._table_cache is not None:
            return self._table_cache
        n = len(self._list)
        base_color = np.zeros((n, 3), dtype=np.float32)
        roughness = np.zeros(n, dtype=np.float32)
        metallic = np.zeros(n, dtype=np.float32)
        coat = np.zeros(n, dtype=np.float32)
        coat_roughness = np.zeros(n, dtype=np.float32)
        sheen = np.zeros(n, dtype=np.float32)
        specular = np.zeros(n, dtype=np.float32)
        emission = np.zeros((n, 3), dtype=np.float32)
        is_wet_tarmac = np.zeros(n, dtype=bool)
        micro_bump = np.zeros(n, dtype=np.float32)
        bump_scale = np.zeros(n, dtype=np.float32)

        for i, m in enumerate(self._list):
            base_color[i] = m.base_color[:3]
            roughness[i] = m.roughness
            metallic[i] = m.metallic
            coat[i] = m.coat
            coat_roughness[i] = m.coat_roughness
            sheen[i] = m.sheen
            specular[i] = m.specular
            emission[i] = np.asarray(m.emission[:3], dtype=np.float32) * np.float32(m.emission_strength)
            is_wet_tarmac[i] = m.is_wet_tarmac
            micro_bump[i] = m.micro_bump
            bump_scale[i] = m.bump_scale

        self._table_cache = {
            "base_color": base_color,
            "roughness": roughness,
            "metallic": metallic,
            "coat": coat,
            "coat_roughness": coat_roughness,
            "sheen": sheen,
            "specular": specular,
            "emission": emission,
            "is_wet_tarmac": is_wet_tarmac,
            "micro_bump": micro_bump,
            "bump_scale": bump_scale,
        }
        return self._table_cache

    def mannequin_clay(self, name: str = "MannequinClay", rgb: Tuple[float, float, float] = (0.70, 0.56, 0.46)) -> MaterialSpec:
        return self.get_pbr(
            name,
            (*rgb, 1.0),
            roughness=0.58 if self.skin_subsurface else 0.65,
            sheen=0.22 if self.skin_subsurface else 0.08,
            specular=0.45,
            micro_bump=0.012,
            bump_scale=80.0,
        )

    def fabric(
        self,
        name: str,
        rgb: Tuple[float, float, float],
        roughness: float = 0.78,
        sheen: float = 0.52,
    ) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=roughness, sheen=sheen, specular=0.28, micro_bump=0.035, bump_scale=95.0
        )

    def leather(self, name: str, rgb: Tuple[float, float, float] = (0.04, 0.038, 0.036)) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=0.34, coat=0.32, coat_roughness=0.18, specular=0.55, micro_bump=0.025, bump_scale=75.0
        )

    def car_paint(self, name: str, rgb: Tuple[float, float, float]) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=0.24, metallic=0.35, coat=0.90, coat_roughness=0.06, specular=0.70
        )

    def tinted_glass(self, name: str, rgb: Tuple[float, float, float] = (0.015, 0.025, 0.040)) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=0.06, metallic=0.12, coat=0.95, coat_roughness=0.03, specular=0.95
        )

    def chrome(self, name: str = "Chrome") -> MaterialSpec:
        return self.get_pbr(name, (0.84, 0.86, 0.90, 1.0), roughness=0.14, metallic=0.96, specular=0.90)

    def gunmetal_joint(self, name: str = "GunmetalJoint") -> MaterialSpec:
        return self.get_pbr(name, (0.06, 0.068, 0.082, 1.0), roughness=0.36, metallic=0.78, specular=0.60)

    def rubber_tire(self, name: str = "RubberTire") -> MaterialSpec:
        return self.get_pbr(name, (0.025, 0.026, 0.028, 1.0), roughness=0.74, specular=0.25, micro_bump=0.045, bump_scale=70.0)

    def gold_trim(self, name: str = "BrushedGold") -> MaterialSpec:
        return self.get_pbr(name, (0.85, 0.64, 0.22, 1.0), roughness=0.26, metallic=0.92, specular=0.80)

    def get_wet_tarmac(self, name: str = "WetTarmac") -> MaterialSpec:
        return self.get_pbr(name, (0.022, 0.026, 0.034, 1.0), roughness=0.25, specular=0.72, is_wet_tarmac=True)

    def emissive(self, name: str, rgb: Tuple[float, float, float], strength: float = 5.0) -> MaterialSpec:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.2, emission=(*rgb, 1.0), emission_strength=strength)

    def wood(self, name: str, rgb: Tuple[float, float, float] = (0.22, 0.12, 0.06), roughness: float = 0.44) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=roughness, coat=0.18, coat_roughness=0.18, specular=0.45, micro_bump=0.045, bump_scale=65.0
        )

    def foliage(self, name: str, rgb: Tuple[float, float, float] = (0.09, 0.22, 0.11), roughness: float = 0.68) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=roughness, sheen=0.28, specular=0.28, micro_bump=0.06, bump_scale=42.0
        )

    def stone_slate(self, name: str, rgb: Tuple[float, float, float] = (0.14, 0.15, 0.17), roughness: float = 0.62) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=roughness, specular=0.40, micro_bump=0.055, bump_scale=48.0
        )

    def cloud_puff(self, name: str = "TwilightCloud", rgb: Tuple[float, float, float] = (0.66, 0.73, 0.88)) -> MaterialSpec:
        return self.get_pbr(
            name, (*rgb, 1.0), roughness=0.92, sheen=0.82, specular=0.10,
            emission=(0.20, 0.25, 0.36, 1.0), emission_strength=0.65,
        )

    def ceramic(self, name: str, rgb: Tuple[float, float, float] = (0.82, 0.80, 0.76)) -> MaterialSpec:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.22, coat=0.70, coat_roughness=0.06, specular=0.60)

    def paper(self, name: str, rgb: Tuple[float, float, float] = (0.76, 0.66, 0.48)) -> MaterialSpec:
        return self.get_pbr(name, (*rgb, 1.0), roughness=0.84, sheen=0.15, specular=0.22)

    def asphalt_road(self, name: str = "WetAsphaltRoad") -> MaterialSpec:
        return self.get_pbr(name, (0.026, 0.030, 0.038, 1.0), roughness=0.26, specular=0.65, is_wet_tarmac=True)


# ==============================================================================
# 3. POLYBUFFER & MESH BUILDER (LOFTING, TUBES, SUBSURF, AUTO-SMOOTH)
# ==============================================================================


class PolyBuffer:
    def __init__(self) -> None:
        self.verts: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, ...]] = []

    def add_vert(self, pt: Tuple[float, float, float]) -> int:
        idx = len(self.verts)
        self.verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
        return idx

    def add_face(self, face: Tuple[int, ...]) -> None:
        if len(face) >= 3:
            self.faces.append(tuple(int(i) for i in face))


class MeshBuilder:
    SUBSURF_RENDER_BOOST: int = 0

    @staticmethod
    def make_superellipse_ring(
        center: Tuple[float, float, float],
        rx: float,
        ry: float,
        n_segs: int = 16,
        power: float = 2.0,
        axis: str = "Z",
    ) -> List[Tuple[float, float, float]]:
        cx, cy, cz = center
        pts: List[Tuple[float, float, float]] = []
        exp = 2.0 / max(0.25, float(power))
        for i in range(n_segs):
            ang = 2.0 * math.pi * i / n_segs
            ca, sa = math.cos(ang), math.sin(ang)
            u = math.copysign(abs(ca) ** exp, ca) * rx
            v = math.copysign(abs(sa) ** exp, sa) * ry
            if axis == "Y":
                pts.append((cx + u, cy, cz + v))
            elif axis == "X":
                pts.append((cx, cy + u, cz + v))
            else:
                pts.append((cx + u, cy + v, cz))
        return pts

    @staticmethod
    def add_loft(
        bm: PolyBuffer,
        rings: Sequence[Sequence[Tuple[float, float, float]]],
        cap_start: bool = True,
        cap_end: bool = True,
        closed: bool = False,
    ) -> List[List[int]]:
        if len(rings) < 2:
            return []
        n_ring = len(rings[0])
        ring_ids: List[List[int]] = []
        for r in rings:
            ring_ids.append([bm.add_vert(pt) for pt in r])

        n_r = len(ring_ids)
        end_i = n_r if closed else n_r - 1
        for i in range(end_i):
            r0 = ring_ids[i]
            r1 = ring_ids[(i + 1) % n_r]
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                bm.add_face((r0[j], r0[jn], r1[jn], r1[j]))

        if not closed:
            if cap_start and n_ring >= 3:
                bm.add_face(tuple(reversed(ring_ids[0])))
            if cap_end and n_ring >= 3:
                bm.add_face(tuple(ring_ids[-1]))
        return ring_ids

    @staticmethod
    def add_box(
        bm: PolyBuffer,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        rot_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> List[int]:
        hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
        local = np.array([
            [-hx, -hy, -hz],
            [ hx, -hy, -hz],
            [ hx,  hy, -hz],
            [-hx,  hy, -hz],
            [-hx, -hy,  hz],
            [ hx, -hy,  hz],
            [ hx,  hy,  hz],
            [-hx,  hy,  hz],
        ], dtype=np.float64)
        rmat = euler_xyz_to_mat3(rot_euler)
        world = local @ rmat.T + np.asarray(center, dtype=np.float64)[None, :]
        vids = [bm.add_vert((float(p[0]), float(p[1]), float(p[2]))) for p in world]
        quads = [
            (0, 3, 2, 1),  # -Z
            (4, 5, 6, 7),  # +Z
            (0, 1, 5, 4),  # -Y
            (2, 3, 7, 6),  # +Y
            (1, 2, 6, 5),  # +X
            (3, 0, 4, 7),  # -X
        ]
        for a, b, c, d in quads:
            bm.add_face((vids[a], vids[b], vids[c], vids[d]))
        return vids

    @staticmethod
    def add_uv_sphere(
        bm: PolyBuffer,
        center: Tuple[float, float, float],
        radii: Tuple[float, float, float],
        u_segments: int = 16,
        v_segments: int = 10,
    ) -> List[int]:
        cx, cy, cz = center
        rx, ry, rz = radii
        added: List[int] = []
        south = bm.add_vert((cx, cy, cz - rz))
        added.append(south)
        rings: List[List[int]] = []
        for iv in range(1, v_segments):
            phi = -0.5 * math.pi + math.pi * (iv / v_segments)
            cp, sp = math.cos(phi), math.sin(phi)
            ring = []
            for iu in range(u_segments):
                th = 2.0 * math.pi * iu / u_segments
                vid = bm.add_vert((cx + rx * cp * math.cos(th), cy + ry * cp * math.sin(th), cz + rz * sp))
                ring.append(vid)
                added.append(vid)
            rings.append(ring)
        north = bm.add_vert((cx, cy, cz + rz))
        added.append(north)

        for iu in range(u_segments):
            iun = (iu + 1) % u_segments
            bm.add_face((south, rings[0][iun], rings[0][iu]))
        for iv in range(len(rings) - 1):
            r0, r1 = rings[iv], rings[iv + 1]
            for iu in range(u_segments):
                iun = (iu + 1) % u_segments
                bm.add_face((r0[iu], r0[iun], r1[iun], r1[iu]))
        top_r = rings[-1]
        for iu in range(u_segments):
            iun = (iu + 1) % u_segments
            bm.add_face((top_r[iu], top_r[iun], north))
        return added

    @staticmethod
    def add_organic_sphere(
        bm: PolyBuffer,
        center: Tuple[float, float, float],
        radii: Tuple[float, float, float],
        u_segments: int = 18,
        v_segments: int = 12,
        seed: float = 0.0,
        noise_amp: float = 0.16,
        flatten_bottom: float = 0.0,
    ) -> List[int]:
        """Organic displaced UV-sphere for natural foliage canopies, shrubbery & 3D cloud puffs."""
        cx, cy, cz = center
        rx, ry, rz = radii

        def disp(ux: float, uy: float, uz: float) -> Tuple[float, float, float]:
            n1 = math.sin(ux * 3.1 + seed * 1.7) * math.cos(uy * 3.3 - seed * 0.9) * math.cos(uz * 2.9 + seed * 0.5)
            n2 = math.sin(ux * 5.7 - uz * 4.3 + seed * 2.3) * math.cos(uy * 5.1 + seed * 1.1)
            scale = 1.0 + noise_amp * (0.65 * n1 + 0.35 * n2)
            dx = rx * ux * scale
            dy = ry * uy * scale
            dz = rz * uz * scale
            if flatten_bottom > 0.0 and dz < 0.0:
                dz *= (1.0 - flatten_bottom)
            return (cx + dx, cy + dy, cz + dz)

        added: List[int] = []
        south = bm.add_vert(disp(0.0, 0.0, -1.0))
        added.append(south)
        rings: List[List[int]] = []
        for iv in range(1, v_segments):
            phi = -0.5 * math.pi + math.pi * (iv / v_segments)
            cp, sp = math.cos(phi), math.sin(phi)
            ring = []
            for iu in range(u_segments):
                th = 2.0 * math.pi * iu / u_segments
                vid = bm.add_vert(disp(cp * math.cos(th), cp * math.sin(th), sp))
                ring.append(vid)
                added.append(vid)
            rings.append(ring)
        north = bm.add_vert(disp(0.0, 0.0, 1.0))
        added.append(north)

        for iu in range(u_segments):
            iun = (iu + 1) % u_segments
            bm.add_face((south, rings[0][iun], rings[0][iu]))
        for iv in range(len(rings) - 1):
            r0, r1 = rings[iv], rings[iv + 1]
            for iu in range(u_segments):
                iun = (iu + 1) % u_segments
                bm.add_face((r0[iu], r0[iun], r1[iun], r1[iu]))
        top_r = rings[-1]
        for iu in range(u_segments):
            iun = (iu + 1) % u_segments
            bm.add_face((top_r[iu], top_r[iun], north))
        return added

    @staticmethod
    def add_curved_tube(
        bm: PolyBuffer,
        points: Sequence[Tuple[float, float, float]],
        radii: Sequence[Tuple[float, float]],
        n_segs: int = 8,
        up_hint: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        cap_start: bool = True,
        cap_end: bool = True,
    ) -> List[List[int]]:
        """Sweeps an elliptical cross-section along `points` using parallel transport frames."""
        if len(points) < 2:
            return []
        pts = [vec3(p) for p in points]
        n_pts = len(pts)

        tangents: List[np.ndarray] = []
        for i in range(n_pts):
            if i == 0:
                t = pts[1] - pts[0]
            elif i == n_pts - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            tn = normalize(t)
            if np.linalg.norm(tn) < 1e-8:
                tn = np.array([0.0, 0.0, 1.0])
            tangents.append(tn)

        up = normalize(vec3(up_hint))
        if abs(float(np.dot(tangents[0], up))) > 0.96:
            up = np.array([1.0, 0.0, 0.0]) if abs(tangents[0][0]) < 0.9 else np.array([0.0, 1.0, 0.0])

        n_vec = normalize(np.cross(up, tangents[0]))
        b_vec = normalize(np.cross(tangents[0], n_vec))

        rings: List[List[Tuple[float, float, float]]] = []
        for i in range(n_pts):
            if i > 0:
                rm = rotation_between_vectors_mat3(tangents[i - 1], tangents[i])
                n_vec = normalize(rm @ n_vec)
                b_vec = normalize(np.cross(tangents[i], n_vec))
            rx, ry = radii[min(i, len(radii) - 1)]
            ring_pts: List[Tuple[float, float, float]] = []
            for s in range(n_segs):
                ang = 2.0 * math.pi * s / n_segs
                off = (rx * math.cos(ang)) * n_vec + (ry * math.sin(ang)) * b_vec
                p = pts[i] + off
                ring_pts.append((float(p[0]), float(p[1]), float(p[2])))
            rings.append(ring_pts)

        return MeshBuilder.add_loft(bm, rings, cap_start=cap_start, cap_end=cap_end)

    @staticmethod
    def add_frustum(
        bm: PolyBuffer,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        r0: float,
        r1: float,
        n_segs: int = 16,
        cap_start: bool = True,
        cap_end: bool = True,
    ) -> List[int]:
        """Cylinder / tapered cone frustum between two 3D endpoints."""
        ring_ids = MeshBuilder.add_curved_tube(
            bm, [p0, p1], [(r0, r0), (r1, r1)], n_segs=n_segs, cap_start=cap_start, cap_end=cap_end
        )
        return [vid for r in ring_ids for vid in r]

    @staticmethod
    def add_grid(
        bm: PolyBuffer,
        x_segments: int = 16,
        y_segments: int = 16,
        size: float = 120.0,
        z: float = 0.0,
    ) -> None:
        half = 0.5 * size
        xs = np.linspace(-half, half, x_segments + 1)
        ys = np.linspace(-half, half, y_segments + 1)
        grid_ids = np.zeros((y_segments + 1, x_segments + 1), dtype=np.int32)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                grid_ids[iy, ix] = bm.add_vert((float(x), float(y), float(z)))
        for iy in range(y_segments):
            for ix in range(x_segments):
                v00 = int(grid_ids[iy, ix])
                v10 = int(grid_ids[iy, ix + 1])
                v11 = int(grid_ids[iy + 1, ix + 1])
                v01 = int(grid_ids[iy + 1, ix])
                bm.add_face((v00, v10, v11, v01))

    @staticmethod
    def _weld_vertices(
        verts: np.ndarray,
        faces: List[Tuple[int, ...]],
        tol: float = 1e-5,
    ) -> Tuple[np.ndarray, List[Tuple[int, ...]]]:
        if len(verts) == 0:
            return verts, faces
        inv_tol = 1.0 / max(1e-9, tol)
        keys = np.round(verts * inv_tol).astype(np.int64)
        unique_map: Dict[Tuple[int, int, int], int] = {}
        remap = np.zeros(len(verts), dtype=np.int32)
        new_verts: List[np.ndarray] = []
        for i in range(len(verts)):
            k = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]))
            nid = unique_map.get(k)
            if nid is None:
                nid = len(new_verts)
                unique_map[k] = nid
                new_verts.append(verts[i])
            remap[i] = nid

        new_faces: List[Tuple[int, ...]] = []
        for f in faces:
            rf = [int(remap[idx]) for idx in f]
            cleaned: List[int] = []
            for idx in rf:
                if not cleaned or cleaned[-1] != idx:
                    cleaned.append(idx)
            if len(cleaned) >= 3 and cleaned[0] == cleaned[-1]:
                cleaned.pop()
            if len(cleaned) >= 3 and len(set(cleaned)) >= 3:
                new_faces.append(tuple(cleaned))
        return np.asarray(new_verts, dtype=np.float64), new_faces

    @staticmethod
    def _recalc_normals_outward(verts: np.ndarray, faces: List[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
        if len(faces) == 0:
            return faces
        # Build directed edge -> faces map to orient connected components consistently
        edge_to_faces: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for fi, f in enumerate(faces):
            nf = len(f)
            for k in range(nf):
                a, b = f[k], f[(k + 1) % nf]
                ek = (a, b) if a < b else (b, a)
                direction = 1 if a < b else -1
                edge_to_faces.setdefault(ek, []).append((fi, direction))

        adj: List[List[Tuple[int, bool]]] = [[] for _ in range(len(faces))]
        for flist in edge_to_faces.values():
            if len(flist) == 2:
                (f0, d0), (f1, d1) = flist
                same_flip = (d0 == d1)  # opposite directed traversal means consistent winding
                adj[f0].append((f1, same_flip))
                adj[f1].append((f0, same_flip))

        visited = [False] * len(faces)
        flipped = [False] * len(faces)
        out_faces = list(faces)

        for start in range(len(faces)):
            if visited[start]:
                continue
            comp: List[int] = []
            q = deque([start])
            visited[start] = True
            flipped[start] = False
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb, need_flip in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        flipped[nb] = (not flipped[cur]) if need_flip else flipped[cur]
                        q.append(nb)

            # Signed volume check for connected component
            vol6 = 0.0
            for fi in comp:
                f = faces[fi]
                if flipped[fi]:
                    f = tuple(reversed(f))
                v0 = verts[f[0]]
                for k in range(1, len(f) - 1):
                    vol6 += float(np.dot(v0, np.cross(verts[f[k]], verts[f[k + 1]])))
            invert_comp = vol6 < -1e-9
            for fi in comp:
                do_flip = flipped[fi] ^ invert_comp
                if do_flip:
                    out_faces[fi] = tuple(reversed(faces[fi]))
        return out_faces

    @staticmethod
    def _catmull_clark_subdivide(
        verts: np.ndarray,
        faces: List[Tuple[int, ...]],
    ) -> Tuple[np.ndarray, List[Tuple[int, ...]]]:
        n_v = len(verts)
        if n_v == 0 or len(faces) == 0:
            return verts, faces

        face_pts = np.zeros((len(faces), 3), dtype=np.float64)
        edge_faces: Dict[Tuple[int, int], List[int]] = {}
        vert_faces: List[List[int]] = [[] for _ in range(n_v)]
        vert_edges: List[List[Tuple[int, int]]] = [[] for _ in range(n_v)]
        seen_ve: List[set] = [set() for _ in range(n_v)]

        for fi, f in enumerate(faces):
            face_pts[fi] = np.mean(verts[list(f)], axis=0)
            nf = len(f)
            for k in range(nf):
                a, b = f[k], f[(k + 1) % nf]
                vert_faces[a].append(fi)
                ek = (a, b) if a < b else (b, a)
                edge_faces.setdefault(ek, []).append(fi)
                if ek not in seen_ve[a]:
                    seen_ve[a].add(ek)
                    vert_edges[a].append(ek)
                if ek not in seen_ve[b]:
                    seen_ve[b].add(ek)
                    vert_edges[b].append(ek)

        edge_keys = list(edge_faces.keys())
        edge_to_idx = {ek: n_v + len(faces) + ei for ei, ek in enumerate(edge_keys)}
        edge_pts = np.zeros((len(edge_keys), 3), dtype=np.float64)
        for ei, ek in enumerate(edge_keys):
            a, b = ek
            fs = edge_faces[ek]
            if len(fs) == 2:
                edge_pts[ei] = 0.25 * (verts[a] + verts[b] + face_pts[fs[0]] + face_pts[fs[1]])
            else:
                edge_pts[ei] = 0.5 * (verts[a] + verts[b])

        new_orig = np.zeros_like(verts)
        for vi in range(n_v):
            fs = vert_faces[vi]
            es = vert_edges[vi]
            bnd_edges = [ek for ek in es if len(edge_faces[ek]) == 1]
            if bnd_edges:
                pts_b = [0.5 * (verts[ek[0]] + verts[ek[1]]) for ek in bnd_edges]
                new_orig[vi] = 0.5 * verts[vi] + 0.5 * np.mean(pts_b, axis=0)
            elif len(fs) >= 3 and len(es) == len(fs):
                n = float(len(fs))
                f_avg = np.mean(face_pts[fs], axis=0)
                r_avg = np.mean([0.5 * (verts[ek[0]] + verts[ek[1]]) for ek in es], axis=0)
                new_orig[vi] = (f_avg + 2.0 * r_avg + (n - 3.0) * verts[vi]) / n
            else:
                new_orig[vi] = verts[vi]

        all_verts = np.vstack([new_orig, face_pts, edge_pts])
        new_faces: List[Tuple[int, ...]] = []
        for fi, f in enumerate(faces):
            fp_idx = n_v + fi
            nf = len(f)
            for k in range(nf):
                v_cur = f[k]
                v_next = f[(k + 1) % nf]
                v_prev = f[(k - 1) % nf]
                e_next = edge_to_idx[(v_cur, v_next) if v_cur < v_next else (v_next, v_cur)]
                e_prev = edge_to_idx[(v_prev, v_cur) if v_prev < v_cur else (v_cur, v_prev)]
                new_faces.append((v_cur, e_next, fp_idx, e_prev))
        return all_verts, new_faces

    @staticmethod
    def _triangulate_and_normals(
        verts: np.ndarray,
        faces: List[Tuple[int, ...]],
        smooth: bool,
        auto_smooth_deg: float = 42.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tris = []
        for f in faces:
            for k in range(1, len(f) - 1):
                tris.append((f[0], f[k], f[k + 1]))
        if not tris:
            return verts, np.zeros((0, 3), dtype=np.int32), np.zeros_like(verts)

        tri_arr = np.asarray(tris, dtype=np.int32)
        p0 = verts[tri_arr[:, 0]]
        p1 = verts[tri_arr[:, 1]]
        p2 = verts[tri_arr[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn_len = np.maximum(1e-10, np.linalg.norm(fn, axis=1, keepdims=True))
        fn_unit = fn / fn_len

        if not smooth:
            flat_verts = verts[tri_arr.ravel()]
            flat_tris = np.arange(len(tri_arr) * 3, dtype=np.int32).reshape(-1, 3)
            flat_norms = np.repeat(fn_unit, 3, axis=0)
            return flat_verts, flat_tris, flat_norms

        # Vectorized fast smooth path: compute vertex normals, check if any corner deviates > auto_smooth_deg
        vn = np.zeros_like(verts, dtype=np.float64)
        np.add.at(vn, tri_arr[:, 0], fn)
        np.add.at(vn, tri_arr[:, 1], fn)
        np.add.at(vn, tri_arr[:, 2], fn)
        vlen = np.maximum(1e-8, np.linalg.norm(vn, axis=1, keepdims=True))
        vn_unit = vn / vlen

        cos_thresh = math.cos(math.radians(auto_smooth_deg))
        d0 = np.einsum("ij,ij->i", fn_unit, vn_unit[tri_arr[:, 0]])
        d1 = np.einsum("ij,ij->i", fn_unit, vn_unit[tri_arr[:, 1]])
        d2 = np.einsum("ij,ij->i", fn_unit, vn_unit[tri_arr[:, 2]])
        sharp_tris = (d0 < cos_thresh) | (d1 < cos_thresh) | (d2 < cos_thresh)
        if not np.any(sharp_tris):
            return verts, tri_arr, vn_unit

        sharp_verts_mask = np.zeros(len(verts), dtype=bool)
        sharp_verts_mask[tri_arr[sharp_tris].ravel()] = True
        vert_tris: Dict[int, List[int]] = {}
        for ti in range(len(tri_arr)):
            for c in range(3):
                vi = int(tri_arr[ti, c])
                if sharp_verts_mask[vi]:
                    vert_tris.setdefault(vi, []).append(ti)

        corner_norms = vn_unit[tri_arr].copy()
        for vi, t_list in vert_tris.items():
            for ti in t_list:
                nf = fn_unit[ti]
                acc = fn[ti].copy()
                for nb in t_list:
                    if nb != ti and float(np.dot(nf, fn_unit[nb])) >= cos_thresh:
                        acc += fn[nb]
                al = float(np.linalg.norm(acc))
                n_val = acc / max(1e-10, al)
                for c in range(3):
                    if tri_arr[ti, c] == vi:
                        corner_norms[ti, c] = n_val

        split_verts = verts[tri_arr.ravel()]
        split_tris = np.arange(len(tri_arr) * 3, dtype=np.int32).reshape(-1, 3)
        split_norms = corner_norms.reshape(-1, 3)
        return split_verts, split_tris, split_norms

    @staticmethod
    def link_object(
        name: str,
        bm: PolyBuffer,
        scene: Scene,
        collection: Collection,
        material: Optional[MaterialSpec] = None,
        smooth: bool = True,
        bevel_width: float = 0.0,
        bevel_segments: int = 2,
        subsurf_levels: int = 0,
        recalc_normals: bool = True,
        is_floor: bool = False,
    ) -> MeshObject:
        verts = np.asarray(bm.verts, dtype=np.float64)
        faces = list(bm.faces)
        verts, faces = MeshBuilder._weld_vertices(verts, faces, tol=1e-5)
        if recalc_normals:
            faces = MeshBuilder._recalc_normals_outward(verts, faces)

        total_sub = subsurf_levels + (max(0, MeshBuilder.SUBSURF_RENDER_BOOST) if subsurf_levels > 0 else 0)
        for _ in range(total_sub):
            verts, faces = MeshBuilder._catmull_clark_subdivide(verts, faces)

        v_out, tri_out, vn_out = MeshBuilder._triangulate_and_normals(verts, faces, smooth=smooth)
        mesh_data = MeshData(v_out, tri_out, vn_out)
        mat = material if material is not None else MaterialSpec(0, "Default")
        obj = MeshObject(name, mesh_data, mat, is_floor=is_floor)
        scene.add_object(obj, collection)
        return obj


# ==============================================================================
# 4. MANNEQUIN RIG & OUTFIT SPEC (1.80M ANATOMICAL RIG + CLOTHING + ANIMATION)
# ==============================================================================


@dataclass
class OutfitSpec:
    preset: str = "suit"  # "suit" | "trench" | "pilot" | "turtleneck"
    jacket_color: Tuple[float, float, float] = (0.06, 0.075, 0.11)
    trouser_color: Tuple[float, float, float] = (0.05, 0.06, 0.085)
    shirt_color: Tuple[float, float, float] = (0.86, 0.88, 0.90)
    tie_color: Tuple[float, float, float] = (0.28, 0.05, 0.06)
    skin_color: Tuple[float, float, float] = (0.72, 0.56, 0.45)
    shoe_color: Tuple[float, float, float] = (0.03, 0.03, 0.035)
    sunglasses: bool = False
    fedora: bool = False
    pilot_cap: bool = False
    briefcase: bool = False
    pocket_square: bool = False
    wristwatch: bool = True

    @classmethod
    def executive_suit(cls) -> "OutfitSpec":
        return cls(
            preset="suit",
            jacket_color=(0.055, 0.070, 0.105),
            trouser_color=(0.048, 0.060, 0.090),
            shirt_color=(0.88, 0.89, 0.91),
            tie_color=(0.30, 0.05, 0.06),
            sunglasses=False,
            briefcase=True,
            pocket_square=True,
            wristwatch=True,
        )

    @classmethod
    def detective_trench(cls) -> "OutfitSpec":
        return cls(
            preset="trench",
            jacket_color=(0.24, 0.21, 0.17),
            trouser_color=(0.06, 0.065, 0.08),
            shirt_color=(0.82, 0.83, 0.85),
            tie_color=(0.09, 0.10, 0.13),
            sunglasses=True,
            fedora=True,
            briefcase=False,
            wristwatch=True,
        )

    @classmethod
    def pilot_uniform(cls) -> "OutfitSpec":
        return cls(
            preset="pilot",
            jacket_color=(0.04, 0.055, 0.10),
            trouser_color=(0.04, 0.052, 0.09),
            shirt_color=(0.90, 0.91, 0.93),
            tie_color=(0.03, 0.04, 0.08),
            sunglasses=True,
            pilot_cap=True,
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

    @classmethod
    def field_agent(cls) -> "OutfitSpec":
        return cls(
            preset="turtleneck",
            jacket_color=(0.16, 0.22, 0.17),
            trouser_color=(0.10, 0.11, 0.13),
            shirt_color=(0.07, 0.075, 0.09),
            sunglasses=True,
            briefcase=False,
            pocket_square=False,
            wristwatch=True,
        )

    @classmethod
    def casual_blazer(cls) -> "OutfitSpec":
        return cls(
            preset="turtleneck",
            jacket_color=(0.36, 0.30, 0.24),
            trouser_color=(0.12, 0.16, 0.24),
            shirt_color=(0.86, 0.87, 0.89),
            sunglasses=False,
            briefcase=False,
            pocket_square=True,
            wristwatch=True,
        )


class MannequinRig:
    Z_ANKLE = 0.085
    Z_KNEE = 0.520
    Z_HIP = 0.935
    Z_WAIST = 1.075
    Z_CHEST = 1.320
    Z_NECK = 1.520
    Z_HEAD = 1.600
    Z_SHOULDER = 1.445
    Z_ELBOW = 1.165
    Z_WRIST = 0.920

    def __init__(
        self,
        name: str,
        outfit: OutfitSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> None:
        self.name = name
        self.outfit = outfit
        self.mats = mats
        self.scene = scene
        self.collection = collection

        self.armature_obj = ArmatureObject(f"{name}_Armature")
        self.armature_obj.location = vec3(location)
        self.armature_obj.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(self.armature_obj, collection)

        self._build_skeleton()
        self._build_geometry()

    def _build_skeleton(self) -> None:
        arm = self.armature_obj
        arm.add_bone("Root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.25), None)
        arm.add_bone("Pelvis", (0.0, 0.0, self.Z_HIP), (0.0, 0.0, self.Z_WAIST), "Root")
        arm.add_bone("Spine", (0.0, 0.0, self.Z_WAIST), (0.0, 0.0, self.Z_CHEST), "Pelvis")
        arm.add_bone("Chest", (0.0, 0.0, self.Z_CHEST), (0.0, 0.0, self.Z_NECK), "Spine")
        arm.add_bone("Head", (0.0, 0.0, self.Z_HEAD), (0.0, 0.0, 1.80), "Chest")

        for side, sx in (("L", -1.0), ("R", 1.0)):
            hx = sx * 0.095
            arm.add_bone(f"Thigh.{side}", (hx, 0.0, self.Z_HIP), (hx, 0.0, self.Z_KNEE), "Pelvis")
            arm.add_bone(f"Shin.{side}", (hx, 0.0, self.Z_KNEE), (hx, 0.0, self.Z_ANKLE), f"Thigh.{side}")
            arm.add_bone(f"Foot.{side}", (hx, 0.0, self.Z_ANKLE), (hx, 0.16, 0.02), f"Shin.{side}")

            ax = sx * 0.195
            arm.add_bone(f"UpperArm.{side}", (ax, 0.0, self.Z_SHOULDER), (ax, 0.0, self.Z_ELBOW), "Chest")
            arm.add_bone(f"Forearm.{side}", (ax, 0.0, self.Z_ELBOW), (ax, 0.0, self.Z_WRIST), f"UpperArm.{side}")
            arm.add_bone(f"Hand.{side}", (ax, 0.0, self.Z_WRIST), (ax, 0.0, self.Z_WRIST - 0.14), f"Forearm.{side}")

    def _make_rigid_part(
        self,
        part_name: str,
        bm: PolyBuffer,
        bone_name: str,
        material: MaterialSpec,
        bevel_width: float = 0.0,
        subsurf_levels: int = 0,
    ) -> MeshObject:
        obj = MeshBuilder.link_object(
            f"{self.name}_{part_name}",
            bm,
            self.scene,
            self.collection,
            material=material,
            smooth=True,
            bevel_width=bevel_width,
            subsurf_levels=subsurf_levels,
        )
        obj.set_parent(self.armature_obj)
        obj.armature_ref = self.armature_obj
        obj.mesh.vertex_groups[bone_name] = np.ones(len(obj.mesh.verts), dtype=np.float32)
        return obj

    def _make_skinned_z_part(
        self,
        part_name: str,
        bm: PolyBuffer,
        z_bones: Sequence[Tuple[float, str]],
        material: MaterialSpec,
        smooth: bool = True,
        subsurf_levels: int = 0,
    ) -> MeshObject:
        obj = MeshBuilder.link_object(
            f"{self.name}_{part_name}",
            bm,
            self.scene,
            self.collection,
            material=material,
            smooth=smooth,
            subsurf_levels=subsurf_levels,
        )
        obj.set_parent(self.armature_obj)
        obj.armature_ref = self.armature_obj
        vz = obj.mesh.verts[:, 2]
        n_v = len(vz)
        groups: Dict[str, np.ndarray] = {b: np.zeros(n_v, dtype=np.float32) for _, b in z_bones}

        for i in range(n_v):
            z = float(vz[i])
            if z <= z_bones[0][0]:
                groups[z_bones[0][1]][i] += 1.0
            elif z >= z_bones[-1][0]:
                groups[z_bones[-1][1]][i] += 1.0
            else:
                for k in range(len(z_bones) - 1):
                    z0, b0 = z_bones[k]
                    z1, b1 = z_bones[k + 1]
                    if z0 <= z <= z1:
                        t = (z - z0) / max(1e-6, z1 - z0)
                        groups[b0][i] += float(1.0 - t)
                        groups[b1][i] += float(t)
                        break

        for bname, arr in groups.items():
            if np.any(arr > 0.0):
                obj.mesh.vertex_groups[bname] = arr
        return obj

    def _build_geometry(self) -> None:
        skin_mat = self.mats.mannequin_clay(f"{self.name}_Skin", self.outfit.skin_color)
        jacket_mat = self.mats.fabric(f"{self.name}_Jacket", self.outfit.jacket_color, roughness=0.76, sheen=0.45)
        trouser_mat = self.mats.fabric(f"{self.name}_Trousers", self.outfit.trouser_color, roughness=0.78, sheen=0.40)
        shirt_mat = self.mats.fabric(f"{self.name}_Shirt", self.outfit.shirt_color, roughness=0.72, sheen=0.25)
        tie_mat = self.mats.fabric(f"{self.name}_Tie", self.outfit.tie_color, roughness=0.48, sheen=0.35)
        shoe_mat = self.mats.leather(f"{self.name}_Shoes", self.outfit.shoe_color)
        joint_mat = self.mats.gunmetal_joint()
        gold_mat = self.mats.gold_trim()

        is_trench = (self.outfit.preset == "trench")
        is_pilot = (self.outfit.preset == "pilot")
        is_turtleneck = (self.outfit.preset == "turtleneck")

        # 1. Sculpted Head (cranio-facial proportions: nose, brow, cheek, chin, ears)
        bm_head = PolyBuffer()
        head_rings = [
            MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.595), 0.056, 0.068, 20, power=2.2),
            MeshBuilder.make_superellipse_ring((0.0, 0.015, 1.635), 0.072, 0.088, 20, power=2.2),
            MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.685), 0.082, 0.098, 20, power=2.1),
            MeshBuilder.make_superellipse_ring((0.0, 0.004, 1.740), 0.084, 0.102, 20, power=2.0),
            MeshBuilder.make_superellipse_ring((0.0, -0.004, 1.785), 0.066, 0.082, 20, power=2.0),
            MeshBuilder.make_superellipse_ring((0.0, -0.006, 1.806), 0.025, 0.030, 20, power=2.0),
        ]
        MeshBuilder.add_loft(bm_head, head_rings)
        # Sculpted nose bridge & tip
        MeshBuilder.add_curved_tube(
            bm_head,
            [(0.0, 0.096, 1.718), (0.0, 0.114, 1.682), (0.0, 0.118, 1.664), (0.0, 0.096, 1.656)],
            [(0.012, 0.010), (0.011, 0.011), (0.013, 0.012), (0.010, 0.008)],
            n_segs=8,
        )
        # Brow ridge & ears
        MeshBuilder.add_box(bm_head, (0.0, 0.088, 1.720), (0.098, 0.026, 0.016))
        for sx in (-1.0, 1.0):
            MeshBuilder.add_uv_sphere(bm_head, (sx * 0.084, -0.004, 1.690), (0.013, 0.020, 0.032), 10, 8)
        self._make_rigid_part("Head", bm_head, "Head", skin_mat, subsurf_levels=1)

        # 2. Neck
        bm_neck = PolyBuffer()
        neck_rings = [
            MeshBuilder.make_superellipse_ring((0.0, 0.002, 1.495), 0.056, 0.056, 18),
            MeshBuilder.make_superellipse_ring((0.0, 0.005, 1.560), 0.050, 0.052, 18),
            MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.615), 0.048, 0.052, 18),
        ]
        MeshBuilder.add_loft(bm_neck, neck_rings)
        self._make_skinned_z_part("Neck", bm_neck, [(1.50, "Chest"), (1.60, "Head")], skin_mat, subsurf_levels=1)

        # 3. Torso Shell (Suit Jacket / Blazer / Long Trench Coat)
        bm_torso = PolyBuffer()
        if is_trench:
            torso_rings = [
                MeshBuilder.make_superellipse_ring((0.0, -0.004, 0.580), 0.215, 0.158, 28, power=2.6),
                MeshBuilder.make_superellipse_ring((0.0, -0.002, 0.740), 0.198, 0.146, 28, power=2.6),
                MeshBuilder.make_superellipse_ring((0.0,  0.000, 0.945), 0.178, 0.132, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.002, 1.095), 0.154, 0.116, 28, power=2.4),
                MeshBuilder.make_superellipse_ring((0.0,  0.006, 1.290), 0.178, 0.128, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.004, 1.445), 0.194, 0.124, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.002, 1.532), 0.112, 0.095, 28, power=2.2),
            ]
        else:
            torso_rings = [
                MeshBuilder.make_superellipse_ring((0.0,  0.000, 0.760), 0.178, 0.128, 28, power=2.6),
                MeshBuilder.make_superellipse_ring((0.0,  0.000, 0.945), 0.168, 0.122, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.002, 1.095), 0.150, 0.112, 28, power=2.4),
                MeshBuilder.make_superellipse_ring((0.0,  0.006, 1.290), 0.176, 0.126, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.004, 1.445), 0.192, 0.122, 28, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0,  0.002, 1.532), 0.110, 0.094, 28, power=2.2),
            ]
        MeshBuilder.add_loft(bm_torso, torso_rings)
        self._make_skinned_z_part(
            "TorsoShell",
            bm_torso,
            [(self.Z_HIP, "Pelvis"), (self.Z_WAIST, "Spine"), (self.Z_CHEST, "Chest")],
            jacket_mat,
            subsurf_levels=1,
        )

        # 4. Shirt / Turtleneck + Tie + Lapels + Pockets + Pilot/Trench trims
        bm_shirt = PolyBuffer()
        if is_turtleneck:
            MeshBuilder.add_loft(
                bm_shirt,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.310), 0.078, 0.092, 18),
                    MeshBuilder.make_superellipse_ring((0.0, 0.010, 1.500), 0.068, 0.072, 18),
                    MeshBuilder.make_superellipse_ring((0.0, 0.008, 1.568), 0.060, 0.062, 18),
                ],
            )
        else:
            MeshBuilder.add_box(bm_shirt, (0.0, 0.105, 1.380), (0.095, 0.042, 0.300))
            MeshBuilder.add_loft(
                bm_shirt,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.006, 1.495), 0.066, 0.070, 18),
                    MeshBuilder.make_superellipse_ring((0.0, 0.006, 1.552), 0.058, 0.062, 18),
                ],
            )
        self._make_rigid_part("ShirtFront", bm_shirt, "Chest", shirt_mat)

        if not is_turtleneck:
            bm_tie = PolyBuffer()
            MeshBuilder.add_uv_sphere(bm_tie, (0.0, 0.104, 1.500), (0.017, 0.014, 0.017), 14, 10)
            tie_pts = [(0.0, 0.112, 1.490), (0.0, 0.162, 1.380), (0.0, 0.148, 1.240), (0.0, 0.130, 1.135)]
            tie_rads = [(0.012, 0.005), (0.021, 0.006), (0.026, 0.006), (0.004, 0.004)]
            MeshBuilder.add_curved_tube(bm_tie, tie_pts, tie_rads, n_segs=8, up_hint=(0.0, 1.0, 0.0))
            self._make_rigid_part("Tie", bm_tie, "Chest", tie_mat, bevel_width=0.002)

        if not is_pilot:
            bm_lap = PolyBuffer()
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

            bm_pk = PolyBuffer()
            pk_y = 0.143 if is_trench else 0.128
            pk_z = 0.945 if is_trench else 0.960
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_pk, (sx * 0.105, pk_y, pk_z), (0.088, 0.012, 0.022), rot_euler=(0, 0, sx * math.radians(14)))
            self._make_rigid_part("JacketPockets", bm_pk, "Pelvis", jacket_mat, bevel_width=0.002)

        if self.outfit.pocket_square:
            bm_ps = PolyBuffer()
            MeshBuilder.add_box(bm_ps, (-0.095, 0.128, 1.365), (0.042, 0.010, 0.026), rot_euler=(0, 0, math.radians(-10)))
            self._make_rigid_part("PocketSquare", bm_ps, "Chest", shirt_mat)

        if is_trench:
            bm_belt = PolyBuffer()
            MeshBuilder.add_loft(
                bm_belt,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.002, 1.060), 0.160, 0.123, 24, power=2.4),
                    MeshBuilder.make_superellipse_ring((0.0, 0.002, 1.110), 0.160, 0.123, 24, power=2.4),
                ],
            )
            self._make_rigid_part("TrenchBelt", bm_belt, "Spine", jacket_mat)
            bm_bkl = PolyBuffer()
            MeshBuilder.add_box(bm_bkl, (0.0, 0.126, 1.085), (0.056, 0.016, 0.052))
            self._make_rigid_part("TrenchBuckle", bm_bkl, "Spine", gold_mat, bevel_width=0.003)

        if is_pilot:
            bm_ep = PolyBuffer()
            navy_mat = self.mats.fabric(f"{self.name}_EpauletteNavy", (0.04, 0.07, 0.16), roughness=0.55)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_ep, (sx * 0.140, 0.004, 1.495), (0.098, 0.042, 0.010), rot_euler=(0, sx * math.radians(-14), 0))
            self._make_rigid_part("Epaulettes", bm_ep, "Chest", navy_mat)
            bm_gold = PolyBuffer()
            for sx in (-1.0, 1.0):
                for gi in range(4):
                    MeshBuilder.add_box(bm_gold, (sx * (0.110 + gi * 0.016), 0.004, 1.503), (0.007, 0.040, 0.004))
            self._make_rigid_part("PilotGoldStripes", bm_gold, "Chest", gold_mat, bevel_width=0.001)

        # 5. Arms, Cuffs, Wrists, Watch, 5-Finger Articulated Hands
        for side, sx in (("L", -1.0), ("R", 1.0)):
            ax = sx * 0.195
            bm_arm = PolyBuffer()
            arm_rings = [
                MeshBuilder.make_superellipse_ring((ax, 0.0, 0.955), 0.044, 0.044, 18),
                MeshBuilder.make_superellipse_ring((ax, 0.0, 1.050), 0.050, 0.050, 18),
                MeshBuilder.make_superellipse_ring((ax, 0.0, 1.165), 0.054, 0.054, 18),
                MeshBuilder.make_superellipse_ring((ax, 0.0, 1.310), 0.062, 0.062, 18),
                MeshBuilder.make_superellipse_ring((ax, 0.0, 1.445), 0.068, 0.066, 18),
                MeshBuilder.make_superellipse_ring((ax - sx * 0.035, 0.0, 1.480), 0.054, 0.056, 18),
            ]
            MeshBuilder.add_loft(bm_arm, arm_rings)
            self._make_skinned_z_part(
                f"Arm.{side}",
                bm_arm,
                [(self.Z_WRIST + 0.03, f"Forearm.{side}"), (self.Z_ELBOW, f"UpperArm.{side}"), (self.Z_SHOULDER, "Chest")],
                jacket_mat,
                subsurf_levels=1,
            )

            bm_cuff = PolyBuffer()
            MeshBuilder.add_loft(
                bm_cuff,
                [
                    MeshBuilder.make_superellipse_ring((ax, 0.0, 0.928), 0.038, 0.036, 14),
                    MeshBuilder.make_superellipse_ring((ax, 0.0, 0.962), 0.040, 0.038, 14),
                ],
            )
            self._make_rigid_part(f"Cuff.{side}", bm_cuff, f"Forearm.{side}", shirt_mat)

            bm_wr = PolyBuffer()
            MeshBuilder.add_uv_sphere(bm_wr, (ax, 0.0, 0.926), (0.030, 0.024, 0.023), 12, 8)
            self._make_rigid_part(f"Wrist.{side}", bm_wr, f"Forearm.{side}", joint_mat)

            if self.outfit.wristwatch and side == "L":
                bm_w = PolyBuffer()
                MeshBuilder.add_loft(
                    bm_w,
                    [
                        MeshBuilder.make_superellipse_ring((ax, 0.0, 0.940), 0.036, 0.032, 16),
                        MeshBuilder.make_superellipse_ring((ax, 0.0, 0.958), 0.036, 0.032, 16),
                    ],
                )
                MeshBuilder.add_box(bm_w, (ax + sx * 0.036, 0.0, 0.949), (0.010, 0.028, 0.026))
                self._make_rigid_part("Wristwatch", bm_w, f"Forearm.{side}", gold_mat)

            bm_hand = PolyBuffer()
            MeshBuilder.add_loft(
                bm_hand,
                [
                    MeshBuilder.make_superellipse_ring((ax, 0.0, 0.835), 0.018, 0.042, 16, power=2.6),
                    MeshBuilder.make_superellipse_ring((ax, 0.0, 0.915), 0.020, 0.036, 16, power=2.4),
                ],
            )
            # 4 fingers + thumb
            for fi, fy in enumerate((-0.028, -0.009, 0.009, 0.027)):
                flen = 0.068 - abs(fi - 1.5) * 0.007
                MeshBuilder.add_curved_tube(
                    bm_hand,
                    [(ax, fy, 0.838), (ax, fy, 0.838 - flen * 0.55), (ax - sx * 0.006, fy, 0.838 - flen)],
                    [(0.008, 0.008), (0.007, 0.007), (0.0055, 0.0055)],
                    n_segs=8,
                )
            MeshBuilder.add_curved_tube(
                bm_hand,
                [(ax, 0.034, 0.895), (ax, 0.056, 0.865), (ax - sx * 0.005, 0.058, 0.840)],
                [(0.010, 0.010), (0.008, 0.008), (0.0065, 0.0065)],
                n_segs=8,
            )
            self._make_rigid_part(f"Hand.{side}", bm_hand, f"Hand.{side}", skin_mat, subsurf_levels=1)

        # 6. Pelvis Trousers, Legs, Ankles & Dress Shoes
        bm_pt = PolyBuffer()
        MeshBuilder.add_loft(
            bm_pt,
            [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.855), 0.158, 0.112, 22, power=2.5),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, 0.985), 0.156, 0.112, 22, power=2.4),
            ],
        )
        self._make_rigid_part("PelvisTrousers", bm_pt, "Pelvis", trouser_mat, subsurf_levels=1)

        for side, sx in (("L", -1.0), ("R", 1.0)):
            lx = sx * 0.095
            bm_leg = PolyBuffer()
            leg_rings = [
                MeshBuilder.make_superellipse_ring((lx, 0.0, 0.080), 0.052, 0.054, 18),
                MeshBuilder.make_superellipse_ring((lx, 0.0, 0.300), 0.064, 0.068, 18),
                MeshBuilder.make_superellipse_ring((lx, 0.0, 0.520), 0.070, 0.072, 18),
                MeshBuilder.make_superellipse_ring((lx, 0.0, 0.740), 0.084, 0.086, 18),
                MeshBuilder.make_superellipse_ring((lx, 0.0, 0.950), 0.090, 0.092, 18),
            ]
            MeshBuilder.add_loft(bm_leg, leg_rings)
            self._make_skinned_z_part(
                f"Leg.{side}",
                bm_leg,
                [(self.Z_ANKLE, f"Shin.{side}"), (self.Z_KNEE, f"Thigh.{side}"), (self.Z_HIP, "Pelvis")],
                trouser_mat,
                subsurf_levels=1,
            )

            bm_ank = PolyBuffer()
            MeshBuilder.add_uv_sphere(bm_ank, (lx, 0.0, 0.076), (0.036, 0.036, 0.024), 12, 8)
            self._make_rigid_part(f"Ankle.{side}", bm_ank, f"Shin.{side}", joint_mat)

            bm_shoe = PolyBuffer()
            shoe_rings = [
                MeshBuilder.make_superellipse_ring((lx, -0.038, 0.042), 0.044, 0.045, 16, power=2.6),
                MeshBuilder.make_superellipse_ring((lx,  0.035, 0.045), 0.050, 0.055, 16, power=2.6),
                MeshBuilder.make_superellipse_ring((lx,  0.145, 0.032), 0.044, 0.042, 16, power=2.4),
                MeshBuilder.make_superellipse_ring((lx,  0.205, 0.020), 0.026, 0.020, 16, power=2.2),
            ]
            MeshBuilder.add_loft(bm_shoe, shoe_rings)
            MeshBuilder.add_box(bm_shoe, (lx, 0.072, 0.010), (0.094, 0.255, 0.020))
            self._make_rigid_part(f"Shoe.{side}", bm_shoe, f"Foot.{side}", shoe_mat, subsurf_levels=1)

        # 7. Headwear, Eyewear & Briefcase
        if self.outfit.sunglasses:
            bm_sg = PolyBuffer()
            glass_mat = self.mats.tinted_glass(f"{self.name}_Sunglasses", (0.012, 0.014, 0.020))
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_sg, (sx * 0.034, 0.096, 1.705), (0.042, 0.012, 0.024))
                MeshBuilder.add_box(bm_sg, (sx * 0.072, 0.042, 1.708), (0.008, 0.115, 0.008))
            MeshBuilder.add_box(bm_sg, (0.0, 0.098, 1.708), (0.028, 0.010, 0.008))
            self._make_rigid_part("Sunglasses", bm_sg, "Head", glass_mat)

        if self.outfit.fedora:
            bm_fed = PolyBuffer()
            MeshBuilder.add_loft(
                bm_fed,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.750), 0.148, 0.172, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.760), 0.148, 0.172, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.765), 0.092, 0.110, 24),
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.845), 0.076, 0.094, 24),
                ],
            )
            self._make_rigid_part("Fedora", bm_fed, "Head", jacket_mat, subsurf_levels=1)
            bm_fb = PolyBuffer()
            MeshBuilder.add_loft(
                bm_fb,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.760), 0.094, 0.112, 20),
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.788), 0.092, 0.110, 20),
                ],
            )
            self._make_rigid_part("FedoraBand", bm_fb, "Head", shoe_mat)

        if self.outfit.pilot_cap:
            bm_cap = PolyBuffer()
            MeshBuilder.add_loft(
                bm_cap,
                [
                    MeshBuilder.make_superellipse_ring((0.0, 0.0, 1.755), 0.092, 0.108, 22),
                    MeshBuilder.make_superellipse_ring((0.0, -0.01, 1.825), 0.106, 0.122, 22),
                ],
            )
            self._make_rigid_part("PilotCap", bm_cap, "Head", jacket_mat, subsurf_levels=1)
            bm_vis = PolyBuffer()
            MeshBuilder.add_box(bm_vis, (0.0, 0.115, 1.752), (0.145, 0.075, 0.012), rot_euler=(math.radians(16), 0, 0))
            self._make_rigid_part("PilotVisor", bm_vis, "Head", shoe_mat)
            bm_emb = PolyBuffer()
            MeshBuilder.add_box(bm_emb, (0.0, 0.105, 1.795), (0.042, 0.010, 0.022))
            self._make_rigid_part("PilotEmblem", bm_emb, "Head", gold_mat)

        if self.outfit.briefcase:
            bm_bc = PolyBuffer()
            bx = 0.255
            MeshBuilder.add_box(bm_bc, (bx, 0.02, 0.640), (0.095, 0.410, 0.295))
            MeshBuilder.add_curved_tube(
                bm_bc,
                [(bx, -0.06, 0.788), (bx, -0.05, 0.835), (bx, 0.05, 0.835), (bx, 0.06, 0.788)],
                [(0.010, 0.010)] * 4,
                n_segs=8,
            )
            self._make_rigid_part("Briefcase", bm_bc, "Hand.R", shoe_mat, bevel_width=0.005)

    def animate_walk_then_talk(
        self,
        start_pos: Tuple[float, float, float],
        end_pos: Tuple[float, float, float],
        walk_frames: Tuple[int, int] = (24, 190),
        total_frames: int = 384,
        talk_yaw_deg: float = 0.0,
        head_look_yaw_deg: float = 0.0,
        gesture_arm: str = "L",
        step_sample: int = 2,
    ) -> None:
        pb = self.armature_obj.pose_bones
        p0 = vec3(start_pos)
        p1 = vec3(end_pos)
        wf0, wf1 = walk_frames
        walk_vec = p1 - p0
        walk_dist = float(np.linalg.norm(walk_vec[:2]))
        walk_yaw = math.atan2(-walk_vec[0], walk_vec[1]) if walk_dist > 1e-4 else math.radians(talk_yaw_deg)
        talk_yaw = math.radians(talk_yaw_deg)

        frames = list(range(1, total_frames + 1, step_sample))
        if frames[-1] != total_frames:
            frames.append(total_frames)

        stride_len = 0.72
        n_cycles = max(1.0, walk_dist / stride_len)

        for f in frames:
            t = (f - 1) / 24.0
            if f <= wf0:
                u = 0.0
                walk_w = 0.0
            elif f >= wf1:
                u = 1.0
                walk_w = 0.0
            else:
                raw_u = (f - wf0) / max(1.0, float(wf1 - wf0))
                u = raw_u * raw_u * (3.0 - 2.0 * raw_u)
                # Smooth envelope into & out of walk
                env_in = min(1.0, (f - wf0) / 14.0)
                env_out = min(1.0, (wf1 - f) / 16.0)
                walk_w = min(env_in, env_out)

            pos = p0 * (1.0 - u) + p1 * u
            # Smooth yaw transition near end of walk
            turn_t = max(0.0, min(1.0, (f - (wf1 - 24)) / 36.0)) if wf1 > wf0 else 1.0
            turn_s = turn_t * turn_t * (3.0 - 2.0 * turn_t)
            dyaw = (talk_yaw - walk_yaw + math.pi) % (2.0 * math.pi) - math.pi
            yaw = walk_yaw + dyaw * turn_s

            self.armature_obj.location = pos
            self.armature_obj.rotation_euler = np.array([0.0, 0.0, yaw], dtype=np.float64)
            self.armature_obj.keyframe_insert("location", frame=f)
            self.armature_obj.keyframe_insert("rotation_euler", frame=f)

            phase = 2.0 * math.pi * n_cycles * u
            bob = abs(math.sin(phase)) * 0.022 * walk_w
            pb["Root"].location = np.array([0.0, 0.0, -bob], dtype=np.float64)
            pb["Root"].keyframe_insert("location", frame=f)

            breath = math.sin(t * 1.4)
            sway = math.sin(t * 0.7)
            g_wave = math.sin(t * 2.1) * (1.0 - walk_w)

            pb["Pelvis"].rotation_euler = np.array([0.02 * walk_w, 0.0, 0.05 * math.sin(phase) * walk_w + 0.02 * sway * (1.0 - walk_w)])
            pb["Spine"].rotation_euler = np.array([0.03 * walk_w + 0.015 * breath, 0.0, -0.04 * math.sin(phase) * walk_w])
            pb["Chest"].rotation_euler = np.array([0.02 * breath, 0.0, -0.05 * math.sin(phase) * walk_w])
            pb["Head"].rotation_euler = np.array([
                0.03 * math.sin(t * 1.1),
                0.0,
                math.radians(head_look_yaw_deg) * (1.0 - walk_w * 0.5) + 0.06 * math.sin(t * 0.6),
            ])

            for side, p_off in (("L", 0.0), ("R", math.pi)):
                s_leg = math.sin(phase + p_off)
                c_leg = math.cos(phase + p_off)
                hip_p = 0.44 * s_leg * walk_w
                knee_b = -max(0.0, 0.58 * max(0.0, -c_leg) + 0.16 * max(0.0, s_leg)) * walk_w
                pb[f"Thigh.{side}"].rotation_euler = np.array([hip_p, 0.0, 0.02 if side == "L" else -0.02])
                pb[f"Shin.{side}"].rotation_euler = np.array([knee_b, 0.0, 0.0])
                pb[f"Foot.{side}"].rotation_euler = np.array([0.16 * c_leg * walk_w, 0.0, 0.0])

            for side, sx, p_off in (("L", -1.0, math.pi), ("R", 1.0, 0.0)):
                abduct = -sx * (0.11 if (side == "R" and self.outfit.briefcase) else 0.08)
                arm_sw = 0.30 * math.sin(phase + p_off) * walk_w
                if side == gesture_arm and walk_w < 0.35:
                    blend = 1.0 - walk_w / 0.35
                    pb[f"UpperArm.{side}"].rotation_euler = np.array([arm_sw + blend * (0.18 + 0.16 * g_wave), 0.0, abduct])
                    pb[f"Forearm.{side}"].rotation_euler = np.array([blend * (0.55 + 0.35 * math.sin(t * 2.1)), 0.0, 0.0])
                    pb[f"Hand.{side}"].rotation_euler = np.array([0.0, -sx * 0.25 * blend, 0.12 * math.sin(t * 2.1) * blend])
                else:
                    pb[f"UpperArm.{side}"].rotation_euler = np.array([arm_sw + 0.04 * sway * (1.0 - walk_w), 0.0, abduct])
                    pb[f"Forearm.{side}"].rotation_euler = np.array([0.20 + 0.08 * walk_w + 0.04 * breath, 0.0, 0.0])
                    pb[f"Hand.{side}"].rotation_euler = np.array([0.0, 0.0, 0.0])

            for bname in (
                "Pelvis", "Spine", "Chest", "Head", "Thigh.L", "Thigh.R", "Shin.L", "Shin.R",
                "Foot.L", "Foot.R", "UpperArm.L", "Forearm.L", "Hand.L", "UpperArm.R", "Forearm.R", "Hand.R",
            ):
                pb[bname].keyframe_insert("rotation_euler", frame=f)

    def animate_idle(
        self,
        total_frames: int = 384,
        phase_offset: float = 0.0,
        gesture_arm: str = "L",
        head_turn_deg: float = 0.0,
        step_sample: int = 4,
    ) -> None:
        pb = self.armature_obj.pose_bones
        frames = list(range(1, total_frames + 1, step_sample))
        if frames[-1] != total_frames:
            frames.append(total_frames)

        for f in frames:
            t = (f - 1) / 24.0 + phase_offset
            breath = math.sin(t * 1.4)
            sway = math.sin(t * 0.7)
            g_wave = math.sin(t * 1.8)

            pb["Pelvis"].rotation_euler = np.array([0.01, 0.0, 0.02 * sway])
            pb["Spine"].rotation_euler = np.array([0.015 * breath, 0.0, 0.0])
            pb["Chest"].rotation_euler = np.array([0.02 * breath, 0.0, 0.015 * sway])
            pb["Head"].rotation_euler = np.array([
                0.03 * math.sin(t * 1.1),
                0.0,
                math.radians(head_turn_deg) + 0.06 * math.sin(t * 0.6),
            ])
            pb["Thigh.L"].rotation_euler = np.array([0.0, 0.0, 0.03])
            pb["Thigh.R"].rotation_euler = np.array([0.0, 0.0, -0.03])
            pb["Shin.L"].rotation_euler = np.array([0.0, 0.0, 0.0])
            pb["Shin.R"].rotation_euler = np.array([0.0, 0.0, 0.0])

            for side, sx in (("L", -1.0), ("R", 1.0)):
                abduct = -sx * (0.11 if (side == "R" and self.outfit.briefcase) else 0.08)
                if side == gesture_arm:
                    pb[f"UpperArm.{side}"].rotation_euler = np.array([0.18 + 0.16 * g_wave, 0.0, abduct])
                    pb[f"Forearm.{side}"].rotation_euler = np.array([0.55 + 0.35 * math.sin(t * 2.1), 0.0, 0.0])
                    pb[f"Hand.{side}"].rotation_euler = np.array([0.0, -sx * 0.25, 0.12 * math.sin(t * 2.1)])
                else:
                    pb[f"UpperArm.{side}"].rotation_euler = np.array([0.04 * sway, 0.0, abduct])
                    pb[f"Forearm.{side}"].rotation_euler = np.array([0.20 + 0.04 * breath, 0.0, 0.0])
                    pb[f"Hand.{side}"].rotation_euler = np.array([0.0, 0.0, 0.0])

            for bname in (
                "Pelvis", "Spine", "Chest", "Head", "Thigh.L", "Thigh.R", "Shin.L", "Shin.R",
                "UpperArm.L", "Forearm.L", "Hand.L", "UpperArm.R", "Forearm.R", "Hand.R",
            ):
                pb[bname].keyframe_insert("rotation_euler", frame=f)

    def animate_seated_at_table(
        self,
        total_frames: int,
        seat_height: float = 0.45,
        phase_offset: float = 0.0,
        activity: str = "converse",  # "converse" | "type" | "read"
        head_turn_deg: float = 0.0,
        step_sample: int = 4,
    ) -> None:
        """Poses and animates the mannequin seated on a chair with feet grounded and hands at table level."""
        pb = self.armature_obj.pose_bones
        frames = list(range(1, total_frames + 1, step_sample))
        if frames[-1] != total_frames:
            frames.append(total_frames)

        root_z = (seat_height + 0.072) - self.Z_HIP
        hip_rad = math.radians(86.0)
        knee_rad = math.radians(-86.0)

        for f in frames:
            t = (f - 1) / 24.0 + phase_offset
            breath = math.sin(t * 1.4)
            sway = math.sin(t * 0.7)

            pb["Root"].location = np.array([0.0, 0.0, root_z], dtype=np.float64)
            pb["Root"].keyframe_insert("location", frame=f)

            lean = 0.14 if activity in ("type", "read") else 0.06
            pb["Pelvis"].rotation_euler = np.array([0.04, 0.0, 0.015 * sway])
            pb["Spine"].rotation_euler = np.array([lean + 0.015 * breath, 0.0, 0.0])
            pb["Chest"].rotation_euler = np.array([0.05 + 0.02 * breath, 0.0, 0.015 * sway])
            pb["Head"].rotation_euler = np.array([
                (-0.22 if activity in ("type", "read") else 0.03) + 0.04 * math.sin(t * 1.1),
                math.radians(head_turn_deg) + 0.07 * math.sin(t * 0.6),
                0.02 * sway,
            ])

            pb["Thigh.L"].rotation_euler = np.array([hip_rad, 0.0, 0.06])
            pb["Thigh.R"].rotation_euler = np.array([hip_rad, 0.0, -0.06])
            pb["Shin.L"].rotation_euler = np.array([knee_rad, 0.0, 0.0])
            pb["Shin.R"].rotation_euler = np.array([knee_rad, 0.0, 0.0])
            pb["Foot.L"].rotation_euler = np.array([0.0, 0.0, 0.0])
            pb["Foot.R"].rotation_euler = np.array([0.0, 0.0, 0.0])

            if activity == "type":
                tap_l = 0.05 * math.sin(t * 5.2)
                tap_r = 0.05 * math.cos(t * 5.8)
                pb["UpperArm.L"].rotation_euler = np.array([0.36, 0.0, 0.06])
                pb["Forearm.L"].rotation_euler = np.array([1.08 + tap_l, 0.0, -0.14])
                pb["Hand.L"].rotation_euler = np.array([-0.15, 0.0, 0.0])
                pb["UpperArm.R"].rotation_euler = np.array([0.36, 0.0, -0.06])
                pb["Forearm.R"].rotation_euler = np.array([1.08 + tap_r, 0.0, 0.14])
                pb["Hand.R"].rotation_euler = np.array([-0.15, 0.0, 0.0])
            else:
                gest = 0.16 * math.sin(t * 1.9)
                pb["UpperArm.L"].rotation_euler = np.array([0.30, 0.0, 0.08])
                pb["Forearm.L"].rotation_euler = np.array([1.04 + gest, 0.0, -0.12])
                pb["Hand.L"].rotation_euler = np.array([0.0, 0.25, 0.10 * math.sin(t * 1.9)])
                pb["UpperArm.R"].rotation_euler = np.array([0.28, 0.0, -0.08])
                pb["Forearm.R"].rotation_euler = np.array([1.02 + 0.04 * breath, 0.0, 0.12])
                pb["Hand.R"].rotation_euler = np.array([0.0, -0.20, 0.0])

            for bname in (
                "Pelvis", "Spine", "Chest", "Head", "Thigh.L", "Thigh.R", "Shin.L", "Shin.R",
                "Foot.L", "Foot.R", "UpperArm.L", "Forearm.L", "Hand.L",
                "UpperArm.R", "Forearm.R", "Hand.R",
            ):
                pb[bname].keyframe_insert("rotation_euler", frame=f)


# ==============================================================================
# 5. VEHICLE ASSET BUILDERS (PRIVATE JET W/ AIRSTAIRS & MULTI-BODY CAR FLEET)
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
                t = (y - y0) / max(1e-6, y1 - y0)
                return r0 * (1.0 - t) + r1 * t, z0 * (1.0 - t) + z1 * t
        return stations[-1][1], stations[-1][2]

    @staticmethod
    def build(
        name: str,
        spec: JetSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        hull_mat = mats.car_paint(f"{name}_Hull", spec.livery_primary)
        stripe_mat = mats.car_paint(f"{name}_Stripe", spec.livery_stripe)
        glass_mat = mats.tinted_glass(f"{name}_CockpitGlass", (0.015, 0.028, 0.048))
        glow_mat = mats.emissive(f"{name}_CabinGlow", spec.interior_glow, strength=spec.cabin_glow_strength)
        chrome_mat = mats.chrome()
        dark_metal = mats.gunmetal_joint()
        tire_mat = mats.rubber_tire()

        def attach(obj: SceneObject) -> SceneObject:
            obj.set_parent(root)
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
            ( 7.75, 0.18, zc - 0.29),
            ( 8.02, 0.065, zc - 0.33),
            ( 8.14, 0.015, zc - 0.345),
        ]
        bm_fus = PolyBuffer()
        rings = [MeshBuilder.make_superellipse_ring((0.0, y, z), rad, rad * 1.03, 36, power=2.05, axis="Y") for (y, rad, z) in fus_stations]
        MeshBuilder.add_loft(bm_fus, rings, cap_end=True)
        attach(MeshBuilder.link_object(f"{name}_Fuselage", bm_fus, scene, collection, material=hull_mat, smooth=True, subsurf_levels=1))

        # Livery cheatline stripe
        bm_str = PolyBuffer()
        str_rings = []
        for y in np.linspace(-4.0, 5.8, 10):
            rad, cz_y = JetBuilder._interp_fuselage(fus_stations, float(y))
            str_rings.append(MeshBuilder.make_superellipse_ring((0.0, float(y), cz_y - 0.08), rad + 0.012, 0.11, 24, power=2.5, axis="Y"))
        MeshBuilder.add_loft(bm_str, str_rings)
        attach(MeshBuilder.link_object(f"{name}_Cheatline", bm_str, scene, collection, material=stripe_mat, smooth=True))

        # Cockpit Windshield
        bm_cock = PolyBuffer()
        cock_rings = [
            MeshBuilder.make_superellipse_ring((0.0, 5.45, zc + 0.26), 0.78, 0.42, 18, power=2.4, axis="Y"),
            MeshBuilder.make_superellipse_ring((0.0, 6.18, zc + 0.14), 0.60, 0.34, 18, power=2.4, axis="Y"),
            MeshBuilder.make_superellipse_ring((0.0, 6.72, zc - 0.02), 0.34, 0.22, 18, power=2.4, axis="Y"),
        ]
        MeshBuilder.add_loft(bm_cock, cock_rings)
        attach(MeshBuilder.link_object(f"{name}_Cockpit", bm_cock, scene, collection, material=glass_mat, smooth=True))

        # Cabin Windows & Frames
        bm_wf, bm_wg = PolyBuffer(), PolyBuffer()
        for wy in (-1.2, -0.1, 1.0, 2.1, 3.2):
            rad, cz_y = JetBuilder._interp_fuselage(fus_stations, wy)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_wf, (sx * (rad - 0.01), wy, cz_y + 0.16), (0.08, 0.46, 0.34))
                MeshBuilder.add_box(bm_wg, (sx * (rad + 0.01), wy, cz_y + 0.16), (0.04, 0.38, 0.27))
        attach(MeshBuilder.link_object(f"{name}_WindowFrames", bm_wf, scene, collection, material=dark_metal))
        attach(MeshBuilder.link_object(f"{name}_CabinWindows", bm_wg, scene, collection, material=glow_mat))

        # Curved Glowing Cabin Doorway + Deployed Airstairs (-X side, y ~ 4.35)
        bm_door = PolyBuffer()
        MeshBuilder.add_box(bm_door, (-r - 0.02, 4.35, zc - 0.08), (0.08, 0.88, 1.56))
        attach(MeshBuilder.link_object(f"{name}_CabinDoorGlow", bm_door, scene, collection, material=glow_mat))

        bm_stairs = PolyBuffer()
        n_steps = 8
        for si in range(n_steps):
            t = si / max(1, n_steps - 1)
            sx_pos = -r - 0.12 - t * 1.45
            sz_pos = (zc - 0.82) * (1.0 - t) + 0.06
            MeshBuilder.add_box(bm_stairs, (sx_pos, 4.35, sz_pos), (0.28, 0.78, 0.045))
        for sy_rail in (3.94, 4.76):
            MeshBuilder.add_curved_tube(
                bm_stairs,
                [(-r - 0.10, sy_rail, zc - 0.10), (-r - 1.55, sy_rail, 0.88)],
                [(0.024, 0.024)] * 2,
                n_segs=8,
            )
        attach(MeshBuilder.link_object(f"{name}_Airstairs", bm_stairs, scene, collection, material=chrome_mat, smooth=True))

        # Swept Main Wings + Winglets
        bm_wings = PolyBuffer()
        half_span = spec.wing_span * 0.5
        for sx in (-1.0, 1.0):
            wing_rings = [
                [(sx * 0.85, 1.85, zc - 0.58), (sx * 0.85, -1.35, zc - 0.58), (sx * 0.85, -1.25, zc - 0.82), (sx * 0.85, 1.75, zc - 0.76)],
                [(sx * 3.80, 0.35, zc - 0.45), (sx * 3.80, -1.85, zc - 0.45), (sx * 3.80, -1.78, zc - 0.62), (sx * 3.80, 0.25, zc - 0.58)],
                [(sx * half_span, -1.45, zc - 0.28), (sx * half_span, -2.55, zc - 0.28), (sx * half_span, -2.50, zc - 0.36), (sx * half_span, -1.50, zc - 0.35)],
                [(sx * (half_span + 0.18), -1.80, zc + 0.65), (sx * (half_span + 0.18), -2.65, zc + 0.65), (sx * (half_span + 0.12), -2.62, zc + 0.62), (sx * (half_span + 0.12), -1.82, zc + 0.62)],
            ]
            MeshBuilder.add_loft(bm_wings, wing_rings)

        # Vertical & Horizontal T-Tail
        MeshBuilder.add_loft(
            bm_wings,
            [
                [(-0.14, -4.60, zc + 0.65), (0.14, -4.60, zc + 0.65), (0.14, -6.50, zc + 0.45), (-0.14, -6.50, zc + 0.45)],
                [(-0.07, -6.10, zc + 2.85), (0.07, -6.10, zc + 2.85), (0.07, -7.35, zc + 2.80), (-0.07, -7.35, zc + 2.80)],
            ],
        )
        for sx in (-1.0, 1.0):
            MeshBuilder.add_loft(
                bm_wings,
                [
                    [(0.0, -6.15, zc + 2.78), (0.0, -7.32, zc + 2.75), (0.0, -7.28, zc + 2.66), (0.0, -6.18, zc + 2.68)],
                    [(sx * 2.55, -6.95, zc + 2.76), (sx * 2.55, -7.65, zc + 2.73), (sx * 2.55, -7.62, zc + 2.68), (sx * 2.55, -6.97, zc + 2.70)],
                ],
            )
        attach(MeshBuilder.link_object(f"{name}_WingsTail", bm_wings, scene, collection, material=hull_mat, smooth=True))

        # Twin Rear-Mounted Turbofans + Navigation Lights
        bm_eng, bm_nav_g = PolyBuffer(), PolyBuffer()
        for sx in (-1.0, 1.0):
            ex, ez = sx * 1.48, zc + 0.14
            MeshBuilder.add_box(bm_eng, (sx * 1.15, -3.65, ez), (0.68, 0.95, 0.14))
            eng_rings = [
                MeshBuilder.make_superellipse_ring((ex, -4.75, ez), 0.34, 0.34, 20, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -3.75, ez), 0.44, 0.44, 20, axis="Y"),
                MeshBuilder.make_superellipse_ring((ex, -2.55, ez), 0.42, 0.42, 20, axis="Y"),
            ]
            MeshBuilder.add_loft(bm_eng, eng_rings)
        attach(MeshBuilder.link_object(f"{name}_Engines", bm_eng, scene, collection, material=chrome_mat, smooth=True))

        MeshBuilder.add_uv_sphere(bm_nav_g, (half_span + 0.18, -1.95, zc + 0.65), (0.09, 0.09, 0.09), 10, 8)
        attach(MeshBuilder.link_object(f"{name}_WingtipGreen", bm_nav_g, scene, collection, material=mats.emissive(f"{name}_NavGreen", (0.12, 1.0, 0.35), 11.0)))

        # Tricycle Landing Gear
        bm_gear, bm_jtires = PolyBuffer(), PolyBuffer()
        for gx, gy, rad in ((0.0, 5.2, 0.24), (-1.95, -0.5, 0.34), (1.95, -0.5, 0.34)):
            MeshBuilder.add_frustum(bm_gear, (gx, gy, rad), (gx, gy, zc - 0.55), 0.065, 0.075, n_segs=12)
            for wsx in (-0.16, 0.16):
                MeshBuilder.add_loft(
                    bm_jtires,
                    [
                        MeshBuilder.make_superellipse_ring((gx + wsx - 0.08, gy, rad), rad, rad, 20, axis="X"),
                        MeshBuilder.make_superellipse_ring((gx + wsx + 0.08, gy, rad), rad, rad, 20, axis="X"),
                    ],
                )
        attach(MeshBuilder.link_object(f"{name}_GearStruts", bm_gear, scene, collection, material=dark_metal, smooth=True))
        attach(MeshBuilder.link_object(f"{name}_GearTires", bm_jtires, scene, collection, material=tire_mat, smooth=True))
        return root


@dataclass
class CarSpec:
    body_style: str = "sedan"  # "sedan" | "suv" | "coupe" | "van"
    paint_color: Tuple[float, float, float] = (0.18, 0.22, 0.29)
    secondary_color: Optional[Tuple[float, float, float]] = None
    headlight_color: Tuple[float, float, float] = (0.92, 0.96, 1.0)
    taillight_color: Tuple[float, float, float] = (1.0, 0.10, 0.08)
    headlight_strength: float = 9.0
    roof_lightbar: bool = False
    roof_rack: bool = False
    rear_spoiler: bool = False
    satcom_dome: bool = False

    @classmethod
    def luxury_sedan(cls) -> "CarSpec":
        return cls(body_style="sedan", paint_color=(0.18, 0.22, 0.29))

    @classmethod
    def black_suv(cls) -> "CarSpec":
        return cls(
            body_style="suv",
            paint_color=(0.045, 0.050, 0.060),
            roof_rack=True,
            headlight_strength=10.5,
        )

    @classmethod
    def sports_coupe(cls) -> "CarSpec":
        return cls(
            body_style="coupe",
            paint_color=(0.58, 0.10, 0.11),
            rear_spoiler=True,
            headlight_strength=10.0,
        )

    @classmethod
    def police_cruiser(cls) -> "CarSpec":
        return cls(
            body_style="sedan",
            paint_color=(0.035, 0.042, 0.055),
            secondary_color=(0.88, 0.90, 0.93),
            roof_lightbar=True,
            headlight_strength=10.5,
        )

    @classmethod
    def surveillance_van(cls) -> "CarSpec":
        return cls(
            body_style="van",
            paint_color=(0.11, 0.13, 0.16),
            satcom_dome=True,
            roof_rack=True,
            headlight_strength=8.5,
        )


class CarBuilder:
    @staticmethod
    def build(
        name: str,
        spec: CarSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        paint_mat = mats.car_paint(f"{name}_Paint", spec.paint_color)
        sec_mat = mats.car_paint(f"{name}_Secondary", spec.secondary_color) if spec.secondary_color else paint_mat
        glass_mat = mats.tinted_glass(f"{name}_CabinGlass", (0.015```python
, 0.024, 0.036))
        trim_mat = mats.gunmetal_joint()
        chrome_mat = mats.chrome()
        tire_mat = mats.rubber_tire()
        hl_mat = mats.emissive(f"{name}_Headlight", spec.headlight_color, spec.headlight_strength)
        tl_mat = mats.emissive(f"{name}_Taillight", spec.taillight_color, 7.0)

        def attach(obj: SceneObject) -> SceneObject:
            obj.set_parent(root)
            return obj

        style = spec.body_style
        if style == "suv":
            ay_f, ay_r = 1.48, -1.48
            r_tire, w_tire, wx_off = 0.39, 0.27, 0.89
            body_stations = [
                (-2.42, 0.90, 0.92, 1.06, 0.34),
                (-2.15, 0.96, 0.98, 1.10, 0.31),
                (-1.48, 0.99, 1.01, 1.12, 0.30),
                (-0.60, 0.99, 1.01, 1.12, 0.29),
                ( 0.45, 0.99, 1.01, 1.11, 0.29),
                ( 1.02, 0.98, 1.00, 1.10, 0.30),
                ( 1.48, 0.97, 0.99, 1.06, 0.31),
                ( 2.18, 0.93, 0.95, 0.94, 0.30),
                ( 2.42, 0.82, 0.84, 0.78, 0.30),
            ]
            roof_stations = [
                (-2.15, 0.92, 1.08), (-1.85, 0.87, 1.66), (-0.40, 0.87, 1.69), (0.45, 0.87, 1.65), (1.12, 0.92, 1.08),
            ]
            roof_cap = (0.0, -0.70, 1.685, 1.56, 2.28, 0.055, -1.0)
            hl_z, tl_z, y_front, y_rear = 0.78, 0.92, 2.38, -2.41
        elif style == "coupe":
            ay_f, ay_r = 1.38, -1.36
            r_tire, w_tire, wx_off = 0.33, 0.26, 0.88
            body_stations = [
                (-2.32, 0.82, 0.80, 0.82, 0.24),
                (-1.98, 0.94, 0.96, 0.92, 0.20),
                (-1.36, 0.98, 0.99, 0.95, 0.19),
                (-0.55, 0.96, 0.97, 0.90, 0.18),
                ( 0.25, 0.96, 0.97, 0.88, 0.18),
                ( 0.85, 0.96, 0.97, 0.86, 0.19),
                ( 1.38, 0.95, 0.97, 0.80, 0.20),
                ( 2.08, 0.88, 0.90, 0.62, 0.18),
                ( 2.36, 0.72, 0.76, 0.48, 0.18),
            ]
            roof_stations = [
                (-1.82, 0.78, 0.88), (-1.05, 0.73, 1.24), (-0.15, 0.74, 1.29), (0.35, 0.76, 1.24), (0.92, 0.84, 0.85),
            ]
            roof_cap = (0.0, -0.35, 1.280, 1.24, 1.38, 0.042, -3.0)
            hl_z, tl_z, y_front, y_rear = 0.50, 0.72, 2.30, -2.33
        elif style == "van":
            ay_f, ay_r = 1.56, -1.56
            r_tire, w_tire, wx_off = 0.37, 0.25, 0.89
            body_stations = [
                (-2.62, 0.86, 0.94, 1.98, 0.30),
                (-2.35, 0.90, 0.98, 2.04, 0.28),
                (-1.56, 0.91, 1.00, 2.06, 0.28),
                ( 0.00, 0.91, 1.00, 2.06, 0.28),
                ( 0.88, 0.90, 0.99, 2.04, 0.28),
                ( 1.38, 0.91, 0.98, 1.72, 0.29),
                ( 1.78, 0.92, 0.97, 1.16, 0.29),
                ( 2.22, 0.90, 0.94, 0.94, 0.29),
                ( 2.48, 0.80, 0.84, 0.72, 0.28),
            ]
            roof_stations = [
                (0.90, 0.86, 1.74), (1.36, 0.85, 1.64), (1.78, 0.88, 1.12),
            ]
            roof_cap = (0.0, -0.85, 2.04, 1.48, 3.15, 0.05, 0.0)
            hl_z, tl_z, y_front, y_rear = 0.68, 0.96, 2.44, -2.63
        else:  # "sedan"
            ay_f, ay_r = 1.42, -1.42
            r_tire, w_tire, wx_off = 0.34, 0.24, 0.84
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
            roof_stations = [
                (-1.90, 0.78, 0.94), (-1.15, 0.74, 1.33), (-0.15, 0.75, 1.40), (0.35, 0.76, 1.36), (0.95, 0.82, 0.92),
            ]
            roof_cap = (0.0, -0.35, 1.385, 1.26, 1.48, 0.045, -2.0)
            hl_z, tl_z, y_front, y_rear = 0.56, 0.76, 2.34, -2.41

        def arch_lift(y: float) -> float:
            for ay in (ay_f, ay_r):
                d = abs(y - ay)
                if d < 0.44:
                    return (r_tire * 0.72) * math.cos(0.5 * math.pi * (d / 0.44))
            return 0.0

        bm_body = PolyBuffer()
        body_rings = []
        for y, wt, wb, zt, zb in body_stations:
            zb_outer = zb + arch_lift(y)
            body_rings.append([
                (-wb * 0.86, y, zb), (wb * 0.86, y, zb), (wb, y, zb_outer + 0.14),
                (wt, y, zt - 0.05), (wt * 0.82, y, zt), (-wt * 0.82, y, zt),
                (-wt, y, zt - 0.05), (-wb, y, zb_outer + 0.14),
            ])
        MeshBuilder.add_loft(bm_body, body_rings)

        if style == "van":
            bm_glass = PolyBuffer()
            MeshBuilder.add_loft(bm_glass, [
                [(-0.83, 1.10, 1.14), (0.83, 1.10, 1.14), (0.81, 1.10, 1.92), (-0.81, 1.10, 1.92)],
                [(-0.85, 1.42, 1.14), (0.85, 1.42, 1.14), (0.80, 1.42, 1.66), (-0.80, 1.42, 1.66)],
                [(-0.86, 1.79, 1.13), (0.86, 1.79, 1.13), (0.82, 1.79, 1.18), (-0.82, 1.79, 1.18)],
            ])
            attach(MeshBuilder.link_object(f"{name}_Glasshouse", bm_glass, scene, collection, material=glass_mat, smooth=True, bevel_width=0.012))
        else:
            bm_glass = PolyBuffer()
            glass_rings = [
                [(-w, y, 0.90 if style != "suv" else 1.06), (w, y, 0.90 if style != "suv" else 1.06), (w * 0.84, y, zc), (-w * 0.84, y, zc)]
                for (y, w, zc) in roof_stations
            ]
            MeshBuilder.add_loft(bm_glass, glass_rings)
            attach(MeshBuilder.link_object(f"{name}_Glasshouse", bm_glass, scene, collection, material=glass_mat, smooth=True, bevel_width=0.015))

        rcx, rcy, rcz, rcx_w, rcy_l, rcz_h, r_tilt = roof_cap
        MeshBuilder.add_box(bm_body, (rcx, rcy, rcz), (rcx_w, rcy_l, rcz_h), rot_euler=(math.radians(r_tilt), 0, 0))
        for sx in (-1.0, 1.0):
            MeshBuilder.add_box(bm_body, (sx * 1.04, 0.72 if style == "van" else 0.62, 1.08 if style in ("suv", "van") else 0.98), (0.18, 0.12, 0.09), rot_euler=(0, 0, sx * math.radians(-14)))
        attach(MeshBuilder.link_object(f"{name}_Body", bm_body, scene, collection, material=paint_mat, smooth=True, bevel_width=0.016, subsurf_levels=1))

        if spec.secondary_color is not None:
            bm_sec = PolyBuffer()
            MeshBuilder.add_box(bm_sec, (0.0, -0.35, 1.39), (1.30, 1.50, 0.055), rot_euler=(math.radians(-2), 0, 0))
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_sec, (sx * 0.935, -0.05, 0.64), (0.05, 1.55, 0.50))
            attach(MeshBuilder.link_object(f"{name}_TwoTone", bm_sec, scene, collection, material=sec_mat, smooth=True))

        if spec.rear_spoiler:
            bm_sp = PolyBuffer()
            MeshBuilder.add_box(bm_sp, (0.0, -2.18, 1.01), (1.62, 0.24, 0.035), rot_euler=(math.radians(-8), 0, 0))
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_sp, (sx * 0.56, -2.15, 0.91), (0.04, 0.14, 0.20))
            attach(MeshBuilder.link_object(f"{name}_Spoiler", bm_sp, scene, collection, material=trim_mat))

        bm_trim = PolyBuffer()
        MeshBuilder.add_box(bm_trim, (0.0, y_front + 0.04, hl_z - 0.18), (1.06, 0.06, 0.18))
        MeshBuilder.add_box(bm_trim, (0.0, y_front - 0.02, 0.21), (1.38, 0.14, 0.04))
        MeshBuilder.add_box(bm_trim, (0.0, y_rear + 0.06, 0.28), (1.46, 0.10, 0.12))
        for sx in (-1.0, 1.0):
            for ay in (ay_f, ay_r):
                MeshBuilder.add_uv_sphere(bm_trim, (sx * 0.70, ay, 0.33), (0.18, 0.35, 0.28), 16, 10)
        if spec.roof_rack:
            z_rr = 2.13 if style == "van" else 1.73
            y0_rr, y1_rr = (-2.30, 0.60) if style == "van" else (-1.85, 0.35)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_curved_tube(bm_trim, [(sx * 0.62, y0_rr, z_rr), (sx * 0.62, y1_rr, z_rr)], [(0.022, 0.022)] * 2, n_segs=8)
            for ry_c in (y0_rr + 0.25, 0.5 * (y0_rr + y1_rr), y1_rr - 0.25):
                MeshBuilder.add_box(bm_trim, (0.0, ry_c, z_rr), (1.28, 0.045, 0.025))
        if spec.satcom_dome:
            MeshBuilder.add_uv_sphere(bm_trim, (0.0, -0.55, 2.24), (0.28, 0.32, 0.16), 20, 12)
            MeshBuilder.add_box(bm_trim, (0.0, -1.65, 2.18), (0.86, 0.92, 0.18))
        attach(MeshBuilder.link_object(f"{name}_Trim", bm_trim, scene, collection, material=trim_mat, bevel_width=0.005))

        if spec.roof_lightbar:
            bm_lb_r, bm_lb_b = PolyBuffer(), PolyBuffer()
            MeshBuilder.add_box(bm_lb_r, (-0.30, -0.45, 1.46), (0.56, 0.22, 0.08))
            MeshBuilder.add_box(bm_lb_b, ( 0.30, -0.45, 1.46), (0.56, 0.22, 0.08))
            attach(MeshBuilder.link_object(f"{name}_LightbarRed", bm_lb_r, scene, collection, material=mats.emissive(f"{name}_RedStrobe", (1.0, 0.08, 0.06), 11.0)))
            attach(MeshBuilder.link_object(f"{name}_LightbarBlue", bm_lb_b, scene, collection, material=mats.emissive(f"{name}_BlueStrobe", (0.10, 0.45, 1.0), 11.0)))

        bm_hl = PolyBuffer()
        for sx in (-1.0, 1.0):
            MeshBuilder.add_box(bm_hl, (sx * 0.56, y_front, hl_z), (0.26, 0.07, 0.045), rot_euler=(0, sx * math.radians(-6), sx * math.radians(-14)))
        attach(MeshBuilder.link_object(f"{name}_Headlights", bm_hl, scene, collection, material=hl_mat, bevel_width=0.006))

        bm_tl = PolyBuffer()
        MeshBuilder.add_box(bm_tl, (0.0, y_rear, tl_z), (1.58, 0.06, 0.048))
        attach(MeshBuilder.link_object(f"{name}_Taillights", bm_tl, scene, collection, material=tl_mat, bevel_width=0.005))

        bm_tires, bm_rims = PolyBuffer(), PolyBuffer()
        for sx in (-1.0, 1.0):
            for ay in (ay_f, ay_r):
                wx = sx * wx_off
                t_rings = [
                    MeshBuilder.make_superellipse_ring((wx - w_tire * 0.5, ay, r_tire), r_tire, r_tire, 28, axis="X"),
                    MeshBuilder.make_superellipse_ring((wx + w_tire * 0.5, ay, r_tire), r_tire, r_tire, 28, axis="X"),
                ]
                MeshBuilder.add_loft(bm_tires, t_rings)
                rim_x = wx + sx * (w_tire * 0.51)
                h_rings = [
                    MeshBuilder.make_superellipse_ring((wx - w_tire * 0.48, ay, r_tire), r_tire * 0.66, r_tire * 0.66, 24, axis="X"),
                    MeshBuilder.make_superellipse_ring((rim_x, ay, r_tire), r_tire * 0.66, r_tire * 0.66, 24, axis="X"),
                ]
                MeshBuilder.add_loft(bm_rims, h_rings)
                for sp in range(10):
                    ang = 2.0 * math.pi * sp / 10.0
                    sy = ay + (r_tire * 0.31) * math.cos(ang)
                    sz = r_tire + (r_tire * 0.31) * math.sin(ang)
                    MeshBuilder.add_box(bm_rims, (rim_x + sx * 0.012, sy, sz), (0.022, r_tire * 0.62, 0.019), rot_euler=(ang, 0, 0))

        attach(MeshBuilder.link_object(f"{name}_Tires", bm_tires, scene, collection, material=tire_mat, smooth=True, bevel_width=0.02))
        attach(MeshBuilder.link_object(f"{name}_AlloyRims", bm_rims, scene, collection, material=chrome_mat, smooth=True, bevel_width=0.004))
        return root


# ==============================================================================
# 5B. FURNITURE & INTERIOR PROP BUILDERS (TABLES, CHAIRS, BENCHES, STUDIO PROPS)
# ==============================================================================


@dataclass
class TableSpec:
    style: str = "conference"  # "conference" | "cafe" | "desk"
    width: float = 2.20
    depth: float = 1.05
    height: float = 0.75
    top_color: Tuple[float, float, float] = (0.20, 0.11, 0.055)
    frame_color: Tuple[float, float, float] = (0.10, 0.11, 0.13)

    @classmethod
    def conference_table(cls) -> "TableSpec":
        return cls(style="conference", width=2.40, depth=1.10, height=0.75, top_color=(0.20, 0.11, 0.055))

    @classmethod
    def cafe_bistro(cls) -> "TableSpec":
        return cls(style="cafe", width=0.96, depth=0.96, height=0.74, top_color=(0.76, 0.78, 0.80))

    @classmethod
    def briefing_desk(cls) -> "TableSpec":
        return cls(style="desk", width=1.65, depth=0.80, height=0.75, top_color=(0.28, 0.17, 0.09))


class TableBuilder:
    @staticmethod
    def build(
        name: str,
        spec: TableSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        top_mat = mats.stone_slate(f"{name}_MarbleTop", spec.top_color, roughness=0.22) if spec.style == "cafe" else mats.wood(f"{name}_WoodTop", spec.top_color)
        frame_mat = mats.get_pbr(f"{name}_Frame", (*spec.frame_color, 1.0), roughness=0.28, metallic=0.88)

        def attach(obj: SceneObject) -> SceneObject:
            obj.set_parent(root)
            return obj

        bm_top = PolyBuffer()
        bm_leg = PolyBuffer()
        h = spec.height

        if spec.style == "cafe":
            r = spec.width * 0.5
            top_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h - 0.036), r * 0.96, r * 0.96, 32),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h - 0.022), r, r, 32),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h), r, r, 32),
            ]
            MeshBuilder.add_loft(bm_top, top_rings)
            MeshBuilder.add_frustum(bm_leg, (0.0, 0.0, 0.03), (0.0, 0.0, h - 0.036), 0.042, 0.034, n_segs=16)
            MeshBuilder.add_frustum(bm_leg, (0.0, 0.0, 0.00), (0.0, 0.0, 0.045), 0.30, 0.09, n_segs=20)
            for ang_d in (0, 90, 180, 270):
                ar = math.radians(ang_d)
                MeshBuilder.add_box(bm_leg, (0.16 * math.cos(ar), 0.16 * math.sin(ar), 0.022), (0.32, 0.042, 0.032), rot_euler=(0, 0, ar))
        elif spec.style == "conference":
            hw, hd = spec.width * 0.5, spec.depth * 0.5
            top_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h - 0.048), hw * 0.985, hd * 0.985, 36, power=8.0),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h - 0.028), hw, hd, 36, power=8.0),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, h), hw, hd, 36, power=8.0),
            ]
            MeshBuilder.add_loft(bm_top, top_rings)
            px = hw * 0.66
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_leg, (sx * px, 0.0, (h - 0.048) * 0.5), (0.07, 0.07, h - 0.048))
                MeshBuilder.add_box(bm_leg, (sx * px, 0.0, 0.025), (0.09, hd * 1.45, 0.05))
                MeshBuilder.add_box(bm_leg, (sx * px, 0.0, h - 0.075), (0.06, hd * 1.30, 0.05))
            MeshBuilder.add_box(bm_leg, (0.0, 0.0, h - 0.09), (px * 2.0, 0.06, 0.06))
        else:  # "desk"
            MeshBuilder.add_box(bm_top, (0.0, 0.0, h - 0.020), (spec.width, spec.depth, 0.040))
            lx = spec.width * 0.5 - 0.07
            ly = spec.depth * 0.5 - 0.07
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    MeshBuilder.add_box(bm_leg, (sx * lx, sy * ly, (h - 0.04) * 0.5), (0.048, 0.048, h - 0.04))
                MeshBuilder.add_box(bm_leg, (sx * lx, 0.0, 0.14), (0.036, ly * 2.0, 0.036))
            MeshBuilder.add_box(bm_leg, (0.0, -ly * 0.4, h - 0.065), (lx * 2.0, 0.04, 0.05))

        attach(MeshBuilder.link_object(f"{name}_Top", bm_top, scene, collection, material=top_mat, smooth=True, bevel_width=0.008))
        attach(MeshBuilder.link_object(f"{name}_Base", bm_leg, scene, collection, material=frame_mat, smooth=True, bevel_width=0.004))
        return root


@dataclass
class ChairSpec:
    style: str = "executive"  # "executive" | "cafe" | "bench"
    seat_color: Tuple[float, float, float] = (0.07, 0.075, 0.09)
    frame_color: Tuple[float, float, float] = (0.14, 0.16, 0.19)
    seat_height: float = 0.45

    @classmethod
    def executive_swivel(cls) -> "ChairSpec":
        return cls(style="executive", seat_color=(0.06, 0.065, 0.08), seat_height=0.45)

    @classmethod
    def cafe_chair(cls) -> "ChairSpec":
        return cls(style="cafe", seat_color=(0.24, 0.14, 0.07), seat_height=0.45)

    @classmethod
    def park_bench(cls) -> "ChairSpec":
        return cls(style="bench", seat_color=(0.26, 0.15, 0.07), frame_color=(0.05, 0.055, 0.065), seat_height=0.44)


class ChairBuilder:
    @staticmethod
    def build(
        name: str,
        spec: ChairSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        seat_mat = mats.leather(f"{name}_Leather", spec.seat_color) if spec.style == "executive" else mats.wood(f"{name}_Wood", spec.seat_color)
        frame_mat = mats.chrome(f"{name}_Chrome") if spec.style == "executive" else mats.get_pbr(f"{name}_Iron", (*spec.frame_color, 1.0), roughness=0.35, metallic=0.85)

        def attach(obj: SceneObject) -> SceneObject:
            obj.set_parent(root)
            return obj

        bm_seat = PolyBuffer()
        bm_frame = PolyBuffer()
        sh = spec.seat_height

        if spec.style == "executive":
            seat_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, sh - 0.065), 0.23, 0.22, 24, power=4.5),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, sh), 0.24, 0.23, 24, power=4.5),
            ]
            MeshBuilder.add_loft(bm_seat, seat_rings)
            back_rings = [
                MeshBuilder.make_superellipse_ring((0.0, -0.22, sh + 0.05), 0.21, 0.045, 20, power=3.5),
                MeshBuilder.make_superellipse_ring((0.0, -0.24, sh + 0.32), 0.22, 0.045, 20, power=3.5),
                MeshBuilder.make_superellipse_ring((0.0, -0.25, sh + 0.56), 0.17, 0.040, 20, power=3.5),
            ]
            MeshBuilder.add_loft(bm_seat, back_rings)
            MeshBuilder.add_frustum(bm_frame, (0.0, 0.0, 0.08), (0.0, 0.0, sh - 0.065), 0.026, 0.024, n_segs=14)
            MeshBuilder.add_box(bm_frame, (0.0, -0.11, sh - 0.065), (0.14, 0.26, 0.03))
            MeshBuilder.add_curved_tube(bm_frame, [(0.0, -0.22, sh - 0.065), (0.0, -0.25, sh + 0.18)], [(0.022, 0.014)] * 2, n_segs=8)
            for k in range(5):
                ang = 2.0 * math.pi * k / 5.0
                ca, sa = math.cos(ang), math.sin(ang)
                MeshBuilder.add_curved_tube(bm_frame, [(0.0, 0.0, 0.10), (0.29 * ca, 0.29 * sa, 0.045)], [(0.018, 0.018), (0.012, 0.012)], n_segs=8)
                MeshBuilder.add_uv_sphere(bm_frame, (0.29 * ca, 0.29 * sa, 0.026), (0.026, 0.026, 0.026), 10, 8)
            for sx in (-1.0, 1.0):
                MeshBuilder.add_curved_tube(bm_frame, [(sx * 0.24, -0.04, sh - 0.03), (sx * 0.26, -0.04, sh + 0.18), (sx * 0.26, 0.12, sh + 0.18)], [(0.014, 0.014)] * 3, n_segs=8)
        elif spec.style == "cafe":
            seat_rings = [
                MeshBuilder.make_superellipse_ring((0.0, 0.0, sh - 0.032), 0.205, 0.205, 24, power=4.0),
                MeshBuilder.make_superellipse_ring((0.0, 0.0, sh), 0.21, 0.21, 24, power=4.0),
            ]
            MeshBuilder.add_loft(bm_seat, seat_rings)
            MeshBuilder.add_box(bm_seat, (0.0, -0.20, sh + 0.34), (0.39, 0.032, 0.18), rot_euler=(math.radians(-6), 0, 0))
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    MeshBuilder.add_frustum(bm_frame, (sx * 0.19, sy * 0.19, 0.0), (sx * 0.15, sy * 0.15, sh - 0.02), 0.013, 0.016, n_segs=10)
                MeshBuilder.add_frustum(bm_frame, (sx * 0.16, -0.16, sh - 0.01), (sx * 0.17, -0.20, sh + 0.38), 0.014, 0.012, n_segs=10)
        else:  # "bench"
            bw = 1.65
            for sy in (-0.15, -0.03, 0.09, 0.21):
                MeshBuilder.add_box(bm_seat, (0.0, sy, sh - 0.018), (bw, 0.095, 0.036))
            for b_off_y, b_off_z in ((-0.25, 0.18), (-0.28, 0.30), (-0.31, 0.42)):
                MeshBuilder.add_box(bm_seat, (0.0, b_off_y, sh + b_off_z), (bw, 0.034, 0.092), rot_euler=(math.radians(-14), 0, 0))
            for sx in (-1.0, 1.0):
                fx = sx * (bw * 0.42)
                MeshBuilder.add_box(bm_frame, (fx, -0.21, sh * 0.5), (0.045, 0.055, sh))
                MeshBuilder.add_box(bm_frame, (fx,  0.19, sh * 0.5), (0.045, 0.055, sh))
                MeshBuilder.add_box(bm_frame, (fx,  0.00, sh - 0.045), (0.042, 0.46, 0.042))
                MeshBuilder.add_box(bm_frame, (fx, -0.27, sh + 0.22), (0.040, 0.045, 0.48), rot_euler=(math.radians(-14), 0, 0))
                MeshBuilder.add_curved_tube(bm_frame, [(fx, -0.24, sh + 0.18), (fx, 0.16, sh + 0.18), (fx, 0.18, sh - 0.02)], [(0.018, 0.020)] * 3, n_segs=8)

        attach(MeshBuilder.link_object(f"{name}_Seat", bm_seat, scene, collection, material=seat_mat, smooth=True, bevel_width=0.006))
        attach(MeshBuilder.link_object(f"{name}_Frame", bm_frame, scene, collection, material=frame_mat, smooth=True, bevel_width=0.003))
        return root


class InteriorPropBuilder:
    """Reusable studio/tabletop props: laptop, articulated desk lamp, dossier stack, and potted Fern."""

    @staticmethod
    def build_laptop(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.75),
        yaw_deg: float = 0.0,
        open_deg: float = 112.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        alu_mat = mats.chrome(f"{name}_Alu")
        kbd_mat = mats.gunmetal_joint()
        scr_mat = mats.emissive(f"{name}_Screen", (0.55, 0.80, 1.0), strength=2.8)

        def attach(o: SceneObject) -> SceneObject:
            o.set_parent(root)
            return o

        bm_base = PolyBuffer()
        MeshBuilder.add_box(bm_base, (0.0, 0.0, 0.007), (0.34, 0.23, 0.014))
        bm_kbd = PolyBuffer()
        MeshBuilder.add_box(bm_kbd, (0.0, 0.02, 0.015), (0.29, 0.11, 0.003))

        tilt = math.radians(open_deg - 90.0)
        hinge_y, hinge_z = -0.112, 0.014
        cy = hinge_y - 0.115 * math.sin(tilt)
        cz = hinge_z + 0.115 * math.cos(tilt)
        MeshBuilder.add_box(bm_base, (0.0, cy, cz), (0.34, 0.008, 0.23), rot_euler=(tilt, 0, 0))
        attach(MeshBuilder.link_object(f"{name}_Body", bm_base, scene, collection, material=alu_mat, bevel_width=0.002))
        attach(MeshBuilder.link_object(f"{name}_Keyboard", bm_kbd, scene, collection, material=kbd_mat))

        bm_scr = PolyBuffer()
        MeshBuilder.add_box(bm_scr, (0.0, cy + 0.005 * math.cos(tilt), cz + 0.005 * math.sin(tilt)), (0.31, 0.004, 0.20), rot_euler=(tilt, 0, 0))
        attach(MeshBuilder.link_object(f"{name}_ScreenGlow", bm_scr, scene, collection, material=scr_mat))
        return root

    @staticmethod
    def build_desk_lamp(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.75),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        brass = mats.gold_trim(f"{name}_Brass")
        shade = mats.get_pbr(f"{name}_Shade", (0.08, 0.14, 0.11, 1.0), roughness=0.22, coat=0.75)
        bulb = mats.emissive(f"{name}_WarmBulb", (1.0, 0.76, 0.42), strength=7.5)

        bm_arm = PolyBuffer()
        MeshBuilder.add_frustum(bm_arm, (0.0, 0.0, 0.0), (0.0, 0.0, 0.025), 0.095, 0.088, n_segs=20)
        MeshBuilder.add_curved_tube(bm_arm, [(0.0, -0.02, 0.02), (0.0, -0.08, 0.24), (0.0, 0.06, 0.42), (0.0, 0.14, 0.36)], [(0.009, 0.009)] * 4, n_segs=10)
        MeshBuilder.link_object(f"{name}_Arm", bm_arm, scene, collection, material=brass, smooth=True).set_parent(root)

        bm_sh = PolyBuffer()
        MeshBuilder.add_frustum(bm_sh, (0.0, 0.14, 0.37), (0.0, 0.16, 0.27), 0.032, 0.105, n_segs=20)
        MeshBuilder.link_object(f"{name}_Shade", bm_sh, scene, collection, material=shade, smooth=True).set_parent(root)

        bm_blb = PolyBuffer()
        MeshBuilder.add_uv_sphere(bm_blb, (0.0, 0.155, 0.285), (0.032, 0.032, 0.036), 12, 8)
        MeshBuilder.link_object(f"{name}_Bulb", bm_blb, scene, collection, material=bulb).set_parent(root)
        return root

    @staticmethod
    def build_dossier_set(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.75),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        manila = mats.paper(f"{name}_Manila", (0.78, 0.67, 0.46))
        binder = mats.fabric(f"{name}_Binder", (0.12, 0.16, 0.24), roughness=0.55)
        mug_mat = mats.ceramic(f"{name}_Mug", (0.85, 0.84, 0.80))

        bm_p = PolyBuffer()
        MeshBuilder.add_box(bm_p, (0.0, 0.0, 0.007), (0.24, 0.32, 0.014), rot_euler=(0, 0, math.radians(8)))
        MeshBuilder.add_box(bm_p, (0.02, -0.01, 0.020), (0.23, 0.31, 0.012), rot_euler=(0, 0, math.radians(-11)))
        MeshBuilder.link_object(f"{name}_Folders", bm_p, scene, collection, material=manila).set_parent(root)

        bm_b = PolyBuffer()
        MeshBuilder.add_box(bm_b, (-0.28, 0.06, 0.016), (0.22, 0.30, 0.032), rot_euler=(0, 0, math.radians(22)))
        MeshBuilder.link_object(f"{name}_Binder", bm_b, scene, collection, material=binder).set_parent(root)

        bm_m = PolyBuffer()
        MeshBuilder.add_frustum(bm_m, (0.24, 0.10, 0.0), (0.24, 0.10, 0.095), 0.042, 0.045, n_segs=18)
        MeshBuilder.add_curved_tube(bm_m, [(0.28, 0.10, 0.075), (0.31, 0.10, 0.05), (0.28, 0.10, 0.025)], [(0.008, 0.008)] * 3, n_segs=8)
        MeshBuilder.link_object(f"{name}_Mug", bm_m, scene, collection, material=mug_mat, smooth=True).set_parent(root)
        return root

    @staticmethod
    def build_potted_fern(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float = 1.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        scene.add_object(root, collection)

        pot_mat = mats.ceramic(f"{name}_Pot", (0.16, 0.18, 0.21))
        fern_mat = mats.foliage(f"{name}_FernLeaf", (0.09, 0.25, 0.12))

        bm_pot = PolyBuffer()
        MeshBuilder.add_frustum(bm_pot, (0.0, 0.0, 0.0), (0.0, 0.0, 0.34 * scale), 0.14 * scale, 0.19 * scale, n_segs=20)
        MeshBuilder.link_object(f"{name}_Pot", bm_pot, scene, collection, material=pot_mat, smooth=True).set_parent(root)

        bm_f = PolyBuffer()
        for k in range(11):
            ang = 2.0 * math.pi * k / 11.0 + (0.2 if k % 2 else 0.0)
            ca, sa = math.cos(ang), math.sin(ang)
            reach = (0.26 + 0.08 * (k % 3)) * scale
            arch_h = (0.56 + 0.12 * (k % 2)) * scale
            pts = [
                (0.0, 0.0, 0.32 * scale),
                (0.35 * reach * ca, 0.35 * reach * sa, arch_h),
                (0.75 * reach * ca, 0.75 * reach * sa, arch_h * 0.92),
                (reach * ca, reach * sa, 0.38 * scale),
            ]
            rads = [(0.012 * scale, 0.008 * scale), (0.048 * scale, 0.010 * scale), (0.036 * scale, 0.008 * scale), (0.008 * scale, 0.005 * scale)]
            MeshBuilder.add_curved_tube(bm_f, pts, rads, n_segs=6, up_hint=(0.0, 0.0, 1.0))
        MeshBuilder.link_object(f"{name}_Fronds", bm_f, scene, collection, material=fern_mat, smooth=True).set_parent(root)
        return root


# ==============================================================================
# 5C. NATURE & SKY BUILDERS (TREES, SHRUBBERY, HEDGES & 3D CLOUDS)
# ==============================================================================


@dataclass
class TreeSpec:
    style: str = "oak"  # "oak" | "pine" | "cypress" | "palm"
    height: float = 4.8
    trunk_color: Tuple[float, float, float] = (0.14, 0.09, 0.055)
    leaf_color: Tuple[float, float, float] = (0.08, 0.20, 0.10)
    seed: float = 1.0

    @classmethod
    def deciduous_oak(cls, height: float = 4.8, seed: float = 1.0) -> "TreeSpec":
        return cls(style="oak", height=height, leaf_color=(0.09, 0.21, 0.10), seed=seed)

    @classmethod
    def evergreen_pine(cls, height: float = 5.6, seed: float = 2.0) -> "TreeSpec":
        return cls(style="pine", height=height, leaf_color=(0.06, 0.16, 0.09), seed=seed)

    @classmethod
    def courtyard_cypress(cls, height: float = 4.6, seed: float = 3.0) -> "TreeSpec":
        return cls(style="cypress", height=height, leaf_color=(0.06, 0.17, 0.095), seed=seed)

    @classmethod
    def coastal_palm(cls, height: float = 5.4, seed: float = 4.0) -> "TreeSpec":
        return cls(style="palm", height=height, trunk_color=(0.20, 0.15, 0.10), leaf_color=(0.11, 0.24, 0.11), seed=seed)


class TreeBuilder:
    @staticmethod
    def build(
        name: str,
        spec: TreeSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        bark_mat = mats.wood(f"{name}_Bark", spec.trunk_color, roughness=0.84)
        leaf_mat = mats.foliage(f"{name}_Foliage", spec.leaf_color)

        bm_trunk = PolyBuffer()
        bm_leaves = PolyBuffer()
        H = spec.height
        s = spec.seed

        if spec.style == "pine":
            MeshBuilder.add_frustum(bm_trunk, (0.0, 0.0, 0.0), (0.0, 0.0, H * 0.88), 0.17, 0.04, n_segs=12)
            for ti, (fz, fr, fh) in enumerate(((0.28, 1.32, 1.20), (0.45, 1.08, 1.15), (0.62, 0.84, 1.05), (0.78, 0.56, 0.95), (0.91, 0.30, 0.72))):
                MeshBuilder.add_organic_sphere(
                    bm_leaves,
                    (0.0, 0.0, H * fz),
                    (fr, fr, fh * 0.55),
                    u_segments=16,
                    v_segments=10,
                    seed=s + ti * 1.9,
                    noise_amp=0.22,
                    flatten_bottom=0.55,
                )
        elif spec.style == "cypress":
            MeshBuilder.add_frustum(bm_trunk, (0.0, 0.0, 0.0), (0.0, 0.0, H * 0.78), 0.13, 0.04, n_segs=12)
            for ti, (fz, rx, rz) in enumerate(((0.26, 0.50, 0.85), (0.44, 0.56, 0.92), (0.62, 0.48, 0.90), (0.79, 0.36, 0.82), (0.93, 0.20, 0.62))):
                MeshBuilder.add_organic_sphere(
                    bm_leaves,
                    (0.06 * math.sin(s + ti), 0.06 * math.cos(s + ti), H * fz),
                    (rx, rx, rz),
                    u_segments=14,
                    v_segments=10,
                    seed=s + ti * 2.1,
                    noise_amp=0.14,
                )
        elif spec.style == "palm":
            pts = [(0.0, 0.0, 0.0), (0.14, 0.05, H * 0.32), (0.36, 0.12, H * 0.65), (0.48, 0.16, H * 0.92)]
            rads = [(0.18, 0.18), (0.15, 0.15), (0.12, 0.12), (0.09, 0.09)]
            MeshBuilder.add_curved_tube(bm_trunk, pts, rads, n_segs=12)
            top_x, top_y, top_z = pts[-1]
            for k in range(11):
                ang = 2.0 * math.pi * k / 11.0 + s
                ca, sa = math.cos(ang), math.sin(ang)
                reach = 1.65 + 0.25 * (k % 2)
                lift = 0.48 if k % 2 == 0 else 0.28
                f_pts = [
                    (top_x, top_y, top_z),
                    (top_x + 0.25 * reach * ca, top_y + 0.25 * reach * sa, top_z + lift),
                    (top_x + 0.55 * reach * ca, top_y + 0.55 * reach * sa, top_z + lift * 0.72),
                    (top_x + 0.82 * reach * ca, top_y + 0.82 * reach * sa, top_z - 0.05),
                    (top_x + reach * ca, top_y + reach * sa, top_z - 0.58),
                ]
                f_rads = [(0.04, 0.02), (0.18, 0.025), (0.24, 0.025), (0.16, 0.020), (0.02, 0.01)]
                MeshBuilder.add_curved_tube(bm_leaves, f_pts, f_rads, n_segs=6, up_hint=(0.0, 0.0, 1.0))
        else:  # "oak"
            MeshBuilder.add_curved_tube(
                bm_trunk,
                [(0.0, 0.0, 0.0), (0.04 * math.sin(s), 0.02, H * 0.25), (-0.03 * math.sin(s), 0.0, H * 0.48)],
                [(0.22, 0.22), (0.17, 0.17), (0.13, 0.13)],
                n_segs=12,
            )
            branch_dirs = [(0.55, 0.35, 0.62), (-0.52, 0.42, 0.64), (0.15, -0.58, 0.60), (-0.30, -0.45, 0.68), (0.0, 0.0, 0.78)]
            for bi, (bx, by, bz) in enumerate(branch_dirs):
                MeshBuilder.add_curved_tube(
                    bm_trunk,
                    [(0.0, 0.0, H * 0.42), (bx * H * 0.22, by * H * 0.22, H * bz)],
                    [(0.09, 0.09), (0.05, 0.05)],
                    n_segs=8,
                )
                MeshBuilder.add_organic_sphere(
                    bm_leaves,
                    (bx * H * 0.28, by * H * 0.28, H * (bz + 0.10)),
                    (H * 0.26, H * 0.25, H * 0.22),
                    u_segments=16,
                    v_segments=10,
                    seed=s + bi * 2.3,
                    noise_amp=0.18,
                    flatten_bottom=0.22,
                )

        MeshBuilder.link_object(f"{name}_Trunk", bm_trunk, scene, collection, material=bark_mat, smooth=True).set_parent(root)
        MeshBuilder.link_object(f"{name}_Canopy", bm_leaves, scene, collection, material=leaf_mat, smooth=True).set_parent(root)
        return root


@dataclass
class ShrubSpec:
    style: str = "bush"  # "bush" | "hedge" | "fern_clump"
    size: Tuple[float, float, float] = (1.1, 1.1, 0.85)
    leaf_color: Tuple[float, float, float] = (0.09, 0.22, 0.11)
    blossom_color: Optional[Tuple[float, float, float]] = None
    seed: float = 1.0

    @classmethod
    def garden_bush(cls, radius: float = 0.65, blossom: bool = False, seed: float = 1.0) -> "ShrubSpec":
        return cls(
            style="bush",
            size=(radius * 2.0, radius * 2.0, radius * 1.35),
            leaf_color=(0.09, 0.22, 0.11),
            blossom_color=(0.82, 0.56, 0.68) if blossom else None,
            seed=seed,
        )

    @classmethod
    def manicured_hedge(cls, length: float = 3.2, width: float = 0.72, height: float = 0.92, seed: float = 2.0) -> "ShrubSpec":
        return cls(style="hedge", size=(length, width, height), leaf_color=(0.07, 0.19, 0.095), seed=seed)

    @classmethod
    def ground_fern(cls, scale: float = 0.85, seed: float = 3.0) -> "ShrubSpec":
        return cls(style="fern_clump", size=(scale, scale, scale), leaf_color=(0.10, 0.26, 0.12), seed=seed)


class ShrubBuilder:
    @staticmethod
    def build(
        name: str,
        spec: ShrubSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        leaf_mat = mats.foliage(f"{name}_Leaf", spec.leaf_color)
        bm = PolyBuffer()
        sx, sy, sz = spec.size

        if spec.style == "hedge":
            n_mounds = max(3, int(round(sx / 0.52)))
            xs = np.linspace(-sx * 0.40, sx * 0.40, n_mounds)
            for mi, mx in enumerate(xs):
                MeshBuilder.add_organic_sphere(
                    bm,
                    (float(mx), 0.0, sz * 0.48),
                    (sx / (n_mounds * 1.10), sy * 0.54, sz * 0.52),
                    u_segments=14,
                    v_segments=10,
                    seed=spec.seed + mi * 1.3,
                    noise_amp=0.10,
                    flatten_bottom=0.45,
                )
        elif spec.style == "fern_clump":
            for k in range(12):
                ang = 2.0 * math.pi * k / 12.0 + spec.seed
                ca, sa = math.cos(ang), math.sin(ang)
                r = 0.48 * sx * (0.85 + 0.25 * (k % 2))
                h = 0.52 * sz * (0.8 + 0.3 * (k % 3 == 0))
                MeshBuilder.add_curved_tube(
                    bm,
                    [(0.0, 0.0, 0.04), (0.4 * r * ca, 0.4 * r * sa, h), (r * ca, r * sa, h * 0.35)],
                    [(0.02, 0.01), (0.075 * sx, 0.015), (0.015, 0.008)],
                    n_segs=6,
                    up_hint=(0.0, 0.0, 1.0),
                )
        else:  # "bush"
            offsets = [(0.0, 0.0, 0.48, 0.46), (-0.28, 0.14, 0.36, 0.34), (0.26, -0.12, 0.38, 0.35), (0.08, 0.24, 0.34, 0.32)]
            for bi, (ox, oy, oz, rad) in enumerate(offsets):
                MeshBuilder.add_organic_sphere(
                    bm,
                    (ox * sx * 0.5, oy * sy * 0.5, oz * sz),
                    (rad * sx * 0.55, rad * sy * 0.55, rad * sz * 0.72),
                    u_segments=14,
                    v_segments=10,
                    seed=spec.seed + bi * 1.7,
                    noise_amp=0.18,
                    flatten_bottom=0.35,
                )

        MeshBuilder.link_object(f"{name}_Foliage", bm, scene, collection, material=leaf_mat, smooth=True).set_parent(root)

        if spec.blossom_color is not None:
            bm_fl = PolyBuffer()
            fl_mat = mats.foliage(f"{name}_Blossom", spec.blossom_color, roughness=0.55)
            for fi in range(7):
                a = 2.0 * math.pi * fi / 7.0 + spec.seed
                MeshBuilder.add_uv_sphere(
                    bm_fl,
                    (0.28 * sx * math.cos(a), 0.28 * sy * math.sin(a), 0.55 * sz + 0.12 * math.sin(fi)),
                    (0.055, 0.055, 0.045),
                    8,
                    6,
                )
            MeshBuilder.link_object(f"{name}_Blossoms", bm_fl, scene, collection, material=fl_mat, smooth=True).set_parent(root)
        return root


@dataclass
class CloudSpec:
    style: str = "cumulus"  # "cumulus" | "stratus"
    width: float = 12.0
    height: float = 3.2
    color: Tuple[float, float, float] = (0.58, 0.65, 0.78)
    seed: float = 1.0

    @classmethod
    def cumulus(cls, width: float = 12.0, height: float = 3.4, seed: float = 1.0) -> "CloudSpec":
        return cls(style="cumulus", width=width, height=height, seed=seed)

    @classmethod
    def twilight_stratus(cls, width: float = 20.0, height: float = 2.2, seed: float = 2.0) -> "CloudSpec":
        return cls(style="stratus", width=width, height=height, color=(0.45, 0.52, 0.66), seed=seed)


class CloudBuilder:
    @staticmethod
    def build(
        name: str,
        spec: CloudSpec,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 40.0, 12.0),
        yaw_deg: float = 0.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        cmat = mats.cloud_puff(f"{name}_Mat", spec.color)
        bm = PolyBuffer()
        w, h = spec.width, spec.height

        if spec.style == "stratus":
            lobe_cfg = [(-0.35, 0.0, 0.0, 0.36, 0.45), (0.0, 0.12, 0.25, 0.42, 0.58), (0.36, -0.08, 0.08, 0.34, 0.42)]
        else:
            lobe_cfg = [
                (-0.32, 0.05, 0.00, 0.24, 0.45),
                (-0.12, -0.05, 0.26, 0.28, 0.68),
                ( 0.10, 0.06, 0.32, 0.30, 0.74),
                ( 0.30, -0.04, 0.10, 0.22, 0.48),
                ( 0.00, 0.18, 0.12, 0.25, 0.52),
            ]
        for li, (ox, oy, oz, rx_f, rz_f) in enumerate(lobe_cfg):
            MeshBuilder.add_organic_sphere(
                bm,
                (ox * w, oy * w * 0.4, oz * h),
                (rx_f * w, rx_f * w * 0.55, rz_f * h),
                u_segments=16,
                v_segments=10,
                seed=spec.seed + li * 2.1,
                noise_amp=0.14,
                flatten_bottom=0.68,
            )

        MeshBuilder.link_object(f"{name}_Mesh", bm, scene, collection, material=cmat, smooth=True).set_parent(root)
        return root

    @staticmethod
    def animate_drift(cloud_root: SceneObject, delta_xyz: Tuple[float, float, float], total_frames: int) -> None:
        p0 = cloud_root.location.copy()
        p1 = p0 + vec3(delta_xyz)
        cloud_root.keyframe_insert("location", 1)
        cloud_root.location = p1
        cloud_root.keyframe_insert("location", total_frames)
        cloud_root.location = p0


# ==============================================================================
# 5D. URBAN & INDUSTRIAL PROPS (STREETLAMP & SHIPPING CONTAINER)
# ==============================================================================


class StreetLampBuilder:
    @staticmethod
    def build(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
        height: float = 5.4,
        lamp_color: Tuple[float, float, float] = (1.0, 0.78, 0.46),
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        pole_mat = mats.gunmetal_joint()
        glow_mat = mats.emissive(f"{name}_LampGlow", lamp_color, strength=11.0)

        bm_pole = PolyBuffer()
        MeshBuilder.add_frustum(bm_pole, (0.0, 0.0, 0.0), (0.0, 0.0, 0.55), 0.13, 0.10, n_segs=14)
        MeshBuilder.add_frustum(bm_pole, (0.0, 0.0, 0.55), (0.0, 0.0, height), 0.075, 0.048, n_segs=14)
        MeshBuilder.add_curved_tube(
            bm_pole,
            [(0.0, 0.0, height - 0.10), (0.0, 0.45, height + 0.28), (0.0, 1.15, height + 0.34)],
            [(0.046, 0.046), (0.040, 0.040), (0.036, 0.036)],
            n_segs=10,
        )
        MeshBuilder.add_box(bm_pole, (0.0, 1.32, height + 0.34), (0.28, 0.52, 0.08))
        MeshBuilder.link_object(f"{name}_Pole", bm_pole, scene, collection, material=pole_mat, smooth=True).set_parent(root)

        bm_led = PolyBuffer()
        MeshBuilder.add_box(bm_led, (0.0, 1.34, height + 0.29), (0.22, 0.42, 0.03))
        MeshBuilder.link_object(f"{name}_LED", bm_led, scene, collection, material=glow_mat).set_parent(root)
        return root


class ShippingContainerBuilder:
    @staticmethod
    def build(
        name: str,
        mats: MaterialLibrary,
        scene: Scene,
        collection: Collection,
        location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
        paint_color: Tuple[float, float, float] = (0.14, 0.25, 0.38),
        length: float = 6.0,
    ) -> SceneObject:
        root = SceneObject(name)
        root.location = vec3(location)
        root.rotation_euler = np.array([0.0, 0.0, math.radians(yaw_deg)], dtype=np.float64)
        scene.add_object(root, collection)

        steel = mats.get_pbr(f"{name}_Steel", (*paint_color, 1.0), roughness=0.52, metallic=0.65, micro_bump=0.04, bump_scale=55.0)
        trim = mats.gunmetal_joint()

        bm_c = PolyBuffer()
        w, h = 2.44, 2.59
        MeshBuilder.add_box(bm_c, (0.0, 0.0, h * 0.5), (w, length, h))
        for ry in np.linspace(-length * 0.46, length * 0.46, 15):
            for sx in (-1.0, 1.0):
                MeshBuilder.add_box(bm_c, (sx * (w * 0.5 + 0.015), float(ry), h * 0.5), (0.03, 0.11, h * 0.88))
        MeshBuilder.link_object(f"{name}_Body", bm_c, scene, collection, material=steel).set_parent(root)

        bm_t = PolyBuffer()
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                MeshBuilder.add_box(bm_t, (sx * w * 0.48, sy * length * 0.49, h * 0.5), (0.10, 0.10, h))
        MeshBuilder.link_object(f"{name}_CornerPosts", bm_t, scene, collection, material=trim).set_parent(root)
        return root


# ==============================================================================
# 6. ENVIRONMENT BUILDER (WET TARMAC, COURTYARD PLAZA, SKYLINE & MARKINGS)
# ==============================================================================


class EnvironmentBuilder:
    @staticmethod
    def build_tarmac_apron(mats: MaterialLibrary, scene: Scene, collection: Collection) -> None:
        bm_floor = PolyBuffer()
        MeshBuilder.add_grid(bm_floor, x_segments=16, y_segments=16, size=120.0)
        MeshBuilder.link_object("TarmacFloor", bm_floor, scene, collection, material=mats.get_wet_tarmac(), smooth=False, recalc_normals=False, is_floor=True)

        yellow_paint = mats.fabric("TaxiwayYellow", (0.68, 0.48, 0.06), roughness=0.65, sheen=0.1)
        white_paint = mats.fabric("ApronWhite", (0.64, 0.66, 0.68), roughness=0.65, sheen=0.1)

        bm_yel = PolyBuffer()
        for seg in range(-4, 7):
            cx = seg * 2.4
            cy = 1.6 + seg * 0.30
            MeshBuilder.add_box(bm_yel, (cx, cy, 0.003), (1.6, 0.16, 0.004), rot_euler=(0, 0, math.radians(7.0)))
        MeshBuilder.link_object("TaxiwayStripes", bm_yel, scene, collection, material=yellow_paint)

        bm_wht = PolyBuffer()
        for sx in (-6.8, -3.4, 0.0, 3.4):
            MeshBuilder.add_box(bm_wht, (sx, -2.4, 0.003), (0.12, 1.3, 0.004))
        MeshBuilder.link_object("ApronHashMarks", bm_wht, scene, collection, material=white_paint)

        hangar_mat = mats.get_pbr("HangarSteel", (0.045, 0.052, 0.065, 1.0), roughness=0.55, metallic=0.65)
        bm_han = PolyBuffer()
        for hx in (-16.0, -6.0, 4.0, 14.0):
            MeshBuilder.add_box(bm_han, (hx, 21.5, 4.5), (0.9, 1.1, 9.0))
        MeshBuilder.add_box(bm_han, (-1.0, 21.5, 9.2), (34.0, 1.6, 1.2))
        MeshBuilder.add_box(bm_han, (-1.0, 25.0, 4.5), (36.0, 0.6, 9.5))
        MeshBuilder.link_object("HangarStructure", bm_han, scene, collection, material=hangar_mat, bevel_width=0.04)

        bm_hlight = PolyBuffer()
        for hx in (-11.0, -1.0, 9.0):
            MeshBuilder.add_box(bm_hlight, (hx, 22.5, 8.2), (5.5, 0.25, 0.14))
        MeshBuilder.link_object("HangarLightStrips", bm_hlight, scene, collection, material=mats.emissive("HangarStripGlow", (1.0, 0.72, 0.40), 7.5))

        bollard_body = mats.gunmetal_joint()
        blue_led = mats.emissive("ApronBlueLED", (0.18, 0.62, 1.0), 10.0)
        bm_bol, bm_bled = PolyBuffer(), PolyBuffer()
        for bx, by in ((-12.0, 6.5), (-8.5, 10.0), (-3.0, 12.0), (6.0, 13.0), (15.0, 9.5)):
            MeshBuilder.add_box(bm_bol, (bx, by, 0.22), (0.12, 0.12, 0.44))
            MeshBuilder.add_uv_sphere(bm_bled, (bx, by, 0.47), (0.06, 0.06, 0.06), 12, 8)
        MeshBuilder.link_object("ApronBollards", bm_bol, scene, collection, material=bollard_body, bevel_width=0.01)
        MeshBuilder.link_object("ApronBollardLEDs", bm_bled, scene, collection, material=blue_led)

    @staticmethod
    def build_courtyard_plaza(mats: MaterialLibrary, scene: Scene, collection: Collection, total_frames: int = 384) -> None:
        """Modern wet-asphalt street + raised slate courtyard plaza + skyline + trees + shrubs + lamps + clouds."""
        bm_road = PolyBuffer()
        MeshBuilder.add_grid(bm_road, x_segments=16, y_segments=16, size=140.0)
        MeshBuilder.link_object("CourtyardFloor", bm_road, scene, collection, material=mats.asphalt_road(), smooth=False, recalc_normals=False, is_floor=True)

        slate_mat = mats.stone_slate("PlazaSlate", (0.095, 0.105, 0.125), roughness=0.38)
        bm_side = PolyBuffer()
        MeshBuilder.add_box(bm_side, (0.0, -5.5, 0.03), (38.0, 14.0, 0.06))
        MeshBuilder.link_object("PlazaSidewalk", bm_side, scene, collection, material=slate_mat, is_floor=True)

        curb_mat = mats.stone_slate("PlazaCurb", (0.16, 0.17, 0.19), roughness=0.58)
        bm_curb = PolyBuffer()
        MeshBuilder.add_box(bm_curb, (0.0, 1.56, 0.06), (38.0, 0.22, 0.12))
        MeshBuilder.link_object("PlazaCurb", bm_curb, scene, collection, material=curb_mat)

        yel_paint = mats.fabric("RoadYellow", (0.72, 0.52, 0.07), roughness=0.62, sheen=0.1)
        bm_mark = PolyBuffer()
        for rx in np.linspace(-18.0, 18.0, 11):
            MeshBuilder.add_box(bm_mark, (float(rx), 4.8, 0.004), (1.8, 0.15, 0.004))
        MeshBuilder.link_object("RoadMarkings", bm_mark, scene, collection, material=yel_paint)

        bldg_mat = mats.get_pbr("CityConcrete", (0.038, 0.044, 0.058, 1.0), roughness=0.65, metallic=0.25)
        win_mat = mats.emissive("CityWindowGlow", (1.0, 0.75, 0.42), strength=2.2)
        bm_bldg, bm_win = PolyBuffer(), PolyBuffer()
        skyline = [
            (-18.0, 26.0, 8.5, 6.0, 11.5),
            (-8.5,  29.0, 9.0, 6.5, 14.5),
            ( 2.0,  27.5, 10.0, 6.0, 12.5),
            (13.5,  28.0, 9.5, 6.5, 15.0),
            (24.0,  26.5, 8.0, 6.0, 10.5),
        ]
        for bx, by, bw, bd, bh in skyline:
            MeshBuilder.add_box(bm_bldg, (bx, by, bh * 0.5), (bw, bd, bh))
            for wz in np.arange(2.6, bh - 1.4, 2.2):
                for wx in np.linspace(bx - bw * 0.36, bx + bw * 0.36, 4):
                    if ((int(abs(wx * 3 + wz * 5))) % 5) != 0:
                        MeshBuilder.add_box(bm_win, (float(wx), by - bd * 0.5 - 0.03, float(wz)), (0.85, 0.06, 0.95))
        MeshBuilder.link_object("CityBuildings", bm_bldg, scene, collection, material=bldg_mat)
        MeshBuilder.link_object("CityLitWindows", bm_win, scene, collection, material=win_mat)

        for idx, (hx, hy) in enumerate(((-9.5, 1.15), (-5.5, 1.15), (6.5, 1.15), (10.5, 1.15))):
            ShrubBuilder.build(f"PlazaHedge_{idx}", ShrubSpec.manicured_hedge(length=3.4, width=0.68, height=0.82, seed=idx + 1.0), mats, scene, collection, location=(hx, hy, 0.06))

        TreeBuilder.build("CourtyardOak_L", TreeSpec.deciduous_oak(height=4.9, seed=1.3), mats, scene, collection, location=(-5.0, -1.2, 0.06))
        TreeBuilder.build("CourtyardOak_R", TreeSpec.deciduous_oak(height=4.6, seed=2.7), mats, scene, collection, location=( 6.6, -1.2, 0.06))
        TreeBuilder.build("CourtyardCypress_1", TreeSpec.courtyard_cypress(height=4.5, seed=3.4), mats, scene, collection, location=(-8.2, 0.6, 0.06))
        TreeBuilder.build("CourtyardCypress_2", TreeSpec.courtyard_cypress(height=4.8, seed=4.2), mats, scene, collection, location=( 9.2, 0.6, 0.06))

        for idx, (bx, by, bs) in enumerate(((-4.2, -0.2, True), (6.2, -0.3, False), (5.0, 0.5, True))):
            ShrubBuilder.build(f"PlazaBush_{idx}", ShrubSpec.garden_bush(radius=0.55, blossom=bs, seed=idx + 2.0), mats, scene, collection, location=(bx, by, 0.06))

        StreetLampBuilder.build("StreetLamp_L", mats, scene, collection, location=(-5.4, 1.35, 0.06), yaw_deg=0.0)
        StreetLampBuilder.build("StreetLamp_R", mats, scene, collection, location=( 5.6, 1.35, 0.06), yaw_deg=0.0)

        c1 = CloudBuilder.build("TwilightCloud_1", CloudSpec.cumulus(width=14.0, height=3.2, seed=1.1), mats, scene, collection, location=(-13.0, 42.0, 15.5))
        c2 = CloudBuilder.build("TwilightCloud_2", CloudSpec.cumulus(width=16.0, height=3.5, seed=2.6), mats, scene, collection, location=(  8.5, 44.0, 16.5))
        c3 = CloudBuilder.build("TwilightCloud_3", CloudSpec.twilight_stratus(width=22.0, height=2.6, seed=3.8), mats, scene, collection, location=(-2.0, 48.0, 14.0))
        CloudBuilder.animate_drift(c1, (4.5, 0.0, 0.0), total_frames)
        CloudBuilder.animate_drift(c2, (3.8, 0.0, 0.0), total_frames)
        CloudBuilder.animate_drift(c3, (2.6, 0.0, 0.0), total_frames)


# ==============================================================================
# 7. FERN CINEMATIC LIGHTING STUDIO (MOODY HIGH-CONTRAST 3-POINT + CYAN RIM)
# ==============================================================================


class LightingStudio:
    @staticmethod
    def _add_area_light(
        scene: Scene,
        name: str,
        location: Tuple[float, float, float],
        look_at: Tuple[float, float, float],
        energy: float,
        color: Tuple[float, float, float],
        size_x: float,
        size_y: float,
    ) -> LightObject:
        d = normalize(vec3(look_at) - vec3(location))
        lgt = LightObject(
            name=name,
            location=vec3(location),
            direction=d,
            color=color,
            energy=energy,
            light_type="AREA",
            size_x=size_x,
            size_y=size_y,
        )
        return scene.add_light(lgt)

    @staticmethod
    def _add_spot_light(
        scene: Scene,
        name: str,
        location: Tuple[float, float, float],
        look_at: Tuple[float, float, float],
        energy: float,
        color: Tuple[float, float, float],
        spot_size_deg: float = 48.0,
        spot_blend: float = 0.40,
    ) -> LightObject:
        d = normalize(vec3(look_at) - vec3(location))
        lgt = LightObject(
            name=name,
            location=vec3(location),
            direction=d,
            color=color,
            energy=energy,
            light_type="SPOT",
            spot_size_rad=math.radians(spot_size_deg),
            spot_blend=spot_blend,
        )
        return scene.add_light(lgt)

    @classmethod
    def apply_fern_twilight_rig(
        cls,
        scene: Scene,
        collection: Collection,
        use_volumetrics: bool = True,
        volumetric_density: float = 0.0055,
        key_energy: float = 240.0,
        fill_energy: float = 65.0,
        rim_energy: float = 310.0,
        amber_energy: float = 70.0,
        sky_energy: float = 175.0,
        practical_lights: bool = True,
    ) -> None:
        scene.use_volumetrics = use_volumetrics
        scene.volumetric_density = volumetric_density

        # 1. High-Angle Key Light (Area)
        cls._add_area_light(
            scene,
            "KeyLight_Upper",
            location=(-6.5, -8.2, 8.8),
            look_at=(0.5, 0.8, 1.1),
            energy=key_energy,
            color=(0.92, 0.95, 1.0),
            size_x=4.2,
            size_y=4.2,
        )
        # 2. Cool Steel-Cyan Sharp Rim Light
        cls._add_area_light(
            scene,
            "RimLight_Cyan",
            location=(9.4, 8.8, 5.5),
            look_at=(-0.2, 0.5, 1.2),
            energy=rim_energy,
            color=(0.38, 0.72, 1.0),
            size_x=3.4,
            size_y=3.4,
        )
        # 3. Soft Fill / Bounce Light
        cls._add_area_light(
            scene,
            "FillLight_Soft",
            location=(-9.5, 3.5, 4.2),
            look_at=(0.2, 0.5, 1.0),
            energy=fill_energy,
            color=(0.62, 0.76, 0.94),
            size_x=5.5,
            size_y=5.5,
        )
        # 4. Warm Amber Practical Accent Light
        cls._add_spot_light(
            scene,
            "AccentLight_Warm",
            location=(-0.8, 14.5, 7.8),
            look_at=(0.4, 2.0, 1.0),
            energy=amber_energy,
            color=(1.0, 0.74, 0.42),
            spot_size_deg=58.0,
            spot_blend=0.45,
        )
        # 5. Skylight Hemisphere
        cls._add_area_light(
            scene,
            "SkyDome_Fill",
            location=(0.0, 0.0, 16.0),
            look_at=(0.0, 0.0, 0.0),
            energy=sky_energy,
            color=(0.24, 0.44, 0.72),
            size_x=22.0,
            size_y=22.0,
        )

        if practical_lights:
            cls._add_spot_light(
                scene,
                "HangarBeam_Center",
                location=(-1.0, 21.0, 8.8),
                look_at=(0.0, 3.5, 0.0),
                energy=115.0,
                color=(1.0, 0.82, 0.52),
                spot_size_deg=65.0,
                spot_blend=0.5,
            )


# ==============================================================================
# 8. CATMULL-ROM CAMERA RIG & DYNAMIC FOCUS TRACKING
# ==============================================================================


@dataclass
class CameraWaypoint:
    frame: int
    pos: Tuple[float, float, float]
    target: Tuple[float, float, float]
    lens_mm: float = 35.0
    fstop: float = 2.8


class CameraRig:
    @staticmethod
    def _catmull_rom_spline(pts: np.ndarray, num_samples: int) -> np.ndarray:
        if len(pts) < 2:
            return np.repeat(pts, num_samples, axis=0)
        p = np.vstack([pts[0:1], pts, pts[-1:]])
        n_seg = len(pts) - 1
        samples_per_seg = max(1, num_samples // n_seg)
        out: List[np.ndarray] = []
        for i in range(1, len(p) - 2):
            p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
            ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(p) - 3))
            for t in ts:
                t2 = t * t
                t3 = t2 * t
                val = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                out.append(val)
        return np.asarray(out, dtype=np.float64)

    @classmethod
    def build_and_animate(
        cls,
        scene: Scene,
        waypoints: List[CameraWaypoint],
        collection: Collection,
        sample_step: int = 2,
        use_dof: bool = True,
    ) -> CameraObject:
        cam = scene.camera if scene.camera is not None else CameraObject("MainCamera")
        if cam not in scene.objects:
            scene.add_object(cam, collection)

        f_start = waypoints[0].frame
        f_end = waypoints[-1].frame
        all_frames = list(range(f_start, f_end + 1, sample_step))
        if all_frames[-1] != f_end:
            all_frames.append(f_end)

        pos_arr = np.array([w.pos for w in waypoints], dtype=np.float64)
        tar_arr = np.array([w.target for w in waypoints], dtype=np.float64)
        lens_arr = np.array([w.lens_mm for w in waypoints], dtype=np.float64)
        fstop_arr = np.array([w.fstop for w in waypoints], dtype=np.float64)
        w_frames = np.array([w.frame for w in waypoints], dtype=np.float64)

        smooth_pos = cls._catmull_rom_spline(pos_arr, len(all_frames))
        smooth_tar = cls._catmull_rom_spline(tar_arr, len(all_frames))

        for idx, f in enumerate(all_frames):
            p = smooth_pos[idx]
            t = smooth_tar[idx]
            lens = float(np.interp(f, w_frames, lens_arr))
            fstop = float(np.interp(f, w_frames, fstop_arr))
            fdist = float(np.linalg.norm(p - t))

            cam.location = p
            cam.target = t
            cam.lens_mm = lens
            cam.fstop = fstop
            cam.focus_distance = fdist

            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("target", frame=f)
            cam.keyframe_insert("lens_mm", frame=f)
            cam.keyframe_insert("fstop", frame=f)
            cam.keyframe_insert("focus_distance", frame=f)

        return cam


# ==============================================================================
# 9. SOFTWARE RENDERER (NUMPY + OPENCV VECTORIZED DEFERRED PBR RASTERIZER)
# ==============================================================================


class SoftwareRenderer:
    @staticmethod
    def _build_camera_basis(pos: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fwd = normalize(target - pos)
        if np.linalg.norm(fwd) < 1e-6:
            fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(fwd, up_world))) > 0.98:
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = normalize(np.cross(fwd, up_world))
        up = normalize(np.cross(right, fwd))
        return right.astype(np.float32), up.astype(np.float32), fwd.astype(np.float32)

    @staticmethod
    def _gather_scene_triangles(
        scene: Scene,
        mirror_z: bool = False,
        skip_names: Sequence[str] = (),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_list: List[np.ndarray] = []
        n_list: List[np.ndarray] = []
        t_list: List[np.ndarray] = []
        m_list: List[np.ndarray] = []
        offset = 0

        for obj in scene.objects:
            if not isinstance(obj, MeshObject) or obj.mesh is None:
                continue
            if obj.name in skip_names or (mirror_z and obj.is_floor):
                continue
            vw, nw = obj.get_deformed_world_verts_and_normals()
            if len(vw) == 0:
                continue

            tris = obj.mesh.tris.copy()
            if mirror_z:
                vw = vw.copy()
                nw = nw.copy()
                vw[:, 2] = -vw[:, 2]
                nw[:, 2] = -nw[:, 2]
                # Flip triangle winding to maintain front-facing orientation under reflection
                tris = tris[:, [0, 2, 1]]

            v_list.append(vw)
            n_list.append(nw)
            t_list.append(tris + offset)
            m_list.append(np.full(len(tris), obj.material.mat_id, dtype=np.int32))
            offset += len(vw)

        if not v_list:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
            )
        return np.vstack(v_list), np.vstack(n_list), np.vstack(t_list), np.concatenate(m_list)

    @classmethod
    def _build_shadow_map(
        cls,
        v_world: np.ndarray,
        tris: np.ndarray,
        key_light: LightObject,
        sm_size: int = 1024,
        ortho_half: float = 19.0,
        focus_center: Optional[np.ndarray] = None,
    ):
        if len(tris) == 0:
            return None
        ldir = normalize(np.asarray(key_light.direction, dtype=np.float64))
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(ldir, up_ref))) > 0.98:
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lright = normalize(np.cross(ldir, up_ref)).astype(np.float32)
        lup = np.cross(lright, ldir).astype(np.float32)
        lfwd = ldir.astype(np.float32)

        focus_c = focus_center.astype(np.float32) if focus_center is not None else np.array([1.0, 2.5, 1.2], dtype=np.float32)
        lpos = focus_c - lfwd * 35.0

        rel = v_world - lpos[None, :]
        lx = rel @ lright
        ly = rel @ lup
        lz = rel @ lfwd

        scale = (sm_size * 0.5) / ortho_half
        px_l = sm_size * 0.5 + lx * scale
        py_l = sm_size * 0.5 - ly * scale

        z_buf, _ = cls._rasterize_triangles(
            px_l.astype(np.float32),
            py_l.astype(np.float32),
            lz.astype(np.float32),
            tris,
            sm_size,
            sm_size,
            backface_cull=False,
        )
        return {
            "depth": z_buf,
            "lpos": lpos,
            "lright": lright,
            "lup": lup,
            "lfwd": lfwd,
            "scale": scale,
            "sm_size": sm_size,
        }

    @staticmethod
    def _sample_shadow_pcf(p_world: np.ndarray, n_dot_l: np.ndarray, sm_data: dict) -> np.ndarray:
        lpos = sm_data["lpos"]
        lright = sm_data["lright"]
        lup = sm_data["lup"]
        lfwd = sm_data["lfwd"]
        scale = sm_data["scale"]
        sm_size = sm_data["sm_size"]
        depth_map = sm_data["depth"]

        rel = p_world - lpos[None, :]
        lx = rel @ lright
        ly = rel @ lup
        lz = rel @ lfwd

        u = sm_size * 0.5 + lx * scale
        v = sm_size * 0.5 - ly * scale

        valid = (u >= 1) & (u < sm_size - 1) & (v >= 1) & (v < sm_size - 1)
        vis = np.ones(len(p_world), dtype=np.float32)
        if not np.any(valid):
            return vis

        idx = np.nonzero(valid)[0]
        ui = np.round(u[idx]).astype(np.int32)
        vi = np.round(v[idx]).astype(np.int32)
        z_sample = lz[idx]
        bias = 0.16 + 0.22 * (1.0 - np.clip(n_dot_l[idx], 0.0, 1.0))

        d0 = depth_map[vi, ui]
        d1 = depth_map[vi + 1, ui]
        d2 = depth_map[vi - 1, ui]
        d3 = depth_map[vi, ui + 1]
        d4 = depth_map[vi, ui - 1]

        t_pass = (
            (z_sample <= d0 + bias).astype(np.float32)
            + (z_sample <= d1 + bias).astype(np.float32)
            + (z_sample <= d2 + bias).astype(np.float32)
            + (z_sample <= d3 + bias).astype(np.float32)
            + (z_sample <= d4 + bias).astype(np.float32)
        ) * 0.2
        vis[idx] = t_pass
        return vis

    @staticmethod
    def _project_points(
        verts: np.ndarray,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal_px: float,
        cx: float,
        cy: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = verts - cam_pos[None, :]
        vx = rel @ right
        vy = rel @ up
        vz = rel @ fwd

        inv_z = 1.0 / np.maximum(0.05, vz)
        px = cx + focal_px * (vx * inv_z)
        py = cy - focal_px * (vy * inv_z)
        v_cam = np.stack([vx, vy, vz], axis=1)
        return v_cam.astype(np.float32), px.astype(np.float32), py.astype(np.float32)

    @staticmethod
    def _clip_near_plane(
        v_cam: np.ndarray,
        v_world: np.ndarray,
        n_world: np.ndarray,
        tris: np.ndarray,
        mat_ids: np.ndarray,
        z_near: float = 0.15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = v_cam[:, 2]
        t_z = z[tris]
        in_mask = t_z >= z_near
        in_count = np.sum(in_mask, axis=1)

        keep = in_count == 3
        if np.all(keep):
            return v_cam, v_world, n_world, tris, mat_ids

        all_keep = keep
        pass_tris = tris[all_keep]
        pass_mats = mat_ids[all_keep]

        clip_1 = np.nonzero(in_count == 1)[0]
        clip_2 = np.nonzero(in_count == 2)[0]

        new_vc: List[np.ndarray] = [v_cam]
        new_vw: List[np.ndarray] = [v_world]
        new_nw: List[np.ndarray] = [n_world]
        new_tr: List[np.ndarray] = [pass_tris]
        new_mt: List[np.ndarray] = [pass_mats]
        next_vid = len(v_cam)

        def intersect(i_in: int, i_out: int) -> int:
            nonlocal next_vid
            z0, z1 = float(z[i_in]), float(z[i_out])
            t = (z_near - z0) / max(1e-6, z1 - z0)
            vc = v_cam[i_in] + t * (v_cam[i_out] - v_cam[i_in])
            vw = v_world[i_in] + t * (v_world[i_out] - v_world[i_in])
            nw = normalize(n_world[i_in] + t * (n_world[i_out] - n_world[i_in]))
            new_vc.append(vc[None, :])
            new_vw.append(vw[None, :])
            new_nw.append(nw[None, :])
            vid = next_vid
            next_vid += 1
            return vid

        for ti in clip_1:
            m = in_mask[ti]
            idx_in = int(np.nonzero(m)[0][0])
            i_in = int(tris[ti, idx_in])
            i_out1 = int(tris[ti, (idx_in + 1) % 3])
            i_out2 = int(tris[ti, (idx_in + 2) % 3])
            v_new1 = intersect(i_in, i_out1)
            v_new2 = intersect(i_in, i_out2)
            new_tr.append(np.array([[i_in, v_new1, v_new2]], dtype=np.int32))
            new_mt.append(np.array([mat_ids[ti]], dtype=np.int32))

        for ti in clip_2:
            m = in_mask[ti]
            idx_out = int(np.nonzero(~m)[0][0])
            i_out = int(tris[ti, idx_out])
            i_in1 = int(tris[ti, (idx_out + 1) % 3])
            i_in2 = int(tris[ti, (idx_out + 2) % 3])
            v_new1 = intersect(i_in1, i_out)
            v_new2 = intersect(i_in2, i_out)
            new_tr.append(np.array([[i_in1, i_in2, v_new1], [i_in2, v_new2, v_new1]], dtype=np.int32))
            new_mt.append(np.array([mat_ids[ti], mat_ids[ti]], dtype=np.int32))

        return (
            np.vstack(new_vc),
            np.vstack(new_vw),
            np.vstack(new_nw),
            np.vstack(new_tr),
            np.concatenate(new_mt),
        )

    @classmethod
    def _rasterize_triangles(
        cls,
        px_v: np.ndarray,
        py_v: np.ndarray,
        z_v: np.ndarray,
        tris: np.ndarray,
        W: int,
        H: int,
        backface_cull: bool = True,
        v_cam: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z_buf = np.full((H, W), np.inf, dtype=np.float32)
        tri_buf = np.full((H, W), -1, dtype=np.int32)
        if len(tris) == 0:
            return z_buf, tri_buf

        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        x0, y0 = px_v[i0], py_v[i0]
        x1, y1 = px_v[i1], py_v[i1]
        x2, y2 = px_v[i2], py_v[i2]

        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

        if backface_cull:
            if v_cam is not None:
                e1 = v_cam[i1] - v_cam[i0]
                e2 = v_cam[i2] - v_cam[i0]
                fn = np.cross(e1, e2)
                vis = np.einsum("ij,ij->i", fn, v_cam[i0]) > 0.0
            else:
                vis = area2 < 0.0
        else:
            vis = np.abs(area2) > 1e-6

        xmin = np.floor(np.minimum(x0, np.minimum(x1, x2))).astype(np.int32)
        xmax = np.ceil(np.maximum(x0, np.maximum(x1, x2))).astype(np.int32)
        ymin = np.floor(np.minimum(y0, np.minimum(y1, y2))).astype(np.int32)
        ymax = np.ceil(np.maximum(y0, np.maximum(y1, y2))).astype(np.int32)

        on_screen = vis & (xmax >= 0) & (xmin < W) & (ymax >= 0) & (ymin < H)
        active_tids = np.nonzero(on_screen)[0]
        if len(active_tids) == 0:
            return z_buf, tri_buf

        for tid in active_tids:
            a = area2[tid]
            if abs(a) < 1e-6:
                continue
            inv_a = 1.0 / a

            x_min = max(0, int(xmin[tid]))
            x_max = min(W - 1, int(xmax[tid]))
            y_min = max(0, int(ymin[tid]))
            y_max = min(H - 1, int(ymax[tid]))
            if x_min > x_max or y_min > y_max:
                continue

            xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
            ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)

            ax0, ay0 = x0[tid], y0[tid]
            ax1, ay1 = x1[tid], y1[tid]
            ax2, ay2 = x2[tid], y2[tid]

            w0 = ((ax1 - gx) * (ay2 - gy) - (ay1 - gy) * (ax2 - gx)) * inv_a
            w1 = ((ax2 - gx) * (ay0 - gy) - (ay2 - gy) * (ax0 - gx)) * inv_a
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            iz0, iz1, iz2 = 1.0 / z_v[i0[tid]], 1.0 / z_v[i1[tid]], 1.0 / z_v[i2[tid]]
            interp_iz = w0 * iz0 + w1 * iz1 + w2 * iz2
            depths = 1.0 / np.maximum(1e-8, interp_iz)

            sub_z = z_buf[y_min : y_max + 1, x_min : x_max + 1]
            sub_t = tri_buf[y_min : y_max + 1, x_min : x_max + 1]

            closer = inside & (depths < sub_z)
            sub_z[closer] = depths[closer]
            sub_t[closer] = tid

        return z_buf, tri_buf

    @staticmethod
    def _value_noise_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xi = np.floor(x).astype(np.int32)
        yi = np.floor(y).astype(np.int32)
        fx = x - xi.astype(np.float32)
        fy = y - yi.astype(np.float32)
        sx = fx * fx * (3.0 - 2.0 * fx)
        sy = fy * fy * (3.0 - 2.0 * fy)

        def hash2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
            h = (ix * 374761393 + iy * 668265263) ^ 0x5BF03635
            h = (h ^ (h >> 13)) * 1274126177
            return ((h ^ (h >> 16)) & 0x7FFFFFFF).astype(np.float32) * (1.0 / 2147483648.0)

        n00 = hash2d(xi, yi)
        n10 = hash2d(xi + 1, yi)
        n01 = hash2d(xi, yi + 1)
        n11 = hash2d(xi + 1, yi + 1)

        nx0 = n00 * (1.0 - sx) + n10 * sx
        nx1 = n01 * (1.0 - sx) + n11 * sx
        return nx0 * (1.0 - sy) + nx1 * sy

    @classmethod
    def _fbm_2d(cls, x: np.ndarray, y: np.ndarray, octaves: int = 2) -> np.ndarray:
        val = np.zeros_like(x, dtype=np.float32)
        amp = 0.5
        scale = 1.0
        for _ in range(octaves):
            val += amp * cls._value_noise_2d(x * scale, y * scale)
            amp *= 0.5
            scale *= 2.0
        return val

    @classmethod
    def _shade_gbuffer(
        cls,
        scene: Scene,
        mats: MaterialLibrary,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal_px: float,
        z_buf: np.ndarray,
        tri_buf: np.ndarray,
        px_v: np.ndarray,
        py_v: np.ndarray,
        v_cam: np.ndarray,
        v_world: np.ndarray,
        n_world: np.ndarray,
        tris: np.ndarray,
        mat_ids: np.ndarray,
        sm_data: Optional[dict] = None,
        refl_img: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Vectorized Deferred Cook-Torrance PBR Shader on all visible pixels."""
        H, W = z_buf.shape
        out_rgb = np.zeros((H, W, 3), dtype=np.float32)

        ys = np.arange(H, dtype=np.float32) + np.float32(0.5)
        xs = np.arange(W, dtype=np.float32) + np.float32(0.5)
        gx, gy = np.meshgrid(xs, ys)
        dx_ray = (gx - np.float32(W * 0.5)) / np.float32(focal_px)
        dy_ray = -(gy - np.float32(H * 0.5)) / np.float32(focal_px)
        ray_x = dx_ray * right[0] + dy_ray * up[0] + fwd[0]
        ray_y = dx_ray * right[1] + dy_ray * up[1] + fwd[1]
        ray_z = dx_ray * right[2] + dy_ray * up[2] + fwd[2]
        r_inv = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-8), ray_x * ray_x + ray_y * ray_y + ray_z * ray_z))
        sky_t = np.clip((ray_z * r_inv + np.float32(0.04)) / np.float32(0.45), np.float32(0.0), np.float32(1.0))
        hor = np.array(scene.world_horizon, dtype=np.float32)
        zen = np.array(scene.world_zenith, dtype=np.float32)
        ws = np.float32(scene.world_strength)
        out_rgb[:, :, :] = (hor[None, None, :] * (np.float32(1.0) - sky_t[:, :, None]) + zen[None, None, :] * sky_t[:, :, None]) * ws

        valid = tri_buf >= 0
        if not np.any(valid):
            return out_rgb

        vy, vx = np.nonzero(valid)
        t_vis = tri_buf[vy, vx]

        ti = tris[t_vis]
        i0, i1, i2 = ti[:, 0], ti[:, 1], ti[:, 2]
        pxf = vx.astype(np.float32) + np.float32(0.5)
        pyf = vy.astype(np.float32) + np.float32(0.5)

        x0, y0 = px_v[i0], py_v[i0]
        x1, y1 = px_v[i1], py_v[i1]
        x2, y2 = px_v[i2], py_v[i2]
        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        inv_d = np.where(np.abs(area2) > np.float32(1e-6), np.float32(1.0) / np.where(np.abs(area2) > np.float32(1e-6), area2, np.float32(1.0)), np.float32(0.0))
        w0 = np.clip(((x1 - pxf) * (y2 - pyf) - (y1 - pyf) * (x2 - pxf)) * inv_d, np.float32(0.0), np.float32(1.0))
        w1 = np.clip(((x2 - pxf) * (y0 - pyf) - (y2 - pyf) * (x0 - pxf)) * inv_d, np.float32(0.0), np.float32(1.0))
        w2 = np.maximum(np.float32(0.0), np.float32(1.0) - w0 - w1)

        pw0 = w0 / np.maximum(np.float32(0.05), v_cam[i0, 2])
        pw1 = w1 / np.maximum(np.float32(0.05), v_cam[i1, 2])
        pw2 = w2 / np.maximum(np.float32(0.05), v_cam[i2, 2])
        pw_inv = np.float32(1.0) / np.maximum(np.float32(1e-8), pw0 + pw1 + pw2)
        pw0 *= pw_inv
        pw1 *= pw_inv
        pw2 *= pw_inv

        p_w = v_world[i0] * pw0[:, None] + v_world[i1] * pw1[:, None] + v_world[i2] * pw2[:, None]
        n_w = n_world[i0] * pw0[:, None] + n_world[i1] * pw1[:, None] + n_world[i2] * pw2[:, None]
        n_inv = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-10), n_w[:, 0]*n_w[:, 0] + n_w[:, 1]*n_w[:, 1] + n_w[:, 2]*n_w[:, 2]))
        n_w *= n_inv[:, None]

        v_dir = cam_pos.astype(np.float32)[None, :] - p_w
        v_dist = np.sqrt(np.maximum(np.float32(1e-8), v_dir[:, 0]*v_dir[:, 0] + v_dir[:, 1]*v_dir[:, 1] + v_dir[:, 2]*v_dir[:, 2]))
        v_dir /= v_dist[:, None]

        n_dot_v_raw = n_w[:, 0]*v_dir[:, 0] + n_w[:, 1]*v_dir[:, 1] + n_w[:, 2]*v_dir[:, 2]
        n_w = np.where((n_dot_v_raw < 0.0)[:, None], -n_w, n_w)

        mids = mat_ids[t_vis]
        tbl = mats.as_lookup_tables()
        albedo = tbl["base_color"][mids].copy()
        rough = tbl["roughness"][mids].copy()
        metal = tbl["metallic"][mids].copy()
        coat = tbl["coat"][mids].copy()
        coat_r = tbl["coat_roughness"][mids].copy()
        sheen = tbl["sheen"][mids].copy()
        spec_lv = tbl["specular"][mids].copy()
        emis = tbl["emission"][mids].copy()
        is_tarmac = tbl["is_wet_tarmac"][mids]
        mbump = tbl["micro_bump"][mids]
        bscale = tbl["bump_scale"][mids]

        puddle_ripple_x = None
        puddle_ripple_y = None
        if np.any(is_tarmac):
            tm = is_tarmac
            tx, ty = p_w[tm, 0], p_w[tm, 1]
            puddle = cls._fbm_2d(tx * np.float32(0.24), ty * np.float32(0.24), octaves=2)
            tr = np.clip((puddle - np.float32(0.35)) / np.float32(0.32), np.float32(0.0), np.float32(1.0))
            rough[tm] = np.float32(0.06) + np.float32(0.38) * tr
            grit_x = cls._value_noise_2d(tx * np.float32(38.0), ty * np.float32(38.0)) - np.float32(0.5)
            grit_y = cls._value_noise_2d(tx * np.float32(38.0) + np.float32(19.3), ty * np.float32(38.0) + np.float32(7.1)) - np.float32(0.5)
            grit_amp = np.float32(0.025) + np.float32(0.065) * tr
            n_w[tm, 0] += grit_x * grit_amp
            n_w[tm, 1] += grit_y * grit_amp
            tn_inv = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-10), n_w[tm, 0]*n_w[tm, 0] + n_w[tm, 1]*n_w[tm, 1] + n_w[tm, 2]*n_w[tm, 2]))
            n_w[tm] *= tn_inv[:, None]
            puddle_ripple_x = grit_x
            puddle_ripple_y = grit_y

        has_bump = (~is_tarmac) & (mbump > np.float32(0.0))
        if np.any(has_bump):
            bx = (p_w[has_bump, 0] + p_w[has_bump, 2]) * bscale[has_bump] * np.float32(0.45)
            by = (p_w[has_bump, 1] + p_w[has_bump, 2]) * bscale[has_bump] * np.float32(0.45)
            nx_b = (cls._value_noise_2d(bx, by) - np.float32(0.5)) * mbump[has_bump] * np.float32(1.1)
            ny_b = (cls._value_noise_2d(bx + np.float32(11.7), by + np.float32(5.3)) - np.float32(0.5)) * mbump[has_bump] * np.float32(1.1)
            n_w[has_bump, 0] += nx_b
            n_w[has_bump, 1] += ny_b
            bn_inv = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-10), n_w[has_bump, 0]*n_w[has_bump, 0] + n_w[has_bump, 1]*n_w[has_bump, 1] + n_w[has_bump, 2]*n_w[has_bump, 2]))
            n_w[has_bump] *= bn_inv[:, None]

        n_dot_v = np.maximum(np.float32(1e-4), n_w[:, 0]*v_dir[:, 0] + n_w[:, 1]*v_dir[:, 1] + n_w[:, 2]*v_dir[:, 2])
        f0_rgb = (np.float32(0.08) * spec_lv * (np.float32(1.0) - metal))[:, None] + albedo * metal[:, None]
        inv_pi = np.float32(1.0 / math.pi)
        diff_base = albedo * ((np.float32(1.0) - metal) * inv_pi)[:, None]
        alpha = np.maximum(np.float32(0.035), rough * rough)
        alpha2 = alpha * alpha
        k_dir = ((rough + np.float32(1.0)) * (rough + np.float32(1.0))) * np.float32(0.125)
        one_minus_k = np.float32(1.0) - k_dir
        g1_v = n_dot_v / (n_dot_v * one_minus_k + k_dir)

        nv_om = np.float32(1.0) - n_dot_v
        sh_term = sheen * (nv_om * nv_om * nv_om) * np.float32(0.45)
        sheen_col = albedo * (sh_term * inv_pi)[:, None]

        ca = np.maximum(np.float32(0.015), coat_r * coat_r)
        ca2 = ca * ca
        has_coat_all = coat > np.float32(0.01)

        accum = emis.copy()

        for l_idx, lgt in enumerate(scene.lights):
            lpos = np.asarray(lgt.location, dtype=np.float32)
            lcol = np.asarray(lgt.color, dtype=np.float32)
            lx = lpos[0] - p_w[:, 0]
            ly = lpos[1] - p_w[:, 1]
            lz = lpos[2] - p_w[:, 2]
            dist2 = lx*lx + ly*ly + lz*lz
            inv_dist = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-4), dist2))
            lx *= inv_dist
            ly *= inv_dist
            lz *= inv_dist

            n_dot_l = n_w[:, 0]*lx + n_w[:, 1]*ly + n_w[:, 2]*lz
            if lgt.light_type == "AREA":
                r_eff2 = np.float32(0.25 * (lgt.size_x * lgt.size_y) + 1.0)
                ldm = lgt.direction
                facing = np.maximum(np.float32(0.08), -(lx*np.float32(ldm[0]) + ly*np.float32(ldm[1]) + lz*np.float32(ldm[2])))
                atten = (np.float32(lgt.energy * 0.3183) * facing) / (dist2 + r_eff2)
            else:
                ldm = lgt.direction
                cos_ang = -(lx*np.float32(ldm[0]) + ly*np.float32(ldm[1]) + lz*np.float32(ldm[2]))
                cos_outer = np.float32(math.cos(lgt.spot_size_rad * 0.5))
                cos_inner = np.float32(math.cos(lgt.spot_size_rad * 0.5 * (1.0 - lgt.spot_blend)))
                spot_f = np.clip((cos_ang - cos_outer) / np.float32(max(1e-4, float(cos_inner - cos_outer))), np.float32(0.0), np.float32(1.0))
                atten = (np.float32(lgt.energy * 0.3183) * spot_f) / (dist2 + np.float32(0.8))

            lit = (n_dot_l > np.float32(0.002)) & (atten > np.float32(0.002))
            if not np.any(lit):
                continue

            idx = np.nonzero(lit)[0]
            nl = n_dot_l[idx]
            att_l = atten[idx]
            if l_idx == 0 and sm_data is not None:
                att_l = att_l * cls._sample_shadow_pcf(p_w[idx], nl, sm_data)

            rad = lcol[None, :] * (att_l * nl)[:, None]
            nv = n_dot_v[idx]

            hx = v_dir[idx, 0] + lx[idx]
            hy = v_dir[idx, 1] + ly[idx]
            hz = v_dir[idx, 2] + lz[idx]
            h_inv = np.float32(1.0) / np.sqrt(np.maximum(np.float32(1e-8), hx*hx + hy*hy + hz*hz))
            hx *= h_inv; hy *= h_inv; hz *= h_inv

            nh = np.maximum(np.float32(0.0), n_w[idx, 0]*hx + n_w[idx, 1]*hy + n_w[idx, 2]*hz)
            vh = np.maximum(np.float32(0.0), v_dir[idx, 0]*hx + v_dir[idx, 1]*hy + v_dir[idx, 2]*hz)

            a2 = alpha2[idx]
            dd = nh * nh * (a2 - np.float32(1.0)) + np.float32(1.0)
            g1_l = nl / (nl * one_minus_k[idx] + k_dir[idx])
            ndf_vis = (a2 / (np.float32(math.pi) * dd * dd + np.float32(1e-6))) * (g1_v[idx] * g1_l) / np.maximum(np.float32(0.05), np.float32(4.0) * nv * nl)

            xm = np.float32(1.0) - vh
            xm2 = xm * xm
            sch = xm2 * xm2 * xm
            fres = f0_rgb[idx] + (np.float32(1.0) - f0_rgb[idx]) * sch[:, None]
            spec = ndf_vis[:, None] * fres

            c_mask = has_coat_all[idx]
            if np.any(c_mask):
                nhc = nh[c_mask]
                ca2c = ca2[idx][c_mask]
                cdd = nhc * nhc * (ca2c - np.float32(1.0)) + np.float32(1.0)
                c_ndf = ca2c / (np.float32(math.pi) * cdd * cdd + np.float32(1e-6))
                c_fres = np.float32(0.04) + np.float32(0.96) * sch[c_mask]
                c_spec = (coat[idx][c_mask] * c_ndf * c_fres * np.float32(0.35)) / np.maximum(np.float32(0.1), np.float32(4.0) * nv[c_mask] * nl[c_mask])
                spec[c_mask] += c_spec[:, None]

            diff = (np.float32(1.0) - fres) * diff_base[idx] + sheen_col[idx]
            accum[idx] += (diff + spec) * rad

        hemi_t = np.clip(n_w[:, 2] * np.float32(0.5) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
        amb_sky = (hor[None, :] * (np.float32(1.0) - hemi_t[:, None]) + zen[None, :] * hemi_t[:, None]) * np.float32(scene.world_strength * 1.45)
        accum += albedo * (np.float32(1.0) - metal)[:, None] * amb_sky

        r_vec = (np.float32(2.0) * n_dot_v)[:, None] * n_w - v_dir
        r_sky_t = np.clip((r_vec[:, 2] + np.float32(0.05)) / np.float32(0.55), np.float32(0.0), np.float32(1.0))
        hor_glow = np.array([0.14, 0.24, 0.42], dtype=np.float32)[None, :] * np.exp(-((r_vec[:, 2] - np.float32(0.06)) / np.float32(0.14)) ** 2)[:, None]
        env_refl = (hor[None, :] * (np.float32(1.0) - r_sky_t[:, None]) + zen[None, :] * r_sky_t[:, None]) * np.float32(1.8) + hor_glow
        nv_om2 = nv_om * nv_om
        nv_sch = nv_om2 * nv_om2 * nv_om
        fres_v = f0_rgb + (np.maximum(np.float32(0.0), (np.float32(1.0) - rough)[:, None]) - f0_rgb) * nv_sch[:, None]
        gloss_w = np.clip(np.float32(1.0) - rough, np.float32(0.0), np.float32(1.0))
        accum += fres_v * env_refl * (np.float32(0.45) + np.float32(0.85) * metal)[:, None] * gloss_w[:, None]
        if np.any(has_coat_all):
            c_fv = np.float32(0.04) + np.float32(0.96) * nv_sch
            accum += (coat * c_fv * (np.float32(1.0) - coat_r))[:, None] * env_refl * np.float32(1.15)

        if refl_img is not None and np.any(is_tarmac):
            tm = is_tarmac
            ry_i = np.clip(vy[tm] // 2, 0, refl_img.shape[0] - 1)
            rx_i = np.clip(vx[tm] // 2, 0, refl_img.shape[1] - 1)
            if puddle_ripple_x is not None:
                u_off = np.clip(rx_i + np.round(puddle_ripple_x * np.float32(3.5)).astype(np.int32), 0, refl_img.shape[1] - 1)
                v_off = np.clip(ry_i + np.round(puddle_ripple_y * np.float32(3.5)).astype(np.int32), 0, refl_img.shape[0] - 1)
            else:
                u_off, v_off = rx_i, ry_i
            r_sample = refl_img[v_off, u_off]
            wetness = np.clip((np.float32(0.44) - rough[tm]) / np.float32(0.38), np.float32(0.0), np.float32(1.0))
            nv_tm = np.float32(1.0) - n_dot_v[tm]
            nv_tm2 = nv_tm * nv_tm
            fres_t = np.float32(0.05) + np.float32(0.90) * (nv_tm2 * nv_tm2)
            accum[tm] += r_sample * (wetness * fres_t * np.float32(0.85))[:, None]

        if scene.use_volumetrics:
            fog_a = np.float32(1.0) - np.exp(-v_dist * np.float32(scene.volumetric_density * 3.5))
            fog_col = np.array([0.045, 0.075, 0.135], dtype=np.float32)
            accum = accum * (np.float32(1.0) - fog_a[:, None]) + fog_col[None, :] * fog_a[:, None]

        out_rgb[vy, vx] = accum
        return out_rgb

    @staticmethod
    def _apply_dof(img_hdr: np.ndarray, z_buf: np.ndarray, cam: CameraObject, W: int) -> np.ndarray:
        H = z_buf.shape[0]
        f_dist = max(0.2, float(cam.focus_distance))
        focal_length = float(cam.lens_mm) * 1e-3
        aperture = focal_length / max(0.5, float(cam.fstop))
        sensor_w = float(cam.sensor_width) * 1e-3
        focal_px = (cam.lens_mm / cam.sensor_width) * W

        valid = np.isfinite(z_buf)
        coc_px = np.zeros_like(z_buf, dtype=np.float32)
        coc_px[valid] = np.abs(z_buf[valid] - f_dist) / np.maximum(0.1, z_buf[valid]) * (aperture * focal_px / f_dist)
        max_coc = np.clip(coc_px, 0.0, 18.0)

        if not np.any(max_coc > 0.8):
            return img_hdr

        blur_1 = cv2.GaussianBlur(img_hdr, (0, 0), sigmaX=2.5, sigmaY=2.5)
        blur_2 = cv2.GaussianBlur(img_hdr, (0, 0), sigmaX=6.5, sigmaY=6.5)

        w1 = np.clip((max_coc - 0.8) / 3.2, 0.0, 1.0)[:, :, None]
        w2 = np.clip((max_coc - 4.0) / 6.0, 0.0, 1.0)[:, :, None]

        blended = img_hdr * (1.0 - w1) + blur_1 * w1
        return blended * (1.0 - w2) + blur_2 * w2

    @staticmethod
    def _apply_fog_glow_and_tonemap(
        img_hdr: np.ndarray,
        use_glow: bool = True,
        exposure: float = 0.0,
    ) -> np.ndarray:
        exp_scale = math.exp(exposure)
        img = img_hdr * exp_scale

        if use_glow:
            lum = img[:, :, 0] * 0.2126 + img[:, :, 1] * 0.7152 + img[:, :, 2] * 0.0722
            thresh = 1.35
            bright = np.maximum(0.0, lum - thresh)[:, :, None]
            glow_input = img * (bright / np.maximum(1e-4, lum[:, :, None]))
            g1 = cv2.GaussianBlur(glow_input, (0, 0), sigmaX=5.0, sigmaY=5.0)
            g2 = cv2.GaussianBlur(glow_input, (0, 0), sigmaX=16.0, sigmaY=16.0)
            img = img + g1 * 0.28 + g2 * 0.16

        # AgX filmic tone curve approximation
        mapped = img / (img + 0.82)
        mapped = np.clip(mapped, 0.0, 1.0)
        mapped = mapped * mapped * (3.0 - 2.0 * mapped)

        # Linear -> sRGB OETF
        srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * (mapped ** (1.0 / 2.4)) - 0.055)
        u8_rgb = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR)

    @classmethod
    def render_frame(cls, scene: Scene, mats: MaterialLibrary, cfg: SceneConfig, frame_num: int) -> np.ndarray:
        scene.frame_set(frame_num)
        cam = scene.camera
        assert cam is not None, "Scene has no active camera"

        W, H = cfg.res_x, cfg.res_y
        focal_px = (cam.lens_mm / cam.sensor_width) * W
        cx, cy = W * 0.5, H * 0.5
        right, up, fwd = cls._build_camera_basis(cam.location, cam.target)

        # 1. Gather world geometry
        v_world, n_world, tris, mat_ids = cls._gather_scene_triangles(scene, mirror_z=False)

        # 2. Shadow map from Key Light (Light 0), centered near camera target
        sm_data = None
        if len(scene.lights) > 0:
            sm_size = 1024 if cfg.quality != "fast" else 512
            sm_focus = np.array([float(cam.target[0]), float(cam.target[1]), 1.2], dtype=np.float32)
            sm_data = cls._build_shadow_map(v_world, tris, scene.lights[0], sm_size=sm_size, ortho_half=22.0, focus_center=sm_focus)

        # 3. Half-res Planar Mirror Reflection pass for wet tarmac puddles
        refl_img = None
        if cfg.quality != "fast":
            rw, rh = max(320, W // 2), max(180, H // 2)
            rfocal = focal_px * (rw / W)
            floor_names = tuple(o.name for o in scene.objects if isinstance(o, MeshObject) and o.is_floor)
            rv_w, rn_w, rtris, rmids = cls._gather_scene_triangles(
                scene, mirror_z=True, skip_names=floor_names + ("TaxiwayStripes", "ApronHashMarks", "RoadMarkings", "PlazaSidewalk")
            )
            if len(rtris) > 0:
                rv_cam, rpx, rpy = cls._project_points(rv_w, cam.location, right, up, fwd, rfocal, rw * 0.5, rh * 0.5)
                rv_cam, rv_w, rn_w, rtris, rmids = cls._clip_near_plane(rv_cam, rv_w, rn_w, rtris, rmids, z_near=0.2)
                inv_rz = 1.0 / np.maximum(0.05, rv_cam[:, 2])
                rpx = rw * 0.5 + rfocal * (rv_cam[:, 0] * inv_rz)
                rpy = rh * 0.5 - rfocal * (rv_cam[:, 1] * inv_rz)
                rz_buf, rtri_buf = cls._rasterize_triangles(
                    rpx, rpy, rv_cam[:, 2], rtris, rw, rh, backface_cull=True, v_cam=rv_cam
                )
                refl_hdr = cls._shade_gbuffer(
                    scene, mats, cam.location, right, up, fwd, rfocal,
                    rz_buf, rtri_buf, rpx, rpy, rv_cam, rv_w, rn_w, rtris, rmids,
                    sm_data=None, refl_img=None,
                )
                refl_img = cv2.GaussianBlur(refl_hdr, (0, 0), sigmaX=1.8, sigmaY=1.8)

        # 4. Main Camera G-Buffer Pass
        v_cam, px_v, py_v = cls._project_points(v_world, cam.location, right, up, fwd, focal_px, cx, cy)
        v_cam, v_world, n_world, tris, mat_ids = cls._clip_near_plane(v_cam, v_world, n_world, tris, mat_ids, z_near=0.15)
        inv_z = 1.0 / np.maximum(0.05, v_cam[:, 2])
        px_v = cx + focal_px * (v_cam[:, 0] * inv_z)
        py_v = cy - focal_px * (v_cam[:, 1] * inv_z)

        z_buf, tri_buf = cls._rasterize_triangles(
            px_v, py_v, v_cam[:, 2], tris, W, H, backface_cull=True, v_cam=v_cam
        )

        # 5. Deferred PBR Shading
        img_hdr = cls._shade_gbuffer(
            scene, mats, cam.location, right, up, fwd, focal_px,
            z_buf, tri_buf, px_v, py_v, v_cam, v_world, n_world, tris, mat_ids,
            sm_data=sm_data, refl_img=refl_img,
        )

        # 6. Depth of Field & Compositor Glow + AgX Filmic Tonemap
        if cfg.use_dof:
            img_hdr = cls._apply_dof(img_hdr, z_buf, cam, W)
        return cls._apply_fog_glow_and_tonemap(
            img_hdr,
            use_glow=cfg.use_compositor_glow,
            exposure=cfg.exposure,
        )


# ==============================================================================
# 10. STORYBOARD RENDERER & CONTACT SHEET COMPOSITOR
# ==============================================================================


class StoryboardRenderer:
    """Renders evenly spaced storyboard PNG frames and composites a crisp labeled contact-sheet PNG via OpenCV."""

    @classmethod
    def render_storyboard(
        cls,
        scene: Scene,
        mats: MaterialLibrary,
        cfg: SceneConfig,
        out_dir: str,
        num_frames: int = 9,
        grid_cols: int = 3,
        thumb_width: int = 640,
    ) -> Tuple[List[str], str]:
        os.makedirs(out_dir, exist_ok=True)
        f_start, f_end = scene.frame_start, scene.frame_end
        frames = [int(round(v)) for v in np.linspace(f_start, f_end, num_frames)]
        fps = max(1, cfg.fps)

        frame_paths: List[str] = []
        loaded_tiles: List[Tuple[int, float, float, np.ndarray]] = []
        t_all = time.perf_counter()

        for idx, frame_num in enumerate(frames, start=1):
            t0 = time.perf_counter()
            print(f"[FernCV] Rendering frame {idx}/{num_frames} (f{frame_num:04d}) ...", flush=True)
            bgr = SoftwareRenderer.render_frame(scene, mats, cfg, frame_num)
            out_path = os.path.abspath(os.path.join(out_dir, f"storyboard_{idx:02d}_f{frame_num:04d}.png"))
            cv2.imwrite(out_path, bgr)
            dt = time.perf_counter() - t0
            print(f"[FernCV]   -> {out_path} ({dt:.2f}s)", flush=True)
            frame_paths.append(out_path)

            lens_mm = scene.camera.lens_mm if scene.camera else 45.0
            ih, iw = bgr.shape[:2]
            th = max(1, int(round(ih * (thumb_width / iw))))
            tile = cv2.resize(bgr, (thumb_width, th), interpolation=cv2.INTER_AREA)
            loaded_tiles.append((frame_num, (frame_num - 1) / fps, lens_mm, tile))

        rows = math.ceil(len(loaded_tiles) / grid_cols)
        th, tw, _ = loaded_tiles[0][3].shape
        pad = 22
        header_h = 56
        label_h = 30
        sheet_w = grid_cols * tw + (grid_cols + 1) * pad
        sheet_h = header_h + rows * (th + label_h) + (rows + 1) * pad

        sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)
        sheet[:, :] = (19, 14, 11)  # BGR dark slate-navy

        cv2.putText(
            sheet,
            f"FERN STUDIO OPENCV STORYBOARD - {num_frames} FRAMES | {fps}FPS | PURE PYTHON+CV2",
            (pad, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 235, 220),
            2,
            cv2.LINE_AA,
        )

        for i, (fnum, sec, lens, tile) in enumerate(loaded_tiles):
            r = i // grid_cols
            c = i % grid_cols
            x0 = pad + c * (tw + pad)
            y0 = header_h + pad + r * (th + label_h + pad)
            cv2.rectangle(sheet, (x0 - 2, y0 - 2), (x0 + tw + 1, y0 + th + 1), (76, 54, 41), 2)
            sheet[y0 : y0 + th, x0 : x0 + tw] = tile
            label = f"F{fnum:04d} | T:{sec:04.1f}S | {lens:02.0f}MM"
            cv2.putText(
                sheet,
                label,
                (x0 + 6, y0 + th + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 230, 209),
                1,
                cv2.LINE_AA,
            )

        contact_path = os.path.abspath(os.path.join(out_dir, "storyboard_contact_sheet.png"))
        cv2.imwrite(contact_path, sheet)
        total_dt = time.perf_counter() - t_all
        print(f"[FernCV] Saved contact sheet -> {contact_path} (total {total_dt:.2f}s)", flush=True)
        return frame_paths, contact_path

    @classmethod
    def render_animation_mp4(
        cls,
        scene: Scene,
        mats: MaterialLibrary,
        cfg: SceneConfig,
        out_dir: str,
        filename: str = "fern_tarmac_demo.mp4",
    ) -> str:
        os.makedirs(out_dir, exist_ok=True)
        out_mp4 = os.path.abspath(os.path.join(out_dir, filename))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_mp4, fourcc, cfg.fps, (cfg.res_x, cfg.res_y))
        t0 = time.perf_counter()
        for f in range(scene.frame_start, scene.frame_end + 1):
            bgr = SoftwareRenderer.render_frame(scene, mats, cfg, f)
            writer.write(bgr)
            if f % 24 == 0 or f == scene.frame_end:
                print(f"[FernCV] Encoded frame {f}/{scene.frame_end} into {out_mp4}", flush=True)
        writer.release()
        print(f"[FernCV] Animation MP4 exported -> {out_mp4} ({time.perf_counter() - t0:.2f}s)", flush=True)
        return out_mp4


# ==============================================================================
# 11. DEMO SCENES (TARMAC HERO DEMO & CHARACTER SHOWCASE)
# ==============================================================================


def build_fern_tarmac_demo(cfg: SceneConfig) -> Tuple[Scene, MaterialLibrary]:
    """16-second (384 frames @ 24fps) hero-framed tarmac narrative scene."""
    t_build = time.perf_counter()
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = Scene(fps=cfg.fps, frame_start=1, frame_end=cfg.frame_end)
    print(
        f"[FernCV] Engine: PURE PYTHON+NUMPY+OPENCV | quality={cfg.quality} | "
        f"{cfg.res_x}x{cfg.res_y} | {cfg.fps}fps ({cfg.frame_end} frames)",
        flush=True,
    )

    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = scene.get_or_create_collection("01_Environment")
    col_veh = scene.get_or_create_collection("02_Vehicles")
    col_chr = scene.get_or_create_collection("03_Characters")
    col_lit = scene.get_or_create_collection("04_Lighting")
    col_cam = scene.get_or_create_collection("05_Camera")

    # 1. Environment: wet tarmac, taxiway markings, hangar & apron bollards
    EnvironmentBuilder.build_tarmac_apron(mats, scene, col_env)

    # 2. Vehicles: Gulfstream private jet with airstairs & executive luxury sedan
    JetBuilder.build("GulfstreamJet", JetSpec(), mats, scene, col_veh, location=(-1.4, 6.2, 0.0), yaw_deg=-12.0)
    CarBuilder.build("ExecutiveSedan", CarSpec.luxury_sedan(), mats, scene, col_veh, location=(4.2, -1.8, 0.0), yaw_deg=118.0)

    # 3. Characters: Pilot standing by jet airstairs, Executive walking from jet to sedan, Detective waiting by sedan
    pilot = MannequinRig("Pilot", OutfitSpec.pilot_uniform(), mats, scene, col_chr, location=(-3.2, 8.8, 0.0), yaw_deg=165.0)
    pilot.animate_idle(total_frames=cfg.frame_end, phase_offset=0.3, gesture_arm="L", head_turn_deg=14.0)

    exe = MannequinRig("Executive", OutfitSpec.executive_suit(), mats, scene, col_chr, location=(-2.6, 7.4, 0.0), yaw_deg=155.0)
    exe.animate_walk_then_talk(
        start_pos=(-2.6, 7.4, 0.0),
        end_pos=(1.8, 0.8, 0.0),
        walk_frames=(16, 210),
        total_frames=cfg.frame_end,
        talk_yaw_deg=-52.0,
        head_look_yaw_deg=18.0,
        gesture_arm="L",
    )

    det = MannequinRig("Detective", OutfitSpec.detective_trench(), mats, scene, col_chr, location=(2.2, -0.2, 0.0), yaw_deg=-160.0)
    det.animate_idle(total_frames=cfg.frame_end, phase_offset=1.1, gesture_arm="R", head_turn_deg=-12.0)

    # 4. Cinematic Lighting
    LightingStudio.apply_fern_twilight_rig(
        scene,
        col_lit,
        use_volumetrics=cfg.use_volumetrics,
        volumetric_density=cfg.volumetric_density,
    )

    # 5. Camera Spline tracking the tarmac encounter
    waypoints = [
        CameraWaypoint(frame=1,   pos=(-4.8, -5.2, 1.35), target=(-1.5, 3.8, 1.25), lens_mm=42.0, fstop=2.4),
        CameraWaypoint(frame=96,  pos=(-2.2, -5.8, 1.40), target=(-0.2, 2.5, 1.15), lens_mm=45.0, fstop=2.2),
        CameraWaypoint(frame=192, pos=( 0.8, -5.4, 1.48), target=( 1.2, 0.6, 1.10), lens_mm=48.0, fstop=2.0),
        CameraWaypoint(frame=288, pos=( 3.4, -4.6, 1.55), target=( 2.0, 0.3, 1.18), lens_mm=50.0, fstop=2.2),
        CameraWaypoint(frame=384, pos=( 5.2, -7.5, 2.10), target=( 0.5, 2.2, 1.22), lens_mm=32.0, fstop=3.5),
    ]
    CameraRig.build_and_animate(scene, waypoints, col_cam, sample_step=2, use_dof=cfg.use_dof)
    print(f"[FernCV] Scene built in {time.perf_counter() - t_build:.2f}s", flush=True)
    return scene, mats


def build_fern_character_showcase(cfg: SceneConfig, closeup: bool = False) -> Tuple[Scene, MaterialLibrary]:
    """Full-body or portrait lineup of Executive, Detective, and Pilot."""
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = Scene(fps=cfg.fps, frame_start=1, frame_end=24)
    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = scene.get_or_create_collection("01_Environment")
    col_chr = scene.get_or_create_collection("02_Characters")
    col_lit = scene.get_or_create_collection("03_Lighting")
    col_cam = scene.get_or_create_collection("04_Camera")

    bm_floor = PolyBuffer()
    MeshBuilder.add_grid(bm_floor, x_segments=8, y_segments=8, size=40.0)
    MeshBuilder.link_object("ShowcaseFloor", bm_floor, scene, col_env, material=mats.get_wet_tarmac(), smooth=False, recalc_normals=False, is_floor=True)

    c_exe = MannequinRig("Executive", OutfitSpec.executive_suit(), mats, scene, col_chr, location=(-1.25, 0.0, 0.0), yaw_deg=14.0)
    c_det = MannequinRig("Detective", OutfitSpec.detective_trench(), mats, scene, col_chr, location=(0.0, 0.0, 0.0), yaw_deg=-6.0)
    c_plt = MannequinRig("Pilot", OutfitSpec.pilot_uniform(), mats, scene, col_chr, location=(1.25, 0.0, 0.0), yaw_deg=-18.0)

    for rig in (c_exe, c_det, c_plt):
        rig.animate_idle(total_frames=24, step_sample=6)

    LightingStudio.apply_fern_twilight_rig(
        scene,
        col_lit,
        use_volumetrics=False,
        key_energy=220.0,
        fill_energy=60.0,
        rim_energy=280.0,
        sky_energy=160.0,
        practical_lights=False,
    )

    if closeup:
        wps = [
            CameraWaypoint(frame=1,  pos=(0.0, -2.15, 1.62), target=(0.0, 0.0, 1.62), lens_mm=65.0, fstop=2.4),
            CameraWaypoint(frame=24, pos=(0.0, -2.15, 1.62), target=(0.0, 0.0, 1.62), lens_mm=65.0, fstop=2.4),
        ]
    else:
        wps = [
            CameraWaypoint(frame=1,  pos=(0.0, -4.35, 1.15), target=(0.0, 0.0, 0.98), lens_mm=36.0, fstop=3.2),
            CameraWaypoint(frame=24, pos=(0.0, -4.35, 1.15), target=(0.0, 0.0, 0.98), lens_mm=36.0, fstop=3.2),
        ]
    CameraRig.build_and_animate(scene, wps, col_cam, sample_step=6, use_dof=cfg.use_dof)
    return scene, mats


# ==============================================================================
# 12. NEW ASSET CATALOG SHOWCASE & COURTYARD DOCUMENTARY DEMO
# ==============================================================================


def build_fern_asset_catalog(cfg: SceneConfig, category: str = "furniture") -> Tuple[Scene, MaterialLibrary]:
    """
    Studio catalog showcase for inspecting all newly added library assets:
      - category="furniture": Conference table, cafe table, briefing desk, executive chair,
                              cafe chair, park bench, laptop, desk lamp, dossiers, potted fern
      - category="vehicles":  Black SUV, Police Cruiser, Sports Coupe, Surveillance Van
      - category="nature":    Deciduous Oak, Evergreen Pine, Courtyard Cypress, Coastal Palm,
                              Garden Bushes, Manicured Hedge, Ground Fern, Cumulus Clouds & StreetLamp
    """
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = Scene(fps=cfg.fps, frame_start=1, frame_end=24)
    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = scene.get_or_create_collection("01_Environment")
    col_ast = scene.get_or_create_collection("02_Assets")
    col_lit = scene.get_or_create_collection("03_Lighting")
    col_cam = scene.get_or_create_collection("04_Camera")

    bm_floor = PolyBuffer()
    MeshBuilder.add_grid(bm_floor, x_segments=12, y_segments=12, size=80.0)
    MeshBuilder.link_object("CatalogFloor", bm_floor, scene, col_env, material=mats.get_wet_tarmac(), smooth=False, recalc_normals=False, is_floor=True)

    if category == "furniture":
        TableBuilder.build("Cat_ConfTable", TableSpec.conference_table(), mats, scene, col_ast, location=(-2.4, 0.3, 0.0), yaw_deg=14.0)
        ChairBuilder.build("Cat_ExecChair1", ChairSpec.executive_swivel(), mats, scene, col_ast, location=(-2.9, -0.55, 0.0), yaw_deg=20.0)
        ChairBuilder.build("Cat_ExecChair2", ChairSpec.executive_swivel(), mats, scene, col_ast, location=(-1.8, 1.10, 0.0), yaw_deg=175.0)
        InteriorPropBuilder.build_laptop("Cat_Laptop", mats, scene, col_ast, location=(-2.65, 0.20, 0.75), yaw_deg=18.0)
        InteriorPropBuilder.build_dossier_set("Cat_Dossier", mats, scene, col_ast, location=(-2.05, 0.35, 0.75), yaw_deg=-10.0)
        InteriorPropBuilder.build_desk_lamp("Cat_Lamp", mats, scene, col_ast, location=(-3.25, 0.55, 0.75), yaw_deg=140.0)

        TableBuilder.build("Cat_CafeTable", TableSpec.cafe_bistro(), mats, scene, col_ast, location=(0.6, 0.0, 0.0))
        ChairBuilder.build("Cat_CafeChair1", ChairSpec.cafe_chair(), mats, scene, col_ast, location=(-0.15, -0.35, 0.0), yaw_deg=55.0)
        ChairBuilder.build("Cat_CafeChair2", ChairSpec.cafe_chair(), mats, scene, col_ast, location=(1.35, -0.25, 0.0), yaw_deg=-55.0)
        InteriorPropBuilder.build_potted_fern("Cat_PottedFern", mats, scene, col_ast, location=(1.65, 0.75, 0.0), scale=1.15)

        ChairBuilder.build("Cat_ParkBench", ChairSpec.park_bench(), mats, scene, col_ast, location=(3.2, 0.45, 0.0), yaw_deg=-22.0)
        TableBuilder.build("Cat_BriefDesk", TableSpec.briefing_desk(), mats, scene, col_ast, location=(0.55, 2.2, 0.0), yaw_deg=-8.0)
        InteriorPropBuilder.build_laptop("Cat_Laptop2", mats, scene, col_ast, location=(0.55, 2.15, 0.75), yaw_deg=172.0)

        LightingStudio.apply_fern_twilight_rig(scene, col_lit, key_energy=220.0, fill_energy=65.0, rim_energy=280.0, sky_energy=150.0, practical_lights=False)
        wps = [
            CameraWaypoint(frame=1,  pos=(0.1, -7.8, 2.25), target=(0.1, 0.5, 0.65), lens_mm=30.0, fstop=4.5),
            CameraWaypoint(frame=24, pos=(0.1, -7.8, 2.25), target=(0.1, 0.5, 0.65), lens_mm=30.0, fstop=4.5),
        ]
    elif category == "vehicles":
        CarBuilder.build("Cat_BlackSUV", CarSpec.black_suv(), mats, scene, col_ast, location=(-5.6, 0.8, 0.0), yaw_deg=-138.0)
        CarBuilder.build("Cat_PoliceCruiser", CarSpec.police_cruiser(), mats, scene, col_ast, location=(-1.8, 0.2, 0.0), yaw_deg=-148.0)
        CarBuilder.build("Cat_SportsCoupe", CarSpec.sports_coupe(), mats, scene, col_ast, location=(2.1, 0.3, 0.0), yaw_deg=-155.0)
        CarBuilder.build("Cat_SurveillanceVan", CarSpec.surveillance_van(), mats, scene, col_ast, location=(6.2, 1.2, 0.0), yaw_deg=142.0)

        LightingStudio.apply_fern_twilight_rig(scene, col_lit, key_energy=250.0, fill_energy=75.0, rim_energy=320.0, sky_energy=180.0, practical_lights=False)
        wps = [
            CameraWaypoint(frame=1,  pos=(0.2, -10.8, 2.45), target=(0.2, 0.6, 0.85), lens_mm=28.0, fstop=4.5),
            CameraWaypoint(frame=24, pos=(0.2, -10.8, 2.45), target=(0.2, 0.6, 0.85), lens_mm=28.0, fstop=4.5),
        ]
    else:  # "nature"
        TreeBuilder.build("Cat_Oak", TreeSpec.deciduous_oak(height=4.8, seed=1.2), mats, scene, col_ast, location=(-5.8, 1.5, 0.0))
        TreeBuilder.build("Cat_Pine", TreeSpec.evergreen_pine(height=5.4, seed=2.4), mats, scene, col_ast, location=(-2.0, 2.2, 0.0))
        TreeBuilder.build("Cat_Cypress", TreeSpec.courtyard_cypress(height=4.8, seed=3.1), mats, scene, col_ast, location=(1.4, 2.0, 0.0))
        TreeBuilder.build("Cat_Palm", TreeSpec.coastal_palm(height=5.2, seed=4.5), mats, scene, col_ast, location=(4.8, 1.6, 0.0))

        ShrubBuilder.build("Cat_Bush1", ShrubSpec.garden_bush(radius=0.68, blossom=True, seed=1.1), mats, scene, col_ast, location=(-4.2, -1.2, 0.0))
        ShrubBuilder.build("Cat_Hedge", ShrubSpec.manicured_hedge(length=2.8, width=0.72, height=0.90, seed=2.2), mats, scene, col_ast, location=(-0.5, -1.4, 0.0))
        ShrubBuilder.build("Cat_FernClump", ShrubSpec.ground_fern(scale=1.1, seed=3.3), mats, scene, col_ast, location=(2.6, -1.3, 0.0))
        StreetLampBuilder.build("Cat_Lamp", mats, scene, col_ast, location=(7.2, 0.5, 0.0), yaw_deg=-90.0)
        ShippingContainerBuilder.build("Cat_Container", mats, scene, col_ast, location=(-10.2, 4.5, 0.0), yaw_deg=18.0)

        CloudBuilder.build("Cat_Cloud1", CloudSpec.cumulus(width=11.0, height=3.2, seed=1.5), mats, scene, col_ast, location=(-5.5, 22.0, 7.6))
        CloudBuilder.build("Cat_Cloud2", CloudSpec.cumulus(width=13.0, height=3.5, seed=2.8), mats, scene, col_ast, location=( 6.5, 24.0, 8.0))

        LightingStudio.apply_fern_twilight_rig(scene, col_lit, key_energy=260.0, fill_energy=80.0, rim_energy=320.0, sky_energy=210.0, practical_lights=False)
        wps = [
            CameraWaypoint(frame=1,  pos=(0.2, -12.8, 2.40), target=(0.2, 2.2, 2.20), lens_mm=26.0, fstop=5.6),
            CameraWaypoint(frame=24, pos=(0.2, -12.8, 2.40), target=(0.2, 2.2, 2.20), lens_mm=26.0, fstop=5.6),
        ]

    CameraRig.build_and_animate(scene, wps, col_cam, sample_step=12, use_dof=cfg.use_dof)
    return scene, mats


def build_fern_courtyard_demo(cfg: SceneConfig) -> Tuple[Scene, MaterialLibrary]:
    """
    16-second Fern Documentary Courtyard & Street Narrative Scene:
      - Outdoor slate courtyard plaza & wet asphalt avenue with city skyline & drifting clouds
      - Executive & Detective seated across a briefing desk with glowing laptop, warm desk lamp,
        case-file dossiers & potted fern
      - Field Agent walking along the plaza past park bench, oak & cypress trees, hedges & streetlamps
      - Black SUV & Police Cruiser parked along the wet street curb
    """
    t_build = time.perf_counter()
    MeshBuilder.SUBSURF_RENDER_BOOST = cfg.subsurf_render_boost
    scene = Scene(fps=cfg.fps, frame_start=1, frame_end=cfg.frame_end)
    print(
        f"[FernCV] Courtyard Demo | quality={cfg.quality} | {cfg.res_x}x{cfg.res_y} | "
        f"{cfg.fps}fps ({cfg.frame_end} frames)",
        flush=True,
    )

    mats = MaterialLibrary(enable_micro_bump=cfg.enable_micro_bump, skin_subsurface=cfg.skin_subsurface)
    col_env = scene.get_or_create_collection("01_Environment")
    col_veh = scene.get_or_create_collection("02_Vehicles")
    col_prp = scene.get_or_create_collection("03_FurnitureProps")
    col_chr = scene.get_or_create_collection("04_Characters")
    col_lit = scene.get_or_create_collection("05_Lighting")
    col_cam = scene.get_or_create_collection("06_Camera")

    EnvironmentBuilder.build_courtyard_plaza(mats, scene, col_env, total_frames=cfg.frame_end)

    # Vehicles on wet street
    CarBuilder.build("BlackSUV", CarSpec.black_suv(), mats, scene, col_veh, location=(-3.4, 3.8, 0.0), yaw_deg=-108.0)
    CarBuilder.build("PoliceInterceptor", CarSpec.police_cruiser(), mats, scene, col_veh, location=(5.4, 5.4, 0.0), yaw_deg=118.0)

    # Briefing desk + chairs + props on slate plaza (z = 0.06)
    pz = 0.06
    TableBuilder.build("BriefingTable", TableSpec.briefing_desk(), mats, scene, col_prp, location=(-0.4, -1.6, pz), yaw_deg=0.0)
    ChairBuilder.build("ExecChair", ChairSpec.executive_swivel(), mats, scene, col_prp, location=(-0.75, -2.32, pz), yaw_deg=-8.0)
    ChairBuilder.build("DetChair", ChairSpec.executive_swivel(), mats, scene, col_prp, location=(0.15, -0.82, pz), yaw_deg=172.0)
    InteriorPropBuilder.build_laptop("BriefingLaptop", mats, scene, col_prp, location=(-0.70, -1.78, pz + 0.75), yaw_deg=175.0)
    InteriorPropBuilder.build_dossier_set("BriefingDossiers", mats, scene, col_prp, location=(0.02, -1.45, pz + 0.75), yaw_deg=-12.0)
    InteriorPropBuilder.build_desk_lamp("BriefingLamp", mats, scene, col_prp, location=(-1.02, -1.35, pz + 0.75), yaw_deg=-145.0)
    InteriorPropBuilder.build_potted_fern("CourtyardFern", mats, scene, col_prp, location=(-1.55, -1.55, pz), scale=1.10)
    ChairBuilder.build("PlazaBench", ChairSpec.park_bench(), mats, scene, col_prp, location=(3.4, -0.2, pz), yaw_deg=155.0)

    # Seated characters at table (no briefcase held under desk while typing)
    exe_spec = OutfitSpec.executive_suit()
    exe_spec.briefcase = False
    exe = MannequinRig("Executive", exe_spec, mats, scene, col_chr, location=(-0.75, -2.32, pz), yaw_deg=-8.0)
    exe.animate_seated_at_table(total_frames=cfg.frame_end, seat_height=0.45, phase_offset=0.2, activity="type", head_turn_deg=10.0)

    det = MannequinRig("Detective", OutfitSpec.detective_trench(), mats, scene, col_chr, location=(0.15, -0.82, pz), yaw_deg=172.0)
    det.animate_seated_at_table(total_frames=cfg.frame_end, seat_height=0.45, phase_offset=1.4, activity="converse", head_turn_deg=-14.0)

    # Walking Field Agent along the plaza sidewalk
    agent = MannequinRig("FieldAgent", OutfitSpec.field_agent(), mats, scene, col_chr, location=(5.2, -2.0, pz), yaw_deg=82.0)
    agent.animate_walk_then_talk(
        start_pos=(5.2, -2.0, pz),
        end_pos=(1.6, -1.3, pz),
        walk_frames=(18, 220),
        total_frames=cfg.frame_end,
        talk_yaw_deg=108.0,
        head_look_yaw_deg=-12.0,
    )

    LightingStudio.apply_fern_twilight_rig(
        scene,
        col_lit,
        use_volumetrics=cfg.use_volumetrics,
        volumetric_density=cfg.volumetric_density,
        key_energy=210.0,
        fill_energy=55.0,
        rim_energy=290.0,
        amber_energy=65.0,
        sky_energy=165.0,
        practical_lights=False,
    )

    waypoints = [
        CameraWaypoint(frame=1,   pos=(-2.8, -5.8, 1.45), target=(-0.2, -1.2, 0.95), lens_mm=34.0, fstop=2.8),
        CameraWaypoint(frame=96,  pos=(-1.2, -6.2, 1.55), target=( 0.1, -1.0, 0.96), lens_mm=36.0, fstop=2.4),
        CameraWaypoint(frame=192, pos=( 1.6, -6.4, 1.62), target=( 0.3, -0.8, 0.98), lens_mm=34.0, fstop=2.6),
        CameraWaypoint(frame=288, pos=( 3.2, -7.2, 2.05), target=( 0.4,  0.4, 1.05), lens_mm=30.0, fstop=3.2),
        CameraWaypoint(frame=384, pos=( 1.8, -12.6, 4.10), target=( 0.4, 2.5, 1.35), lens_mm=24.0, fstop=4.0),
    ]
    CameraRig.build_and_animate(scene, waypoints, col_cam, sample_step=2, use_dof=cfg.use_dof)
    print(f"[FernCV] Courtyard scene built in {time.perf_counter() - t_build:.2f}s", flush=True)
    return scene, mats


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure Python + OpenCV Fern-Style 3D Documentary Rendering Engine")
    parser.add_argument("--mode", choices=("storyboard", "showcase", "catalog", "courtyard", "animation"), default="storyboard")
    parser.add_argument("--quality", choices=("fast", "balanced", "high"), default="balanced")
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames", type=int, default=9, help="Number of frames for storyboard contact sheet")
    parser.add_argument("--out", type=str, default="./fern_cv_out", help="Output directory")
    parser.add_argument("--no-dof", action="store_true", help="Disable depth-of-field blur")
    parser.add_argument("--no-glow", action="store_true", help="Disable compositor bloom glow")
    parser.add_argument("--exposure", type=float, default=0.0, help="Camera EV exposure offset")
    return parser.parse_args()


def _build_config_from_args(args: argparse.Namespace) -> SceneConfig:
    return SceneConfig(
        res_x=args.res_x,
        res_y=args.res_y,
        fps=args.fps,
        quality=args.quality,
        use_dof=not args.no_dof,
        use_compositor_glow=not args.no_glow,
        exposure=args.exposure,
    )


def main() -> None:
    args = _parse_args()
    cfg = _build_config_from_args(args)
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "showcase":
        for closeup, fname in ((False, "character_showcase_fullbody.png"), (True, "character_showcase_portraits.png")):
            scene, mats = build_fern_character_showcase(cfg, closeup=closeup)
            out_path = os.path.abspath(os.path.join(args.out, fname))
            t0 = time.perf_counter()
            bgr = SoftwareRenderer.render_frame(scene, mats, cfg, 12)
            cv2.imwrite(out_path, bgr)
            print(f"[FernCV] Rendered character showcase -> {out_path} ({time.perf_counter() - t0:.2f}s)", flush=True)
        return

    if args.mode == "catalog":
        for cat in ("furniture", "vehicles", "nature"):
            scene, mats = build_fern_asset_catalog(cfg, category=cat)
            out_path = os.path.abspath(os.path.join(args.out, f"catalog_{cat}.png"))
            t0 = time.perf_counter()
            bgr = SoftwareRenderer.render_frame(scene, mats, cfg, 12)
            cv2.imwrite(out_path, bgr)
            print(f"[FernCV] Rendered asset catalog ({cat}) -> {out_path} ({time.perf_counter() - t0:.2f}s)", flush=True)
        return

    if args.mode == "courtyard":
        scene, mats = build_fern_courtyard_demo(cfg)
        StoryboardRenderer.render_storyboard(scene, mats, cfg, args.out, num_frames=args.frames, grid_cols=3)
        return

    scene, mats = build_fern_tarmac_demo(cfg)
    if args.mode == "storyboard":
        StoryboardRenderer.render_storyboard(scene, mats, cfg, args.out, num_frames=args.frames, grid_cols=3)
    elif args.mode == "animation":
        StoryboardRenderer.render_animation_mp4(scene, mats, cfg, args.out)


if __name__ == "__main__":
    main()

