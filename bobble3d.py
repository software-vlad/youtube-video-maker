"""
bobble3d.py — Compact, Textured & Shadowed Python + OpenCV 3D Animation Library
================================================================================
Pure Python + NumPy + OpenCV stylized 3D engine:
- Procedural textures (wood, grass, rug, brick, shingles, asphalt, siding, wallpaper, stone)
- Analytical perspective TexQuad warping + near-plane clipping + per-tile horizon fog
- Single-pass soft directional cast shadows + point lights + rim/wrap shading + corner AO
- Better shapes: beveled boxes, lathe (vases/pots/lamps), torus, pill, cap_dome, gable_roof
- Expressive Big-Head cartoon rig: 3D perspective iris/eyelids/mouth/ears/blush/freckles/VFX
- Async parallel rendering (asyncio + spawn ProcessPool) + automatic storyboard contact sheet
"""

from __future__ import annotations
import asyncio, concurrent.futures, functools, importlib, math, multiprocessing, os, pickle, sys, time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2, numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
RGB = Tuple[int, int, int]

# =============================================================================
# 1. MATH & EASING
# =============================================================================

def clamp(v: float, lo: float, hi: float) -> float: return lo if v < lo else (hi if v > hi else v)
def lerp(a: float, b: float, t: float) -> float: return a + (b - a) * t
def vec3(x: float, y: float, z: float) -> np.ndarray: return np.array([x, y, z], dtype=np.float32)
def to_bgr(c: Sequence[float]) -> Tuple[int, int, int]:
    return (int(clamp(c[2], 0, 255)), int(clamp(c[1], 0, 255)), int(clamp(c[0], 0, 255)))
def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v)); return v / n if n > 1e-8 else v.copy()
def rot_x(r: float) -> np.ndarray:
    c, s = math.cos(r), math.sin(r); return np.array([[1,0,0],[0,c,-s],[0,s,c]], np.float32)
def rot_y(r: float) -> np.ndarray:
    c, s = math.cos(r), math.sin(r); return np.array([[c,0,s],[0,1,0],[-s,0,c]], np.float32)
def rot_z(r: float) -> np.ndarray:
    c, s = math.cos(r), math.sin(r); return np.array([[c,-s,0],[s,c,0],[0,0,1]], np.float32)
def euler_yxz(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    return rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)

class Ease:
    linear = staticmethod(lambda t: clamp(t, 0.0, 1.0))
    smooth = staticmethod(lambda t: (u := clamp(t, 0, 1)) * u * (3 - 2 * u))
    @staticmethod
    def cubic(t: float) -> float:
        u = clamp(t, 0.0, 1.0); return 4*u**3 if u < 0.5 else 1 - (-2*u + 2)**3 / 2
    @staticmethod
    def back(t: float) -> float:
        u = clamp(t, 0.0, 1.0); return 1 + 2.70158*(u - 1)**3 + 1.70158*(u - 1)**2
    stepped = staticmethod(lambda steps=12: (lambda t: math.floor(clamp(t, 0, 1) * steps) / steps))
    @staticmethod
    def bounce(t: float) -> float:
        t = clamp(t, 0, 1)
        for thr, off, add in ((1/2.75, 0, 0), (2/2.75, 1.5/2.75, 0.75), (2.5/2.75, 2.25/2.75, 0.9375)):
            if t < thr: return 7.5625 * (t - off)**2 + add
        return 7.5625 * (t - 2.625/2.75)**2 + 0.984375

# =============================================================================
# 2. PROCEDURAL TEXTURE STUDIO (ZERO EXTERNAL ASSETS!)
# =============================================================================

class Tex:
    """Fast LRU-cached 128x128 procedural texture generator, tiling & poster builder."""

    @staticmethod
    @functools.lru_cache(maxsize=64)
    def get(kind: str, tint: Optional[RGB] = None, seed: int = 7) -> np.ndarray:
        rng, S = np.random.default_rng(seed), 128
        img = np.zeros((S, S, 3), np.float32)
        xs, ys = np.linspace(0, 1, S)[None, :], np.linspace(0, 1, S)[:, None]

        if kind == "wood":
            g = np.sin(xs * 26 + np.sin(ys * 22) * 1.4) * 9 + rng.normal(0, 3.2, (S, S))
            pl = ((np.arange(S) // 32)[:, None] * 37 % 19 - 9) * 1.3
            img[:,:,0], img[:,:,1], img[:,:,2] = 72 + g*0.6 + pl, 118 + g*0.8 + pl, 168 + g + pl
            img[::32, :] *= 0.58
            for r in range(4): sx = (r*47 + 20) % S; img[r*32:(r+1)*32, sx:sx+2] *= 0.58
        elif kind == "grass":
            n = rng.normal(0, 8, (S, S))
            img[:,:,0], img[:,:,1], img[:,:,2] = 62 + n*0.6, 168 + n, 88 + n*0.7
            for _ in range(190):
                px, py = int(rng.integers(2, S-3)), int(rng.integers(7, S-2))
                cv2.line(img, (px, py), (px + int(rng.integers(-2, 3)), py - int(rng.integers(3, 7))), (48, 138, 68), 1)
            for _ in range(16):
                cv2.circle(img, (int(rng.integers(4, S-4)), int(rng.integers(4, S-4))), 2, (95,232,250) if rng.random()>0.4 else (245,245,255), -1)
        elif kind == "rug":
            img[:] = (66, 68, 186)
            cv2.rectangle(img, (7,7), (120,120), (80,178,232), 6); cv2.rectangle(img, (17,17), (110,110), (225,218,200), 3)
            for cy in range(32, 100, 22):
                for cx in range(32, 100, 22):
                    cv2.fillConvexPoly(img, np.array([[cx,cy-7],[cx+7,cy],[cx,cy+7],[cx-7,cy]], np.int32), (82,182,236))
            img += rng.normal(0, 5.5, (S, S, 1))
        elif kind == "brick":
            img[:] = (186, 192, 200)
            for r in range(8):
                y0, y1, off = r*16+2, (r+1)*16-1, (16 if r%2 else 0)
                for c in range(-1, 5):
                    x0, x1 = max(0, c*32+off+2), min(S, (c+1)*32+off-1)
                    if x1 > x0: img[y0:y1, x0:x1] = np.array([56, 74, 176]) * rng.uniform(0.84, 1.14)
            img += rng.normal(0, 4, (S, S, 1))
        elif kind == "shingles":
            img[:] = (50, 56, 155)
            for r in range(8):
                y0, y1, off = r*16, (r+1)*16, (10 if r%2 else 0)
                for c in range(-1, 7):
                    x0, x1 = max(0, c*20+off), min(S, (c+1)*20+off-1)
                    if x1 > x0: img[y0:y1-1, x0:x1] = np.array([56, 66, 182]) * rng.uniform(0.85, 1.12)
                img[y1-2:y1, :] *= 0.62
        elif kind == "asphalt":
            img[:] = (74, 70, 68) + rng.normal(0, 7, (S, S, 1))
            img[:6, :] = (178, 180, 184); img[-6:, :] = (178, 180, 184)  # continuous sidewalk curbs along road!
        elif kind == "siding":
            img[:] = (205, 232, 244)
            for r in range(8):
                y0, y1 = r*16, (r+1)*16
                img[y0:y1] *= np.linspace(0.90, 1.04, 16)[:, None, None]; img[y1-1:y1] *= 0.68
            img += rng.normal(0, 2.5, (S, S, 1))
        elif kind == "wallpaper":
            img[:] = (202, 224, 236)
            for x in range(8, S, 24): img[:, x:x+8] *= 0.94
            img[110:113, :] = (165, 172, 180); img[113:, :] = (238, 242, 246)
        elif kind == "fabric":
            img[:] = (158, 112, 66); img[::4, :] *= 0.92; img[:, ::4] *= 0.92; img += rng.normal(0, 4, (S, S, 1))
        elif kind == "window":
            img[:] = (250, 215, 130); cv2.rectangle(img, (0,0), (S-1,S-1), (235,240,245), 10)
            cv2.line(img, (S//2,0), (S//2,S), (235,240,245), 7); cv2.line(img, (0,S//2), (S,S//2), (235,240,245), 7)
            cv2.line(img, (18,42), (48,14), (255,250,225), 5)
        elif kind == "door":
            img[:] = (45, 72, 124) + rng.normal(0, 3, (S, S, 1))
            cv2.rectangle(img, (18,14), (110,56), (34,54,96), 4); cv2.rectangle(img, (18,68), (110,114), (34,54,96), 4)
            cv2.circle(img, (104,66), 6, (80,205,245), -1)
        elif kind == "stone":
            img[:] = (155, 152, 148) + rng.normal(0, 6, (S, S, 1))
            for r in range(4):
                for c in range(4): cv2.rectangle(img, (c*32+2,r*32+2), (c*32+29,r*32+29), (170,168,162), 1)
        elif kind == "crate":
            img[:] = (68, 118, 172) + rng.normal(0, 4, (S, S, 1))
            cv2.rectangle(img, (6,6), (121,121), (48, 86, 132), 12)
            cv2.line(img, (10,10), (117,117), (52, 92, 140), 10)
        else:
            img[:] = (225, 225, 232)
            for r in range(4):
                for c in range(4):
                    if (r + c) % 2: img[r*32:(r+1)*32, c*32:(c+1)*32] = (185, 190, 205)

        if tint is not None: img *= np.array([tint[2], tint[1], tint[0]], np.float32) / 255.0
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    @functools.lru_cache(maxsize=64)
    def tiled(kind: str, tx: int = 1, ty: int = 1, tint: Optional[RGB] = None, lightmap: str = "") -> np.ndarray:
        out = np.tile(Tex.get(kind, tint), (max(1, ty), max(1, tx), 1)).astype(np.float32)
        h, w = out.shape[:2]
        if "ao_edges" in lightmap:
            xs, ys = np.linspace(-1, 1, w)[None, :], np.linspace(-1, 1, h)[:, None]
            out *= np.clip(1.0 - 0.24 * np.maximum(np.abs(xs)**5, np.abs(ys)**5), 0.72, 1.0)[:, :, None]
        if "wall_ao" in lightmap:
            ys = np.linspace(0, 1, h)[:, None]
            out *= np.clip(1.0 - 0.26 * np.exp(-((1.0 - ys) * 8.0)) - 0.14 * np.exp(-(ys * 9.0)), 0.65, 1.0)[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def poster(title: str, sub: str = "", bg: RGB = (195, 70, 45), accent: RGB = (255, 220, 90)) -> np.ndarray:
        im = np.full((140, 110, 3), to_bgr(bg), np.uint8)
        cv2.circle(im, (55, 55), 26, to_bgr(accent), -1, cv2.LINE_AA)
        cv2.putText(im, title, (14, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255,255,255), 2, cv2.LINE_AA)
        if sub: cv2.putText(im, sub, (14, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235,240,255), 1, cv2.LINE_AA)
        return im

# =============================================================================
# 3. 3D GEOMETRY PRIMITIVES (BEVEL, LATHE, TORUS, PILL, CAP DOME)
# =============================================================================

@functools.lru_cache(maxsize=128)
def _cached_ico(r: float, subdiv: int) -> Tuple[np.ndarray, np.ndarray]:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [normalize(np.array(v, np.float32)) for v in (
        [-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1])]
    faces = [(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
             (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    for _ in range(subdiv):
        cache: Dict[Tuple[int, int], int] = {}; nf = []
        def mid(a: int, b: int) -> int:
            k = (min(a, b), max(a, b))
            if k not in cache: cache[k] = len(verts); verts.append(normalize((verts[a] + verts[b]) * 0.5))
            return cache[k]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf.extend([(a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)])
        faces = nf
    v = np.array(verts, np.float32) * r
    return v, Mesh._outward(v, np.array(faces, np.int32), np.zeros(3, np.float32))

@functools.lru_cache(maxsize=256)
def _cached_box(sx: float, sy: float, sz: float, subdiv: int, cy: float, bevel: float) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz, n = sx*0.5, sy*0.5, sz*0.5, max(1, subdiv)
    va, ta = [], []
    def face(o, u, v):
        b = len(va)
        for j in range(n + 1):
            for i in range(n + 1): va.append((o + (i/n)*u + (j/n)*v).tolist())
        for j in range(n):
            for i in range(n): a = b + j*(n+1) + i; ta.extend([[a, a+1, a+n+2], [a, a+n+2, a+n+1]])
    for o, u, v in ((vec3(-hx,-hy,+hz),vec3(sx,0,0),vec3(0,sy,0)), (vec3(+hx,-hy,-hz),vec3(-sx,0,0),vec3(0,sy,0)),
                    (vec3(+hx,-hy,+hz),vec3(0,0,-sz),vec3(0,sy,0)), (vec3(-hx,-hy,-hz),vec3(0,0,sz),vec3(0,sy,0)),
                    (vec3(-hx,+hy,+hz),vec3(sx,0,0),vec3(0,0,-sz)), (vec3(-hx,-hy,-hz),vec3(sx,0,0),vec3(0,0,sz))):
        face(o, u, v)
    v = np.array(va, np.float32)
    if bevel > 0 and n >= 2:
        rel = v / np.maximum(np.array([hx, hy, hz], np.float32), 1e-5)
        r_len = np.linalg.norm(rel, axis=1, keepdims=True)
        v = v * (1.0 - bevel * np.clip((r_len - 1.0) / 0.732, 0.0, 1.0) * 0.22)
    v[:, 1] += cy
    return v, Mesh._outward(v, np.array(ta, np.int32))

@dataclass
class Mesh:
    verts: np.ndarray; tris: np.ndarray; colors: np.ndarray
    toon: bool = True; unlit: bool = False; outline: bool = False; outline_px: float = 0.017
    shininess: float = 0.0; cast_shadow: bool = True; double_sided: bool = False; ao_bottom: float = 0.0

    def copy(self) -> "Mesh":
        return Mesh(self.verts.copy(), self.tris.copy(), self.colors.copy(), self.toon, self.unlit,
                    self.outline, self.outline_px, self.shininess, self.cast_shadow, self.double_sided, self.ao_bottom)

    def transformed(self, pos: Sequence[float] = (0,0,0), rot: Optional[np.ndarray] = None, scale: Any = 1.0) -> "Mesh":
        m = self.copy()
        m.verts *= float(scale) if isinstance(scale, (int, float)) else np.asarray(scale, np.float32)
        if rot is not None: m.verts = m.verts @ rot.T
        m.verts += np.asarray(pos, np.float32)
        return m

    def textured(self, tex_kind: str, scale: float = 1.0, axis: str = "xz") -> "Mesh":
        tex = Tex.get(tex_kind); th, tw = tex.shape[:2]; c = self.verts[self.tris].mean(axis=1)
        u, v = (c[:,0], c[:,2]) if axis=="xz" else ((c[:,0], c[:,1]) if axis=="xy" else (c[:,0]+c[:,2], c[:,1]))
        bgr = tex[(np.floor(v*scale*th).astype(np.int32))%th, (np.floor(u*scale*tw).astype(np.int32))%tw].astype(np.float32)
        self.colors = np.stack([bgr[:,2], bgr[:,1], bgr[:,0]], axis=1); return self

    def noise_tint(self, amp: float = 14.0, seed: int = 3) -> "Mesh":
        self.colors = np.clip(self.colors + np.random.default_rng(seed).uniform(-amp, amp, (len(self.tris), 1)), 0, 255)
        return self

    @staticmethod
    def _outward(v: np.ndarray, t: np.ndarray, center: Optional[np.ndarray] = None) -> np.ndarray:
        if len(t) == 0: return t
        c = v.mean(axis=0) if center is None else center
        v0, v1, v2 = v[t[:,0]], v[t[:,1]], v[t[:,2]]
        flip = np.sum(np.cross(v1 - v0, v2 - v0) * ((v0 + v1 + v2) / 3.0 - c), axis=1) < 0
        out = t.copy(); out[flip, 1], out[flip, 2] = out[flip, 2], out[flip, 1]; return out

    @staticmethod
    def merge(meshes: List["Mesh"], **kw) -> "Mesh":
        ms = [m for m in meshes if len(m.tris)]
        if not ms: return Mesh(np.zeros((0,3),np.float32), np.zeros((0,3),np.int32), np.zeros((0,3),np.float32))
        vs, ts, cs, off = [], [], [], 0
        for m in ms: vs.append(m.verts); ts.append(m.tris + off); cs.append(m.colors); off += len(m.verts)
        b = ms[0]
        res = Mesh(np.vstack(vs), np.vstack(ts), np.vstack(cs), b.toon, b.unlit, b.outline, b.outline_px, b.shininess, b.cast_shadow, b.double_sided, b.ao_bottom)
        for k, val in kw.items(): setattr(res, k, val)
        return res

    @staticmethod
    def box(sx=1.0, sy=1.0, sz=1.0, color: RGB=(200,200,200), subdiv=1, center_y=0.0, bevel=0.0, **kw) -> "Mesh":
        v, t = _cached_box(float(sx), float(sy), float(sz), int(subdiv), float(center_y), float(bevel))
        return Mesh(v.copy(), t.copy(), np.tile(np.array(color, np.float32), (len(t), 1)), **kw)

    @staticmethod
    def icosphere(radius=0.5, subdiv=2, color: RGB=(255,220,190), **kw) -> "Mesh":
        v, t = _cached_ico(float(radius), int(subdiv))
        return Mesh(v.copy(), t.copy(), np.tile(np.array(color, np.float32), (len(t), 1)), **kw)

    @staticmethod
    def lathe(profile: Sequence[Tuple[float, float]], segments: int = 12, color: RGB = (180,120,80), **kw) -> "Mesh":
        pts, verts, tris = list(profile), [], []
        for r, y in pts:
            for s in range(segments): a = 2*math.pi*s/segments; verts.append([r*math.cos(a), y, r*math.sin(a)])
        for ri in range(len(pts)-1):
            for s in range(segments):
                ns = (s+1)%segments; a, b, c, d = ri*segments+s, ri*segments+ns, (ri+1)*segments+ns, (ri+1)*segments+s
                tris.extend([[a, c, b], [a, d, c]])
        if pts[0][0] > 1e-4:
            bc = len(verts); verts.append([0.0, pts[0][1], 0.0])
            for s in range(segments): tris.append([bc, (s+1)%segments, s])
        if pts[-1][0] > 1e-4:
            tc = len(verts); verts.append([0.0, pts[-1][1], 0.0]); base = (len(pts)-1)*segments
            for s in range(segments): tris.append([tc, base+s, base+(s+1)%segments])
        v = np.array(verts, np.float32); t = Mesh._outward(v, np.array(tris, np.int32))
        return Mesh(v, t, np.tile(np.array(color, np.float32), (len(t), 1)), **kw)

    @staticmethod
    def cylinder(rb=0.25, rt=0.25, h=1.0, segments=10, color: RGB=(160,110,70), center_y=0.0, **kw) -> "Mesh":
        return Mesh.lathe([(rb, center_y - h*0.5), (rt, center_y + h*0.5)], segments, color, **kw)

    @staticmethod
    def cone(radius=0.6, height=1.2, segments=8, color: RGB=(48,130,64), center_y=0.0, **kw) -> "Mesh":
        return Mesh.lathe([(radius, center_y - height*0.5), (0.002, center_y + height*0.5)], segments, color, **kw)

    @staticmethod
    def pill(radius=0.25, height=0.8, segments=12, color: RGB=(220,110,90), center_y=0.0, **kw) -> "Mesh":
        """Smooth hemispherical-capped capsule/pill mesh."""
        half = max(0.02, height*0.5 - radius)
        prof = [(max(0.01, radius*math.cos(a)), center_y - half + radius*math.sin(a)) for a in np.linspace(-math.pi*0.48, 0, 4)]
        prof += [(max(0.01, radius*math.cos(a)), center_y + half + radius*math.sin(a)) for a in np.linspace(0, math.pi*0.48, 4)]
        return Mesh.lathe(prof, segments, color, **kw)

    @staticmethod
    def torus(r_major=0.4, r_minor=0.12, seg_u=16, seg_v=8, color: RGB=(235,140,80), **kw) -> "Mesh":
        verts, tris = [], []
        for i in range(seg_u):
            u = 2*math.pi*i/seg_u; cu, su = math.cos(u), math.sin(u)
            for j in range(seg_v):
                v = 2*math.pi*j/seg_v; rr = r_major + r_minor*math.cos(v)
                verts.append([rr*cu, r_minor*math.sin(v), rr*su])
        for i in range(seg_u):
            ni = (i+1)%seg_u
            for j in range(seg_v):
                nj = (j+1)%seg_v; a, b, c, d = i*seg_v+j, ni*seg_v+j, ni*seg_v+nj, i*seg_v+nj
                tris.extend([[a, b, c], [a, c, d]])
        t = np.array(tris, np.int32)
        return Mesh(np.array(verts, np.float32), t, np.tile(np.array(color, np.float32), (len(t), 1)), **kw)

    @staticmethod
    def cap_dome(radius=0.40, min_y_frac=0.35, segments=18, rings=6, color: RGB=(42,34,30), back_only=False, **kw) -> "Mesh":
        min_phi, max_phi = math.asin(clamp(min_y_frac, -0.95, 0.95)), math.pi*0.5
        verts = [[0.0, radius, 0.0]]
        for phi in np.linspace(max_phi, min_phi, rings+1)[1:]:
            y, r = radius*math.sin(phi), radius*math.cos(phi)
            for s in range(segments): th = 2*math.pi*s/segments; verts.append([r*math.sin(th), y, r*math.cos(th)])
        va = np.array(verts, np.float32)
        tris = [[0, 1+s, 1+(s+1)%segments] for s in range(segments)]
        for ri in range(rings-1):
            r0, r1 = 1+ri*segments, 1+(ri+1)*segments
            for s in range(segments): ns = (s+1)%segments; tris.extend([[r0+s, r1+s, r1+ns], [r0+s, r1+ns, r0+ns]])
        ta = np.array(tris, np.int32)
        if back_only: ta = ta[va[ta].mean(axis=1)[:, 2] <= 0.16*radius]
        ta = Mesh._outward(va, ta, np.zeros(3, np.float32))
        return Mesh(va, ta, np.tile(np.array(color, np.float32), (len(ta), 1)), **kw)

    @staticmethod
    def gable_roof(w=4.0, h=1.5, d=4.0, color: RGB=(185,72,58), gable_color: RGB=(235,224,196), **kw) -> "Mesh":
        hx, hz = w*0.5, d*0.5
        v = np.array([[-hx,0,+hz],[+hx,0,+hz],[0,h,+hz],[-hx,0,-hz],[+hx,0,-hz],[0,h,-hz]], np.float32)
        t = Mesh._outward(v, np.array([[0,1,2],[4,3,5],[1,4,5],[1,5,2],[3,0,2],[3,2,5],[3,4,1],[3,1,0]], np.int32))
        return Mesh(v, t, np.array([gable_color, gable_color] + [color]*6, np.float32), **kw)

    @staticmethod
    def plane_grid(w: float, d: float, nx=12, nz=6, color_a: RGB=(86,162,72), color_b: RGB=(96,174,78),
                   height_fn: Optional[Callable[[float, float], float]] = None, **kw) -> "Mesh":
        vs = [[(-w*0.5+i*w/nx), (height_fn(-w*0.5+i*w/nx, -d*0.5+j*d/nz) if height_fn else 0.0), (-d*0.5+j*d/nz)]
              for j in range(nz+1) for i in range(nx+1)]
        ts, cs = [], []
        for j in range(nz):
            for i in range(nx):
                a = j*(nx+1)+i; b, c, di = a+1, a+nx+2, a+nx+1
                ts.extend([[a, di, c], [a, c, b]]); col = color_a if (i+j)%2==0 else color_b; cs.extend([col, col])
        return Mesh(np.array(vs, np.float32), np.array(ts, np.int32), np.array(cs, np.float32), **kw)

# =============================================================================
# 4. DRAWABLES & EXPRESSIVE "BIG-HEAD + DROOP STICK" CHARACTER RIG
# =============================================================================

@dataclass
class TexQuad:
    corners: np.ndarray; image_bgr: np.ndarray; is_ground: bool = False; ground_layer: int = 0
    lit: bool = True; double_sided: bool = False; ps1_nearest: bool = False; fog: bool = True

@dataclass
class Capsule3D:
    p0: np.ndarray; p1: np.ndarray; radius: float; color: RGB
    outline_color: RGB = (26,26,34); cast_shadow: bool = True

@dataclass
class SphereDot3D:
    center: np.ndarray; radius: float; color: RGB; outline_color: RGB = (26,26,34)

@dataclass
class SpeechBubble3D:
    world_pos: np.ndarray; text: str; bg: RGB = (255,255,248); fg: RGB = (24,24,34); scale: float = 1.0

@dataclass
class CharacterStyle:
    name: str = "Leo"; head_radius: float = 0.36; skin_color: RGB = (255,224,195); eye_color: RGB = (48,86,155)
    shirt_color: RGB = (245,200,58); pants_color: RGB = (50,72,122); limb_color: RGB = (38,38,46)
    shoe_color: RGB = (220,62,55); hair_color: RGB = (42,34,30); hair_style: str = "tufts"
    body_style: str = "stick_shirt"; has_glasses: bool = False; has_headphones: bool = False
    has_bowtie: bool = False; has_freckles: bool = False; cap_color: RGB = (222,55,55)
    accessory_color: RGB = (65,215,225); torso_height: float = 0.50; leg_length: float = 0.44
    arm_length: float = 0.45; limb_radius: float = 0.031

@dataclass
class CharacterPose:
    pos: np.ndarray = field(default_factory=lambda: vec3(0,0,0))
    yaw: float = 0.0; squash_y: float = 1.0; torso_slouch: float = 0.12; torso_tilt: float = 0.0
    head_yaw: float = 0.0; head_pitch: float = 0.0; head_roll: float = 0.0
    expression: str = "happy"; emote_fx: str = ""
    gaze_x: float = 0.0; gaze_y: float = 0.0; blink: float = 0.0; talk_phase: float = 0.0
    l_arm_p: float = 0.15; l_arm_r: float = 0.25; l_elbow: float = 0.35
    r_arm_p: float = 0.15; r_arm_r: float = 0.25; r_elbow: float = 0.35
    l_leg_p: float = 0.0;  l_knee: float = 0.0;   r_leg_p: float = 0.0; r_knee: float = 0.0

class BobbleCharacter:
    def __init__(self, style: CharacterStyle):
        self.style, self.pose = style, CharacterPose()
        self._head = Mesh.icosphere(style.head_radius, 3, style.skin_color, toon=False, outline=True, outline_px=0.017, shininess=0.22)
        self._hair = self._build_headgear()
        self._torso = None if style.body_style == "pure_stick" else Mesh.cylinder(
            0.19 if style.body_style=="chunky_tee" else 0.145, 0.14 if style.body_style=="chunky_tee" else 0.105,
            style.torso_height*0.88, 12, style.shirt_color, center_y=style.torso_height*0.46, outline=True, outline_px=0.013, shininess=0.12)
        self._shoe = Mesh.merge([
            Mesh.box(0.145, 0.075, 0.22, style.shoe_color, 2, 0.045, 0.35, outline=True, outline_px=0.011),
            Mesh.box(0.152, 0.028, 0.228, (248,248,250), 1, 0.012)
        ], outline=False)

    def _build_headgear(self) -> List[Mesh]:
        s, R, parts = self.style, self.style.head_radius, []
        if s.hair_style == "tufts":
            for ang, tilt in ((-0.22,-0.25),(0.0,0.04),(0.24,0.28)):
                parts.append(Mesh.cone(R*0.11, R*0.42, 6, s.hair_color).transformed((ang*R*0.6, R*1.05, -0.02), euler_yxz(0,0,tilt)))
        elif s.hair_style == "spiky":
            for i in range(5):
                ang = -0.55 + i*0.27
                parts.append(Mesh.cone(R*0.14, R*0.42, 6, s.hair_color).transformed((math.sin(ang)*R*0.45, R*0.97, -0.04), euler_yxz(0,-0.15,-ang*0.9)))
        elif s.hair_style == "bob":
            parts.extend([Mesh.cap_dome(R*1.11, 0.48, 18, 5, s.hair_color, shininess=0.28),
                          Mesh.cap_dome(R*1.10, -0.55, 20, 8, s.hair_color, back_only=True, shininess=0.25),
                          Mesh.box(R*0.20, R*0.80, R*0.45, s.hair_color, 2, bevel=0.3).transformed((+R*0.96, R*0.05, -R*0.05)),
                          Mesh.box(R*0.20, R*0.80, R*0.45, s.hair_color, 2, bevel=0.3).transformed((-R*0.96, R*0.05, -R*0.05))])
        elif s.hair_style == "cap":
            parts.extend([Mesh.cap_dome(R*1.12, 0.42, 18, 6, s.cap_color, shininess=0.20),
                          Mesh.box(R*1.24, R*0.09, R*0.72, s.cap_color, 2, bevel=0.35).transformed((0, R*0.46, -R*1.02), euler_yxz(0,-0.18,0))])
        elif s.hair_style == "beanie":
            rc = tuple(max(0, int(c*0.84)) for c in s.cap_color)
            parts.extend([Mesh.cap_dome(R*1.12, 0.40, 18, 6, s.cap_color),
                          Mesh.cylinder(R*1.08, R*1.05, R*0.16, 18, rc).transformed((0, R*0.43, 0)),
                          Mesh.icosphere(R*0.22, 1, (248,248,242)).transformed((0, R*1.24, 0))])
        if s.has_headphones:
            for si in range(-3, 4):
                a = si*0.28
                parts.append(Mesh.box(R*0.36, R*0.09, R*0.16, s.accessory_color).transformed((math.sin(a)*R*1.16, math.cos(a)*R*1.16, 0), euler_yxz(0,0,-a)))
            for sd in (+1, -1):
                parts.append(Mesh.cylinder(R*0.30, R*0.26, R*0.16, 12, s.accessory_color, shininess=0.45).transformed((sd*R*1.12, 0.02, 0), euler_yxz(0,0,math.pi/2)))
        if s.has_bowtie:
            for sd, rot in ((-1,-math.pi/2), (+1,+math.pi/2)):
                parts.append(Mesh.cone(0.07, 0.12, 5, (215,50,70)).transformed((sd*0.055, -R*1.02, R*0.25), euler_yxz(0,0,rot)))
        return parts

    def at(self, x: float, y: float, z: float, yaw: float = 0.0) -> "BobbleCharacter":
        self.pose.pos = vec3(x, y, z); self.pose.yaw = yaw; return self
    def emote(self, expr: str = "happy", fx: str = "", gaze: Tuple[float, float] = (0,0), blink: float = 0.0, talk_t: float = 0.0) -> "BobbleCharacter":
        self.pose.expression, self.pose.emote_fx, self.pose.gaze_x, self.pose.gaze_y, self.pose.blink, self.pose.talk_phase = expr, fx, gaze[0], gaze[1], blink, talk_t
        return self
    def idle(self, t: float, phase: float = 0.0) -> "BobbleCharacter":
        w = t*3.2 + phase; self.pose.squash_y = 1.0 + 0.025*math.sin(w); self.pose.head_pitch = 0.04*math.sin(w*0.8)
        self.pose.l_arm_r = self.pose.r_arm_r = 0.22 + 0.04*math.sin(w); self.pose.l_elbow = self.pose.r_elbow = 0.30 + 0.05*math.cos(w)
        return self
    def walk(self, phase: float, speed: float = 1.0, droop: float = 0.12) -> "BobbleCharacter":
        s, c = math.sin(phase), math.cos(phase); bounce = abs(s)
        self.pose.pos[1] = max(0.0, bounce*0.08*speed); self.pose.squash_y = 1.0 - 0.06*speed*(1-bounce) + 0.05*speed*bounce
        self.pose.torso_slouch, self.pose.torso_tilt = droop + 0.08*speed, 0.07*s*speed
        self.pose.head_roll, self.pose.head_pitch = -0.06*s*speed, 0.05*c*speed
        sw = 0.72*min(1.3, speed)
        self.pose.l_leg_p, self.pose.r_leg_p = s*sw, -s*sw
        self.pose.l_knee, self.pose.r_knee = max(0.0,-c*0.65*speed), max(0.0,c*0.65*speed)
        self.pose.l_arm_p, self.pose.r_arm_p = -s*sw*0.85, s*sw*0.85; self.pose.l_arm_r = self.pose.r_arm_r = 0.26
        self.pose.l_elbow, self.pose.r_elbow = 0.45+0.25*max(0,-s), 0.45+0.25*max(0,s)
        return self
    def wave(self, t: float, hand: str = "right") -> "BobbleCharacter":
        ang, elb = 2.45 + 0.35*math.sin(t*10), 0.55 + 0.35*math.sin(t*10)
        if hand == "right": self.pose.r_arm_p, self.pose.r_arm_r, self.pose.r_elbow = -0.25, ang, elb
        else: self.pose.l_arm_p, self.pose.l_arm_r, self.pose.l_elbow = -0.25, ang, elb
        return self

    def extract_renderables(self) -> Tuple[List[Mesh], List[Capsule3D], List[SphereDot3D], Dict[str, Any]]:
        s, p = self.style, self.pose; sq_y = p.squash_y; sq_xz = 1.0 / math.sqrt(max(0.5, sq_y))
        Rb, Ry = euler_yxz(p.yaw, p.torso_slouch, p.torso_tilt), rot_y(p.yaw)
        hip = p.pos + vec3(0, s.leg_length*sq_y + 0.075, 0); shld = hip + Rb @ vec3(0, s.torso_height*sq_y, 0)
        Rh = Ry @ euler_yxz(p.head_yaw, p.head_pitch, p.head_roll)
        hc = shld + Rb @ vec3(0, s.head_radius*0.92*sq_y + 0.05, 0.03); h_scale = (sq_xz, sq_y*0.97 + 0.03, sq_xz)
        meshes = [self._head.transformed(hc, Rh, h_scale)] + [hm.transformed(hc, Rh, h_scale) for hm in self._hair]
        caps: List[Capsule3D] = []; dots = [SphereDot3D(hc + Rh @ vec3(sd*s.head_radius*0.99*sq_xz, -0.02, -0.04), s.head_radius*0.16, s.skin_color) for sd in (-1, +1)]
        if self._torso is not None: meshes.append(self._torso.transformed(hip, Rb, (sq_xz, sq_y, sq_xz)))
        else: caps.append(Capsule3D(hip, shld, s.limb_radius*1.3, s.limb_color))
        for sd, ap, ar, el in ((+1,p.l_arm_p,p.l_arm_r,p.l_elbow), (-1,p.r_arm_p,p.r_arm_r,p.r_elbow)):
            sh = shld + Rb @ vec3(sd*0.145*sq_xz, -0.05, 0); Ru = Rb @ euler_yxz(0, -ap, sd*ar)
            eb = sh + Ru @ vec3(0, -s.arm_length*0.5, 0); hd = eb + (Ru @ euler_yxz(0, -el, -sd*0.15)) @ vec3(0, -s.arm_length*0.5, 0)
            caps.extend([Capsule3D(sh, eb, s.limb_radius, s.limb_color), Capsule3D(eb, hd, s.limb_radius*0.95, s.limb_color)])
            dots.append(SphereDot3D(hd, s.limb_radius*1.85, s.skin_color))
        leg_col = s.pants_color if s.body_style != "pure_stick" else s.limb_color
        for sd, lp, kn_b in ((+1,p.l_leg_p,p.l_knee), (-1,p.r_leg_p,p.r_knee)):
            hp = hip + Ry @ vec3(sd*0.09*sq_xz, 0, 0); Rt = Ry @ euler_yxz(0, -lp, 0)
            kn = hp + Rt @ vec3(0, -s.leg_length*0.5*sq_y, 0); ank = kn + (Rt @ euler_yxz(0, kn_b, 0)) @ vec3(0, -s.leg_length*0.5*sq_y, 0)
            ank[1] = max(0.055, ank[1])
            caps.extend([Capsule3D(hp, kn, s.limb_radius*1.1, leg_col), Capsule3D(kn, ank, s.limb_radius, leg_col)])
            sp = ank + Ry @ vec3(0, -0.045, 0.045); sp[1] = max(0.0, sp[1] - 0.005)
            meshes.append(self._shoe.transformed(sp, Ry))
        return meshes, caps, dots, dict(hc=hc, Rh=Rh, R=s.head_radius, expr=p.expression, fx=p.emote_fx,
                                          gaze=(p.gaze_x, p.gaze_y), blink=p.blink, talk=p.talk_phase,
                                          glasses=s.has_glasses, freckles=s.has_freckles, skin=s.skin_color, eye_col=s.eye_color)

# =============================================================================
# 5. CAMERA, SCENE & RENDER CONFIG
# =============================================================================

@dataclass
class Camera:
    pos: np.ndarray = field(default_factory=lambda: vec3(0, 2.2, 6.0))
    target: np.ndarray = field(default_factory=lambda: vec3(0, 1.0, 0))
    fov_deg: float = 50.0; roll: float = 0.0; near: float = 0.18

    @staticmethod
    def orbit(center: Sequence[float], radius: float, height: float, angle: float, fov: float = 50.0) -> "Camera":
        c = np.asarray(center, np.float32)
        return Camera(c + vec3(math.sin(angle)*radius, height, math.cos(angle)*radius), c, fov)

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fwd = normalize(self.target - self.pos)
        right = normalize(np.cross(fwd, vec3(0, 1, 0) if abs(float(fwd[1])) < 0.995 else vec3(0, 0, 1)))
        up = np.cross(right, fwd)
        if abs(self.roll) > 1e-4:
            cr, sr = math.cos(self.roll), math.sin(self.roll); right, up = right*cr + up*sr, -right*sr + up*cr
        return self.pos, right, up, fwd

@dataclass
class RenderConfig:
    width: int = 960; height: int = 540
    sky_top: RGB = (70,155,245); sky_bottom: RGB = (205,238,255); fog_color: RGB = (205,238,255)
    fog_start: float = 18.0; fog_end: float = 42.0
    sun_dir: np.ndarray = field(default_factory=lambda: normalize(vec3(0.55, 0.85, 0.45)))
    ambient: float = 0.58; ground_y: float = 0.0; soft_shadows: bool = True; shadow_alpha: float = 0.34
    ps1_jitter: float = 0.0; scanlines: float = 0.0; vignette: float = 0.16; letterbox: float = 0.05
    point_lights: List[Tuple[np.ndarray, RGB, float]] = field(default_factory=list)

    @staticmethod
    def preset(name: str, width: int = 960, height: int = 540) -> "RenderConfig":
        if name == "indoor": return RenderConfig(width, height, (34,32,52), (56,50,74), (56,50,74), 16, 38, normalize(vec3(0.45,0.88,0.55)), 0.62)
        if name == "sunset": return RenderConfig(width, height, (78,66,145), (255,168,108), (248,175,132), 16, 40, normalize(vec3(0.75,0.45,0.45)), 0.55)
        if name == "ps1":    return RenderConfig(width, height, (55,115,205), (175,212,240), (175,212,240), 12, 30, ps1_jitter=2.5, scanlines=0.10, vignette=0.24)
        return RenderConfig(width, height)

class Scene:
    def __init__(self, config: Optional[RenderConfig] = None, preset: str = ""):
        self.config = config or (RenderConfig.preset(preset) if preset else RenderConfig())
        self.meshes: List[Mesh] = []; self.quads: List[TexQuad] = []; self.characters: List[BobbleCharacter] = []
        self.capsules: List[Capsule3D] = []; self.dots: List[SphereDot3D] = []; self.bubbles: List[SpeechBubble3D] = []

    def add(self, obj: Any) -> Any:
        if isinstance(obj, BobbleCharacter): self.characters.append(obj)
        elif isinstance(obj, Mesh): self.meshes.append(obj)
        elif isinstance(obj, TexQuad): self.quads.append(obj)
        elif isinstance(obj, SpeechBubble3D): self.bubbles.append(obj)
        return obj

    def add_textured_box(self, center: Sequence[float], size: Sequence[float], tex_side: str,
                         tex_top: Optional[str] = None, tile_side: Tuple[int,int]=(1,1), yaw: float = 0.0, ps1_nearest: bool = False) -> None:
        sx, sy, sz = size; hx, hy, hz = sx*0.5, sy*0.5, sz*0.5; R, c = rot_y(yaw), np.asarray(center, np.float32)
        im_s, im_t = Tex.tiled(tex_side, tile_side[0], tile_side[1], lightmap="wall_ao"), Tex.tiled(tex_top or tex_side, 1, 1, lightmap="ao_edges")
        for pts, im in (([[-hx,+hy,+hz],[+hx,+hy,+hz],[+hx,-hy,+hz],[-hx,-hy,+hz]], im_s),
                        ([[+hx,+hy,-hz],[-hx,+hy,-hz],[-hx,-hy,-hz],[+hx,-hy,-hz]], im_s),
                        ([[+hx,+hy,+hz],[+hx,+hy,-hz],[+hx,-hy,-hz],[+hx,-hy,+hz]], im_s),
                        ([[-hx,+hy,-hz],[-hx,+hy,+hz],[-hx,-hy,+hz],[-hx,-hy,-hz]], im_s),
                        ([[-hx,+hy,-hz],[+hx,+hy,-hz],[+hx,+hy,+hz],[-hx,+hy,+hz]], im_t)):
            self.quads.append(TexQuad(c + np.array(pts, np.float32) @ R.T, im, ps1_nearest=ps1_nearest))

# =============================================================================
# 6. VECTORIZED HYBRID RENDERER (TEXTURES + REAL CAST SHADOWS + RICH FACES)
# =============================================================================

class Renderer:
    def __init__(self):
        self._sky_cache: Tuple[Any, Optional[np.ndarray]] = (None, None)
        self._vig_cache: Tuple[Any, Optional[np.ndarray]] = (None, None)

    def _sky(self, w: int, h: int, top: RGB, bot: RGB) -> np.ndarray:
        k = (w, h, top, bot)
        if self._sky_cache[0] != k:
            t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
            self._sky_cache = (k, np.broadcast_to((np.array(top[::-1], np.float32)*(1-t) + np.array(bot[::-1], np.float32)*t).astype(np.uint8), (h, w, 3)).copy())
        return self._sky_cache[1].copy()

    def _vig(self, w: int, h: int, strength: float) -> np.ndarray:
        k = (w, h, round(strength, 3))
        if self._vig_cache[0] != k:
            xs, ys = np.linspace(-1, 1, w, np.float32)[None, :], np.linspace(-1, 1, h, np.float32)[:, None]
            self._vig_cache = (k, np.clip(1.0 - strength*np.maximum(0.0, xs*xs*0.72 + ys*ys - 0.35), 0.58, 1.0)[:, :, None])
        return self._vig_cache[1]

    def _proj(self, pts: np.ndarray, cp: np.ndarray, r: np.ndarray, u: np.ndarray, fwd: np.ndarray, f: float, w: int, h: int, jit: float = 0.0):
        rel = pts - cp; cx, cy, cz = rel @ r, rel @ u, rel @ fwd; sz = np.maximum(cz, 0.05)
        sx, sy = w*0.5 + f*(cx/sz), h*0.5 - f*(cy/sz)
        if jit > 0: sx, sy = np.round(sx/jit)*jit, np.round(sy/jit)*jit
        return np.stack([cx, cy, cz], 1), np.stack([sx, sy], 1)

    def _clip_near(self, tri_c: np.ndarray, tri_col: np.ndarray, near: float):
        cnt = (tri_c[:, :, 2] >= near).sum(1)
        out_c, out_k = [tri_c[cnt == 3]], [tri_col[cnt == 3]]
        for idx in np.where((cnt == 1) | (cnt == 2))[0]:
            poly, col, cl = tri_c[idx], tri_col[idx], []
            for k in range(3):
                a, b = poly[k], poly[(k+1)%3]; ai, bi = a[2] >= near, b[2] >= near
                if ai: cl.append(a)
                if ai != bi: cl.append(a + ((near - a[2]) / (b[2] - a[2] + 1e-8)) * (b - a))
            if len(cl) == 3: out_c.append(np.array([cl], np.float32)); out_k.append(col[None])
            elif len(cl) == 4: out_c.append(np.array([[cl[0],cl[1],cl[2]],[cl[0],cl[2],cl[3]]], np.float32)); out_k.extend([col[None], col[None]])
        return np.vstack(out_c), np.vstack(out_k)

    def _draw_tex_quad(self, img: np.ndarray, q: TexQuad, cp: np.ndarray, r: np.ndarray, u: np.ndarray, fwd: np.ndarray, f: float, cfg: RenderConfig, near: float) -> None:
        w, h = cfg.width, cfg.height; P0, P1, P2, P3 = q.corners
        n = normalize(np.cross(P2 - P0, P1 - P0)); cent = q.corners.mean(axis=0)
        if not q.double_sided and float(np.dot(n, cp - cent)) <= 0: return
        cc = [np.array([np.dot(p-cp, r), np.dot(p-cp, u), np.dot(p-cp, fwd)]) for p in q.corners]; cl = []
        for k in range(4):
            a, b = cc[k], cc[(k+1)%4]; ai, bi = a[2] >= near, b[2] >= near
            if ai: cl.append(a)
            if ai != bi: cl.append(a + ((near - a[2]) / (b[2] - a[2] + 1e-8)) * (b - a))
        if len(cl) < 3: return
        scr = np.array([[w*0.5 + f*p[0]/p[2], h*0.5 - f*p[1]/p[2]] for p in cl], np.float32)
        x0, y0 = max(0, int(math.floor(scr[:,0].min()))), max(0, int(math.floor(scr[:,1].min())))
        x1, y1 = min(w, int(math.ceil(scr[:,0].max()))+1), min(h, int(math.ceil(scr[:,1].max()))+1)
        if x1 <= x0 or y1 <= y0: return
        tex = q.image_bgr
        if q.lit or q.fog:
            lit = np.ones(3, np.float32)
            if q.lit:
                lit *= cfg.ambient + (1.0 - cfg.ambient)*max(0.0, float(np.dot(n, cfg.sun_dir))) + 0.08*float(n[1])
                for lp, lcol, lrad in cfg.point_lights:
                    dv = lp - cent; d = float(np.linalg.norm(dv)) + 1e-5
                    lit += (np.array(lcol, np.float32)/255.0) * (max(0.0, 1.0 - d/lrad)**2 * max(0.0, float(np.dot(n, dv/d))) * 1.15)
            tex_f = tex.astype(np.float32) * np.array([lit[2], lit[1], lit[0]], np.float32)
            if q.fog and cfg.fog_end > cfg.fog_start:
                ft = clamp((float(np.linalg.norm(cp - cent)) - cfg.fog_start) / (cfg.fog_end - cfg.fog_start), 0.0, 0.85)
                tex_f = tex_f * (1.0 - ft) + np.array(cfg.fog_color[::-1], np.float32) * ft
            tex = np.clip(tex_f, 0, 255).astype(np.uint8)
        th, tw = tex.shape[:2]; Eu, Ev, d0 = (P1 - P0)/max(1, tw-1), (P3 - P0)/max(1, th-1), P0 - cp
        A = np.array([[np.dot(Eu,r),np.dot(Ev,r),np.dot(d0,r)], [np.dot(Eu,u),np.dot(Ev,u),np.dot(d0,u)], [np.dot(Eu,fwd),np.dot(Ev,fwd),np.dot(d0,fwd)]], np.float64)
        M = np.array([[f,0,w*0.5-x0],[0,-f,h*0.5-y0],[0,0,1]], np.float64) @ A
        cv2.warpPerspective(tex, M, (x1-x0, y1-y0), dst=img[y0:y1, x0:x1], flags=cv2.INTER_NEAREST if (q.ps1_nearest or cfg.ps1_jitter>0) else cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)

    def _shade_mesh(self, mesh: Mesh, cp: np.ndarray, r: np.ndarray, u: np.ndarray, fwd: np.ndarray, f: float, cfg: RenderConfig, near: float):
        if len(mesh.tris) == 0: return np.zeros(0, np.float32), np.zeros((0,3,2), np.int32), np.zeros((0,3), np.uint8)
        v, t = mesh.verts, mesh.tris; v0, v1, v2 = v[t[:,0]], v[t[:,1]], v[t[:,2]]
        norms = np.cross(v1 - v0, v2 - v0); norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-8)
        cent = (v0 + v1 + v2) / 3.0; to_cam = cp - cent; dist = np.linalg.norm(to_cam, axis=1); dot_cam = np.sum(norms * to_cam, axis=1)
        f_idx = np.where(np.ones(len(t), bool) if mesh.double_sided else (dot_cam > 0))[0]
        cam_v, _ = self._proj(v, cp, r, u, fwd, f, cfg.width, cfg.height, cfg.ps1_jitter)
        all_cam, all_col = [], []
        if len(f_idx):
            fn, fc, base = norms[f_idx], cent[f_idx], mesh.colors[f_idx]
            if mesh.unlit: lit = base.copy()
            else:
                ndotl = np.sum(fn * cfg.sun_dir, axis=1)
                if mesh.toon:
                    lit = base * (np.where(ndotl > 0.32, 1.06, np.where(ndotl > -0.15, 0.80, 0.60)) + 0.07*fn[:,1])[:, None]
                    lit += np.where(ndotl < 0.0, 1.0, 0.0)[:, None] * np.array([-8.0, -2.0, 14.0], np.float32)
                else:
                    lit = base * (0.68 + 0.36 * np.clip(0.55*ndotl + 0.45, 0.0, 1.0))[:, None] + np.array([8.0, 5.0, 2.0], np.float32) * (0.5 + 0.5*fn[:,1])[:, None]
                if mesh.shininess > 0:
                    rim = (1.0 - np.clip(np.sum(fn * (to_cam[f_idx] / np.maximum(dist[f_idx, None], 1e-5)), 1), 0, 1)) ** 2.6
                    lit += (rim * mesh.shininess * 75.0)[:, None]
                if mesh.ao_bottom > 0: lit *= np.clip(1.0 - mesh.ao_bottom * np.exp(-np.maximum(0.0, fc[:, 1]) * 3.5), 0.5, 1.0)[:, None]
                for lp, lcol, lrad in cfg.point_lights:
                    dv = lp - fc; d = np.sqrt(np.sum(dv*dv, 1)) + 1e-5
                    lit += base * (np.array(lcol, np.float32)/255.0) * (np.maximum(0.0, 1.0 - d/lrad)**2 * np.maximum(0.0, np.sum(fn*(dv/d[:,None]), 1)) * 1.15)[:, None]
            if cfg.fog_end > cfg.fog_start:
                ft = np.clip((dist[f_idx] - cfg.fog_start) / (cfg.fog_end - cfg.fog_start), 0.0, 0.85)[:, None]
                lit = lit * (1.0 - ft) + np.array(cfg.fog_color, np.float32) * ft
            tc, lc = self._clip_near(cam_v[t[f_idx]], np.clip(lit, 0, 255), near)
            all_cam.append(tc); all_col.append(lc)
        if mesh.outline and not mesh.double_sided and len(b_idx := np.where(dot_cam <= 0)[0]):
            vn = np.zeros_like(v); np.add.at(vn, t[:,0], norms); np.add.at(vn, t[:,1], norms); np.add.at(vn, t[:,2], norms)
            cam_e, _ = self._proj(v + (vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)) * mesh.outline_px, cp, r, u, fwd, f, cfg.width, cfg.height, cfg.ps1_jitter)
            tcb = cam_e[t[b_idx]]; tcb[:, :, 2] += 0.015
            tcb, ink = self._clip_near(tcb, np.tile(np.array([26,26,34], np.float32), (len(tcb), 1)), near)
            all_cam.append(tcb); all_col.append(ink)
        if not all_cam: return np.zeros(0, np.float32), np.zeros((0,3,2), np.int32), np.zeros((0,3), np.uint8)
        cam_t, rgb = np.vstack(all_cam), np.vstack(all_col)
        if len(cam_t) == 0: return np.zeros(0, np.float32), np.zeros((0,3,2), np.int32), np.zeros((0,3), np.uint8)
        cz = cam_t[:, :, 2]; sx, sy = cfg.width*0.5 + f*(cam_t[:,:,0]/cz), cfg.height*0.5 - f*(cam_t[:,:,1]/cz)
        if cfg.ps1_jitter > 0: sx, sy = np.round(sx/cfg.ps1_jitter)*cfg.ps1_jitter, np.round(sy/cfg.ps1_jitter)*cfg.ps1_jitter
        keep = (sx.max(1) >= -40) & (sx.min(1) <= cfg.width+40) & (sy.max(1) >= -40) & (sy.min(1) <= cfg.height+40)
        if not np.any(keep): return np.zeros(0, np.float32), np.zeros((0,3,2), np.int32), np.zeros((0,3), np.uint8)
        return cz[keep].mean(1)*0.7 + cz[keep].max(1)*0.3, np.stack([sx[keep], sy[keep]], 2).astype(np.int32), np.stack([rgb[keep,2], rgb[keep,1], rgb[keep,0]], 1).astype(np.uint8)

    def _render_cast_shadows(self, img: np.ndarray, meshes: List[Mesh], caps: List[Capsule3D], cp: np.ndarray, r: np.ndarray, u: np.ndarray, fwd: np.ndarray, f: float, cfg: RenderConfig, near: float) -> None:
        sd = cfg.sun_dir
        if sd[1] < 0.15: return
        w, h, gy, mask, k_xz = cfg.width, cfg.height, cfg.ground_y, np.zeros((cfg.height, cfg.width), np.uint8), np.array([sd[0]/sd[1], sd[2]/sd[1]], np.float32)
        def sp(pts: np.ndarray) -> np.ndarray:
            dy = np.maximum(0.0, pts[:, 1] - gy); out = pts.copy(); out[:, 0] -= dy*k_xz[0]; out[:, 2] -= dy*k_xz[1]; out[:, 1] = gy + 0.004; return out
        for m in meshes:
            if not m.cast_shadow or len(m.tris) == 0: continue
            cam_v, _ = self._proj(sp(m.verts), cp, r, u, fwd, f, w, h)
            tc, _ = self._clip_near(cam_v[m.tris], np.zeros((len(m.tris), 1), np.float32), near)
            if len(tc) == 0: continue
            cz = tc[:,:,2]; sx, sy = (w*0.5 + f*(tc[:,:,0]/cz)).astype(np.int32), (h*0.5 - f*(tc[:,:,1]/cz)).astype(np.int32)
            keep = (sx.max(1) >= 0) & (sx.min(1) < w) & (sy.max(1) >= 0) & (sy.min(1) < h)
            for p in np.stack([sx[keep], sy[keep]], 2): cv2.fillConvexPoly(mask, p, 255, cv2.LINE_8)
        for cap in caps:
            if not cap.cast_shadow: continue
            pc, ps = self._proj(sp(np.stack([cap.p0, cap.p1])), cp, r, u, fwd, f, w, h)
            if pc[0,2] > near and pc[1,2] > near:
                cv2.line(mask, tuple(ps[0].astype(int)), tuple(ps[1].astype(int)), 255, max(2, int(cap.radius*f/max(near, 0.5*(pc[0,2]+pc[1,2]))))*2, cv2.LINE_8)
        if not np.any(mask): return
        if cfg.soft_shadows: mask = cv2.boxFilter(mask, -1, (7, 7))
        a = (mask.astype(np.float32) / 255.0) * cfg.shadow_alpha
        img[:] = np.clip(img.astype(np.float32) * (1.0 - a[:, :, None]) + np.array([42, 32, 26], np.float32) * a[:, :, None], 0, 255).astype(np.uint8)

    def _draw_face(self, img: np.ndarray, face: Dict[str, Any], cp: np.ndarray, r: np.ndarray, u: np.ndarray, fwd: np.ndarray, f: float, w: int, h: int) -> None:
        hc, Rh, R = face["hc"], face["Rh"], face["R"]
        expr, fx, (gx, gy), blink, talk = face["expr"], face["fx"], face["gaze"], face["blink"], face["talk"]
        def proj(lp: np.ndarray, ln: Optional[np.ndarray] = None):
            wp = hc + Rh @ (lp * (R * 1.02)); rel = wp - cp; cz = float(np.dot(rel, fwd))
            if cz < 0.2: return None, 0.0, 0.0
            return (w*0.5 + f*float(np.dot(rel, r))/cz, h*0.5 - f*float(np.dot(rel, u))/cz), cz, (float(np.dot(Rh @ ln, normalize(cp - wp))) if ln is not None else 1.0)
        if proj(vec3(0,0,1), vec3(0,0,1))[2] < -0.15: return

        for sd in (-1, +1):
            ln = vec3(math.sin(sd*0.55)*math.cos(-0.14), math.sin(-0.14), math.cos(sd*0.55)*math.cos(-0.14))
            pt, cz, vis = proj(ln, ln)
            if pt and vis > 0.15:
                rx, ry, cx, cy = max(3, int(0.07*R*f/cz*max(0.35, vis))), max(2, int(0.045*R*f/cz)), int(pt[0]), int(pt[1])
                x0, y0, x1, y1 = max(0, cx-rx-2), max(0, cy-ry-2), min(w, cx+rx+3), min(h, cy+ry+3)
                if x1 > x0 and y1 > y0:
                    roi = img[y0:y1, x0:x1]; ov = roi.copy()
                    cv2.ellipse(ov, (cx-x0, cy-y0), (rx, ry), 0, 0, 360, (145, 130, 248), -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.36, roi, 0.64, 0, roi)
                if face["freckles"]:
                    for dx, dy in ((-rx//2, -2), (0, -4), (rx//2, -1)): cv2.circle(img, (cx+dx, cy+dy), max(1, rx//6), (110,120,185), -1, cv2.LINE_AA)

        eyes_2d, iris_bgr = [], to_bgr(face["eye_col"])
        for sd in (-1, +1):
            ay, ap = sd * 0.34, 0.14
            ln = vec3(math.sin(ay)*math.cos(ap), math.sin(ap), math.cos(ay)*math.cos(ap))
            pt, cz, vis = proj(ln, ln)
            if pt and vis > 0.08:
                sc = R * f / cz
                erx, ery_o = max(3, int(0.158*sc*max(0.30, vis))), max(3, int(0.198*sc*(1.20 if expr == "surprised" else 1.0)))
                ery, cx, cy, thk = max(1, int(ery_o*(1.0 - 0.90*blink))), int(round(pt[0])), int(round(pt[1])), max(2, int(0.028*sc))
                eyes_2d.append((cx, cy, erx, ery_o, sc))
                if blink > 0.72 or (expr == "wink" and sd == -1):
                    cv2.ellipse(img, (cx, cy), (erx, max(2, int(erx*0.42))), 0, 180 if expr=="wink" else 0, 360 if expr=="wink" else 180, (26,26,34), thk, cv2.LINE_AA)
                else:
                    cv2.ellipse(img, (cx, cy), (erx, ery), 0, 0, 360, (252,252,255), -1, cv2.LINE_AA)
                    pr, px, py = max(2, int(min(erx, ery)*(0.42 if expr=="surprised" else 0.60))), int(cx + gx*erx*0.32), int(cy - gy*ery*0.32)
                    cv2.circle(img, (px, py), pr, iris_bgr, -1, cv2.LINE_AA); cv2.circle(img, (px, py), max(1, int(pr*0.58)), (20,20,28), -1, cv2.LINE_AA)
                    if pr >= 3:
                        cv2.circle(img, (px-max(1,pr//3), py-max(1,pr//3)), max(1,pr//3), (255,255,255), -1, cv2.LINE_AA)
                        cv2.circle(img, (px+max(1,pr//3), py+max(1,pr//3)), max(1,pr//5), (255,255,255), -1, cv2.LINE_AA)
                    if expr in ("angry", "bored", "smirk"):
                        lh = int(ery*(0.75 if expr=="bored" else 0.55))
                        cv2.ellipse(img, (cx, cy-ery+lh//2), (erx+2, lh), sd*14 if expr=="angry" else 0, 180, 360, to_bgr(face["skin"]), -1, cv2.LINE_AA)
                        cv2.line(img, (cx-erx, cy-ery+lh), (cx+erx, cy-ery+lh+(sd*4 if expr=="angry" else 0)), (26,26,34), thk, cv2.LINE_AA)
                    cv2.ellipse(img, (cx, cy), (erx, ery), 0, 0, 360, (24,24,32), thk, cv2.LINE_AA)
                bp = ap + (0.34 if expr == "surprised" else 0.25)
                bi = vec3(math.sin(ay-sd*0.14)*math.cos(bp), math.sin(bp+(-0.07 if expr=="angry" else 0.03)), math.cos(ay-sd*0.14)*math.cos(bp))
                bo = vec3(math.sin(ay+sd*0.14)*math.cos(bp), math.sin(bp+(0.07 if expr=="angry" else (-0.05 if expr=="sad" else 0.0))), math.cos(ay+sd*0.14)*math.cos(bp))
                p1, _, v1 = proj(bi, bi); p2, _, v2 = proj(bo, bo)
                if p1 and p2 and (v1 > 0.02 or v2 > 0.02): cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (28,26,32), max(2, int(0.044*sc)), cv2.LINE_AA)

        if face["glasses"] and len(eyes_2d) == 2:
            e0, e1 = eyes_2d; thk = max(2, int(0.034 * e0[4]))
            for ex, ey, erx, ery, _ in eyes_2d: cv2.ellipse(img, (ex, ey), (int(erx*1.48), int(max(erx, ery)*1.32)), 0, 0, 360, (30,30,40), thk, cv2.LINE_AA)
            dx = 1 if e1[0] > e0[0] else -1
            cv2.line(img, (e0[0]+dx*int(e0[2]*1.45), e0[1]), (e1[0]-dx*int(e1[2]*1.45), e1[1]), (30,30,40), thk, cv2.LINE_AA)

        if (n_res := proj(vec3(0, 0.01, 1.03), vec3(0,0,1)))[0] and n_res[2] > 0.15:
            np_pt, np_cz, _ = n_res; sc = R*f/np_cz; nr = max(2, int(0.052*sc))
            cv2.circle(img, (int(np_pt[0]), int(np_pt[1])), nr, to_bgr(np.array(face["skin"])*0.84), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(np_pt[0]), int(np_pt[1])), (nr, nr), 0, 10, 170, (42,32,32), max(1, int(0.02*sc)), cv2.LINE_AA)

        mp, mz, mv = proj(vec3(0, -0.32, 0.95), normalize(vec3(0, -0.32, 0.95)))
        if mp and mv > 0.10:
            sc = R * f / mz; thk = max(2, int(0.036*sc))
            if expr in ("surprised", "talking"):
                open_f = 0.16 if expr=="surprised" else 0.045 + 0.095*(0.5 + 0.5*math.sin(talk) + 0.25*math.cos(talk*2.3))
                rx, ry, mx, my = max(4, int((0.11 if expr=="surprised" else 0.16)*sc*max(0.35, mv))), max(2, int(open_f*sc)), int(mp[0]), int(mp[1])
                cv2.ellipse(img, (mx, my), (rx, ry), 0, 0, 360, (60,28,138), -1, cv2.LINE_AA)
                if ry >= 5:
                    cv2.ellipse(img, (mx, my+int(ry*0.45)), (int(rx*0.62), max(2,int(ry*0.38))), 0, 0, 360, (125,115,228), -1, cv2.LINE_AA)
                    cv2.ellipse(img, (mx, my-int(ry*0.58)), (int(rx*0.70), max(2,int(ry*0.26))), 0, 0, 180, (250,250,255), -1, cv2.LINE_AA)
                cv2.ellipse(img, (mx, my), (rx, ry), 0, 0, 360, (24,22,30), thk, cv2.LINE_AA)
            elif expr == "grin":
                pt_t, pt_b = [], []
                for k in range(7):
                    uk = -1.0 + 2.0*k/6.0; ang = uk*0.45
                    q1, _, _ = proj(vec3(math.sin(ang)*0.96, -0.22-0.03*uk*uk, math.cos(ang)*0.96))
                    q2, _, _ = proj(vec3(math.sin(ang)*0.96, -0.46+0.17*uk*uk, math.cos(ang)*0.96))
                    if q1: pt_t.append([int(q1[0]), int(q1[1])])
                    if q2: pt_b.append([int(q2[0]), int(q2[1])])
                if len(pt_t) >= 3 and len(pt_b) >= 3:
                    poly = np.array(pt_t + pt_b[::-1], np.int32)
                    cv2.fillPoly(img, [poly], (62,28,142), cv2.LINE_AA)
                    cv2.fillPoly(img, [np.array(pt_t + [[p[0], p[1]+max(2,int(0.055*sc))] for p in pt_t[::-1]], np.int32)], (252,252,255), cv2.LINE_AA)
                    cv2.polylines(img, [poly], True, (24,22,30), thk, cv2.LINE_AA)
            else:
                pts = [ [int(q[0]), int(q[1])] for k in range(7)
                        if (q := proj(vec3(math.sin((uk:=-1+2*k/6)*0.38)*0.95,
                                           (-0.35+0.11*uk*uk) if expr in ("happy","wink") else (-0.33+0.07*uk+0.06*uk*uk) if expr=="smirk" else (-0.27-0.10*uk*uk) if expr in ("sad","nervous") else (-0.32-0.04*uk*uk),
                                           math.cos(uk*0.38)*0.95))[0]) ]
                if len(pts) >= 2: cv2.polylines(img, [np.array(pts, np.int32)], False, (26,24,32), thk, cv2.LINE_AA)

        if fx and (vp_res := proj(vec3(1.25, 0.95, 0.2)))[0]:
            (vx, vy), vcz = (int(vp_res[0][0]), int(vp_res[0][1])), vp_res[1]; vr = max(6, int(0.16*R*f/vcz))
            if fx == "sparkle":
                for dx, dy, sz in ((0,0,vr), (-vr, vr//2, vr//2)):
                    pts = np.array([[vx+dx,vy+dy-sz],[vx+dx+sz//4,vy+dy-sz//4],[vx+dx+sz,vy+dy],[vx+dx+sz//4,vy+dy+sz//4],
                                    [vx+dx,vy+dy+sz],[vx+dx-sz//4,vy+dy+sz//4],[vx+dx-sz,vy+dy],[vx+dx-sz//4,vy+dy-sz//4]], np.int32)
                    cv2.fillPoly(img, [pts], (90,235,255), cv2.LINE_AA); cv2.polylines(img, [pts], True, (30,35,45), 1, cv2.LINE_AA)
            elif fx == "exclaim": cv2.putText(img, "!", (vx-4, vy+vr//2), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, vr/14), (45,75,255), 3, cv2.LINE_AA)
            elif fx == "sweat":
                drop = np.array([[vx,vy-vr],[vx+vr//2,vy+vr//3],[vx,vy+vr*2//3],[vx-vr//2,vy+vr//3]], np.int32)
                cv2.fillPoly(img, [drop], (255,220,95), cv2.LINE_AA); cv2.polylines(img, [drop], True, (30,30,45), 1, cv2.LINE_AA)
            elif fx == "music":
                rn = max(3, vr//3)
                cv2.circle(img, (vx-rn, vy+rn), rn, (210,90,255), -1, cv2.LINE_AA); cv2.circle(img, (vx+rn, vy+rn//2), rn, (210,90,255), -1, cv2.LINE_AA)
                cv2.line(img, (vx, vy+rn), (vx, vy-vr), (210,90,255), 2, cv2.LINE_AA); cv2.line(img, (vx+rn*2, vy+rn//2), (vx+rn*2, vy-vr-2), (210,90,255), 2, cv2.LINE_AA)
                cv2.line(img, (vx, vy-vr), (vx+rn*2, vy-vr-2), (210,90,255), 3, cv2.LINE_AA)

    def render(self, scene: Scene, camera: Camera) -> np.ndarray:
        cfg = scene.config; w, h = cfg.width, cfg.height; img = self._sky(w, h, cfg.sky_top, cfg.sky_bottom)
        cp, r, u, fwd = camera.basis(); f = (h * 0.5) / math.tan(math.radians(camera.fov_deg) * 0.5)
        meshes, caps, dots, faces = list(scene.meshes), list(scene.capsules), list(scene.dots), []
        for ch in scene.characters:
            cm, cc, cd, fr = ch.extract_renderables(); meshes.extend(cm); caps.extend(cc); dots.extend(cd); faces.append(fr)

        for q in sorted([q for q in scene.quads if q.is_ground], key=lambda x: x.ground_layer):
            self._draw_tex_quad(img, q, cp, r, u, fwd, f, cfg, camera.near)
        self._render_cast_shadows(img, meshes, caps, cp, r, u, fwd, f, cfg, camera.near)

        items: List[Tuple[float, int, int]] = []
        p_d, p_s, p_c = [], [], []
        for m in meshes:
            d, s, c = self._shade_mesh(m, cp, r, u, fwd, f, cfg, camera.near)
            if len(d): p_d.append(d); p_s.append(s); p_c.append(c)
        if p_d:
            pd, ps, pc = np.concatenate(p_d), np.vstack(p_s), np.vstack(p_c)
            items.extend((float(dv), 0, i) for i, dv in enumerate(pd))
        else: ps, pc = np.zeros((0,3,2), np.int32), np.zeros((0,3), np.uint8)

        cap_p, dot_p, q_p = [], [], []
        for cap in caps:
            ptc, pts = self._proj(np.stack([cap.p0, cap.p1]), cp, r, u, fwd, f, w, h, cfg.ps1_jitter)
            if ptc[0,2] < camera.near and ptc[1,2] < camera.near: continue
            zc = max(camera.near, 0.5*(float(ptc[0,2])+float(ptc[1,2])))
            cap_p.append((pts[0].astype(int), pts[1].astype(int), max(1, int(cap.radius*f/zc)), cap)); items.append((zc, 1, len(cap_p)-1))
        for dot in dots:
            ptc, pts = self._proj(dot.center[None], cp, r, u, fwd, f, w, h, cfg.ps1_jitter)
            if (zc := float(ptc[0,2])) >= camera.near:
                dot_p.append((int(pts[0,0]), int(pts[0,1]), max(2, int(dot.radius*f/zc)), dot)); items.append((zc, 2, len(dot_p)-1))
        for idx, fr in enumerate(faces):
            if (hz := float(np.dot(fr["hc"] - cp, fwd))) > camera.near: items.append((hz - fr["R"]*1.08, 3, idx))
        for q in scene.quads:
            if not q.is_ground and (cz := float(((q.corners - cp) @ fwd).mean())) > camera.near:
                q_p.append(q); items.append((cz, 4, len(q_p)-1))

        items.sort(key=lambda x: -x[0])
        for _, tag, idx in items:
            if tag == 0: cv2.fillConvexPoly(img, ps[idx], (int(pc[idx,0]), int(pc[idx,1]), int(pc[idx,2])), cv2.LINE_8)
            elif tag == 1:
                p0, p1, px, cap = cap_p[idx]
                cv2.line(img, tuple(p0), tuple(p1), to_bgr(cap.outline_color), max(2, px*2+4), cv2.LINE_AA)
                cv2.line(img, tuple(p0), tuple(p1), to_bgr(cap.color), max(1, px*2), cv2.LINE_AA)
            elif tag == 2:
                dx, dy, px, dot = dot_p[idx]
                cv2.circle(img, (dx, dy), px+2, to_bgr(dot.outline_color), -1, cv2.LINE_AA); cv2.circle(img, (dx, dy), px, to_bgr(dot.color), -1, cv2.LINE_AA)
            elif tag == 3: self._draw_face(img, faces[idx], cp, r, u, fwd, f, w, h)
            else: self._draw_tex_quad(img, q_p[idx], cp, r, u, fwd, f, cfg, camera.near)

        for b in scene.bubbles:
            ptc, pts = self._proj(b.world_pos[None], cp, r, u, fwd, f, w, h)
            if ptc[0,2] < camera.near: continue
            font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.62*b.scale; (tw, th), _ = cv2.getTextSize(b.text, font, fs, 2)
            rx, ry = tw//2 + 14, th//2 + 10; bx, by = int(clamp(pts[0,0], rx+8, w-rx-8)), int(clamp(pts[0,1], ry+8, h-ry-28))
            tail = np.array([[bx-8, by+ry-2], [bx+8, by+ry-2], [bx-4, by+ry+14]], np.int32)
            cv2.fillConvexPoly(img, tail, to_bgr(b.bg), cv2.LINE_AA); cv2.polylines(img, [tail], True, (24,24,34), 2, cv2.LINE_AA)
            cv2.rectangle(img, (bx-rx, by-ry), (bx+rx, by+ry), to_bgr(b.bg), -1); cv2.rectangle(img, (bx-rx, by-ry), (bx+rx, by+ry), (24,24,34), 2, cv2.LINE_AA)
            cv2.putText(img, b.text, (bx-tw//2, by+th//2-2), font, fs, to_bgr(b.fg), 2, cv2.LINE_AA)

        if cfg.vignette > 0: img = (img.astype(np.float32) * self._vig(w, h, cfg.vignette)).astype(np.uint8)
        if cfg.scanlines > 0: img[::2] = (img[::2].astype(np.float32) * (1.0 - cfg.scanlines)).astype(np.uint8)
        if cfg.letterbox > 0: bh = int(h * cfg.letterbox); img[:bh] = 0; img[h-bh:] = 0
        return img

# =============================================================================
# 7. TEXTURED & SHADOWED WORLD BUILDERS + ASYNC VIDEO PIPELINE
# =============================================================================

_ENV_CACHE: Dict[str, Any] = {}

class World:
    @staticmethod
    def tree_pine(x: float, z: float, sc: float = 1.0, seed: int = 1) -> Mesh:
        parts = [Mesh.cylinder(0.18*sc, 0.12*sc, 1.1*sc, 7, (115,75,45), center_y=0.55*sc).textured("wood", 2.0, "xy")]
        for i, g in enumerate(((42,128,62), (52,148,72), (66,168,84))):
            parts.append(Mesh.cone((0.95-i*0.22)*sc, (1.15-i*0.15)*sc, 8, g, center_y=(1.35+i*0.65)*sc, outline=True, outline_px=0.018).noise_tint(10, seed+i))
        return Mesh.merge(parts).transformed((x, 0, z))

    @staticmethod
    def tree_oak(x: float, z: float, sc: float = 1.0, seed: int = 2) -> Mesh:
        return Mesh.merge([
            Mesh.cylinder(0.20*sc, 0.14*sc, 1.3*sc, 7, (110,72,42), center_y=0.65*sc).textured("wood", 2.0, "xy"),
            Mesh.icosphere(0.75*sc, 1, (70,164,74), outline=True, outline_px=0.018).noise_tint(12, seed).transformed((0, 1.8*sc, 0)),
            Mesh.icosphere(0.58*sc, 1, (86,182,82)).noise_tint(12, seed+1).transformed((0.45*sc, 1.55*sc, 0.2*sc)),
            Mesh.icosphere(0.55*sc, 1, (58,145,68)).noise_tint(12, seed+2).transformed((-0.42*sc, 1.62*sc, -0.18*sc)),
        ]).transformed((x, 0, z))

    @staticmethod
    def living_room(scene: Scene, t: float) -> None:
        scene.config = RenderConfig.preset("indoor", scene.config.width, scene.config.height)
        scene.config.point_lights = [(vec3(0.2, 0.95, 0.15), (80, 245, 255), 3.6), (vec3(-3.0, 2.0, -2.8), (255, 210, 130), 5.5)]
        if "lr" not in _ENV_CACHE:
            quads = [
                TexQuad(np.array([[-4.5,0,-4.5],[4.5,0,-4.5],[4.5,0,4.5],[-4.5,0,4.5]], np.float32), Tex.tiled("wood",5,5,lightmap="ao_edges"), is_ground=True, ground_layer=0),
                TexQuad(np.array([[-2.2,0.004,-1.5],[2.4,0.004,-1.5],[2.4,0.004,1.9],[-2.2,0.004,1.9]], np.float32), Tex.tiled("rug",1,1), is_ground=True, ground_layer=1),
                TexQuad(np.array([[-4.5,3.8,-4.5],[4.5,3.8,-4.5],[4.5,0,-4.5],[-4.5,0,-4.5]], np.float32), Tex.tiled("wallpaper",3,1,lightmap="wall_ao")),
                TexQuad(np.array([[-4.5,3.8,4.5],[-4.5,3.8,-4.5],[-4.5,0,-4.5],[-4.5,0,4.5]], np.float32), Tex.tiled("wallpaper",3,1,lightmap="wall_ao")),
                TexQuad(np.array([[-2.5,2.85,-4.45],[-0.5,2.85,-4.45],[-0.5,1.35,-4.45],[-2.5,1.35,-4.45]], np.float32), Tex.get("window"), lit=False),
            ]
            meshes = [
                Mesh.merge([Mesh.box(3.1,0.36,1.15,(62,108,152),2,0.22,0.25).textured("fabric",2.0), Mesh.box(3.1,0.72,0.30,(56,98,140),2,0.72,0.20).transformed((0,0,-0.42)),
                            Mesh.box(0.30,0.56,1.15,(54,94,134),2,0.48,0.20).transformed((-1.42,0,0)), Mesh.box(0.30,0.56,1.15,(54,94,134),2,0.48,0.20).transformed((+1.42,0,0))], ao_bottom=0.25).transformed((0.4,0,-2.2)),
                Mesh.merge([Mesh.box(1.9,0.10,1.05,(150,96,52),2,0.52).textured("wood",1.5),
                            *[Mesh.box(0.10,0.48,0.10,(120,74,40),center_y=0.24).transformed((lx,0,lz)) for lx in (-0.82,0.82) for lz in (-0.42,0.42)]]).transformed((0.2,0,0.15)),
                Mesh.merge([Mesh.lathe([(0.16,0),(0.24,0.42),(0.26,0.48),(0.21,0.48)],12,(195,105,68),shininess=0.25),
                            Mesh.icosphere(0.28,1,(65,165,78)).noise_tint(15,9).transformed((0,0.68,0)),
                            Mesh.icosphere(0.22,1,(78,184,86)).noise_tint(15,10).transformed((0.15,0.80,0.08))]).transformed((3.4,0,-1.3)),
                Mesh.box(0.55,2.4,1.65,(138,92,52),2,center_y=1.2,ao_bottom=0.25).transformed((-3.95,0,-1.6)),
                *[Mesh.box(0.32,0.36,0.14,[(220,75,70),(75,165,225),(235,195,65),(90,195,110),(175,95,205)][(bi+int(ry*3))%5]).transformed((-3.72,ry,-2.15+bi*0.24)) for ry in (0.65,1.35,2.0) for bi in range(5)],
                Mesh.cylinder(0.24,0.05,1.95,8,(62,62,70),center_y=0.98).transformed((-3.0,0,-2.8)),
                Mesh.lathe([(0.36,1.85),(0.20,2.30)],12,(255,228,145),unlit=True,cast_shadow=False).transformed((-3.0,0,-2.8)),
                Mesh.box(1.5,0.65,0.75,(70,70,82),1,center_y=0.325).transformed((2.9,0,-2.9),rot_y(-0.55)),
                Mesh.box(1.25,0.95,0.85,(52,54,62),2,1.12,0.22,outline=True).transformed((2.9,0,-2.9),rot_y(-0.55)),
            ]
            _ENV_CACHE["lr"] = (quads, meshes)
        scene.quads.extend(_ENV_CACHE["lr"][0]); scene.meshes.extend(_ENV_CACHE["lr"][1])
        scene.add(Mesh.box(0.34,0.34,0.34,(95,245,255),unlit=True,outline=True).transformed((0.2, 0.92+0.08*math.sin(t*3.5), 0.15), euler_yxz(t*1.8, t*1.1, 0.4)))
        tv = np.full((120, 160, 3), (38, 25, 58), np.uint8)
        cv2.circle(tv, (80+int(35*math.cos(t*3)), int(60+24*math.sin(t*5))), 22, (80,240,255), -1)
        cv2.putText(tv, "BOBBLE TV", (18,32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,240,120), 2, cv2.LINE_AA)
        cv2.putText(tv, "LIVE!", (52,102), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120,255,140), 2, cv2.LINE_AA)
        scene.add(TexQuad(vec3(2.9,1.12,-2.9) + np.array([[-.48,.36,.44],[.48,.36,.44],[.48,-.36,.44],[-.48,-.36,.44]], np.float32) @ rot_y(-0.55).T, tv, lit=False))
        scene.add(TexQuad(np.array([[1.4,2.8,-4.42],[2.4,2.8,-4.42],[2.4,1.6,-4.42],[1.4,1.6,-4.42]], np.float32), Tex.poster("CUBE", "GLOW"), lit=False))

    @staticmethod
    def park(scene: Scene, t: float) -> None:
        scene.config = RenderConfig.preset("day", scene.config.width, scene.config.height)
        if "pk" not in _ENV_CACHE:
            g_tex, r_tex = Tex.tiled("grass", 2, 2), Tex.tiled("asphalt", 2, 1)
            quads = [TexQuad(np.array([[gx*12-6,0,gz*12-6],[gx*12+6,0,gz*12-6],[gx*12+6,0,gz*12+6],[gx*12-6,0,gz*12+6]], np.float32), g_tex, is_ground=True, ground_layer=0) for gx in (-1,0,1) for gz in (-1,0,1)]
            for gx in range(-2, 3):
                x0, x1 = gx*8-4, gx*8+4
                quads.append(TexQuad(np.array([[x0,0.006,0.1],[x1,0.006,0.1],[x1,0.006,2.9],[x0,0.006,2.9]], np.float32), r_tex, is_ground=True, ground_layer=1))
                for dx in (x0+1.5, x0+5.5): quads.append(TexQuad(np.array([[dx,0.012,1.42],[dx+1.2,0.012,1.42],[dx+1.2,0.012,1.58],[dx,0.012,1.58]], np.float32), np.full((8,8,3),(65,215,248),np.uint8), is_ground=True, ground_layer=2))
            hc, Rh = vec3(-4.2, 0, -4.5), rot_y(0.22)
            def hq(pts, tex, lit=True): quads.append(TexQuad(hc + np.array(pts, np.float32) @ Rh.T, tex, lit=lit))
            hq([[-2.1,2.5,1.8],[2.1,2.5,1.8],[2.1,0,1.8],[-2.1,0,1.8]], Tex.tiled("siding",3,2,lightmap="wall_ao"))
            hq([[2.1,2.5,-1.8],[-2.1,2.5,-1.8],[-2.1,0,-1.8],[2.1,0,-1.8]], Tex.tiled("siding",3,2,lightmap="wall_ao"))
            hq([[2.1,2.5,1.8],[2.1,2.5,-1.8],[2.1,0,-1.8],[2.1,0,1.8]], Tex.tiled("brick",2,2,lightmap="wall_ao"))
            hq([[-2.1,2.5,-1.8],[-2.1,2.5,1.8],[-2.1,0,1.8],[-2.1,0,-1.8]], Tex.tiled("brick",2,2,lightmap="wall_ao"))
            hq([[-0.42,1.55,1.85],[0.42,1.55,1.85],[0.42,0,1.85],[-0.42,0,1.85]], Tex.get("door"))
            hq([[-1.55,1.90,1.85],[-0.78,1.90,1.85],[-0.78,1.15,1.85],[-1.55,1.15,1.85]], Tex.get("window"), False)
            hq([[0.78,1.90,1.85],[1.55,1.90,1.85],[1.55,1.15,1.85],[0.78,1.15,1.85]], Tex.get("window"), False)
            hq([[0,4.04,-1.95],[2.32,2.42,-1.95],[2.32,2.42,1.95],[0,4.04,1.95]], Tex.tiled("shingles",3,2))
            hq([[-2.32,2.42,-1.95],[0,4.04,-1.95],[0,4.04,1.95],[-2.32,2.42,1.95]], Tex.tiled("shingles",3,2))
            quads.append(TexQuad(np.array([[-4.5,0.01,-2.6],[-3.3,0.01,-2.6],[-3.3,0.01,0.1],[-4.5,0.01,0.1]], np.float32), Tex.tiled("stone",1,2), is_ground=True, ground_layer=1))
            meshes = [
                Mesh.plane_grid(34,10,16,5,(78,158,68),(92,172,76), lambda x,z: max(0.0, 1.8*math.sin(x*0.25+1)*math.cos(z*0.2)+1.1) if z<2 else 0.0, cast_shadow=False).transformed((0,0,-12.5)),
                Mesh.gable_roof(4.2, 1.5, 3.6, (175,65,55), (235,226,198)).transformed((-4.2,2.5,-4.5), Rh),
                Mesh.box(0.55,1.2,0.55,(155,72,62),center_y=3.5).textured("brick",1.5,"xy").transformed((-3.0,0,-4.9), Rh),
                *[Mesh.box(0.14,0.72,0.10,(248,248,244),center_y=0.36).transformed((float(fx),0,-1.6)) for fx in np.linspace(-8.5,4.5,16) if not -4.8<fx<-3.6],
                Mesh.box(13.0,0.08,0.06,(240,240,236),6,center_y=0.45).transformed((-2.0,0,-1.6)),
                *[World.tree_pine(tx,tz,sc,sd) for tx,tz,sc,sd in ((-8.5,-5.2,1.25,1),(3.8,-4.8,1.15,2),(7.5,-2.5,1.35,3),(-9.2,4.8,1.1,4))],
                *[World.tree_oak(tx,tz,sc,sd) for tx,tz,sc,sd in ((0.6,-5.6,1.1,5),(6.5,5.2,1.2,6),(-5.5,5.5,1.0,7))],
                Mesh.merge([Mesh.box(1.8,0.10,0.55,(155,98,52),center_y=0.46), Mesh.box(1.8,0.45,0.10,(145,90,48),center_y=0.76).transformed((0,0,-0.25))]).transformed((3.5,0,-0.7),rot_y(-0.15)),
                Mesh.cylinder(0.08,0.06,3.2,6,(55,62,70),center_y=1.6).transformed((5.2,0,-0.4)),
                Mesh.icosphere(0.24,1,(255,245,175),unlit=True,cast_shadow=False).transformed((5.2,3.35,-0.4)),
                Mesh.icosphere(1.2,1,(255,236,115),unlit=True,cast_shadow=False).transformed((11.0,10.5,-18.0)),
            ]
            _ENV_CACHE["pk"] = (quads, meshes)
        scene.quads.extend(_ENV_CACHE["pk"][0]); scene.meshes.extend(_ENV_CACHE["pk"][1])
        for idx, (cx, cy, cz, csc) in enumerate(((-6.5,7.2,-13,1.3), (1.5,8.2,-15.5,1.6), (8.5,6.8,-12,1.1))):
            drift = ((cx + t*(0.45 + 0.12*idx) + 14.0) % 28.0) - 14.0
            scene.add(Mesh.merge([Mesh.icosphere(0.85*csc,1,(252,252,255),unlit=True,cast_shadow=False),
                                  Mesh.icosphere(0.65*csc,1,(246,248,255),unlit=True,cast_shadow=False).transformed((0.75*csc,-0.12*csc,0.1)),
                                  Mesh.icosphere(0.62*csc,1,(246,248,255),unlit=True,cast_shadow=False).transformed((-0.72*csc,-0.15*csc,-0.1))],
                                 unlit=True, cast_shadow=False).transformed((drift, cy, cz)))

_W_FN: Optional[Callable[[int, int, float], Tuple[Scene, Camera]]] = None
_W_REN: Optional[Renderer] = None
def _w_init(fn): global _W_FN; _W_FN = fn
def _w_run(args):
    global _W_REN
    idx, tot, fps = args
    if _W_REN is None: _W_REN = Renderer()
    return idx, _W_REN.render(*_W_FN(idx, tot, idx / fps))

def make_storyboard(frames: List[np.ndarray], labels: Optional[List[str]] = None, cols: int = 4, thumb_w: int = 360) -> np.ndarray:
    h0, w0 = frames[0].shape[:2]; th = int(thumb_w*h0/w0); rows = math.ceil(len(frames)/cols); pad = 12
    sheet = np.full((rows*th+(rows+1)*pad+38, cols*thumb_w+(cols+1)*pad, 3), (24,26,34), np.uint8)
    cv2.putText(sheet, "BOBBLE3D STORYBOARD", (pad, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240,240,250), 2, cv2.LINE_AA)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols); x0, y0 = pad + c*(thumb_w+pad), 38 + pad + r*(th+pad)
        sheet[y0:y0+th, x0:x0+thumb_w] = cv2.resize(fr, (thumb_w, th), interpolation=cv2.INTER_AREA)
        if labels and i < len(labels):
            cv2.rectangle(sheet, (x0+6,y0+6), (x0+210,y0+28), (18,20,28), -1)
            cv2.putText(sheet, labels[i], (x0+10,y0+22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140,240,255), 1, cv2.LINE_AA)
    return sheet

async def render_video_async(scene_fn: Callable[[int, int, float], Tuple[Scene, Camera]], output_mp4: str = "bobble3d_movie.mp4",
                             total_frames: int = 240, fps: int = 24, workers: Optional[int] = None,
                             storyboard_path: Optional[str] = "storyboard.png", storyboard_count: int = 8) -> Dict[str, Any]:
    t0 = time.perf_counter(); workers = workers or max(2, min(8, os.cpu_count() or 4))
    s0, _ = scene_fn(0, total_frames, 0.0); w, h = s0.config.width, s0.config.height
    resolved, use_proc = scene_fn, False
    try:
        if (mn := getattr(scene_fn, "__module__", "")) == "__main__" and (mf := getattr(sys.modules.get(mn), "__file__", None)):
            resolved = getattr(importlib.import_module(os.path.splitext(os.path.basename(mf))[0]), scene_fn.__name__)
        pickle.dumps(resolved); use_proc = getattr(resolved, "__module__", "__main__") != "__main__"
    except Exception: use_proc = False
    loop, out = asyncio.get_running_loop(), [None]*total_frames
    ex_cls = concurrent.futures.ProcessPoolExecutor if use_proc else concurrent.futures.ThreadPoolExecutor
    kw: Dict[str, Any] = {"max_workers": workers}
    if use_proc: kw.update(mp_context=multiprocessing.get_context("spawn"), initializer=_w_init, initargs=(resolved,))
    run_fn = _w_run if use_proc else (lambda a: (a[0], Renderer().render(*scene_fn(a[0], a[1], a[0]/a[2]))))
    print(f"[Bobble3D] Rendering {total_frames} frames ({w}x{h}@{fps}fps) via asyncio + {workers}x {'Process' if use_proc else 'Thread'}Pool...")
    with ex_cls(**kw) as pool:
        for st in range(0, total_frames, workers*6):
            for idx, im in await asyncio.gather(*[loop.run_in_executor(pool, run_fn, (i, total_frames, float(fps))) for i in range(st, min(total_frames, st+workers*6))]):
                out[idx] = im
    vw = cv2.VideoWriter(output_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in out: vw.write(fr)
    vw.release()
    if storyboard_path:
        idxs = [int(round(i*(total_frames-1)/max(1, storyboard_count-1))) for i in range(storyboard_count)]
        cv2.imwrite(storyboard_path, make_storyboard([out[i] for i in idxs], [f"F{i:03d} ({i/fps:.1f}s)" for i in idxs]))
    dt = time.perf_counter() - t0
    print(f"[Bobble3D] Saved {output_mp4} in {dt:.2f}s ({total_frames/max(1e-3, dt):.1f} fps render speed)")
    return {"mp4": output_mp4, "storyboard": storyboard_path, "frames": total_frames, "seconds": dt}

# =============================================================================
# 8. CONCISE DEMO MOVIE: "THE MYSTERY CUBE"
# =============================================================================

_CAST: Optional[Dict[str, BobbleCharacter]] = None
def make_cast() -> Dict[str, BobbleCharacter]:
    global _CAST
    if _CAST is None:
        _CAST = {
            "leo":  BobbleCharacter(CharacterStyle("Leo",  0.37, (255,226,198), (52,115,185), (245,200,55), (45,70,120), shoe_color=(220,65,55), hair_style="tufts", has_freckles=True)),
            "maya": BobbleCharacter(CharacterStyle("Maya", 0.35, (240,195,160), (65,145,110), (225,78,128), (42,46,62), shoe_color=(250,240,90), hair_style="bob", has_headphones=True)),
            "sam":  BobbleCharacter(CharacterStyle("Sam",  0.36, (255,230,206), (72,118,76),  (68,178,120), (65,78,95), shoe_color=(60,130,225), hair_style="cap", body_style="chunky_tee", has_glasses=True)),
            "pip":  BobbleCharacter(CharacterStyle("Pip",  0.33, (215,165,128), (110,72,50),  (95,140,235), (48,52,65), shoe_color=(245,245,245), hair_style="beanie", cap_color=(245,165,45), body_style="pure_stick", has_bowtie=True, torso_height=0.45, leg_length=0.38)),
        }
    return _CAST

def build_demo_frame(frame_idx: int, total_frames: int, t: float) -> Tuple[Scene, Camera]:
    scene, c = Scene(), make_cast()
    leo, maya, sam, pip = c["leo"], c["maya"], c["sam"], c["pip"]
    for i, ch in enumerate((leo, maya, sam, pip)):
        cyc = (t + i*0.77) % 3.1; ch.pose.blink = math.sin(math.pi*cyc/0.14) if cyc < 0.14 else 0.0

    if t < 6.5:
        World.living_room(scene, t); u = clamp(t/6.5, 0, 1)
        cam = Camera.orbit((0.15,1.05,-0.3), lerp(5.4,4.3,Ease.smooth(u)), lerp(1.1,0.8,u), lerp(-0.35,0.42,Ease.cubic(u)))
        leo.at(-1.35,0,0.35,1.15).idle(t,0).emote("talking" if t<2.2 else ("surprised" if t<4.5 else "grin"), "exclaim" if 2.2<=t<4.5 else ("sparkle" if t>=4.5 else ""), talk_t=t*14)
        if t >= 4.5: leo.wave(t,"right"); scene.add(SpeechBubble3D(vec3(-1.35,1.92,0.35), "Let's take it outside!"))
        elif t < 2.2: scene.add(SpeechBubble3D(vec3(-1.35,1.92,0.35), "Whoa... what IS that?!"))
        maya.at(1.55,0,0.45,-1.25).idle(t,1.2).emote("surprised" if t<3 else "talking", "sparkle" if t>=3 else "", talk_t=t*15)
        if 2.3 <= t < 4.4: scene.add(SpeechBubble3D(vec3(1.55,1.88,0.45), "It's glowing!!"))
        sam.at(-0.35,0,-1.15,0.25).idle(t,2.3).emote("smirk" if t<3.5 else "wink")
        pip.at(0.95,abs(math.sin(t*5))*0.22,-0.95,-0.55).emote("grin","music"); pip.pose.l_arm_r = pip.pose.r_arm_r = 1.6 + 0.3*math.sin(t*10)
    else:
        lt = t - 6.5; World.park(scene, lt)
        if lt < 3.8:
            rx = lerp(-6.5, 0.8, Ease.smooth(lt/3.8)); cam = Camera(vec3(rx+3.2,1.9,5.6), vec3(rx-0.5,1.0,1.2))
            for ch,dx,dz,spd,ex,fx in ((leo,.6,1.2,1.1,"grin","sparkle"),(maya,-.4,1.8,1.05,"happy",""),(sam,-1.4,.9,.95,"talking",""),(pip,-2.2,1.6,1.2,"grin","music")):
                ch.at(rx+dx,0,dz,math.pi*0.5).walk(lt*11*spd,1.15).emote(ex,fx,talk_t=lt*14); ch.pose.head_yaw = -0.65
            if 0.6 < lt < 3.2: scene.add(SpeechBubble3D(vec3(rx-1.2,1.95,0.9), "Best day ever!!"))
        else:
            ct = (lt-3.8)/3.7; cam = Camera.orbit((0.4,1.05,0.8), lerp(5.8,4.4,Ease.smooth(ct)), lerp(1.05,0.6,ct), lerp(0.28,-0.22,Ease.cubic(ct)))
            leo.at(-0.75,abs(math.sin(lt*6))*0.14,1.0,0.25).idle(lt).emote("grin","sparkle"); leo.pose.r_arm_r, leo.pose.r_elbow = 2.6, 0.2
            scene.add(Mesh.box(0.32,0.32,0.32,(95,245,255),unlit=True,outline=True).transformed((-1.32,1.78+0.10*math.sin(lt*5),1.25),euler_yxz(lt*2.5,lt*1.4,0.3)))
            maya.at(0.25,0,0.65,-0.10).idle(lt,0.8).wave(lt,"left").emote("wink","music")
            sam.at(1.25,0,0.85,-0.30).idle(lt,1.6).emote("smirk"); sam.pose.l_arm_r = sam.pose.r_arm_r = 0.8
            pip.at(2.15,abs(math.sin(lt*7.5))*0.26,1.1,-0.45).emote("talking","sparkle",talk_t=lt*16); pip.pose.l_arm_r = pip.pose.r_arm_r = 2.2
            if lt > 4.6: scene.add(SpeechBubble3D(vec3(0.25,2.02,0.65), "Bobble3D Rocks!!"))

    for ch in (leo, maya, sam, pip): scene.add(ch)
    return scene, cam

if __name__ == "__main__":
    asyncio.run(render_video_async(build_demo_frame, "bobble3d_showcase.mp4", 336, 24, storyboard_path="bobble3d_storyboard.png"))
