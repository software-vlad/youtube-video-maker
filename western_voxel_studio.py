"""
================================================================================
MICRO-VOXEL WESTERN CINEMATIC ENGINE & PNG RENDERER (ALL-IN-ONE)
================================================================================
Dependencies: python >= 3.8, numpy, opencv-python
Features:
  - 15-20x finer micro-voxels than standard Minecraft blocks (~6.7cm voxels).
  - Pure-NumPy accelerated Chebyshev Distance Field for fast box-skipping raymarching.
  - Multi-part articulated rigid DDA raytracer for characters, horses, doors & props.
  - Screen-Space Ambient Occlusion (SSAO), sun contact shadows & warm point lights.
  - Micro-voxel cube edge beveling, specular glints, downsampled bloom & ACES tone mapping.
  - Procedural sunset atmosphere: layered voxel clouds, horizon mist & stepped mesas.
  - Full 64s / 6-Act choreography with smooth cinematic camera motions.
  - Strictly outputs lossless PNG images (hero stills, contact sheet, or frame sequences).
================================================================================
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import argparse
from multiprocessing import Pool
import numpy as np
import cv2


# ==============================================================================
# SECTION 1: PALETTE, MATERIALS & PURE-NUMPY MATH
# ==============================================================================

def build_palette():
    pal = np.zeros((256, 3), dtype=np.float32)
    em = np.zeros(256, dtype=np.float32)
    spec = np.zeros(256, dtype=np.float32)

    def set_col(idx, rgb, emit=0.0, sp=0.0):
        pal[idx] = np.array(rgb, dtype=np.float32) ** 2.2
        em[idx] = emit
        spec[idx] = sp

    # 1..6: Desert Sand / Dusty Road / Ruts
    set_col(1, (0.64, 0.43, 0.25))
    set_col(2, (0.59, 0.39, 0.22))
    set_col(3, (0.68, 0.46, 0.27))
    set_col(4, (0.53, 0.34, 0.19))  # Road rut / compacted dust
    set_col(5, (0.48, 0.30, 0.17))  # Deeper wheel track
    set_col(6, (0.72, 0.51, 0.31))  # Sunlit sand crest

    # 7..12: Red Mesa Sandstone & Rocks
    set_col(7, (0.62, 0.26, 0.15))
    set_col(8, (0.54, 0.21, 0.12))
    set_col(9, (0.70, 0.33, 0.18))
    set_col(10, (0.44, 0.18, 0.11))
    set_col(11, (0.74, 0.41, 0.22))
    set_col(12, (0.38, 0.24, 0.18))  # Dark rock pebble

    # 13..20: Timber / Weathered Wood / Planks
    set_col(13, (0.44, 0.27, 0.14))  # Warm cedar
    set_col(14, (0.38, 0.23, 0.12))  # Mid pine
    set_col(15, (0.49, 0.31, 0.17))  # Sunlit board
    set_col(16, (0.31, 0.18, 0.09))  # Dark oak / beam
    set_col(17, (0.24, 0.13, 0.07))  # Deep walnut trim
    set_col(18, (0.55, 0.38, 0.22))  # Bleached boardwalk plank
    set_col(19, (0.47, 0.32, 0.18))  # Boardwalk plank 2
    set_col(20, (0.36, 0.16, 0.08))  # Mahogany saloon bar / door

    # 21..24: Roof Shingles & Brick Chimney
    set_col(21, (0.26, 0.20, 0.17))
    set_col(22, (0.22, 0.17, 0.14))
    set_col(23, (0.31, 0.24, 0.19))
    set_col(24, (0.52, 0.21, 0.14))  # Chimney brick

    # 25..28: Iron / Steel / Gunmetal
    set_col(25, (0.15, 0.15, 0.17), sp=0.45)
    set_col(26, (0.25, 0.26, 0.29), sp=0.60)
    set_col(27, (0.10, 0.10, 0.11), sp=0.30)
    set_col(28, (0.38, 0.40, 0.44), sp=0.75)

    # 29..32: Brass / Gold
    set_col(29, (0.95, 0.75, 0.22), sp=0.85)  # Gold badge / buckle
    set_col(30, (0.76, 0.56, 0.16), sp=0.75)  # Aged brass

    # 33..38: Emissive Lights & Glowing Windows
    set_col(33, (1.00, 0.85, 0.45), emit=3.6)  # Lantern flame core
    set_col(34, (1.00, 0.68, 0.24), emit=2.2)  # Warm glowing saloon window
    set_col(35, (0.96, 0.56, 0.18), emit=1.5)  # Soft amber upper window
    set_col(36, (1.00, 0.78, 0.38), emit=2.6)  # Chandelier warm glow
    set_col(37, (0.98, 0.46, 0.14), emit=1.8)  # Lantern outer glass

    # 39..42: Desert Flora
    set_col(39, (0.23, 0.43, 0.17))  # Saguaro green
    set_col(40, (0.17, 0.34, 0.13))  # Saguaro rib shadow
    set_col(41, (0.34, 0.41, 0.22))  # Sagebrush
    set_col(42, (0.54, 0.41, 0.22))  # Tumbleweed dry twigs

    # 43..46: Water & Wet Wood
    set_col(43, (0.22, 0.48, 0.58), sp=0.90)  # Trough water
    set_col(44, (0.30, 0.58, 0.66), sp=0.95)  # Water ripple highlight
    set_col(45, (0.22, 0.12, 0.06))           # Wet dark trough wood

    # 47..52: Canvas & Leather
    set_col(47, (0.86, 0.80, 0.68))           # Wagon canvas light
    set_col(48, (0.76, 0.69, 0.56))           # Wagon canvas rib shadow
    set_col(49, (0.42, 0.21, 0.09), sp=0.20)  # Saddle leather
    set_col(50, (0.26, 0.13, 0.06), sp=0.20)  # Dark boot leather
    set_col(51, (0.58, 0.35, 0.18))           # Tan leather / chaps
    set_col(52, (0.72, 0.56, 0.36))           # Rope / straw

    # 53..65 & 93..94: Character Clothing, Skin, Hair
    set_col(53, (0.82, 0.60, 0.45))  # Skin sunlit
    set_col(54, (0.70, 0.48, 0.35))  # Skin shaded
    set_col(55, (0.09, 0.07, 0.06))  # Eyes / dark pupils
    set_col(56, (0.18, 0.11, 0.07))  # Dark brown hair / mustache
    set_col(57, (0.75, 0.72, 0.68))  # Grey-white hair / mustache (Gus)
    set_col(58, (0.75, 0.14, 0.11))  # Crimson bandana / red accent
    set_col(59, (0.18, 0.48, 0.54))  # Turquoise shirt (Clara)
    set_col(60, (0.15, 0.15, 0.18))  # Charcoal frock coat (Sheriff)
    set_col(61, (0.18, 0.25, 0.40))  # Denim jeans
    set_col(62, (0.72, 0.25, 0.12))  # Rusty duster / poncho (Outlaw Red)
    set_col(63, (0.84, 0.74, 0.56))  # Cream Stetson / shirt
    set_col(64, (0.22, 0.17, 0.13))  # Dark brown Stetson
    set_col(65, (0.90, 0.88, 0.84))  # White apron / shirt (Gus)
    set_col(93, (0.64, 0.62, 0.59))  # Light grey Stetson (Red)
    set_col(94, (0.12, 0.11, 0.12))  # Black vest / bowler hat / bandana

    # 66..78: Horse Coats & Markings
    set_col(66, (0.44, 0.18, 0.08), sp=0.25)  # Chestnut coat
    set_col(67, (0.36, 0.14, 0.06), sp=0.20)  # Chestnut muscle shade
    set_col(68, (0.52, 0.23, 0.11), sp=0.30)  # Chestnut highlight
    set_col(69, (0.10, 0.08, 0.07))           # Black mane/tail/hoof
    set_col(70, (0.92, 0.90, 0.86))           # White blaze / socks
    set_col(71, (0.76, 0.54, 0.24), sp=0.25)  # Palomino gold coat
    set_col(72, (0.66, 0.45, 0.18), sp=0.20)  # Palomino shade
    set_col(73, (0.85, 0.65, 0.33), sp=0.30)  # Palomino highlight
    set_col(74, (0.92, 0.85, 0.66))           # Flaxen cream mane/tail
    set_col(75, (0.78, 0.76, 0.74), sp=0.20)  # Pinto white/grey coat
    set_col(76, (0.58, 0.56, 0.55), sp=0.20)  # Pinto dapple grey
    set_col(77, (0.30, 0.22, 0.16), sp=0.20)  # Pinto brown patches
    set_col(78, (0.18, 0.16, 0.15), sp=0.15)  # Hooves dark grey

    # 86..92: Saloon Signs, Bottles, Dust/Smoke
    set_col(86, (0.95, 0.86, 0.64), sp=0.20)  # Cream-gold SALOON lettering
    set_col(87, (0.12, 0.56, 0.24), sp=0.70)  # Emerald bottle
    set_col(88, (0.72, 0.12, 0.14), sp=0.70)  # Ruby bottle / curtain
    set_col(89, (0.86, 0.54, 0.14), sp=0.70)  # Whiskey amber bottle
    set_col(90, (0.85, 0.82, 0.78))           # Chimney smoke / paper poster
    set_col(91, (0.72, 0.54, 0.36))           # Hoof dust cloud
    set_col(92, (0.28, 0.26, 0.28))           # Window frame / glass accent

    return pal, em, spec


def build_cheb_pure_numpy(grid):
    """Computes safe 3D Chebyshev jumping radius using a 6-pass separable L1 transform."""
    SX, SY, SZ = grid.shape
    d = np.where(grid > 0, 0, 500).astype(np.int16)
    for x in range(1, SX):
        np.minimum(d[x], d[x - 1] + 1, out=d[x])
    for x in range(SX - 2, -1, -1):
        np.minimum(d[x], d[x + 1] + 1, out=d[x])
    for y in range(1, SY):
        np.minimum(d[:, y], d[:, y - 1] + 1, out=d[:, y])
    for y in range(SY - 2, -1, -1):
        np.minimum(d[:, y], d[:, y + 1] + 1, out=d[:, y])
    for z in range(1, SZ):
        np.minimum(d[:, :, z], d[:, :, z - 1] + 1, out=d[:, :, z])
    for z in range(SZ - 2, -1, -1):
        np.minimum(d[:, :, z], d[:, :, z + 1] + 1, out=d[:, :, z])
    return np.clip((d - 1) // 3 + 1, 0, 255).astype(np.uint8)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def fill_ellipsoid(g, cx, cy, cz, rx, ry, rz, val):
    LX, LY, LZ = g.shape
    x = np.arange(LX, dtype=np.float32)[:, None, None]
    y = np.arange(LY, dtype=np.float32)[None, :, None]
    z = np.arange(LZ, dtype=np.float32)[None, None, :]
    m = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 <= 1.0
    g[m] = val


def fill_box(g, x0, x1, y0, y1, z0, z1, val):
    LX, LY, LZ = g.shape
    x0c, x1c = max(0, int(x0)), min(LX, int(x1))
    y0c, y1c = max(0, int(y0)), min(LY, int(y1))
    z0c, z1c = max(0, int(z0)), min(LZ, int(z1))
    if x1c > x0c and y1c > y0c and z1c > z0c:
        g[x0c:x1c, y0c:y1c, z0c:z1c] = val


# ==============================================================================
# SECTION 2: CORE VOXEL RENDERER PIPELINE
# ==============================================================================

class VoxelRenderer:
    def __init__(self, grid, cheb=None, pal=None, em=None, spec=None):
        self.grid = np.ascontiguousarray(grid)
        self.SX, self.SY, self.SZ = self.grid.shape
        self.cheb = np.ascontiguousarray(cheb) if cheb is not None else build_cheb_pure_numpy(self.grid)
        self.grid_f = self.grid.ravel()
        self.cheb_f = self.cheb.ravel()
        self.STRIDE_X = self.SY * self.SZ
        self.STRIDE_Y = self.SZ
        if pal is None:
            self.pal, self.em, self.spec = build_palette()
        else:
            self.pal, self.em, self.spec = pal, em, spec

    def _build_rays(self, W, H, cam_pos, cam_look, fov):
        fwd = cam_look - cam_pos
        fwd = fwd / np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(fwd, world_up)
        if np.linalg.norm(right) < 1e-5:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)
        s = np.tan(np.deg2rad(fov * 0.5))

        u = (np.arange(W, dtype=np.float32) + 0.5) / W * 2.0 - 1.0
        v = (np.arange(H, dtype=np.float32) + 0.5) / H * 2.0 - 1.0
        uu, vv = np.meshgrid(u * (W / H), -v)
        rd = fwd[None, None, :] + (uu[:, :, None] * right[None, None, :] + vv[:, :, None] * up[None, None, :]) * s
        rd = rd / np.linalg.norm(rd, axis=2, keepdims=True)
        rd = np.where(np.abs(rd) < 1e-6, 1e-6, rd)
        return rd.reshape(-1, 3), fwd, right, up, s

    def _march_static(self, cam_pos, rd_f, t_init=None, max_steps=72):
        N = rd_f.shape[0]
        SX, SY, SZ = self.SX, self.SY, self.SZ
        dx, dy, dz = rd_f[:, 0], rd_f[:, 1], rd_f[:, 2]
        idx, idy, idz = 1.0 / dx, 1.0 / dy, 1.0 / dz

        t0x = (0.0 - cam_pos[0]) * idx; t1x = (SX - cam_pos[0]) * idx
        t0y = (0.0 - cam_pos[1]) * idy; t1y = (SY - cam_pos[1]) * idy
        t0z = (0.0 - cam_pos[2]) * idz; t1z = (SZ - cam_pos[2]) * idz
        tmin = np.maximum(np.maximum(np.minimum(t0x, t1x), np.minimum(t0y, t1y)), np.minimum(t0z, t1z))
        tmax = np.minimum(np.minimum(np.maximum(t0x, t1x), np.maximum(t0y, t1y)), np.maximum(t0z, t1z))
        if t_init is not None:
            tmin = np.maximum(tmin, t_init)

        valid = tmax > np.maximum(tmin, 0.0)
        active = np.flatnonzero(valid).astype(np.int32)
        t = np.maximum(tmin[active], 0.0) + 1e-4
        tmax_a = tmax[active]

        hit_val = np.zeros(N, dtype=np.uint8)
        hit_t = np.full(N, 1e9, dtype=np.float32)
        hit_ix = np.zeros(N, dtype=np.int32)
        hit_iy = np.zeros(N, dtype=np.int32)
        hit_iz = np.zeros(N, dtype=np.int32)

        STRIDE_X, STRIDE_Y = self.STRIDE_X, self.STRIDE_Y
        grid_f, cheb_f = self.grid_f, self.cheb_f

        adx, ady, adz = dx[active], dy[active], dz[active]
        aidx, aidy, aidz = idx[active], idy[active], idz[active]
        sx_pos, sy_pos, sz_pos = adx > 0, ady > 0, adz > 0
        px = cam_pos[0] + t * adx
        py = cam_pos[1] + t * ady
        pz = cam_pos[2] + t * adz

        steps = 0
        while len(active) > 0 and steps < max_steps:
            steps += 1
            ix = px.astype(np.int32)
            iy = py.astype(np.int32)
            iz = pz.astype(np.int32)
            inb = (t < tmax_a) & (ix >= 0) & (ix < SX) & (iy >= 0) & (iy < SY) & (iz >= 0) & (iz < SZ)
            if not np.all(inb):
                active = active[inb]
                if len(active) == 0:
                    break
                t, tmax_a = t[inb], tmax_a[inb]
                px, py, pz = px[inb], py[inb], pz[inb]
                ix, iy, iz = ix[inb], iy[inb], iz[inb]
                adx, ady, adz = adx[inb], ady[inb], adz[inb]
                aidx, aidy, aidz = aidx[inb], aidy[inb], aidz[inb]
                sx_pos, sy_pos, sz_pos = sx_pos[inb], sy_pos[inb], sz_pos[inb]

            lin = ix * STRIDE_X + iy * STRIDE_Y + iz
            val = grid_f[lin]
            hit = val > 0
            if np.any(hit):
                ha = active[hit]
                hit_val[ha] = val[hit]
                hit_t[ha] = t[hit]
                hit_ix[ha], hit_iy[ha], hit_iz[ha] = ix[hit], iy[hit], iz[hit]
                keep = ~hit
                active = active[keep]
                if len(active) == 0:
                    break
                t, tmax_a = t[keep], tmax_a[keep]
                px, py, pz = px[keep], py[keep], pz[keep]
                ix, iy, iz = ix[keep], iy[keep], iz[keep]
                adx, ady, adz = adx[keep], ady[keep], adz[keep]
                aidx, aidy, aidz = aidx[keep], aidy[keep], aidz[keep]
                sx_pos, sy_pos, sz_pos = sx_pos[keep], sy_pos[keep], sz_pos[keep]
                lin = lin[keep]

            D = cheb_f[lin].astype(np.int32) - 1
            bx = np.where(sx_pos, ix + 1 + D, ix - D)
            by = np.where(sy_pos, iy + 1 + D, iy - D)
            bz = np.where(sz_pos, iz + 1 + D, iz - D)
            dt = np.minimum(np.minimum((bx - px) * aidx, (by - py) * aidy), (bz - pz) * aidz) + 5e-4
            dt = np.maximum(dt, 0.012)
            t += dt
            px += dt * adx
            py += dt * ady
            pz += dt * adz

        return hit_val, hit_t, hit_ix, hit_iy, hit_iz

    def _trace_part(self, part_g, world_pos, rot_mat, scale, pivot,
                    W, H, cam_pos, fwd, right, up, s, rd_f,
                    hv, ht, normals, pos_world, uv_face):
        LX, LY, LZ = part_g.shape
        corners = np.array([[x, y, z] for x in (0, LX) for y in (0, LY) for z in (0, LZ)], dtype=np.float32)
        w_corners = ((corners - pivot[None, :]) * scale) @ rot_mat.T + world_pos[None, :]
        rel = w_corners - cam_pos[None, :]
        cz = rel @ fwd
        if np.max(cz) <= 0.15:
            return
        cx = rel @ right
        cy = rel @ up
        cz_safe = np.maximum(cz, 0.15)
        sx = (cx / cz_safe / s / (W / H) * 0.5 + 0.5) * W
        sy = (-cy / cz_safe / s * 0.5 + 0.5) * H
        x0 = max(0, int(np.floor(sx.min())) - 2)
        x1 = min(W, int(np.ceil(sx.max())) + 2)
        y0 = max(0, int(np.floor(sy.min())) - 2)
        y1 = min(H, int(np.ceil(sy.max())) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        ys, xs = np.mgrid[y0:y1, x0:x1]
        pix = (ys * W + xs).ravel()
        rd_sub = rd_f[pix]

        ro_loc = (rot_mat.T @ (cam_pos - world_pos)) / scale + pivot
        rd_loc = rd_sub @ rot_mat
        rd_loc = np.where(np.abs(rd_loc) < 1e-6, 1e-6, rd_loc)
        inv_l = 1.0 / rd_loc

        t0x = (0.0 - ro_loc[0]) * inv_l[:, 0]; t1x = (LX - ro_loc[0]) * inv_l[:, 0]
        t0y = (0.0 - ro_loc[1]) * inv_l[:, 1]; t1y = (LY - ro_loc[1]) * inv_l[:, 1]
        t0z = (0.0 - ro_loc[2]) * inv_l[:, 2]; t1z = (LZ - ro_loc[2]) * inv_l[:, 2]
        tmin = np.maximum(np.maximum(np.minimum(t0x, t1x), np.minimum(t0y, t1y)), np.minimum(t0z, t1z))
        tmax = np.minimum(np.minimum(np.maximum(t0x, t1x), np.maximum(t0y, t1y)), np.maximum(t0z, t1z))

        ok = (tmax > np.maximum(tmin, 0.0)) & (np.maximum(tmin, 0.0) * scale < ht[pix])
        act = np.flatnonzero(ok)
        if len(act) == 0:
            return

        t_cur = np.maximum(tmin[act], 0.0) + 1e-4
        rl, il = rd_loc[act], inv_l[act]
        p = ro_loc[None, :] + t_cur[:, None] * rl
        ix = np.clip(np.floor(p[:, 0]).astype(np.int32), 0, LX - 1)
        iy = np.clip(np.floor(p[:, 1]).astype(np.int32), 0, LY - 1)
        iz = np.clip(np.floor(p[:, 2]).astype(np.int32), 0, LZ - 1)

        step_x = np.where(rl[:, 0] > 0, 1, -1)
        step_y = np.where(rl[:, 1] > 0, 1, -1)
        step_z = np.where(rl[:, 2] > 0, 1, -1)

        tmx = (ix + (rl[:, 0] > 0) - ro_loc[0]) * il[:, 0]
        tmy = (iy + (rl[:, 1] > 0) - ro_loc[1]) * il[:, 1]
        tmz = (iz + (rl[:, 2] > 0) - ro_loc[2]) * il[:, 2]
        tdx, tdy, tdz = np.abs(il[:, 0]), np.abs(il[:, 1]), np.abs(il[:, 2])

        tx_in0 = (ix + (rl[:, 0] < 0) - ro_loc[0]) * il[:, 0]
        ty_in0 = (iy + (rl[:, 1] < 0) - ro_loc[1]) * il[:, 1]
        tz_in0 = (iz + (rl[:, 2] < 0) - ro_loc[2]) * il[:, 2]
        last_ax = np.where((tx_in0 >= ty_in0) & (tx_in0 >= tz_in0), 0, np.where(ty_in0 >= tz_in0, 1, 2))

        for _ in range(LX + LY + LZ + 2):
            if len(act) == 0:
                break
            inb = (ix >= 0) & (ix < LX) & (iy >= 0) & (iy < LY) & (iz >= 0) & (iz < LZ)
            if not np.all(inb):
                act = act[inb]
                if len(act) == 0:
                    break
                ix, iy, iz = ix[inb], iy[inb], iz[inb]
                tmx, tmy, tmz = tmx[inb], tmy[inb], tmz[inb]
                tdx, tdy, tdz = tdx[inb], tdy[inb], tdz[inb]
                step_x, step_y, step_z = step_x[inb], step_y[inb], step_z[inb]
                rl, il, last_ax = rl[inb], il[inb], last_ax[inb]

            vals = part_g[ix, iy, iz]
            hits = vals > 0
            if np.any(hits):
                p_hit = pix[act[hits]]
                ix_h, iy_h, iz_h = ix[hits], iy[hits], iz[hits]
                rl_h, il_h, ax_h = rl[hits], il[hits], last_ax[hits]

                tx_e = (ix_h + (rl_h[:, 0] < 0) - ro_loc[0]) * il_h[:, 0]
                ty_e = (iy_h + (rl_h[:, 1] < 0) - ro_loc[1]) * il_h[:, 1]
                tz_e = (iz_h + (rl_h[:, 2] < 0) - ro_loc[2]) * il_h[:, 2]
                t_loc = np.maximum(np.maximum(tx_e, ty_e), tz_e)
                t_w = np.maximum(t_loc, 0.0) * scale

                closer = t_w < ht[p_hit]
                if np.any(closer):
                    ph_c = p_hit[closer]
                    ht[ph_c] = t_w[closer]
                    hv[ph_c] = vals[hits][closer]
                    pos_world[ph_c] = cam_pos[None, :] + t_w[closer, None] * rd_f[ph_c]

                    nl = np.zeros((np.sum(closer), 3), dtype=np.float32)
                    ax_c, rl_c = ax_h[closer], rl_h[closer]
                    m0, m1, m2 = ax_c == 0, ax_c == 1, ax_c == 2
                    nl[m0, 0] = np.where(rl_c[m0, 0] > 0, -1.0, 1.0)
                    nl[m1, 1] = np.where(rl_c[m1, 1] > 0, -1.0, 1.0)
                    nl[m2, 2] = np.where(rl_c[m2, 2] > 0, -1.0, 1.0)
                    normals[ph_c] = nl @ rot_mat.T

                    p_l = ro_loc[None, :] + t_loc[closer, None] * rl_c
                    fx = p_l[:, 0] - ix_h[closer]
                    fy = p_l[:, 1] - iy_h[closer]
                    fz = p_l[:, 2] - iz_h[closer]
                    uv_c = np.zeros((np.sum(closer), 2), dtype=np.float32)
                    uv_c[m0, 0] = fy[m0]; uv_c[m0, 1] = fz[m0]
                    uv_c[m1, 0] = fx[m1]; uv_c[m1, 1] = fz[m1]
                    uv_c[m2, 0] = fx[m2]; uv_c[m2, 1] = fy[m2]
                    uv_face[ph_c] = np.clip(uv_c, 0.0, 1.0)

                keep = ~hits
                act = act[keep]
                if len(act) == 0:
                    break
                ix, iy, iz = ix[keep], iy[keep], iz[keep]
                tmx, tmy, tmz = tmx[keep], tmy[keep], tmz[keep]
                tdx, tdy, tdz = tdx[keep], tdy[keep], tdz[keep]
                step_x, step_y, step_z = step_x[keep], step_y[keep], step_z[keep]
                rl, il, last_ax = rl[keep], il[keep], last_ax[keep]

            mx_lt_my = tmx < tmy
            min_xy = np.where(mx_lt_my, tmx, tmy)
            z_min = tmz < min_xy
            x_min = (~z_min) & mx_lt_my
            y_min = (~z_min) & (~mx_lt_my)
            ix = np.where(x_min, ix + step_x, ix)
            iy = np.where(y_min, iy + step_y, iy)
            iz = np.where(z_min, iz + step_z, iz)
            tmx = np.where(x_min, tmx + tdx, tmx)
            tmy = np.where(y_min, tmy + tdy, tmy)
            tmz = np.where(z_min, tmz + tdz, tmz)
            last_ax = np.where(x_min, 0, np.where(y_min, 1, 2))

    def _march_shadow(self, origins, sun_dir, shadow_spheres=None, max_steps=68):
        M = origins.shape[0]
        lit = np.ones(M, dtype=np.float32)

        if shadow_spheres:
            for sc, sr2 in shadow_spheres:
                oc = sc[None, :] - origins
                proj = oc @ sun_dir
                m_front = proj > (np.sqrt(sr2) + 0.65)
                if np.any(m_front):
                    oc_f = oc[m_front]
                    proj_f = proj[m_front]
                    d2 = np.sum(oc_f * oc_f, axis=1) - proj_f * proj_f
                    hit_s = d2 < sr2
                    if np.any(hit_s):
                        idx_f = np.flatnonzero(m_front)[hit_s]
                        lit[idx_f] = 0.0

        active = np.flatnonzero(lit > 0.5).astype(np.int32)
        if len(active) == 0:
            return lit

        SX, SY, SZ = self.SX, self.SY, self.SZ
        dx, dy, dz = sun_dir[0], sun_dir[1], sun_dir[2]
        if abs(dx) < 1e-6: dx = 1e-6
        if abs(dy) < 1e-6: dy = 1e-6
        if abs(dz) < 1e-6: dz = 1e-6
        idx, idy, idz = 1.0 / dx, 1.0 / dy, 1.0 / dz
        sx_pos, sy_pos, sz_pos = dx > 0, dy > 0, dz > 0

        px = origins[active, 0].copy()
        py = origins[active, 1].copy()
        pz = origins[active, 2].copy()

        STRIDE_X, STRIDE_Y = self.STRIDE_X, self.STRIDE_Y
        grid_f, cheb_f = self.grid_f, self.cheb_f

        steps = 0
        while len(active) > 0 and steps < max_steps:
            steps += 1
            ix = px.astype(np.int32)
            iy = py.astype(np.int32)
            iz = pz.astype(np.int32)
            inb = (ix >= 0) & (ix < SX) & (iy >= 0) & (iy < SY) & (iz >= 0) & (iz < SZ)
            if not np.all(inb):
                active = active[inb]
                if len(active) == 0:
                    break
                px, py, pz = px[inb], py[inb], pz[inb]
                ix, iy, iz = ix[inb], iy[inb], iz[inb]

            lin = ix * STRIDE_X + iy * STRIDE_Y + iz
            hit = grid_f[lin] > 0
            if np.any(hit):
                lit[active[hit]] = 0.0
                keep = ~hit
                active = active[keep]
                if len(active) == 0:
                    break
                px, py, pz = px[keep], py[keep], pz[keep]
                ix, iy, iz = ix[keep], iy[keep], iz[keep]
                lin = lin[keep]

            D = cheb_f[lin].astype(np.int32) - 1
            bx = ix + 1 + D if sx_pos else ix - D
            by = iy + 1 + D if sy_pos else iy - D
            bz = iz + 1 + D if sz_pos else iz - D
            dt = np.minimum(np.minimum((bx - px) * idx, (by - py) * idy), (bz - pz) * idz) + 5e-4
            dt = np.maximum(dt, 0.015)
            px += dt * dx
            py += dt * dy
            pz += dt * dz
        return lit

    def render(self, W, H, cam_pos, cam_look, fov=50.0,
               dynamic_parts=None, shadow_spheres=None,
               point_lights=None, sun_dir=None, sun_warmth=1.0,
               dust_motes=None, ground_z=8.0, use_pyramid=True):
        cam_pos = np.asarray(cam_pos, dtype=np.float32)
        cam_look = np.asarray(cam_look, dtype=np.float32)
        if sun_dir is None:
            sun_dir = np.array([-0.72, -0.42, 0.54], dtype=np.float32)
        sun_dir = np.asarray(sun_dir, dtype=np.float32)
        sun_dir = sun_dir / np.linalg.norm(sun_dir)

        # 1. Primary static raymarch (with 1/4-res depth pyramid prepass)
        t_init = None
        if use_pyramid and W >= 320:
            w1, h1 = max(1, W // 4), max(1, H // 4)
            rd1, _, _, _, _ = self._build_rays(w1, h1, cam_pos, cam_look, fov)
            hv1, ht1, _, _, _ = self._march_static(cam_pos, rd1, max_steps=72)
            ht1_2d = np.where(hv1 > 0, ht1, 1e9).reshape(h1, w1)
            t_min_2d = cv2.erode(ht1_2d, np.ones((3, 3), np.uint8)) - 4.5
            t_start = np.where(t_min_2d > 1e8, 1e9, np.maximum(t_min_2d, 0.0))
            t_init = cv2.resize(t_start, (W, H), interpolation=cv2.INTER_NEAREST).ravel()

        rd_f, fwd, right, up, s = self._build_rays(W, H, cam_pos, cam_look, fov)
        hv, ht, hix, hiy, hiz = self._march_static(cam_pos, rd_f, t_init=t_init, max_steps=72)

        N = W * H
        normals = np.zeros((N, 3), dtype=np.float32)
        pos_world = np.zeros((N, 3), dtype=np.float32)
        uv_face = np.zeros((N, 2), dtype=np.float32)

        hit_mask = hv > 0
        hm_idx = np.flatnonzero(hit_mask)
        if len(hm_idx) > 0:
            d_h = rd_f[hm_idx]
            ix_h, iy_h, iz_h = hix[hm_idx], hiy[hm_idx], hiz[hm_idx]
            tx_in = (ix_h + (d_h[:, 0] < 0) - cam_pos[0]) / d_h[:, 0]
            ty_in = (iy_h + (d_h[:, 1] < 0) - cam_pos[1]) / d_h[:, 1]
            tz_in = (iz_h + (d_h[:, 2] < 0) - cam_pos[2]) / d_h[:, 2]
            t_ex = np.maximum(np.maximum(tx_in, ty_in), tz_in)
            ht[hm_idx] = t_ex
            p_ex = cam_pos[None, :] + t_ex[:, None] * d_h
            pos_world[hm_idx] = p_ex

            is_x = (tx_in >= ty_in) & (tx_in >= tz_in)
            is_y = (~is_x) & (ty_in >= tz_in)
            is_z = (~is_x) & (~is_y)
            n_h = np.zeros_like(d_h)
            n_h[is_x, 0] = np.where(d_h[is_x, 0] > 0, -1.0, 1.0)
            n_h[is_y, 1] = np.where(d_h[is_y, 1] > 0, -1.0, 1.0)
            n_h[is_z, 2] = np.where(d_h[is_z, 2] > 0, -1.0, 1.0)
            normals[hm_idx] = n_h

            fx = p_ex[:, 0] - ix_h
            fy = p_ex[:, 1] - iy_h
            fz = p_ex[:, 2] - iz_h
            uv_h = np.zeros((len(hm_idx), 2), dtype=np.float32)
            uv_h[is_x, 0] = fy[is_x]; uv_h[is_x, 1] = fz[is_x]
            uv_h[is_y, 0] = fx[is_y]; uv_h[is_y, 1] = fz[is_y]
            uv_h[is_z, 0] = fx[is_z]; uv_h[is_z, 1] = fy[is_z]
            uv_face[hm_idx] = np.clip(uv_h, 0.0, 1.0)

        # 2. Trace dynamic articulated parts
        if dynamic_parts:
            for part_g, wpos, rmat, scale, piv in dynamic_parts:
                self._trace_part(part_g, wpos, rmat, scale, piv,
                                 W, H, cam_pos, fwd, right, up, s, rd_f,
                                 hv, ht, normals, pos_world, uv_face)

        # 3. Seamless infinite desert ground extension beyond town grid
        miss_idx = np.flatnonzero(hv == 0)
        ext_ground_mask = np.zeros(N, dtype=bool)
        if len(miss_idx) > 0:
            d_m = rd_f[miss_idx]
            g_hit = (d_m[:, 2] < -1e-4) & (cam_pos[2] > ground_z)
            if np.any(g_hit):
                g_pix = miss_idx[g_hit]
                t_g = (ground_z - cam_pos[2]) / d_m[g_hit, 2]
                ok_g = (t_g > 0.0) & (t_g < 1800.0)
                if np.any(ok_g):
                    gp = g_pix[ok_g]
                    tg = t_g[ok_g]
                    pg = cam_pos[None, :] + tg[:, None] * rd_f[gp]
                    gx = np.floor(pg[:, 0] * 0.45)
                    gy = np.floor(pg[:, 1] * 0.45)
                    wave = np.sin(gx * 0.09 + gy * 0.05) + 0.5 * np.cos(gx * 0.17 - gy * 0.13)
                    sand_id = np.where(wave > 0.55, 3, np.where(wave < -0.5, 2, 1))
                    hv[gp] = sand_id.astype(np.uint8)
                    ht[gp] = tg
                    pos_world[gp] = pg
                    normals[gp] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    uv_face[gp] = 0.5
                    ext_ground_mask[gp] = True

        [Ohit_all = hv > 0

        # 4. Sun Shadows
        lit_idx = np.flatnonzero(hit_all & (self.em[hv] == 0) & (~ext_ground_mask))
        shadow = np.ones(N, dtype=np.float32)
        if len(lit_idx) > 0:
            ndotl_s = np.sum(normals[lit_idx] * sun_dir[None, :], axis=1)
            need_shad = lit_idx[ndotl_s > 0.0]
            if len(need_shad) > 0:
                orig = pos_world[need_shad] + 0.16 * normals[need_shad]
                shadow[need_shad] = self._march_shadow(orig, sun_dir, shadow_spheres=shadow_spheres, max_steps=68)

        # 5. Screen-Space Ambient Occlusion (SSAO)
        depth_2d = np.where(hit_all, ht, 2000.0).reshape(H, W)
        ao = np.ones((H, W), dtype=np.float32)
        for rad, wt in ((2, 0.075), (5, 0.065)):
            d_pad = np.pad(depth_2d, rad, mode='edge')
            for dy, dx in ((-rad, 0), (rad, 0), (0, -rad), (0, rad)):
                d_s = d_pad[rad + dy:rad + dy + H, rad + dx:rad + dx + W]
                diff = depth_2d - d_s
                occ_tap = np.clip((diff - 0.35) / 2.8, 0.0, 1.0) * (diff < 7.0)
                ao -= occ_tap * wt
        ao = np.clip(ao, 0.42, 1.0).ravel()

        # 6. Surface Shading with micro-voxel edge beveling & emissive lighting
        rgb = np.zeros((N, 3), dtype=np.float32)
        if np.any(hit_all):
            hi = np.flatnonzero(hit_all)
            albedo = self.pal[hv[hi]]
            n = normals[hi]
            pw = pos_world[hi]
            uv = uv_face[hi]

            edge = np.minimum(np.minimum(uv[:, 0], 1.0 - uv[:, 0]), np.minimum(uv[:, 1], 1.0 - uv[:, 1]))
            bevel = 0.93 + 0.07 * np.clip(edge / 0.12, 0.0, 1.0)
            dist_fade = np.clip(1.0 - ht[hi] / 140.0, 0.0, 1.0)
            bevel = 1.0 - dist_fade * (1.0 - bevel)

            ndotl = np.maximum(np.sum(n * sun_dir[None, :], axis=1), 0.0)
            sun_col = np.array([1.95, 1.34 * sun_warmth, 0.78 * sun_warmth], dtype=np.float32)
            sky_up = 0.5 + 0.5 * n[:, 2]
            sky_col = (sky_up[:, None] * np.array([0.22, 0.30, 0.52], dtype=np.float32) +
                       (1.0 - sky_up[:, None]) * np.array([0.36, 0.21, 0.14], dtype=np.float32))

            sp_val = self.spec[hv[hi]]
            spec_term = np.zeros((len(hi), 3), dtype=np.float32)
            sp_mask = sp_val > 0.01
            if np.any(sp_mask):
                hvec = sun_dir[None, :] - rd_f[hi[sp_mask]]
                hvec = hvec / np.linalg.norm(hvec, axis=1, keepdims=True)
                ndoth = np.maximum(np.sum(n[sp_mask] * hvec, axis=1), 0.0)
                sp_pow = (ndoth ** 28) * sp_val[sp_mask] * shadow[hi[sp_mask]]
                spec_term[sp_mask] = sp_pow[:, None] * sun_col[None, :] * 0.85

            pl_accum = np.zeros((len(hi), 3), dtype=np.float32)
            if point_lights:
                for lx, ly, lz, lrad, lc in point_lights:
                    lv = np.array([lx, ly, lz], dtype=np.float32) - pw
                    d2 = np.sum(lv * lv, axis=1) + 4.0
                    d = np.sqrt(d2)
                    in_r = d < lrad
                    if np.any(in_r):
                        atten = ((1.0 - d[in_r] / lrad) ** 2) * (190.0 / d2[in_r])
                        pl_ndotl = np.maximum(np.sum(n[in_r] * (lv[in_r] / d[in_r, None]), axis=1), 0.18)
                        pl_accum[in_r] += (atten * pl_ndotl)[:, None] * np.array(lc, dtype=np.float32)

            direct = (ndotl * shadow[hi])[:, None] * sun_col[None, :]
            indirect = sky_col * 0.62 * ao[hi, None] + pl_accum
            em_v = self.em[hv[hi], None]

            col_h = albedo * (direct + indirect) * bevel[:, None] + spec_term + albedo * em_v

            fog_dist = np.maximum(ht[hi] - 75.0, 0.0)
            fog = 1.0 - np.exp(-fog_dist * 0.00105)
            sun_align = np.maximum(np.sum(rd_f[hi] * sun_dir[None, :], axis=1), 0.0) ** 6
            fog_col = (np.array([0.62, 0.34, 0.21], dtype=np.float32)[None, :] +
                       sun_align[:, None] * np.array([0.78, 0.42, 0.16], dtype=np.float32))
            rgb[hi] = col_h * (1.0 - fog[:, None]) + fog_col * fog[:, None]

        # 7. Sunset sky, procedural voxel clouds & stepped mesas
        sky_idx = np.flatnonzero(~hit_all)
        if len(sky_idx) > 0:
            d_s = rd_f[sky_idx]
            z_ang = np.clip(d_s[:, 2], -0.1, 1.0)
            t_sky = np.clip(z_ang * 2.1, 0.0, 1.0)[:, None]
            zenith = np.array([0.07, 0.14, 0.34], dtype=np.float32)
            mid_sky = np.array([0.46, 0.25, 0.30], dtype=np.float32)
            horizon = np.array([0.96, 0.48, 0.20], dtype=np.float32)
            sky_c = np.where(t_sky < 0.35,
                             horizon * (1.0 - t_sky / 0.35) + mid_sky * (t_sky / 0.35),
                             mid_sky * (1.0 - (t_sky - 0.35) / 0.65) + zenith * ((t_sky - 0.35) / 0.65))

            sun_g = np.maximum(np.sum(d_s * sun_dir[None, :], axis=1), 0.0)
            sky_c += (sun_g[:, None] ** 10) * np.array([1.1, 0.62, 0.24], dtype=np.float32)
            sky_c += (sun_g[:, None] ** 80) * np.array([1.6, 1.1, 0.6], dtype=np.float32)
            sky_c += (sun_g > 0.9965)[:, None] * np.array([3.5, 2.5, 1.4], dtype=np.float32)

            cloud_mask = (d_s[:, 2] > 0.065) & (d_s[:, 2] < 0.44)
            if np.any(cloud_mask):
                dc = d_s[cloud_mask]
                px_c = dc[:, 0] / (dc[:, 2] + 0.18)
                py_c = dc[:, 1] / (dc[:, 2] + 0.18)
                cu = np.floor(px_c * 9.0)
                cv = np.floor(py_c * 5.0)
                cn = (0.55 * np.sin(cu * 0.32 + 0.7) * np.cos(cv * 0.48 - 0.4) +
                      0.35 * np.cos((cu * 0.55 - cv * 0.35) + 1.1) +
                      0.22 * np.sin(cu * 0.95 + cv * 0.7))
                alt_env = np.exp(-((dc[:, 2] - 0.19) / 0.14) ** 2)
                is_cloud = (cn * alt_env) > 0.34
                if np.any(is_cloud):
                    idx_c = np.flatnonzero(cloud_mask)[is_cloud]
                    sun_cl = np.maximum(np.sum(d_s[idx_c] * sun_dir[None, :], axis=1), 0.0)
                    low_lit = np.clip(1.0 - (d_s[idx_c, 2] - 0.08) / 0.24, 0.0, 1.0)[:, None]
                    top_col = np.array([0.36, 0.20, 0.30], dtype=np.float32)[None, :]
                    bot_col = (np.array([0.92, 0.46, 0.22], dtype=np.float32)[None, :] +
                               (sun_cl[:, None] ** 3) * np.array([0.85, 0.48, 0.20], dtype=np.float32))
                    cl_col = top_col * (1.0 - low_lit) + bot_col * low_lit
                    density = np.clip(((cn[is_cloud] * alt_env[is_cloud]) - 0.34) * 2.4, 0.25, 0.88)[:, None]
                    sky_c[idx_c] = sky_c[idx_c] * (1.0 - density) + cl_col * density

            az = np.arctan2(d_s[:, 1], d_s[:, 0])
            horiz_mist = (np.array([0.62, 0.34, 0.21], dtype=np.float32)[None, :] +
                          (sun_g[:, None] ** 6) * np.array([0.78, 0.42, 0.16], dtype=np.float32))

            az_f = np.floor(az * 130.0) / 130.0
            far_h = 0.02 + 0.12 * np.clip(np.sin(az_f * 4.0 + 0.6) + 0.65 * np.cos(az_f * 9.0 + 1.2) + 0.35 * np.sin(az_f * 17.0), 0.0, 1.4)
            far_h = np.minimum(far_h, 0.125)
            far_h = np.floor(far_h * 70.0) / 70.0
            is_far = d_s[:, 2] < far_h
            h_blend_f = np.clip(d_s[:, 2] / 0.08, 0.0, 1.0)[:, None]
            far_rock = np.array([0.46, 0.24, 0.21], dtype=np.float32)[None, :] + (sun_g[:, None] ** 5) * np.array([0.42, 0.22, 0.12], dtype=np.float32)
            far_col = horiz_mist * (1.0 - 0.55 * h_blend_f) + far_rock * (0.55 * h_blend_f)
            sky_c = np.where(is_far[:, None], far_col, sky_c)

            az_n = np.floor(az * 95.0) / 95.0
            near_h = 0.006 + 0.070 * np.clip(np.cos(az_n * 3.0 - 0.5) + 0.55 * np.sin(az_n * 11.0), 0.0, 1.3)
            near_h = np.minimum(near_h, 0.075)
            near_h = np.floor(near_h * 60.0) / 60.0
            is_near = d_s[:, 2] < near_h
            h_blend_n = np.clip(d_s[:, 2] / 0.055, 0.0, 1.0)[:, None]
            near_rock = np.array([0.36, 0.18, 0.16], dtype=np.float32)[None, :] + (sun_g[:, None] ** 4) * np.array([0.32, 0.15, 0.08], dtype=np.float32)
            near_col = horiz_mist * (1.0 - 0.70 * h_blend_n) + near_rock * (0.70 * h_blend_n)
            sky_c = np.where(is_near[:, None], near_col, sky_c)

            rgb[sky_idx] = sky_c

        # 8. Dust motes in atmospheric sunlight
        if dust_motes is not None and len(dust_motes) > 0:
            rel_m = dust_motes - cam_pos[None, :]
            mz = rel_m @ fwd
            valid_m = mz > 2.0
            if np.any(valid_m):
                rel_m = rel_m[valid_m]; mz = mz[valid_m]
                mx = rel_m @ right; my = rel_m @ up
                sx_m = ((mx / mz / s / (W / H) * 0.5 + 0.5) * W).astype(np.int32)
                sy_m = ((-my / mz / s * 0.5 + 0.5) * H).astype(np.int32)
                in_scr = (sx_m >= 0) & (sx_m < W) & (sy_m >= 0) & (sy_m < H)
                if np.any(in_scr):
                    sx_m, sy_m, mz = sx_m[in_scr], sy_m[in_scr], mz[in_scr]
                    pidx = sy_m * W + sx_m
                    vis_m = mz < ht[pidx]
                    if np.any(vis_m):
                        rgb[pidx[vis_m]] += np.array([0.55, 0.36, 0.16], dtype=np.float32)

        img_hdr = rgb.reshape(H, W, 3)

        # 9. Downsampled Bloom
        bright = np.maximum(img_hdr - 1.18, 0.0)
        b_half = cv2.resize(bright, (max(1, W // 2), max(1, H // 2)), interpolation=cv2.INTER_AREA)
        b_blur1 = cv2.GaussianBlur(b_half, (0, 0), 3.5)
        b_quart = cv2.resize(b_blur1, (max(1, W // 4), max(1, H // 4)), interpolation=cv2.INTER_AREA)
        b_blur2 = cv2.GaussianBlur(b_quart, (0, 0), 5.0)
        bloom = (cv2.resize(b_blur1, (W, H), interpolation=cv2.INTER_LINEAR) * 0.38 +
                 cv2.resize(b_blur2, (W, H), interpolation=cv2.INTER_LINEAR) * 0.32)
        img_hdr = img_hdr + bloom

        # 10. Vignette + ACES Filmic Tone Mapping + sRGB Gamma
        vy, vx = np.mgrid[0:H, 0:W].astype(np.float32)
        vx = (vx / W - 0.5) * 2.0
        vy = (vy / H - 0.5) * 2.0
        vig = 1.0 - 0.18 * (vx * vx + vy * vy)
        img_hdr *= vig[:, :, None]

        a, b, c, d_t, e = 2.51, 0.03, 2.43, 0.59, 0.14
        img_tm = np.clip((img_hdr * (a * img_hdr + b)) / (img_hdr * (c * img_hdr + d_t) + e), 0.0, 1.0)
        img_srgb = (np.power(img_tm, 1.0 / 2.2) * 255.0).astype(np.uint8)
        return cv2.cvtColor(img_srgb, cv2.COLOR_RGB2BGR)


# ==============================================================================
# SECTION 3: ARTICULATED MICRO-VOXEL ASSETS
# ==============================================================================

def build_character_model(role="sheriff", draw_gun=False):
    parts = {}
    if role == "sheriff":
        coat_c, shirt_c, pants_c, chaps_c, boot_c = 60, 63, 61, 50, 50
        hat_c, band_c, neck_c, hair_c = 64, 30, 58, 56
        has_star, has_gun, hat_style = True, True, "stetson"
        apron, braid, skirt = False, False, False
    elif role == "outlaw":
        coat_c, shirt_c, pants_c, chaps_c, boot_c = 62, 93, 94, 49, 50
        hat_c, band_c, neck_c, hair_c = 93, 58, 94, 56
        has_star, has_gun, hat_style = False, True, "stetson"
        apron, braid, skirt = False, False, False
    elif role == "bartender":
        coat_c, shirt_c, pants_c, chaps_c, boot_c = 94, 65, 94, 94, 50
        hat_c, band_c, neck_c, hair_c = 94, 58, 58, 57
        has_star, has_gun, hat_style = False, False, "bowler"
        apron, braid, skirt = True, False, False
    else:  # clara
        coat_c, shirt_c, pants_c, chaps_c, boot_c = 49, 59, 61, 51, 49
        hat_c, band_c, neck_c, hair_c = 63, 59, 58, 56
        has_star, has_gun, hat_style = False, False, "stetson"
        apron, braid, skirt = False, True, True

    # 1. Torso & Pelvis
    t = np.zeros((12, 10, 17), dtype=np.uint8)
    fill_box(t, 2, 10, 3, 7, 1, 5, pants_c)
    fill_box(t, 2, 10, 2, 8, 3, 5, 50)
    fill_box(t, 5, 7, 7, 8, 3, 5, 29)
    if has_gun:
        fill_box(t, 10, 11, 4, 7, 0, 4, 49)
        if not draw_gun:
            fill_box(t, 10, 11, 5, 7, 3, 5, 26)
    fill_box(t, 2, 10, 3, 7, 5, 14, shirt_c)
    fill_box(t, 2, 4, 2, 8, 5, 14, coat_c)
    fill_box(t, 8, 10, 2, 8, 5, 14, coat_c)
    fill_box(t, 2, 10, 2, 4, 5, 14, coat_c)
    fill_box(t, 4, 8, 2, 7, 12, 14, coat_c)
    if role == "sheriff":
        fill_box(t, 2, 10, 2, 3, 0, 5, coat_c)
        fill_box(t, 2, 3, 2, 6, 0, 5, coat_c)
        fill_box(t, 9, 10, 2, 6, 0, 5, coat_c)
    if role == "outlaw":
        fill_box(t, 1, 11, 2, 8, 10, 14, coat_c)
        fill_box(t, 2, 10, 7, 8, 8, 13, coat_c)
        fill_box(t, 4, 8, 7, 8, 12, 14, 58)
    if apron:
        fill_box(t, 3, 9, 7, 8, 0, 10, 65)
        fill_box(t, 4, 8, 6, 8, 12, 14, 58)
    if has_star:
        fill_box(t, 8, 10, 7, 8, 10, 12, 29)
    if skirt:
        fill_box(t, 2, 10, 2, 8, 0, 4, chaps_c)
    fill_box(t, 4, 8, 4, 7, 14, 17, 53)
    fill_box(t, 4, 8, 4, 8, 13, 15, neck_c)
    fill_box(t, 5, 7, 7, 8, 11, 14, neck_c)
    parts["torso"] = (t, np.array([6.0, 5.0, 1.0], dtype=np.float32))

    # 2. Head & Hat
    h = np.zeros((15, 15, 14), dtype=np.uint8)
    fill_box(h, 5, 10, 5, 10, 1, 7, 53)
    fill_box(h, 5, 10, 4, 6, 2, 7, hair_c)
    fill_box(h, 5, 10, 9, 10, 5, 6, 54)
    h[6, 9, 4] = 55; h[8, 9, 4] = 55
    h[7, 10, 3] = 53
    if role in ("sheriff", "bartender"):
        fill_box(h, 6, 9, 10, 11, 2, 3, hair_c)
        h[5, 9, 1] = hair_c; h[9, 9, 1] = hair_c
    if role == "outlaw":
        fill_box(h, 5, 10, 9, 11, 1, 3, 94)
        fill_box(h, 4, 11, 6, 10, 1, 3, 94)
    if braid:
        fill_box(h, 4, 5, 5, 9, 1, 6, hair_c)
        fill_box(h, 10, 11, 5, 9, 1, 6, hair_c)
        fill_box(h, 6, 9, 3, 5, 0, 6, hair_c)
        h[7, 3, 0] = 58

    hat_z = 6 if hat_style == "stetson" else 7
    if hat_style == "stetson":
        fill_box(h, 1, 14, 1, 14, hat_z, hat_z + 1, hat_c)
        for rx_i, ry_i in [(1, 1), (13, 1), (1, 13), (13, 13), (1, 2), (2, 1),
                           (12, 1), (13, 2), (1, 12), (2, 13), (12, 13), (13, 12)]:
            h[rx_i, ry_i, hat_z] = 0
        fill_box(h, 1, 3, 3, 12, hat_z + 1, hat_z + 2, hat_c)
        fill_box(h, 12, 14, 3, 12, hat_z + 1, hat_z + 2, hat_c)
        fill_box(h, 4, 11, 4, 11, hat_z + 1, hat_z + 2, band_c)
        fill_box(h, 4, 11, 4, 11, hat_z + 2, hat_z + 6, hat_c)
        fill_box(h, 6, 9, 5, 11, hat_z + 5, hat_z + 6, 0)
        fill_box(h, 7, 8, 5, 11, hat_z + 4, hat_z + 5, hat_c)
    else:
        fill_box(h, 3, 12, 3, 12, hat_z, hat_z + 1, hat_c)
        fill_box(h, 4, 11, 4, 11, hat_z + 1, hat_z + 2, band_c)
        fill_box(h, 4, 11, 4, 11, hat_z + 2, hat_z + 5, hat_c)
        fill_box(h, 5, 10, 5, 10, hat_z + 5, hat_z + 6, hat_c)
    parts["head"] = (h, np.array([7.5, 7.5, 0.8], dtype=np.float32))

    # 3. Arms
    for side in ("l", "r"):
        ua = np.zeros((5, 5, 8), dtype=np.uint8)
        arm_col = shirt_c if (apron or role == "clara") else coat_c
        fill_box(ua, 1, 4, 1, 4, 1, 7, arm_col)
        parts[f"uarm_{side}"] = (ua, np.array([2.5, 2.5, 6.2], dtype=np.float32))

        fa = np.zeros((5, 9, 7), dtype=np.uint8)
        cuff_col = shirt_c if not apron else 53
        fill_box(fa, 1, 4, 1, 4, 2, 6, cuff_col)
        fill_box(fa, 1, 4, 1, 4, 0, 2, 53)
        if side == "r" and has_gun and draw_gun:
            fill_box(fa, 2, 3, 3, 7, 0, 2, 26)
            fill_box(fa, 2, 3, 1, 3, 1, 3, 49)
        if side == "r" and role == "bartender":
            fill_box(fa, 1, 4, 3, 6, 0, 3, 89)
            fill_box(fa, 1, 4, 3, 6, 3, 4, 65)
        parts[f"farm_{side}"] = (fa, np.array([2.5, 2.5, 5.8], dtype=np.float32))

    # 4. Legs & Boots
    for side in ("l", "r"):
        th = np.zeros((6, 6, 9), dtype=np.uint8)
        fill_box(th, 1, 5, 1, 5, 1, 8, pants_c)
        if chaps_c != pants_c:
            fill_box(th, 1, 5, 2, 6, 1, 7, chaps_c)
        parts[f"thigh_{side}"] = (th, np.array([3.0, 3.0, 7.5], dtype=np.float32))

        sh = np.zeros((6, 8, 10), dtype=np.uint8)
        fill_box(sh, 1, 5, 2, 6, 3, 9, chaps_c if chaps_c != pants_c else pants_c)
        fill_box(sh, 1, 5, 2, 6, 1, 4, boot_c)
        fill_box(sh, 1, 5, 2, 8, 0, 2, boot_c)
        fill_box(sh, 1, 5, 2, 4, 0, 1, 27)
        sh[2, 1, 1] = 29; sh[3, 1, 1] = 29
        parts[f"shin_{side}"] = (sh, np.array([3.0, 4.0, 8.5], dtype=np.float32))

    return parts


def pose_character(parts, world_pos, yaw=0.0, scale=0.68,
                   walk_phase=0.0, walk_amp=0.0,
                   head_yaw=0.0, head_pitch=0.0,
                   arm_l_rot=(0.0, 0.0), arm_r_rot=(0.0, 0.0),
                   farm_l_pitch=0.25, farm_r_pitch=0.25,
                   riding=False, hat_tip=0.0, crouch=0.0, base_pitch=0.0):
    world_pos = np.asarray(world_pos, dtype=np.float32)
    Rz = rot_z(yaw)
    bob = abs(np.sin(walk_phase)) * 0.45 * walk_amp - crouch
    hip_z = 16.5 * scale + bob
    if riding:
        hip_z = -1.15 * scale

    pelvis_pos = world_pos + np.array([0.0, 0.0, hip_z], dtype=np.float32)
    torso_pitch = base_pitch - 0.15 * crouch + (0.08 if riding else 0.0)
    R_torso = Rz @ rot_x(torso_pitch)

    out = []

    def add(name, pos, R):
        g, piv = parts[name]
        out.append((g, pos, R, scale, piv))

    add("torso", pelvis_pos, R_torso)
    neck_pos = pelvis_pos + R_torso @ (np.array([0.0, 0.0, 14.5], dtype=np.float32) * scale)
    R_head = R_torso @ rot_z(head_yaw) @ rot_x(head_pitch - 0.25 * hat_tip)
    add("head", neck_pos, R_head)

    sw = np.sin(walk_phase) * 0.55 * walk_amp
    for side, sgn, arot, fp in [("l", -1.0, arm_l_rot, farm_l_pitch), ("r", 1.0, arm_r_rot, farm_r_pitch)]:
        sh_pos = pelvis_pos + R_torso @ (np.array([sgn * 5.0, 0.0, 12.5], dtype=np.float32) * scale)
        ax = arot[0] + (sw if side == "r" else -sw)
        ay = arot[1] - sgn * 0.12
        if side == "r" and hat_tip > 0.01:
            ax += 1.25 * hat_tip
            ay -= 0.45 * hat_tip
            fp += 1.15 * hat_tip
        R_ua = R_torso @ rot_y(ay) @ rot_x(ax)
        add(f"uarm_{side}", sh_pos, R_ua)
        el_pos = sh_pos + R_ua @ (np.array([0.0, 0.0, -5.8], dtype=np.float32) * scale)
        R_fa = R_ua @ rot_x(fp + max(0.0, ax * 0.4))
        add(f"farm_{side}", el_pos, R_fa)

    leg_sw = np.sin(walk_phase) * 0.58 * walk_amp
    for side, sgn, lsw in [("l", -1.0, leg_sw), ("r", 1.0, -leg_sw)]:
        hip_p = pelvis_pos + R_torso @ (np.array([sgn * 2.4, 0.0, 0.2], dtype=np.float32) * scale)
        if riding:
            R_th = Rz @ rot_x(base_pitch) @ rot_y(sgn * 0.34) @ rot_x(0.42)
            R_sh = R_th @ rot_x(-0.78)
        else:
            th_p = lsw + 0.3 * crouch
            kn_p = -max(0.0, -np.cos(walk_phase) * sgn) * 0.65 * walk_amp - 0.5 * crouch
            R_th = Rz @ rot_x(th_p)
            R_sh = R_th @ rot_x(kn_p)
        add(f"thigh_{side}", hip_p, R_th)
        kn_pos = hip_p + R_th @ (np.array([0.0, 0.0, -7.2], dtype=np.float32) * scale)
        add(f"shin_{side}", kn_pos, R_sh)

    spheres = []
    for z_off, rad in [(2.0, 3.8), (6.5, 4.2), (11.5, 4.5), (17.0, 4.5), (-3.5, 3.2), (-9.0, 3.0)]:
        if riding and z_off < 0:
            continue
        spheres.append((pelvis_pos + R_torso @ (np.array([0.0, 0.0, z_off], dtype=np.float32) * scale), (rad * scale) ** 2))
    return out, spheres


def build_horse_model(coat="chestnut"):
    parts = {}
    if coat == "chestnut":
        c1, c2, c3, mane_c, tail_c, hoof_c = 66, 67, 68, 69, 69, 69
        blaze, socks, blanket_c = True, True, 58
    elif coat == "palomino":
        c1, c2, c3, mane_c, tail_c, hoof_c = 71, 72, 73, 74, 74, 78
        blaze, socks, blanket_c = True, False, 59
    else:
        c1, c2, c3, mane_c, tail_c, hoof_c = 75, 76, 75, 69, 76, 78
        blaze, socks, blanket_c = False, False, 62

    # 1. Body & Saddle
    b = np.zeros((14, 28, 16), dtype=np.uint8)
    fill_ellipsoid(b, 7.0, 14.0, 6.8, 5.2, 12.0, 5.2, c1)
    fill_ellipsoid(b, 7.0, 21.0, 7.4, 5.0, 5.8, 5.2, c3)
    fill_ellipsoid(b, 7.0, 6.5, 7.4, 5.3, 6.0, 5.2, c2)
    if coat == "pinto":
        fill_ellipsoid(b, 9.5, 16.0, 8.0, 3.0, 5.0, 4.0, 77)
        fill_ellipsoid(b, 4.0, 8.0, 7.5, 3.0, 4.5, 3.8, 77)
    fill_box(b, 2, 12, 10, 19, 10, 13, blanket_c)
    fill_box(b, 2, 12, 11, 18, 11, 13, 63)
    fill_box(b, 2, 12, 12, 17, 11, 13, blanket_c)
    fill_box(b, 3, 11, 11, 18, 12, 14, 49)
    fill_box(b, 4, 10, 10, 12, 13, 15, 50)
    fill_box(b, 4, 10, 17, 19, 13, 15, 50)
    fill_box(b, 6, 8, 17, 19, 14, 16, 29)
    fill_box(b, 1, 3, 13, 15, 4, 12, 50)
    fill_box(b, 11, 13, 13, 15, 4, 12, 50)
    fill_box(b, 1, 2, 13, 16, 3, 5, 26)
    fill_box(b, 12, 13, 13, 16, 3, 5, 26)
    parts["body"] = (b, np.array([7.0, 14.0, 2.0], dtype=np.float32))

    # 2. Neck
    n = np.zeros((9, 12, 16), dtype=np.uint8)
    for k in range(14):
        yy = 3.2 + k * 0.42
        zz = 1.5 + k * 0.90
        r = 3.6 - k * 0.12
        fill_ellipsoid(n, 4.5, yy, zz, r * 0.85, r * 1.15, 2.0, c1 if k < 9 else c3)
        fill_box(n, 3, 6, max(0, int(yy - r * 1.1) - 1), int(yy - r * 0.5) + 1, int(zz), int(zz) + 2, mane_c)
    parts["neck"] = (n, np.array([4.5, 3.2, 2.2], dtype=np.float32))

    # 3. Head & Bridle
    hd = np.zeros((9, 14, 11), dtype=np.uint8)
    fill_ellipsoid(hd, 4.5, 4.2, 6.2, 2.8, 3.3, 2.8, c1)
    for k in range(8):
        yy = 5.2 + k * 0.90
        zz = 5.8 - k * 0.48
        rx = 2.2 - k * 0.11
        rz = 2.0 - k * 0.11
        fill_ellipsoid(hd, 4.5, yy, zz, rx, 1.3, rz, c2 if k > 5 else c1)
    if blaze:
        hd[4, 7:12, 4:8] = 70
        for k in range(5):
            hd[4, 6 + k, max(2, 7 - k // 2)] = 70
    hd[3, 12, 2] = 69; hd[5, 12, 2] = 69
    hd[2, 5, 7] = 55; hd[6, 5, 7] = 55
    fill_box(hd, 2, 4, 2, 4, 8, 11, c1)
    fill_box(hd, 5, 7, 2, 4, 8, 11, c1)
    hd[2:7, 9, 4:6] = 50
    hd[2, 5:10, 4:6] = 50; hd[6, 5:10, 4:6] = 50
    hd[2, 10, 3] = 29; hd[6, 10, 3] = 29
    hd[3:6, 2:4, 8:10] = mane_c
    parts["head"] = (hd, np.array([4.5, 3.0, 7.5], dtype=np.float32))

    # 4. Tail
    t1 = np.zeros((5, 7, 9), dtype=np.uint8)
    fill_box(t1, 1, 4, 1, 4, 0, 8, tail_c)
    fill_box(t1, 1, 4, 0, 3, 0, 6, tail_c)
    parts["tail1"] = (t1, np.array([2.5, 3.5, 8.0], dtype=np.float32))

    t2 = np.zeros((5, 7, 9), dtype=np.uint8)
    fill_box(t2, 1, 4, 1, 4, 2, 9, tail_c)
    fill_box(t2, 2, 3, 1, 3, 0, 3, tail_c)
    parts["tail2"] = (t2, np.array([2.5, 2.5, 8.5], dtype=np.float32))

    # 5. Four Legs & Hooves
    for name in ("fl", "fr", "bl", "br"):
        up = np.zeros((6, 7, 10), dtype=np.uint8)
        if name.startswith("b"):
            fill_ellipsoid(up, 3.0, 3.5, 5.5, 2.4, 3.0, 4.2, c2)
        else:
            fill_ellipsoid(up, 3.0, 3.5, 6.0, 2.1, 2.3, 3.8, c1)
        fill_box(up, 2, 4, 2, 5, 0, 6, c1)
        parts[f"leg_{name}_up"] = (up, np.array([3.0, 3.5, 8.5], dtype=np.float32))

        lo = np.zeros((5, 6, 10), dtype=np.uint8)
        fill_box(lo, 1, 4, 2, 4, 2, 9, c1)
        if socks and name.startswith("b"):
            fill_box(lo, 1, 4, 2, 4, 2, 5, 70)
        fill_box(lo, 1, 4, 2, 5, 0, 2, hoof_c)
        parts[f"leg_{name}_lo"] = (lo, np.array([2.5, 3.0, 8.8], dtype=np.float32))

    return parts


def pose_horse(parts, world_pos, yaw=0.0, scale=0.72,
               gait_phase=0.0, speed=0.0,
               head_pitch=0.0, head_yaw=0.0,
               tail_sway=0.0, rear=0.0):
    world_pos = np.asarray(world_pos, dtype=np.float32)
    Rz = rot_z(yaw)
    amp = np.clip(speed, 0.0, 1.0)
    bob = np.sin(gait_phase * 2.0) * 0.7 * amp
    body_pitch = rear * 0.45 + np.cos(gait_phase * 2.0) * 0.04 * amp

    base_z = (13.8 * scale) + bob + rear * 3.5 * scale
    body_pos = world_pos + np.array([0.0, 0.0, base_z], dtype=np.float32)
    R_body = Rz @ rot_x(body_pitch)

    out = []

    def add(name, pos, R):
        g, piv = parts[name]
        out.append((g, pos, R, scale, piv))

    add("body", body_pos, R_body)

    neck_p = body_pos + R_body @ (np.array([0.0, 10.2, 7.6], dtype=np.float32) * scale)
    neck_tilt = -0.18 + head_pitch * 0.45 + np.sin(gait_phase * 2.0 + 0.6) * 0.08 * amp
    R_neck = R_body @ rot_z(head_yaw * 0.4) @ rot_x(neck_tilt)
    add("neck", neck_p, R_neck)

    head_p = neck_p + R_neck @ (np.array([0.0, 5.2, 10.4], dtype=np.float32) * scale)
    R_head = R_neck @ rot_z(head_yaw * 0.6) @ rot_x(head_pitch * 0.65 + 0.12)
    add("head", head_p, R_head)

    t1_p = body_pos + R_body @ (np.array([0.0, -11.5, 9.2], dtype=np.float32) * scale)
    R_t1 = R_body @ rot_y(tail_sway) @ rot_x(-0.35 - 0.25 * amp)
    add("tail1", t1_p, R_t1)
    t2_p = t1_p + R_t1 @ (np.array([0.0, -0.5, -7.2], dtype=np.float32) * scale)
    R_t2 = R_t1 @ rot_y(tail_sway * 0.7) @ rot_x(-0.18 - 0.2 * amp)
    add("tail2", t2_p, R_t2)

    phases = {"fl": gait_phase, "br": gait_phase + 0.2, "fr": gait_phase + np.pi, "bl": gait_phase + np.pi + 0.2}
    offsets = {
        "fl": np.array([-3.6, 8.5, 5.0], dtype=np.float32),
        "fr": np.array([ 3.6, 8.5, 5.0], dtype=np.float32),
        "bl": np.array([-3.8, -8.5, 5.5], dtype=np.float32),
        "br": np.array([ 3.8, -8.5, 5.5], dtype=np.float32),
    }
    for name in ("fl", "fr", "bl", "br"):
        ph = phases[name]
        hip_p = body_pos + R_body @ (offsets[name] * scale)
        if rear > 0.05 and name in ("fl", "fr"):
            up_a = 0.85 * rear
            lo_a = -1.15 * rear
        else:
            up_a = np.sin(ph) * 0.52 * amp
            bend = max(0.0, np.cos(ph)) * 0.65 * amp
            lo_a = -bend if name.startswith("f") else -bend * 0.45
        R_up = Rz @ rot_x(up_a)
        R_lo = R_up @ rot_x(lo_a)
        add(f"leg_{name}_up", hip_p, R_up)
        kn_p = hip_p + R_up @ (np.array([0.0, 0.0, -7.2], dtype=np.float32) * scale)
        add(f"leg_{name}_lo", kn_p, R_lo)

    saddle_pos = body_pos + R_body @ (np.array([0.0, 0.5, 11.2], dtype=np.float32) * scale)

    spheres = [
        (body_pos + R_body @ (np.array([0.0, -7.0, 5.5], dtype=np.float32) * scale), (5.5 * scale) ** 2),
        (body_pos + R_body @ (np.array([0.0,  0.0, 5.8], dtype=np.float32) * scale), (5.5 * scale) ** 2),
        (body_pos + R_body @ (np.array([0.0,  7.0, 5.5], dtype=np.float32) * scale), (5.5 * scale) ** 2),
        (neck_p + R_neck @ (np.array([0.0, 2.0, 5.0], dtype=np.float32) * scale), (3.8 * scale) ** 2),
        (head_p + R_head @ (np.array([0.0, 3.0, -1.0], dtype=np.float32) * scale), (3.2 * scale) ** 2),
        (body_pos + R_body @ (np.array([-3.6, 8.5, -3.0], dtype=np.float32) * scale), (2.5 * scale) ** 2),
        (body_pos + R_body @ (np.array([ 3.6, 8.5, -3.0], dtype=np.float32) * scale), (2.5 * scale) ** 2),
        (body_pos + R_body @ (np.array([-3.8, -8.5, -3.0], dtype=np.float32) * scale), (2.5 * scale) ** 2),
        (body_pos + R_body @ (np.array([ 3.8, -8.5, -3.0], dtype=np.float32) * scale), (2.5 * scale) ** 2),
    ]
    return out, spheres, saddle_pos, body_pitch


def build_batwing_door():
    d = np.zeros((11, 2, 18), dtype=np.uint8)
    fill_box(d, 0, 11, 0, 2, 0, 18, 20)
    fill_box(d, 2, 9, 0, 2, 2, 16, 0)
    for z in range(3, 15, 2):
        fill_box(d, 2, 9, 0, 2, z, z + 1, 14)
    fill_box(d, 0, 1, 0, 2, 3, 5, 29)
    fill_box(d, 0, 1, 0, 2, 13, 15, 29)
    return d


def build_tumbleweed():
    g = np.zeros((15, 15, 15), dtype=np.uint8)
    cx = cy = cz = 7.0
    rng = np.random.default_rng(42)
    for x in range(15):
        for y in range(15):
            for z in range(15):
                r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                if 3.2 <= r <= 6.8:
                    if ((x ^ y ^ z) & 1) == 0 or rng.random() < 0.35:
                        g[x, y, z] = 42 if rng.random() < 0.7 else 52
    return g


def build_dust_puff():
    g = np.zeros((9, 9, 7), dtype=np.uint8)
    fill_ellipsoid(g, 4.0, 4.0, 3.0, 3.6, 3.6, 2.6, 91)
    return g


def build_smoke_puff():
    g = np.zeros((9, 9, 9), dtype=np.uint8)
    fill_ellipsoid(g, 4.0, 4.0, 4.0, 3.6, 3.6, 3.6, 90)
    return g


def build_reins():
    r = np.zeros((7, 10, 4), dtype=np.uint8)
    fill_box(r, 0, 1, 0, 10, 1, 2, 50)
    fill_box(r, 6, 7, 0, 10, 1, 2, 50)
    fill_box(r, 0, 7, 0, 1, 1, 2, 50)
    return r


def create_all_assets():
    door_l = build_batwing_door()
    door_r = door_l[::-1, :, :].copy()
    rng = np.random.default_rng(77)
    dust_base = np.column_stack([
        rng.uniform(45.0, 420.0, size=90),
        rng.uniform(70.0, 225.0, size=90),
        rng.uniform(10.0, 42.0, size=90),
    ]).astype(np.float32)
    dust_vel = np.column_stack([
        rng.uniform(2.0, 5.5, size=90),
        rng.uniform(-0.8, 0.8, size=90),
        rng.uniform(-0.3, 0.4, size=90),
    ]).astype(np.float32)

    return {
        "wyatt": build_character_model("sheriff", draw_gun=False),
        "outlaw": build_character_model("outlaw", draw_gun=False),
        "gus": build_character_model("bartender", draw_gun=False),
        "clara": build_character_model("clara", draw_gun=False),
        "h_chest": build_horse_model("chestnut"),
        "h_pal": build_horse_model("palomino"),
        "h_pinto": build_horse_model("pinto"),
        "door_l": door_l,
        "door_r": door_r,
        "tw": build_tumbleweed(),
        "dust_puff": build_dust_puff(),
        "smoke_puff": build_smoke_puff(),
        "reins": build_reins(),
        "dust_base": dust_base,
        "dust_vel": dust_vel,
    }


# ==============================================================================
# SECTION 4: 27.6M MICRO-VOXEL TOWN WORLD BUILDER
# ==============================================================================

def box(g, x0, x1, y0, y1, z0, z1, val):
    SX, SY, SZ = g.shape
    x0c, x1c = max(0, int(x0)), min(SX, int(x1))
    y0c, y1c = max(0, int(y0)), min(SY, int(y1))
    z0c, z1c = max(0, int(z0)), min(SZ, int(z1))
    if x1c > x0c and y1c > y0c and z1c > z0c:
        g[x0c:x1c, y0c:y1c, z0c:z1c] = val


def draw_voxel_text(g, text, x_start, y_front, z_bottom, val=86, scale=2):
    FONT = {
        'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        'A': ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
        'O': ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        'N': ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
        'H': ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
        'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
        'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        'I': ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
        'F': ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
        'G': ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
        'D': ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
        ' ': ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    }
    cx = x_start
    for ch in text:
        bmp = FONT.get(ch.upper(), FONT[' '])
        for row_i, row in enumerate(bmp):
            zz = z_bottom + (6 - row_i) * scale
            for col_i, bit in enumerate(row):
                if bit == '1':
                    xx = cx + col_i * scale
                    box(g, xx, xx + scale, y_front, y_front + 2, zz, zz + scale, val)
        cx += 6 * scale


def add_barrel(g, cx, cy, z0, r=4.5, h=12):
    for z in range(z0, z0 + h):
        frac = abs((z - z0) - h * 0.5) / (h * 0.5)
        rr = r * (1.0 - 0.16 * frac * frac)
        is_hoop = (z == z0 + 2) or (z == z0 + h - 3)
        for x in range(int(cx - rr - 1), int(cx + rr + 2)):
            for y in range(int(cy - rr - 1), int(cy + rr + 2)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= rr ** 2:
                    if is_hoop and (x - cx) ** 2 + (y - cy) ** 2 >= (rr - 1.1) ** 2:
                        box(g, x, x + 1, y, y + 1, z, z + 1, 25)
                    else:
                        box(g, x, x + 1, y, y + 1, z, z + 1, 14 if ((x + y) & 1) == 0 else 16)


def add_crate(g, x0, y0, z0, size=10):
    box(g, x0, x0 + size, y0, y0 + size, z0, z0 + size, 15)
    box(g, x0 + 1, x0 + size - 1, y0 + 1, y0 + size - 1, z0 + 1, z0 + size - 1, 14)
    for i in range(size):
        box(g, x0 + i, x0 + i + 1, y0, y0 + 1, z0 + i, z0 + i + 1, 16)
        box(g, x0 + i, x0 + i + 1, y0 + size - 1, y0 + size, z0 + i, z0 + i + 1, 16)


def add_lantern(g, cx, cy, z_top):
    box(g, cx, cx + 1, cy, cy + 1, z_top - 2, z_top + 1, 25)
    box(g, cx - 1, cx + 2, cy - 1, cy + 2, z_top - 3, z_top - 2, 30)
    box(g, cx - 1, cx + 2, cy - 1, cy + 2, z_top - 6, z_top - 3, 37)
    g[cx, cy, z_top - 5:z_top - 3] = 33
    box(g, cx - 1, cx + 2, cy - 1, cy + 2, z_top - 7, z_top - 6, 30)


def add_saguaro(g, cx, cy, z0, height=38, arm1=True, arm2=True, dir_x=1):
    for z in range(z0, z0 + height):
        r = 3.2 - 0.5 * ((z - z0) / height)
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                if dx * dx + dy * dy <= r * r:
                    col = 39 if (abs(dx) == 0 or abs(dy) == 0) else 40
                    box(g, cx + dx, cx + dx + 1, cy + dy, cy + dy + 1, z, z + 1, col)
    if arm1:
        az = z0 + int(height * 0.45)
        for k in range(14):
            ax = cx + dir_x * min(7, k + 1)
            azz = az + max(0, k - 4)
            box(g, ax - 1, ax + 2, cy - 1, cy + 2, azz, azz + 2, 39)
    if arm2:
        az = z0 + int(height * 0.58)
        for k in range(11):
            ax = cx - dir_x * min(6, k + 1)
            azz = az + max(0, k - 3)
            box(g, ax - 1, ax + 2, cy - 1, cy + 2, azz, azz + 2, 40 if (k % 2) else 39)


def add_rock_outcrop(g, cx, cy, z0, rx, ry, rz, seed=1):
    SX, SY, SZ = g.shape
    x0, x1 = max(0, int(cx - rx - 4)), min(SX, int(cx + rx + 5))
    y0, y1 = max(0, int(cy - ry - 4)), min(SY, int(cy + ry + 5))
    z1 = min(SZ, int(z0 + rz + 4))
    xs, ys, zs = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), np.arange(z0, z1), indexing='ij')
    nx = (xs - cx) / rx
    ny = (ys - cy) / ry
    nz = (zs - z0) / rz
    strata = 0.14 * np.sin(zs * 0.45 + seed) + 0.12 * np.cos(xs * 0.18 - ys * 0.15)
    dist = np.sqrt(nx * nx + ny * ny) + nz * 0.48 + strata
    mask = (dist <= 1.0) & (zs >= z0)
    col_layer = 7 + ((zs // 4 + (xs // 12)) % 4)
    col_layer = np.where(col_layer > 10, 11, col_layer).astype(np.uint8)
    sub = g[x0:x1, y0:y1, z0:z1]
    sub[mask] = col_layer[mask]


def add_wheel(g, cx, cy, cz, radius=9, axis='x'):
    for a_deg in range(0, 360, 4):
        a = np.deg2rad(a_deg)
        for dr in (radius - 1.2, radius):
            u = int(round(dr * np.cos(a)))
            v = int(round(dr * np.sin(a)))
            col = 25 if dr == radius else 16
            if axis == 'x':
                box(g, cx, cx + 2, cy + u, cy + u + 1, cz + v, cz + v + 1, col)
            else:
                box(g, cx + u, cx + u + 1, cy, cy + 2, cz + v, cz + v + 1, col)
    for s_i in range(8):
        a = s_i * np.pi / 4.0
        for rr in range(2, radius - 1):
            u = int(round(rr * np.cos(a)))
            v = int(round(rr * np.sin(a)))
            if axis == 'x':
                box(g, cx, cx + 2, cy + u, cy + u + 1, cz + v, cz + v + 1, 14)
            else:
                box(g, cx + u, cx + u + 1, cy, cy + 2, cz + v, cz + v + 1, 14)
    if axis == 'x':
        box(g, cx - 1, cx + 3, cy - 1, cy + 2, cz - 1, cz + 2, 25)
    else:
        box(g, cx - 1, cx + 2, cy - 1, cy + 3, cz - 1, cz + 2, 25)


def build_western_town():
    SX, SY, SZ = 480, 360, 160
    grid = np.zeros((SX, SY, SZ), dtype=np.uint8)

    # 1. Desert Terrain
    xx, yy = np.meshgrid(np.arange(SX, dtype=np.float32), np.arange(SY, dtype=np.float32), indexing='ij')
    edge_dist = np.maximum(0.0, np.maximum(np.abs(yy - 180.0) - 115.0, np.abs(xx - 240.0) - 195.0))
    dune = (1.0 - np.exp(-edge_dist * 0.035)) * (2.5 * np.sin(xx * 0.03 + yy * 0.02) + 1.5 * np.cos(xx * 0.05 - yy * 0.04))
    h_map = np.clip(np.round(8.0 + dune), 6, 15).astype(np.int32)

    sand_wave = np.sin(xx * 0.055 + yy * 0.03) + 0.55 * np.cos(xx * 0.11 - yy * 0.08)
    sand_col = np.where(sand_wave > 0.55, 3, np.where(sand_wave < -0.5, 2, 1)).astype(np.uint8)

    in_road = (yy >= 122) & (yy <= 178)
    rut1 = np.abs(yy - (142.0 + 3.0 * np.sin(xx * 0.025))) < 2.2
    rut2 = np.abs(yy - (158.0 + 3.0 * np.sin(xx * 0.025))) < 2.2
    sand_col[in_road] = 4
    sand_col[rut1 | rut2] = 5

    zz = np.arange(SZ)[None, None, :]
    gmask = zz <= h_map[:, :, None]
    grid[gmask] = np.broadcast_to(sand_col[:, :, None], (SX, SY, SZ))[gmask]

    rng = np.random.default_rng(101)
    for _ in range(130):
        px = int(rng.integers(10, SX - 10))
        py = int(rng.integers(10, SY - 10))
        if 118 <= py <= 190:
            continue
        pz = int(h_map[px, py])
        box(grid, px, px + rng.integers(2, 4), py, py + rng.integers(2, 4), pz, pz + rng.integers(1, 3), 12)

    # 2. Surrounding Sandstone Mesas
    add_rock_outcrop(grid, 45, 325, 8, 36, 26, 58, seed=3)
    add_rock_outcrop(grid, 435, 322, 8, 38, 28, 66, seed=7)
    add_rock_outcrop(grid, 38, 45, 8, 28, 22, 32, seed=11)
    add_rock_outcrop(grid, 442, 52, 8, 30, 24, 38, seed=15)
    add_rock_outcrop(grid, 118, 336, 8, 26, 20, 40, seed=19)
    add_rock_outcrop(grid, 348, 338, 8, 28, 20, 44, seed=23)

    # ==============================================================
    # 3. RED MESA SALOON (X=162..318, Y=214..298)
    # ==============================================================
    SX0, SX1 = 162, 318
    SY0, SY1 = 214, 298
    SZ0 = 9

    box(grid, SX0, SX1, SY0, SY1, SZ0, SZ0 + 4, 12)

    # Boardwalk & Porch Deck
    box(grid, 55, 425, 184, 215, 9, 13, 16)
    for x in range(55, 425):
        plank_c = 18 if ((x // 4) % 2 == 0) else 19
        box(grid, x, x + 1, 184, 214, 12, 13, 17 if (x % 4 == 0) else plank_c)
    for step in range(4):
        sy = 176 + step * 2
        sz = 9 + step
        box(grid, 222, 258, sy, sy + 2, 8, sz + 1, 18 if (step % 2 == 0) else 19)
    box(grid, 220, 222, 176, 184, 8, 14, 16)
    box(grid, 258, 260, 176, 184, 8, 14, 16)

    # Saloon Walls
    box(grid, SX0 + 2, SX1 - 2, SY0 + 2, SY1 - 2, 12, 13, 14)
    for z in range(13, 82):
        plank = 13 + ((z // 3) % 3)
        if z % 3 == 0:
            plank = 14
        box(grid, SX0, SX1, SY0, SY0 + 3, z, z + 1, plank)
        box(grid, SX0, SX1, SY1 - 3, SY1, z, z + 1, plank)
        box(grid, SX0, SX0 + 3, SY0, SY1, z, z + 1, plank)
        box(grid, SX1 - 3, SX1, SY0, SY1, z, z + 1, plank)

    for cx in (SX0, SX1 - 4):
        box(grid, cx, cx + 4, SY0 - 1, SY0 + 4, 13, 84, 17)
        box(grid, cx, cx + 4, SY1 - 4, SY1 + 1, 13, 84, 17)
    box(grid, SX0 - 1, SX1 + 1, SY0 - 1, SY0 + 4, 48, 52, 17)
    box(grid, SX0 - 1, SX1 + 1, SY0 - 1, SY0 + 4, 80, 84, 17)

    # Entrance Doorway
    box(grid, 229, 251, SY0 - 2, SY0 + 5, 13, 42, 0)
    box(grid, 226, 229, SY0 - 1, SY0 + 4, 13, 45, 17)
    box(grid, 251, 254, SY0 - 1, SY0 + 4, 13, 45, 17)
    box(grid, 226, 254, SY0 - 1, SY0 + 4, 42, 46, 17)
    box(grid, 231, 249, SY0 - 1, SY0 + 3, 38, 42, 34)

    # Interior: Bar, Stools, Bottles, Chandelier, Piano, Poker Table
    box(grid, 190, 290, 262, 270, 13, 25, 20)
    box(grid, 189, 291, 261, 271, 25, 27, 17)
    box(grid, 192, 288, 259, 261, 15, 16, 29)
    for bsx in range(202, 280, 16):
        box(grid, bsx - 1, bsx + 2, 253, 256, 13, 20, 16)
        box(grid, bsx - 2, bsx + 3, 252, 257, 20, 22, 49)
    box(grid, 194, 286, 290, 295, 13, 46, 17)
    box(grid, 200, 280, 287, 291, 24, 25, 15)
    box(grid, 200, 280, 287, 291, 33, 34, 15)
    for i, bx in enumerate(range(204, 278, 5)):
        bcol = [87, 88, 89][i % 3]
        box(grid, bx, bx + 2, 288, 290, 25, 29, bcol)
        box(grid, bx, bx + 2, 288, 290, 34, 38, bcol)
    box(grid, 238, 242, 242, 246, 44, 52, 25)
    box(grid, 232, 248, 236, 252, 42, 44, 30)
    for cx, cy in [(232, 244), (247, 244), (240, 236), (240, 251)]:
        box(grid, cx, cx + 2, cy, cy + 2, 44, 46, 36)
    box(grid, 168, 176, 236, 254, 13, 30, 20)
    box(grid, 175, 179, 238, 252, 20, 22, 65)
    box(grid, 274, 292, 234, 250, 18, 20, 39)
    box(grid, 281, 285, 240, 244, 13, 18, 17)

    # First-Story Glowing Windows
    for wx0, wx1 in [(176, 210), (270, 304)]:
        box(grid, wx0 - 2, wx1 + 2, SY0 - 1, SY0 + 4, 20, 42, 17)
        box(grid, wx0, wx1, SY0 - 1, SY0 + 4, 22, 40, 0)
        box(grid, wx0, wx1, SY0 + 1, SY0 + 4, 22, 40, 34)
        box(grid, wx0 + 4, wx1 - 4, SY0 + 1, SY0 + 3, 25, 37, 36)
        mid_x = (wx0 + wx1) // 2
        box(grid, mid_x - 1, mid_x + 1, SY0, SY0 + 2, 22, 40, 17)
        box(grid, wx0, wx1, SY0, SY0 + 2, 30, 32, 17)
        box(grid, wx0, wx0 + 5, SY0 + 1, SY0 + 3, 22, 40, 88)
        box(grid, wx1 - 5, wx1, SY0 + 1, SY0 + 3, 22, 40, 88)
        box(grid, wx0 - 3, wx1 + 3, SY0 - 3, SY0 + 1, 19, 21, 16)

    # Porch Roof & Posts
    for py in range(182, 215):
        pz = 47 + (py - 182) // 10
        box(grid, SX0 - 2, SX1 + 2, py, py + 1, pz, pz + 3, 14 if (py % 2 == 0) else 16)
    for px in [166, 196, 220, 258, 284, 312]:
        box(grid, px, px + 3, 186, 189, 13, 48, 16)
        box(grid, px - 1, px + 4, 185, 190, 13, 16, 17)
        box(grid, px - 1, px + 4, 185, 190, 45, 48, 17)
        for k in range(5):
            box(grid, px - 1 - k, px - k, 186, 189, 41 + k, 43 + k, 16)
            box(grid, px + 3 + k, px + 4 + k, 186, 189, 41 + k, 43 + k, 16)
    for rx0, rx1 in [(168, 220), (260, 312)]:
        box(grid, rx0, rx1, 186, 189, 23, 25, 17)
        box(grid, rx0, rx1, 186, 189, 14, 16, 17)
        for bx_i in range(rx0 + 4, rx1, 5):
            box(grid, bx_i, bx_i + 2, 187, 188, 16, 23, 15)

    # Hanging Lanterns (clear of knee braces) & Signboard
    add_lantern(grid, 209, 185, 46)
    add_lantern(grid, 271, 185, 46)
    box(grid, 284, 286, 168, 186, 43, 45, 25)
    box(grid, 284, 286, 170, 182, 34, 43, 20)
    box(grid, 283, 287, 173, 179, 36, 41, 30)

    # Balcony Deck & Railing
    box(grid, SX0 - 1, SX1 + 1, 183, 214, 50, 52, 16)
    box(grid, SX0 - 1, SX1 + 1, 183, 186, 61, 63, 17)
    box(grid, SX0 - 1, SX0 + 2, 183, 214, 61, 63, 17)
    box(grid, SX1 - 2, SX1 + 1, 183, 214, 61, 63, 17)
    for bx_i in range(SX0 + 2, SX1 - 2, 5):
        box(grid, bx_i, bx_i + 2, 184, 185, 52, 61, 15)
    for by_i in range(186, 214, 5):
        box(grid, SX0, SX0 + 1, by_i, by_i + 2, 52, 61, 15)
        box(grid, SX1 - 1, SX1, by_i, by_i + 2, 52, 61, 15)

    # Upper French Doors & Windows
    box(grid, 227, 253, SY0 - 1, SY0 + 4, 52, 78, 17)
    box(grid, 229, 251, SY0 - 1, SY0 + 4, 53, 76, 0)
    box(grid, 229, 251, SY0 + 1, SY0 + 4, 53, 76, 35)
    box(grid, 232, 248, SY0 + 1, SY0 + 3, 56, 72, 34)
    box(grid, 239, 241, SY0, SY0 + 2, 53, 76, 17)
    box(grid, 229, 251, SY0, SY0 + 2, 64, 66, 17)

    for wx0, wx1 in [(180, 206), (274, 300)]:
        box(grid, wx0 - 2, wx1 + 2, SY0 - 1, SY0 + 4, 56, 76, 17)
        box(grid, wx0, wx1, SY0 - 1, SY0 + 4, 58, 74, 0)
        box(grid, wx0, wx1, SY0 + 1, SY0 + 4, 58, 74, 35)
        box(grid, wx0 + 3, wx1 - 3, SY0 + 1, SY0 + 3, 60, 72, 34)
        mid_x = (wx0 + wx1) // 2
        box(grid, mid_x - 1, mid_x + 1, SY0, SY0 + 2, 58, 74, 17)
        box(grid, wx0, wx1, SY0, SY0 + 2, 65, 67, 17)
        box(grid, wx0 - 6, wx0 - 2, SY0 - 1, SY0 + 1, 56, 76, 20)
        box(grid, wx1 + 2, wx1 + 6, SY0 - 1, SY0 + 1, 56, 76, 20)

    # False Front & SALOON 3D Lettering
    box(grid, SX0, SX1, SY0, SY0 + 4, 82, 108, 14)
    box(grid, 192, 288, SY0, SY0 + 4, 108, 118, 13)
    box(grid, 188, 292, SY0 - 2, SY0 + 5, 116, 120, 17)
    box(grid, SX0 - 2, 192, SY0 - 2, SY0 + 5, 106, 110, 17)
    box(grid, 288, SX1 + 2, SY0 - 2, SY0 + 5, 106, 110, 17)
    box(grid, 192, 288, SY0 - 2, SY0 + 1, 87, 107, 17)
    box(grid, 195, 285, SY0 - 1, SY0 + 1, 89, 105, 20)
    draw_voxel_text(grid, "SALOON", 206, SY0 - 3, 90, val=86, scale=2)

    # Closed Solid Gable Roof
    for y in range(SY0 + 3, SY1 + 2):
        z_roof = 82 + min(16, (y - (SY0 + 3)) // 3) if y < (SY0 + SY1) // 2 else 82 + min(16, (SY1 - y + 1) // 3)
        shingle = 21 + ((y // 2) % 3)
        box(grid, SX0, SX0 + 3, y, y + 1, 81, z_roof, 14 if (y % 3) else 15)
        box(grid, SX1 - 3, SX1, y, y + 1, 81, z_roof, 14 if (y % 3) else 15)
        box(grid, SX0 - 3, SX1 + 3, y, y + 1, z_roof, z_roof + 3, shingle)

    # Brick Chimney
    box(grid, 294, 304, 276, 286, 86, 122, 24)
    box(grid, 293, 305, 275, 287, 120, 123, 25)
    box(grid, 296, 302, 278, 284, 118, 123, 0)

    # Props
    add_barrel(grid, 174, 198, 13, r=4.5, h=12)
    add_barrel(grid, 184, 204, 13, r=4.5, h=12)
    add_barrel(grid, 304, 200, 13, r=4.5, h=12)
    add_crate(grid, 294, 192, 13, size=9)
    add_barrel(grid, 176, 198, 52, r=4.0, h=10)
    box(grid, 186, 212, 204, 212, 13, 18, 16)
    box(grid, 185, 213, 203, 213, 18, 20, 15)
    box(grid, 185, 213, 211, 213, 20, 27, 15)

    # Hitching Rails & Water Trough
    for hx0, hx1 in [(170, 210), (270, 310)]:
        box(grid, hx0, hx0 + 3, 171, 174, 8, 21, 16)
        box(grid, hx1 - 3, hx1, 171, 174, 8, 21, 16)
        box(grid, hx0 - 2, hx1 + 2, 171, 174, 18, 20, 15)
    box(grid, 134, 158, 174, 187, 8, 15, 45)
    box(grid, 136, 156, 176, 185, 10, 16, 0)
    box(grid, 136, 156, 176, 185, 10, 14, 43)
    box(grid, 139, 153, 178, 183, 13, 14, 44)

    # ==============================================================
    # 4. SHERIFF'S OFFICE (X=338..424, Y=222..290)
    # ==============================================================
    box(grid, 338, 424, 222, 290, 9, 12, 12)
    for z in range(12, 62):
        plank = 14 if (z % 3 == 0) else 16
        box(grid, 338, 424, 222, 225, z, z + 1, plank)
        box(grid, 338, 424, 287, 290, z, z + 1, plank)
        box(grid, 338, 341, 222, 290, z, z + 1, plank)
        box(grid, 421, 424, 222, 290, z, z + 1, plank)
    for y in range(224, 292):
        zr = 62 + min(10, (y - 224) // 3) if y < 258 else 62 + min(10, (292 - y) // 3)
        box(grid, 338, 341, y, y + 1, 61, zr, 15)
        box(grid, 421, 424, y, y + 1, 61, zr, 15)
        box(grid, 336, 426, y, y + 1, zr, zr + 2, 21 + ((y // 2) % 3))

    box(grid, 338, 424, 222, 225, 62, 82, 14)
    box(grid, 336, 426, 220, 226, 80, 84, 17)
    box(grid, 350, 412, 220, 223, 64, 78, 17)
    draw_voxel_text(grid, "SHERIFF", 354, 219, 66, val=29, scale=1)
    box(grid, 336, 426, 185, 222, 43, 46, 16)
    for px in (342, 370, 394, 418):
        box(grid, px, px + 3, 186, 189, 13, 43, 16)
    add_lantern(grid, 381, 186, 42)
    box(grid, 368, 386, 221, 226, 13, 38, 20)
    box(grid, 372, 382, 221, 224, 24, 34, 34)
    box(grid, 394, 412, 221, 226, 22, 36, 35)
    for bar_x in range(396, 412, 4):
        box(grid, bar_x, bar_x + 1, 220, 223, 22, 36, 25)
    box(grid, 350, 358, 220, 222, 25, 34, 90)
    box(grid, 352, 356, 219, 221, 29, 32, 17)
    box(grid, 346, 349, 172, 175, 8, 20, 16)
    box(grid, 386, 389, 172, 175, 8, 20, 16)
    box(grid, 344, 391, 172, 175, 18, 20, 15)

    # ==============================================================
    # 5. GENERAL STORE (X=60..136, Y=222..290)
    # ==============================================================
    for z in range(12, 66):
        plank = 15 if (z % 4 == 0) else 13
        box(grid, 60, 136, 222, 225, z, z + 1, plank)
        box(grid, 60, 136, 287, 290, z, z + 1, plank)
        box(grid, 60, 63, 222, 290, z, z + 1, plank)
        box(grid, 133, 136, 222, 290, z, z + 1, plank)
    for y in range(224, 292):
        zr = 66 + min(10, (y - 224) // 3) if y < 258 else 66 + min(10, (292 - y) // 3)
        box(grid, 60, 63, y, y + 1, 65, zr, 13)
        box(grid, 133, 136, y, y + 1, 65, zr, 13)
        box(grid, 58, 138, y, y + 1, zr, zr + 2, 21 + ((y // 2) % 3))

    box(grid, 60, 136, 222, 225, 66, 86, 15)
    box(grid, 58, 138, 220, 226, 84, 88, 17)
    draw_voxel_text(grid, "GOODS", 74, 219, 70, val=86, scale=2)
    for y in range(186, 222):
        az = 40 + (y - 186) // 5
        for x in range(60, 136):
            acol = 58 if ((x // 6) % 2 == 0) else 47
            box(grid, x, x + 1, y, y + 1, az, az + 2, acol)
    for px in (64, 98, 132):
        box(grid, px, px + 3, 187, 190, 13, 41, 16)
    box(grid, 90, 108, 221, 226, 13, 38, 20)
    for wx0, wx1 in [(68, 84), (114, 128)]:
        box(grid, wx0 - 1, wx1 + 1, 220, 225, 19, 36, 17)
        box(grid, wx0, wx1, 220, 225, 20, 35, 34)
        box(grid, (wx0 + wx1) // 2, (wx0 + wx1) // 2 + 1, 220, 222, 20, 35, 17)
        box(grid, wx0, wx1, 220, 222, 27, 29, 17)
    add_crate(grid, 68, 196, 13, 10)
    add_barrel(grid, 122, 198, 13, 4.5, 12)
    add_wheel(grid, 137, 238, 17, radius=9, axis='x')

    # ==============================================================
    # 6. WOODEN WATER TOWER (X=18..52, Y=228..264)
    # ==============================================================
    for lx in (22, 46):
        for ly in (232, 256):
            box(grid, lx, lx + 3, ly, ly + 3, 8, 74, 16)
    for hz in (28, 50, 72):
        box(grid, 22, 49, 232, 259, hz, hz + 3, 14)
    tcx, tcy = 35.5, 245.5
    for z in range(75, 108):
        hoop = z in (80, 81, 91, 92, 102, 103)
        for x in range(19, 53):
            for y in range(229, 263):
                d2 = (x - tcx) ** 2 + (y - tcy) ** 2
                if d2 <= 15.5 ** 2:
                    if hoop and d2 >= 14.0 ** 2:
                        grid[x, y, z] = 25
                    else:
                        grid[x, y, z] = 13 if ((x + y) & 1) else 14
    for z in range(108, 124):
        rr = 17.5 * (1.0 - (z - 108) / 16.5)
        for x in range(18, 54):
            for y in range(228, 264):
                if (x - tcx) ** 2 + (y - tcy) ** 2 <= rr * rr:
                    grid[x, y, z] = 21 + (z & 1)

    # ==============================================================
    # 7. COVERED SUPPLY WAGON (X=365..422, Y=102..128)
    # ==============================================================
    wx0, wy0 = 368, 106
    box(grid, wx0, wx0 + 44, wy0, wy0 + 20, 15, 22, 14)
    box(grid, wx0 + 2, wx0 + 42, wy0 + 2, wy0 + 18, 17, 24, 0)
    add_crate(grid, wx0 + 6, wy0 + 4, 17, 9)
    add_crate(grid, wx0 + 18, wy0 + 5, 17, 10)
    add_barrel(grid, wx0 + 34, wy0 + 10, 17, 4.0, 11)
    box(grid, wx0 - 4, wx0, wy0 + 4, wy0 + 16, 16, 22, 16)
    box(grid, wx0 - 22, wx0, wy0 + 9, wy0 + 11, 14, 16, 16)
    for x in range(wx0, wx0 + 44):
        is_rib = ((x - wx0) % 9 == 0)
        for y in range(wy0, wy0 + 20):
            ny = (y - (wy0 + 9.5)) / 10.0
            zh = int(22 + 21 * np.sqrt(max(0.0, 1.0 - ny * ny)))
            for z in range(22, zh + 1):
                if abs(ny) > 0.85 or z >= zh - 1 or x >= wx0 + 42:
                    if x >= wx0 + 42 and abs(ny) < 0.35 and z < 32:
                        continue
                    grid[x, y, z] = 48 if is_rib else 47
    add_wheel(grid, wx0 + 8, wy0 - 2, 17, radius=9, axis='y')
    add_wheel(grid, wx0 + 8, wy0 + 20, 17, radius=9, axis='y')
    add_wheel(grid, wx0 + 36, wy0 - 2, 18, radius=10, axis='y')
    add_wheel(grid, wx0 + 36, wy0 + 20, 18, radius=10, axis='y')

    # ==============================================================
    # 8. STREET LANTERNS, CACTI, SAGEBRUSH & FENCES
    # ==============================================================
    for lx, ly in [(125, 174), (324, 174)]:
        box(grid, lx, lx + 2, ly, ly + 2, 8, 38, 16)
        box(grid, lx - 2, lx + 3, ly, ly + 2, 36, 38, 25)
        add_lantern(grid, lx - 2, ly, 36)

    cacti = [
        (82, 94, 42, True, True, 1),
        (118, 52, 34, True, False, -1),
        (312, 72, 40, True, True, 1),
        (445, 168, 36, False, True, -1),
        (24, 142, 38, True, True, 1),
        (145, 318, 32, True, True, -1),
        (332, 316, 36, True, False, 1),
    ]
    for cx, cy, ch, a1, a2, dx in cacti:
        cz = int(h_map[cx, cy])
        add_saguaro(grid, cx, cy, cz, height=ch, arm1=a1, arm2=a2, dir_x=dx)

    for fx in range(45, 175, 20):
        fz = int(h_map[fx, 80])
        box(grid, fx, fx + 3, 79, 82, fz, fz + 13, 16)
        if fx + 20 < 175:
            box(grid, fx, fx + 22, 80, 81, fz + 6, fz + 8, 14)
            box(grid, fx, fx + 22, 80, 81, fz + 10, fz + 12, 15)

    for fx in range(285, 435, 20):
        fz = int(h_map[fx, 76])
        box(grid, fx, fx + 3, 75, 78, fz, fz + 13, 16)
        if fx + 20 < 435:
            box(grid, fx, fx + 22, 76, 77, fz + 6, fz + 8, 14)
            box(grid, fx, fx + 22, 76, 77, fz + 10, fz + 12, 15)

    for _ in range(55):
        sx = int(rng.integers(15, SX - 15))
        sy = int(rng.integers(15, SY - 15))
        if 115 <= sy <= 295 and 50 <= sx <= 430:
            continue
        sz = int(h_map[sx, sy])
        r = int(rng.integers(3, 6))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(0, r):
                    if dx * dx + dy * dy + dz * dz * 1.5 <= r * r and rng.random() < 0.65:
                        if 0 <= sx + dx < SX and 0 <= sy + dy < SY and sz + dz < SZ:
                            grid[sx + dx, sy + dy, sz + dz] = 41

    cheb = build_cheb_pure_numpy(grid)
    return grid, cheb, h_map


# ==============================================================================
# SECTION 5: 64-SECOND / 6-ACT ANIMATION CHOREOGRAPHY
# ==============================================================================

def clamp01(x):
    return float(np.clip(x, 0.0, 1.0))


def smoothstep(t0, t1, t):
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    x = clamp01((t - t0) / (t1 - t0))
    return x * x * (3.0 - 2.0 * x)


def lerp(a, b, s):
    return a + (b - a) * s


def lerp_vec(a, b, s):
    return np.asarray(a, dtype=np.float32) * (1.0 - s) + np.asarray(b, dtype=np.float32) * s


def ground_or_porch_z(x, y):
    if 55.0 <= x <= 425.0 and 184.0 <= y <= 298.0:
        return 13.0
    if 222.0 <= x <= 258.0 and 176.0 <= y < 184.0:
        return 9.0 + (y - 176.0) * 0.5
    return 8.0


def get_scene_state(t, assets):
    parts = []
    spheres = []

    # 1. Batwing Saloon Doors
    door_pulse = 0.0
    for t_push, strength in [(21.5, 1.0), (48.0, 1.15), (50.8, 1.05), (53.0, 0.85)]:
        if t >= t_push:
            dt = t - t_push
            door_pulse += strength * np.exp(-dt * 1.05) * np.sin(dt * 4.8)
    door_ang_l = float(np.clip(door_pulse + 0.08 * np.sin(t * 1.1), -1.15, 1.15))
    door_ang_r = float(np.clip(-door_pulse - 0.08 * np.sin(t * 1.1 + 0.4), -1.15, 1.15))
    parts.append((assets["door_l"], np.array([229.0, 215.0, 15.0], dtype=np.float32),
                  rot_z(door_ang_l), 1.0, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
    parts.append((assets["door_r"], np.array([251.0, 215.0, 15.0], dtype=np.float32),
                  rot_z(door_ang_r), 1.0, np.array([11.0, 1.0, 0.0], dtype=np.float32)))

    # 2. Palomino Mare at Water Trough
    pal_head_p = -0.36 + 0.14 * np.sin(t * 0.9)
    pal_head_y = 0.12 * np.sin(t * 0.55)
    hp2, hs2, _, _ = pose_horse(
        assets["h_pal"], [150.0, 156.0, 8.0], yaw=-0.15, scale=0.72,
        head_pitch=pal_head_p, head_yaw=pal_head_y, tail_sway=0.22 * np.sin(t * 2.1),
    )
    parts += hp2; spheres += hs2

    # 3. Pinto Mustang tied to East Hitching Rail
    pinto_react = smoothstep(14.0, 18.0, t) * (1.0 - smoothstep(23.0, 27.0, t))
    hp3, hs3, _, _ = pose_horse(
        assets["h_pinto"], [292.0, 155.0, 8.0], yaw=-0.25, scale=0.72,
        gait_phase=t * 3.0, speed=0.12 * pinto_react,
        head_pitch=-0.10 + 0.18 * pinto_react, head_yaw=0.25 * np.sin(t * 0.8),
        tail_sway=-0.24 * np.sin(t * 1.9),
    )
    parts += hp3; spheres += hs3

    # 4. Cowgirl Clara
    s_clara_walk = smoothstep(19.0, 26.0, t)
    if s_clara_walk < 0.01:
        clara_pos = [134.0, 162.0, 8.0]
        clara_yaw = -1.35
        clara_amp = 0.0
        clara_arm_r = (0.78 + 0.16 * np.sin(t * 2.6), 0.0)
        clara_fp_r = 0.45
    elif s_clara_walk < 0.99:
        cx = lerp(134.0, 196.0, s_clara_walk)
        cy = lerp(162.0, 196.0, s_clara_walk)
        cz = ground_or_porch_z(cx, cy)
        clara_pos = [cx, cy, cz]
        clara_yaw = lerp(-1.35, -0.55, s_clara_walk)
        clara_amp = 0.85
        clara_arm_r = (0.0, 0.0)
        clara_fp_r = 0.25
    else:
        clara_pos = [196.0, 196.0, 13.0]
        clara_yaw = np.pi - 0.35
        clara_amp = 0.0
        clara_arm_r = (0.15, 0.0)
        clara_fp_r = 0.35
    p, s = pose_character(
        assets["clara"], clara_pos, yaw=clara_yaw, scale=0.66,
        walk_phase=t * 5.6, walk_amp=clara_amp,
        head_yaw=0.18 * np.sin(t * 0.7), arm_r_rot=clara_arm_r, farm_r_pitch=clara_fp_r,
    )
    parts += p; spheres += s

    # 5. Chestnut Stallion + Outlaw Red
    if t < 20.5:
        s_ride = smoothstep(0.0, 20.0, t)
        hx = lerp(352.0, 204.0, s_ride)
        hy = lerp(146.0, 152.0, s_ride) + 2.5 * np.sin(s_ride * np.pi)
        hyaw = lerp(np.pi * 0.5 - 0.04, 0.72, smoothstep(16.0, 20.5, t))
        hspeed = 0.92 * (1.0 - smoothstep(17.5, 20.5, t))
    else:
        hx, hy, hyaw, hspeed = 204.0, 152.0, 0.72, 0.0

    rear1 = np.sin(smoothstep(20.4, 23.0, t) * np.pi) * 0.85
    rear2 = np.sin(smoothstep(39.0, 41.5, t) * np.pi) * 0.45
    rear_amt = float(max(rear1, rear2))

    hp1, hs1, sad_pos, b_pitch = pose_horse(
        assets["h_chest"], [hx, hy, 8.0], yaw=hyaw, scale=0.72,
        gait_phase=t * 9.5, speed=hspeed,
        head_pitch=-0.08 + 0.15 * rear_amt, tail_sway=0.35 * np.sin(t * 4.5),
        rear=rear_amt,
    )
    parts += hp1; spheres += hs1

    if hspeed > 0.25:
        for k in range(3):
            phase_d = (t * 2.2 + k * 0.33) % 1.0
            back_dir = np.array([np.sin(hyaw), -np.cos(hyaw), 0.0], dtype=np.float32)
            d_pos = np.array([hx, hy, 9.2], dtype=np.float32) + back_dir * (8.0 + phase_d * 14.0)
            d_pos[2] += phase_d * 4.0
            d_sc = 0.55 * (1.0 - 0.65 * phase_d)
            parts.append((assets["dust_puff"], d_pos, rot_z(t + k), d_sc, np.array([4.5, 4.5, 3.5], dtype=np.float32)))

    if t < 23.5:
        rp, rs = pose_character(
            assets["outlaw"], sad_pos, yaw=hyaw, scale=0.68, riding=True,
            arm_l_rot=(0.40, 0.0), arm_r_rot=(0.40, 0.0),
            farm_l_pitch=0.72, farm_r_pitch=0.72, base_pitch=b_pitch,
        )
        parts += rp; spheres += rs
        R_h = rot_z(hyaw) @ rot_x(b_pitch)
        parts.append((assets["reins"], sad_pos + R_h @ np.array([0.0, 8.5, 4.2], dtype=np.float32),
                      R_h, 0.70, np.array([3.5, 0.0, 1.5], dtype=np.float32)))
    elif t < 25.5:
        sd = smoothstep(23.5, 25.5, t)
        rpos = lerp_vec(sad_pos, [215.0, 152.0, 8.0], sd)
        ryaw = lerp(hyaw, -0.35, sd)
        rp, rs = pose_character(assets["outlaw"], rpos, yaw=ryaw, scale=0.68, walk_phase=sd * np.pi, walk_amp=0.5)
        parts += rp; spheres += rs
    elif t < 44.5:
        sw = smoothstep(25.5, 31.0, t)
        rx = lerp(215.0, 224.0, sw)
        ry = lerp(152.0, 152.0, sw)
        ryaw = -0.35
        amp = 0.85 if t < 31.0 else 0.0
        tense_crouch = 0.55 * smoothstep(33.0, 35.5, t) * (1.0 - smoothstep(42.5, 44.5, t))
        hand_hover = 0.25 * smoothstep(34.0, 36.0, t) * (1.0 - smoothstep(42.5, 44.5, t))
        rp, rs = pose_character(
            assets["outlaw"], [rx, ry, 8.0], yaw=ryaw, scale=0.68,
            walk_phase=t * 5.2, walk_amp=amp, crouch=tense_crouch,
            arm_r_rot=(-hand_hover, 0.0), farm_r_pitch=0.35 + hand_hover * 1.4,
        )
        parts += rp; spheres += rs
    elif t < 54.0:
        se = smoothstep(44.5, 54.0, t)
        rx = lerp(224.0, 232.0, se)
        ry = lerp(152.0, 248.0, se)
        rz = ground_or_porch_z(rx, ry)
        rp, rs = pose_character(
            assets["outlaw"], [rx, ry, rz], yaw=lerp(-0.35, 0.0, smoothstep(44.5, 47.0, t)),
            scale=0.68, walk_phase=t * 6.0, walk_amp=0.9,
        )
        parts += rp; spheres += rs
    else:
        rp, rs = pose_character(
            assets["outlaw"], [230.0, 253.0, 13.0], yaw=0.0, scale=0.68,
            arm_r_rot=(0.45, 0.0), farm_r_pitch=0.6,
        )
        parts += rp; spheres += rs

    # 6. Sheriff Wyatt
    if t < 11.0:
        sw1 = smoothstep(0.0, 10.5, t)
        wx = lerp(352.0, 252.0, sw1)
        wy = 196.0
        wyaw = lerp(np.pi * 0.5, np.pi + 0.25, smoothstep(8.5, 11.0, t))
        w_amp = 0.85 * (1.0 - smoothstep(9.5, 11.0, t))
        w_hat = np.sin(smoothstep(7.0, 10.0, t) * np.pi) * 0.45
        p, s = pose_character(assets["wyatt"], [wx, wy, 13.0], yaw=wyaw, scale=0.68,
                              walk_phase=t * 5.4, walk_amp=w_amp, hat_tip=w_hat)
    elif t < 31.0:
        sw2 = smoothstep(23.0, 30.5, t)
        wx = lerp(252.0, 243.0, sw2)
        wy = lerp(196.0, 174.0, sw2)
        wz = ground_or_porch_z(wx, wy)
        wyaw = np.pi + 0.30
        w_amp = 0.8 * smoothstep(23.0, 24.5, t) * (1.0 - smoothstep(29.5, 31.0, t))
        p, s = pose_character(assets["wyatt"], [wx, wy, wz], yaw=wyaw, scale=0.68,
                              walk_phase=t * 5.2, walk_amp=w_amp, hat_tip=0.25 * (1.0 - sw2))
    elif t < 44.5:
        sw3 = smoothstep(31.0, 34.0, t)
        wx = lerp(243.0, 242.0, sw3)
        wy = lerp(174.0, 168.0, sw3)
        wz = ground_or_porch_z(wx, wy)
        tense_crouch = 0.55 * smoothstep(33.5, 36.0, t) * (1.0 - smoothstep(42.5, 44.5, t))
        hand_hover = 0.25 * smoothstep(34.0, 36.0, t) * (1.0 - smoothstep(42.5, 44.5, t))
        w_hat = np.sin(smoothstep(43.0, 44.5, t) * np.pi) * 0.55
        p, s = pose_character(
            assets["wyatt"], [wx, wy, wz], yaw=np.pi - 0.35, scale=0.68,
            walk_phase=t * 5.0, walk_amp=0.6 * (1.0 - sw3),
            crouch=tense_crouch, hat_tip=w_hat,
            arm_r_rot=(-hand_hover, 0.0), farm_r_pitch=0.35 + hand_hover * 1.4,
        )
    elif t < 54.5:
        se = smoothstep(45.5, 54.5, t)
        wx = lerp(242.0, 248.0, se)
        wy = lerp(168.0, 248.0, se)
        wz = ground_or_porch_z(wx, wy)
        p, s = pose_character(
            assets["wyatt"], [wx, wy, wz], yaw=lerp(np.pi - 0.35, 0.0, smoothstep(45.5, 48.0, t)),
            scale=0.68, walk_phase=t * 5.8, walk_amp=0.9,
        )
    else:
        p, s = pose_character(
            assets["wyatt"], [250.0, 253.0, 13.0], yaw=0.0, scale=0.68,
            hat_tip=0.25 * max(0.0, np.sin((t - 54.0) * 1.2)),
        )
    parts += p; spheres += s

    # 7. Bartender Gus
    if t < 20.5:
        gx, gy, gyaw, gamp = 240.0, 275.0, np.pi, 0.0
    elif t < 25.0:
        sg = smoothstep(20.5, 25.0, t)
        gx, gy, gyaw, gamp = 236.0, lerp(255.0, 204.0, sg), np.pi - 0.12, 0.85
    elif t < 44.5:
        gx, gy, gyaw, gamp = 236.0, 204.0, np.pi - 0.12, 0.0
    elif t < 51.0:
        sg = smoothstep(44.5, 51.0, t)
        gx, gy, gyaw, gamp = lerp(236.0, 240.0, sg), lerp(204.0, 275.0, sg), 0.0 if sg < 0.7 else np.pi, 0.85
    else:
        gx, gy, gyaw, gamp = 240.0, 275.0, np.pi, 0.0
    p, s = pose_character(
        assets["gus"], [gx, gy, 13.0], yaw=gyaw, scale=0.68,
        walk_phase=t * 5.2, walk_amp=gamp,
        arm_r_rot=(0.75 + 0.15 * np.sin(t * 2.0), 0.0), farm_r_pitch=0.55,
    )
    parts += p; spheres += s

    # 8. Tumbleweed & Chimney Smoke
    tw_x = 95.0 + ((t * 14.0) % 280.0)
    tw_y = 114.0 + 7.0 * np.sin(t * 0.45)
    tw_z = 12.2 + abs(np.sin(t * 3.1)) * 1.8
    parts.append((assets["tw"], np.array([tw_x, tw_y, tw_z], dtype=np.float32),
                  rot_y(t * 2.4) @ rot_z(0.5), 0.65, np.array([7.5, 7.5, 7.5], dtype=np.float32)))

    for k in range(5):
        sp_ph = (t * 0.28 + k * 0.20) % 1.0
        sx = 299.0 + sp_ph * 18.0 + 2.5 * np.sin(t + k)
        sy = 281.0 + sp_ph * 8.0
        sz = 124.0 + sp_ph * 28.0
        sc = 0.55 + sp_ph * 0.75
        parts.append((assets["smoke_puff"], np.array([sx, sy, sz], dtype=np.float32),
                      rot_z(t * 0.5 + k), sc, np.array([4.5, 4.5, 4.5], dtype=np.float32)))

    # 9. Lanterns & Sunlight Progression
    flicker1 = 1.0 + 0.07 * np.sin(t * 9.3) + 0.04 * np.cos(t * 14.7)
    flicker2 = 1.0 + 0.07 * np.cos(t * 8.1) + 0.04 * np.sin(t * 13.2)
    sunset_boost = 1.0 + 0.30 * (t / 64.0)
    point_lights = [
        (209.0, 185.0, 40.0, 52.0, (2.6 * flicker1 * sunset_boost, 1.45 * flicker1 * sunset_boost, 0.48 * flicker1)),
        (271.0, 185.0, 40.0, 52.0, (2.6 * flicker2 * sunset_boost, 1.45 * flicker2 * sunset_boost, 0.48 * flicker2)),
        (240.0, 232.0, 36.0, 68.0, (3.2 * sunset_boost, 1.68 * sunset_boost, 0.55)),
        (381.0, 184.0, 36.0, 46.0, (2.4 * flicker1 * sunset_boost, 1.35 * flicker1 * sunset_boost, 0.42)),
        (123.0, 174.0, 31.0, 42.0, (2.4 * flicker2 * sunset_boost, 1.35 * flicker2 * sunset_boost, 0.42)),
        (322.0, 174.0, 31.0, 42.0, (2.4 * flicker1 * sunset_boost, 1.35 * flicker1 * sunset_boost, 0.42)),
    ]

    sun_z = lerp(0.56, 0.40, t / 64.0)
    sun_dir = np.array([-0.72, -0.42, sun_z], dtype=np.float32)
    sun_warmth = lerp(1.04, 0.88, t / 64.0)

    dust_motes = assets["dust_base"] + assets["dust_vel"] * t
    dust_motes[:, 0] = 45.0 + np.mod(dust_motes[:, 0] - 45.0, 375.0)
    dust_motes[:, 1] = 70.0 + np.mod(dust_motes[:, 1] - 70.0, 155.0)
    dust_motes[:, 2] = 10.0 + np.mod(dust_motes[:, 2] - 10.0, 32.0)

    # 10. 6-Act Camera Path
    if t < 10.0:
        s = smoothstep(0.0, 10.0, t)
        cam_pos = lerp_vec([68.0, 52.0, 62.0], [138.0, 65.0, 34.0], s)
        cam_look = lerp_vec([225.0, 195.0, 32.0], [235.0, 185.0, 26.0], s)
        fov = lerp(52.0, 50.0, s)
    elif t < 20.0:
        s_in = smoothstep(10.0, 12.5, t)
        track_pos = np.array([hx - 42.0, 106.0, 22.0], dtype=np.float32)
        track_look = np.array([hx + 4.0, hy + 2.0, 19.0], dtype=np.float32)
        cam_pos = lerp_vec([138.0, 65.0, 34.0], track_pos, s_in)
        cam_look = lerp_vec([235.0, 185.0, 26.0], track_look, s_in)
        fov = lerp(50.0, 45.0, s_in)
    elif t < 32.0:
        s = smoothstep(20.0, 32.0, t)
        s_in = smoothstep(20.0, 22.0, t)
        p_start = np.array([hx - 42.0, 106.0, 22.0], dtype=np.float32)
        l_start = np.array([hx + 4.0, hy + 2.0, 19.0], dtype=np.float32)
        p_mid = lerp_vec([226.0, 118.0, 27.0], [236.0, 134.0, 24.0], s)
        l_mid = lerp_vec([236.0, 206.0, 28.0], [236.0, 198.0, 22.0], s)
        cam_pos = lerp_vec(p_start, p_mid, s_in)
        cam_look = lerp_vec(l_start, l_mid, s_in)
        fov = lerp(45.0, 48.0, s_in)
    elif t < 44.0:
        s = smoothstep(32.0, 44.0, t)
        s_in = smoothstep(32.0, 34.0, t)
        ang = lerp(-2.35, -0.75, s)
        orbit_pos = np.array([233.0 + 46.0 * np.cos(ang), 160.0 + 36.0 * np.sin(ang), 20.5], dtype=np.float32)
        orbit_look = np.array([233.0, 162.0, 19.0], dtype=np.float32)
        cam_pos = lerp_vec([236.0, 134.0, 24.0], orbit_pos, s_in)
        cam_look = lerp_vec([236.0, 198.0, 22.0], orbit_look, s_in)
        fov = lerp(48.0, 46.0, s_in)
    elif t < 54.0:
        s = smoothstep(44.0, 54.0, t)
        s_in = smoothstep(44.0, 46.5, t)
        glide_pos = lerp_vec([240.0, 152.0, 24.0], [240.0, 220.0, 25.0], s)
        glide_look = lerp_vec([240.0, 215.0, 25.0], [240.0, 275.0, 23.0], s)
        ang_end = -0.75
        prev_pos = np.array([233.0 + 46.0 * np.cos(ang_end), 160.0 + 36.0 * np.sin(ang_end), 20.5], dtype=np.float32)
        cam_pos = lerp_vec(prev_pos, glide_pos, s_in)
        cam_look = lerp_vec([233.0, 162.0, 19.0], glide_look, s_in)
        fov = lerp(46.0, 56.0, s)
    else:
        s = smoothstep(54.0, 64.0, t)
        if s < 0.35:
            ss = s / 0.35
            cam_pos = lerp_vec([240.0, 220.0, 25.0], [215.0, 145.0, 36.0], ss)
            cam_look = lerp_vec([240.0, 275.0, 23.0], [240.0, 210.0, 32.0], ss)
            fov = lerp(56.0, 54.0, ss)
        else:
            ss = (s - 0.35) / 0.65
            cam_pos = lerp_vec([215.0, 145.0, 36.0], [105.0, 36.0, 98.0], ss)
            cam_look = lerp_vec([240.0, 210.0, 32.0], [242.0, 205.0, 32.0], ss)
            fov = 54.0

    return {
        "cam_pos": cam_pos,
        "cam_look": cam_look,
        "fov": float(fov),
        "parts": parts,
        "spheres": spheres,
        "point_lights": point_lights,
        "sun_dir": sun_dir,
        "sun_warmth": float(sun_warmth),
        "dust_motes": dust_motes,
    }


# ==============================================================================
# SECTION 6: KEYFRAME RENDERING, SEQUENCE & MAIN ENTRY
# ==============================================================================

_G_RENDERER = None
_G_ASSETS = None


def _init_worker(grid, cheb):
    global _G_RENDERER, _G_ASSETS
    _G_RENDERER = VoxelRenderer(grid, cheb=cheb)
    _G_ASSETS = create_all_assets()


def _render_sequence_frame(task):
    idx, t_sec, W, H, out_path, use_pyramid = task
    st = get_scene_state(t_sec, _G_ASSETS)
    img = _G_RENDERER.render(
        W, H,
        cam_pos=st["cam_pos"],
        cam_look=st["cam_look"],
        fov=st["fov"],
        dynamic_parts=st["parts"],
        shadow_spheres=st["spheres"],
        point_lights=st["point_lights"],
        sun_dir=st["sun_dir"],
        sun_warmth=st["sun_warmth"],
        dust_motes=st["dust_motes"],
        use_pyramid=use_pyramid,
    )
    cv2.imwrite(out_path, img)
    return idx


def render_keyframes(renderer, assets, out_dir, W=960, H=540, use_pyramid=True):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Character & Horse Lineup Still
    lineup_parts, lineup_spheres = [], []
    p, s = pose_character(assets["wyatt"], [195.0, 145.0, 8.0], yaw=np.pi + 0.15, scale=0.68, hat_tip=0.45, farm_r_pitch=0.45)
    lineup_parts += p; lineup_spheres += s
    p, s = pose_character(assets["gus"], [215.0, 145.0, 8.0], yaw=np.pi - 0.10, scale=0.68, arm_r_rot=(0.75, 0.0), farm_r_pitch=0.55)
    lineup_parts += p; lineup_spheres += s
    p, s = pose_character(assets["clara"], [235.0, 145.0, 8.0], yaw=np.pi + 0.08, scale=0.66, walk_phase=0.4, walk_amp=0.3)
    lineup_parts += p; lineup_spheres += s
    hp, hs, sad_pos, bp = pose_horse(assets["h_chest"], [265.0, 148.0, 8.0], yaw=np.pi + 0.65, scale=0.72, gait_phase=1.1, speed=0.85, tail_sway=0.3)
    lineup_parts += hp; lineup_spheres += hs
    rp, rs = pose_character(assets["outlaw"], sad_pos, yaw=np.pi + 0.65, scale=0.68, riding=True,
                            arm_l_rot=(0.40, 0.0), arm_r_rot=(0.40, 0.0), farm_l_pitch=0.72, farm_r_pitch=0.72, base_pitch=bp)
    lineup_parts += rp; lineup_spheres += rs

    img_lineup = renderer.render(
        W, H, cam_pos=[230.0, 96.0, 26.0], cam_look=[232.0, 152.0, 19.0], fov=44.0,
        dynamic_parts=lineup_parts, shadow_spheres=lineup_spheres,
        sun_dir=[-0.65, -0.45, 0.55], use_pyramid=False,
    )
    cv2.imwrite(os.path.join(out_dir, "00_character_horse_lineup.png"), img_lineup)
    print("Saved: 00_character_horse_lineup.png")

    # 2. All 6 Storyboard Acts
    keyframes = [
        (3.5,  "01_act1_establishing_town.png",  "ACT 1: Sundown Over Red Mesa Town"),
        (15.5, "02_act2_outlaw_arrival.png",     "ACT 2: Outlaw Red Gallops In"),
        (22.2, "03_act3_saloon_porch.png",       "ACT 3: Horse Rears & Batwing Entrance"),
        (37.5, "04_act4_street_standoff.png",    "ACT 4: Main Street Standoff"),
        (50.5, "05_act5_saloon_interior.png",    "ACT 5: Entering Red Mesa Saloon"),
        (63.0, "06_act6_twilight_finale.png",    "ACT 6: Twilight Over Red Mesa"),
    ]

    thumbs = []
    for t_sec, fname, label in keyframes:
        t0 = time.time()
        st = get_scene_state(t_sec, assets)
        img = renderer.render(
            W, H,
            cam_pos=st["cam_pos"],
            cam_look=st["cam_look"],
            fov=st["fov"],
            dynamic_parts=st["parts"],
            shadow_spheres=st["spheres"],
            point_lights=st["point_lights"],
            sun_dir=st["sun_dir"],
            sun_warmth=st["sun_warmth"],
            dust_motes=st["dust_motes"],
            use_pyramid=use_pyramid,
        )
        out_path = os.path.join(out_dir, fname)
        cv2.imwrite(out_path, img)
        print(f"Saved: {fname} (t={t_sec:.1f}s) in {time.time() - t0:.2f}s")

        th = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
        bar = np.zeros((32, 480, 3), dtype=np.uint8)
        bar[:] = (28, 22, 20)
        cv2.putText(bar, f"{label} (t={t_sec:.1f}s)", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 195, 165), 1, cv2.LINE_AA)
        thumbs.append(np.vstack([th, bar]))

    # 3. 3x2 Contact Sheet
    row1 = np.hstack(thumbs[0:3])
    row2 = np.hstack(thumbs[3:6])
    sheet = np.vstack([row1, row2])
    cv2.imwrite(os.path.join(out_dir, "07_storyboard_contact_sheet.png"), sheet)
    print("Saved: 07_storyboard_contact_sheet.png")


def main():
    parser = argparse.ArgumentParser(description="Micro-Voxel Western Scene & PNG Generator")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["keyframes", "sequence", "single"],
        default="keyframes",
        help="Render mode: 'keyframes' (hero stills & 6-act contact sheet), 'sequence' (frame-by-frame PNG sequence), or 'single' (one timestamp)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="western_renders",
        help="Directory where PNG images will be saved",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=960,
        help="Render width in pixels (e.g. 960 for stills, 640 for sequence)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=540,
        help="Render height in pixels (e.g. 540 for stills, 360 for sequence)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Framerate for frame sequence timing calculation",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=64.0,
        help="Total scene duration in seconds (default: 64.0s)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Starting frame index for sequence mode",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Ending frame index (inclusive) for sequence mode",
    )
    parser.add_argument(
        "--single-time",
        type=float,
        default=22.2,
        help="Timestamp in seconds when using --mode single",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel multiprocessing worker processes (default: 4)",
    )
    parser.add_argument(
        "--no-pyramid",
        action="store_true",
        help="Disable quarter-resolution depth pyramid acceleration",
    )

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 66)
    print("   MICRO-VOXEL WESTERN SCENE & STORYBOARD ENGINE (PNG ONLY)")
    print("=" * 66)
    print("Constructing 480 x 360 x 160 town grid (27.6M micro-voxels)...")
    t0 = time.time()
    grid, cheb, _ = build_western_town()
    print(f"World built in {time.time() - t0:.2f}s | Solid micro-voxels: {np.sum(grid > 0):,}")

    use_pyr = not args.no_pyramid

    if args.mode == "keyframes":
        print(f"\n[Mode: Keyframes] Output directory: '{args.out_dir}'")
        print(f"Resolution: {args.width}x{args.height} | Pyramid Prepass: {use_pyr}")
        renderer = VoxelRenderer(grid, cheb=cheb)
        assets = create_all_assets()
        t_k = time.time()
        render_keyframes(
            renderer, assets, args.out_dir,
            W=args.width, H=args.height, use_pyramid=use_pyr
        )
        print(f"\nAll keyframe stills and contact sheet rendered in {time.time() - t_k:.1f}s!")

    elif args.mode == "single":
        print(f"\n[Mode: Single Frame] Rendering timestamp t = {args.single_time:.2f}s...")
        renderer = VoxelRenderer(grid, cheb=cheb)
        assets = create_all_assets()
        st = get_scene_state(args.single_time, assets)
        t_s = time.time()
        img = renderer.render(
            args.width,
            args.height,
            cam_pos=st["cam_pos"],
            cam_look=st["cam_look"],
            fov=st["fov"],
            dynamic_parts=st["parts"],
            shadow_spheres=st["spheres"],
            point_lights=st["point_lights"],
            sun_dir=st["sun_dir"],
            sun_warmth=st["sun_warmth"],
            dust_motes=st["dust_motes"],
            use_pyramid=use_pyr,
        )
        out_fn = os.path.join(args.out_dir, f"frame_t{args.single_time:05.2f}.png")
        cv2.imwrite(out_fn, img)
        print(f"Saved {out_fn} in {time.time() - t_s:.2f}s")

    elif args.mode == "sequence":
        total_frames = int(round(args.duration * args.fps))
        end_f = args.end_frame if args.end_frame is not None else total_frames
        frame_indices = list(range(args.start_frame, min(end_f, total_frames)))

        print(f"\n[Mode: Frame Sequence] Rendering frames {args.start_frame} to {frame_indices[-1]} ({len(frame_indices)} frames total)")
        print(f"Resolution: {args.width}x{args.height} @ {args.fps}fps | Multiprocessing Pool: {args.workers} workers")
        print("Notice: Frames are strictly saved as individual lossless PNGs.\n")

        tasks = []
        for f_idx in frame_indices:
            t_sec = f_idx / float(args.fps)
            fn = os.path.join(args.out_dir, f"frame_{f_idx:05d}.png")
            tasks.append((f_idx, t_sec, args.width, args.height, fn, use_pyr))

        t_seq = time.time()
        completed = 0
        with Pool(args.workers, initializer=_init_worker, initargs=(grid, cheb)) as pool:
            for idx in pool.imap_unordered(_render_sequence_frame, tasks):
                completed += 1
                elapsed = time.time() - t_seq
                fps_render = completed / max(elapsed, 1e-4)
                eta = (len(tasks) - completed) / max(fps_render, 1e-4)
                print(
                    f"[{completed:04d}/{len(tasks):04d}] Frame {idx:05d}.png written | "
                    f"{fps_render:.2f} frames/s | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s",
                    end="\r",
                )

        print(f"\nSequence complete! Saved {len(tasks)} PNG frames in {time.time() - t_seq:.1f}s.")

    print("\nAll tasks finished successfully. Check the output directory for your PNGs.")


if __name__ == "__main__":
    main()

