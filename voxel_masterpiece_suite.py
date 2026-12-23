"""
================================================================================
  VOXEL ARCHITECTURAL MASTERPIECE SUITE
  Pure Python + NumPy + OpenCV (cv2) only
  
  Features:
  - Hierarchical L_inf Chebyshev Acceleration Grid (coarse empty-space skipping)
  - 3D Emissive GI Irradiance Volume (sparse diffusion with occlusion attenuation)
  - Physically inspired shading: Soft jittered sun shadows, 8-neighbor corner AO,
    normal-cone cavity darkening, Blinn-Phong speculars, calm water ripples,
    underwater depth refraction, and Big-Block edge bevel highlighting
  - Post-processing: Area SSAA downsampling, Multi-Scale Gaussian HDR Bloom,
    ACES Filmic Tone Mapping, sRGB conversion, and cinematic vignette
  - Cross-platform process-tile parallelism (POSIX fork & Windows/macOS spawn)
  - 6 Complete Architectural Dioramas + Scale Comparison + Master Gallery Poster
================================================================================
"""

import os
import time
import multiprocessing as mp
import numpy as np
import cv2


# ==============================================================================
# SECTION 1: CORE VOXEL ENGINE & ACCELERATED RAYTRACER
# ==============================================================================

class MaterialRegistry:
    """Stores material attributes: albedo, emission, reflection, roughness, etc."""
    def __init__(self):
        self.albedo = np.zeros((256, 3), dtype=np.float32)
        self.emit = np.zeros((256, 3), dtype=np.float32)
        self.reflect = np.zeros(256, dtype=np.float32)
        self.rough = np.ones(256, dtype=np.float32)
        self.transp = np.zeros(256, dtype=np.float32)
        self.jitter = np.zeros(256, dtype=np.float32)
        self.is_water = np.zeros(256, dtype=bool)

    def add(self, idx, rgb, emit=(0.0, 0.0, 0.0), reflect=0.0, rough=0.85,
            transp=0.0, jitter=0.04, is_water=False):
        c = np.array(rgb, dtype=np.float32)
        if c.max() > 1.0:
            c = c / 255.0
        # Convert sRGB palette color to linear color space
        self.albedo[idx] = np.power(np.clip(c, 0.0, 1.0), 2.2)
        self.emit[idx] = np.array(emit, dtype=np.float32)
        self.reflect[idx] = reflect
        self.rough[idx] = rough
        self.transp[idx] = transp
        self.jitter[idx] = jitter
        self.is_water[idx] = is_water
        return idx


def build_acceleration_grid(grid, B=4, max_dist=32):
    """Computes a coarse Chebyshev (L_inf) distance field for empty space skipping."""
    W, H, D = grid.shape
    pw = (B - W % B) % B
    ph = (B - H % B) % B
    pd = (B - D % B) % B
    if pw or ph or pd:
        g_pad = np.pad(grid, ((0, pw), (0, ph), (0, pd)), mode='constant', constant_values=0)
    else:
        g_pad = grid
    Wp, Hp, Dp = g_pad.shape
    cw, ch, cd = Wp // B, Hp // B, Dp // B
    c_occ = (g_pad.reshape(cw, B, ch, B, cd, B).max(axis=(1, 3, 5)) > 0)
    dist_c = np.where(c_occ, 0, max_dist + 1).astype(np.int32)
    for _ in range(max_dist):
        p = np.pad(dist_c, 1, mode='constant', constant_values=max_dist + 1)
        mx = np.minimum(np.minimum(p[:-2, :, :], p[1:-1, :, :]), p[2:, :, :])
        mxy = np.minimum(np.minimum(mx[:, :-2, :], mx[:, 1:-1, :]), mx[:, 2:, :])
        mxyz = np.minimum(np.minimum(mxy[:, :, :-2], mxy[:, :, 1:-1]), mxy[:, :, 2:])
        new_d = np.minimum(dist_c, mxyz + 1)
        if np.array_equal(new_d, dist_c):
            break
        dist_c = new_d
    return np.minimum(dist_c, max_dist)


def build_emissive_volume(grid, mats, B=4, blur_iters=9):
    """Builds a coarse 3D diffuse irradiance volume for realistic bounce light."""
    emit_lut = mats.emit
    is_emit = np.max(emit_lut, axis=1) > 1e-5
    if not np.any(is_emit):
        return None
    emit_pts = np.argwhere(is_emit[grid])
    if len(emit_pts) == 0:
        return None
    W, H, D = grid.shape
    cw = (W + B - 1) // B
    ch = (H + B - 1) // B
    cd = (D + B - 1) // B
    vol = np.zeros((cw, ch, cd, 3), dtype=np.float32)
    em_vals = emit_lut[grid[emit_pts[:, 0], emit_pts[:, 1], emit_pts[:, 2]]]
    cx = emit_pts[:, 0] // B
    cy = emit_pts[:, 1] // B
    cz = emit_pts[:, 2] // B
    np.add.at(vol, (cx, cy, cz), em_vals / float(B * B * B))
    pw = cw * B - W
    ph = ch * B - H
    pd = cd * B - D
    g_pad = np.pad(grid, ((0, pw), (0, ph), (0, pd)), mode='constant') if (pw or ph or pd) else grid
    occ = ((g_pad > 0).reshape(cw, B, ch, B, cd, B).sum(axis=(1, 3, 5)) > (0.35 * B * B * B)).astype(np.float32)
    src = vol.copy()
    for _ in range(blur_iters):
        p = np.pad(vol, ((1, 1), (1, 1), (1, 1), (0, 0)), mode='constant')
        v_new = (
            p[1:-1, 1:-1, 1:-1] * 2.0 +
            p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] +
            p[1:-1, :-2, 1:-1] + p[1:-1, 2:, 1:-1] +
            p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
        ) / 8.0
        v_new = v_new * (1.0 - 0.35 * occ[..., None]) * 0.94
        vol = np.maximum(v_new, src)
    return vol


def raytrace_grid(grid, dist_c, origins, dirs, B=4, max_steps=650, ignore_mask=None):
    """Hierarchical DDA with branchless coarse jumping and 1D indexing."""
    W, H, D = grid.shape
    flat_grid = grid.ravel()
    sx, sy = H * D, D
    flat_dc = dist_c.ravel()
    _, ch_d, cd_d = dist_c.shape
    dc_sx, dc_sy = ch_d * cd_d, cd_d
    N = origins.shape[0]

    eps = 1e-6
    valid_d = np.abs(dirs) > eps
    safe_d = np.where(valid_d, dirs, 1.0)
    inv_d = np.where(valid_d, 1.0 / safe_d, 1e12).astype(np.float32)

    t0s = (0.0 - origins) * inv_d
    t1s = (np.array([W, H, D], dtype=np.float32) - origins) * inv_d
    t_enter = np.maximum(np.max(np.minimum(t0s, t1s), axis=1), 0.0)
    t_exit = np.min(np.maximum(t0s, t1s), axis=1)

    active = np.where(t_exit > t_enter + 1e-4)[0]
    hit_t = np.full(N, -1.0, dtype=np.float32)
    hit_vox = np.zeros((N, 3), dtype=np.int32)
    hit_norm = np.zeros((N, 3), dtype=np.int8)
    hit_mat = np.zeros(N, dtype=np.uint8)
    hit_pos = np.zeros((N, 3), dtype=np.float32)
    if len(active) == 0:
        return hit_t, hit_vox, hit_norm, hit_mat, hit_pos

    t_cur = t_enter[active] + 5e-4
    o_act = origins[active].astype(np.float32)
    d_act = dirs[active].astype(np.float32)
    id_act = inv_d[active]
    sign_d = np.where(d_act >= 0, 1, -1).astype(np.int32)
    step_sign = (d_act >= 0).astype(np.int32)

    t_min_axes = np.minimum(t0s[active], t1s[active])
    last_ax = np.argmax(t_min_axes, axis=1).astype(np.int8)
    pos = o_act + d_act * t_cur[:, None]

    for _ in range(max_steps):
        if len(active) == 0:
            break
        vox = np.floor(pos).astype(np.int32)
        in_b = (
            (vox[:, 0] >= 0) & (vox[:, 0] < W) &
            (vox[:, 1] >= 0) & (vox[:, 1] < H) &
            (vox[:, 2] >= 0) & (vox[:, 2] < D)
        )
        if not np.all(in_b):
            active = active[in_b]; o_act = o_act[in_b]; d_act = d_act[in_b]
            id_act = id_act[in_b]; t_cur = t_cur[in_b]; pos = pos[in_b]
            vox = vox[in_b]; last_ax = last_ax[in_b]; sign_d = sign_d[in_b]; step_sign = step_sign[in_b]
            if len(active) == 0:
                break

        mat = flat_grid[vox[:, 0] * sx + vox[:, 1] * sy + vox[:, 2]]
        if ignore_mask is not None:
            hit = (mat > 0) & (~ignore_mask[mat])
        else:
            hit = mat > 0

        if np.any(hit):
            hi = active[hit]
            hit_mat[hi] = mat[hit]
            hit_vox[hi] = vox[hit]
            hit_t[hi] = t_cur[hit]
            hit_pos[hi] = pos[hit]
            nrm = np.zeros((np.sum(hit), 3), dtype=np.int8)
            la = last_ax[hit]
            sd = sign_d[hit]
            for ax in range(3):
                m = la == ax
                nrm[m, ax] = -sd[m, ax]
            hit_norm[hi] = nrm

            keep = ~hit
            if not np.any(keep):
                break
            active = active[keep]; o_act = o_act[keep]; d_act = d_act[keep]
            id_act = id_act[keep]; t_cur = t_cur[keep]; pos = pos[keep]
            vox = vox[keep]; last_ax = last_ax[keep]; sign_d = sign_d[keep]; step_sign = step_sign[keep]

        c_vox = vox // B
        k = flat_dc[c_vox[:, 0] * dc_sx + c_vox[:, 1] * dc_sy + c_vox[:, 2]]

        fine_b = vox + step_sign
        coarse_b = (c_vox + np.where(step_sign == 1, k[:, None], 1 - k[:, None])) * B
        target_b = np.where((k > 0)[:, None], coarse_b, fine_b).astype(np.float32)

        dt = (target_b - pos) * id_act
        dt = np.where(np.abs(d_act) < 1e-7, 1e12, dt)
        dt = np.maximum(dt, 0.0)

        dt0 = dt[:, 0]
        dt1 = dt[:, 1]
        dt2 = dt[:, 2]
        ax = (dt1 < dt0).astype(np.int8)
        m01 = np.minimum(dt0, dt1)
        m_lt = dt2 < m01
        ax = np.where(m_lt, np.int8(2), ax)
        min_dt = np.minimum(m01, dt2) + 2e-4
        t_cur += min_dt
        pos = o_act + d_act * t_cur[:, None]
        last_ax = ax.astype(np.int8)

    return hit_t, hit_vox, hit_norm, hit_mat, hit_pos


def raytrace_shadow(grid, dist_c, origins, dirs, B=4, max_steps=400, ignore_mask=None):
    """Traces shadow rays returning occlusion booleans."""
    W, H, D = grid.shape
    flat_grid = grid.ravel()
    sx, sy = H * D, D
    flat_dc = dist_c.ravel()
    _, ch_d, cd_d = dist_c.shape
    dc_sx, dc_sy = ch_d * cd_d, cd_d
    N = origins.shape[0]
    occluded = np.zeros(N, dtype=bool)
    if N == 0:
        return occluded

    eps = 1e-6
    valid_d = np.abs(dirs) > eps
    safe_d = np.where(valid_d, dirs, 1.0)
    inv_d = np.where(valid_d, 1.0 / safe_d, 1e12).astype(np.float32)

    active = np.arange(N, dtype=np.int32)
    t_cur = np.full(N, 2e-2, dtype=np.float32)
    o_act = origins.astype(np.float32)
    d_act = dirs.astype(np.float32)
    id_act = inv_d
    step_sign = (d_act >= 0).astype(np.int32)
    pos = o_act + d_act * t_cur[:, None]

    for _ in range(max_steps):
        if len(active) == 0:
            break
        vox = np.floor(pos).astype(np.int32)
        in_b = (
            (vox[:, 0] >= 0) & (vox[:, 0] < W) &
            (vox[:, 1] >= 0) & (vox[:, 1] < H) &
            (vox[:, 2] >= 0) & (vox[:, 2] < D)
        )
        if not np.all(in_b):
            active = active[in_b]; o_act = o_act[in_b]; d_act = d_act[in_b]
            id_act = id_act[in_b]; t_cur = t_cur[in_b]; pos = pos[in_b]
            vox = vox[in_b]; step_sign = step_sign[in_b]
            if len(active) == 0:
                break

        mat = flat_grid[vox[:, 0] * sx + vox[:, 1] * sy + vox[:, 2]]
        if ignore_mask is not None:
            hit = (mat > 0) & (~ignore_mask[mat])
        else:
            hit = mat > 0

        if np.any(hit):
            occluded[active[hit]] = True
            keep = ~hit
            if not np.any(keep):
                break
            active = active[keep]; o_act = o_act[keep]; d_act = d_act[keep]
            id_act = id_act[keep]; t_cur = t_cur[keep]; pos = pos[keep]
            vox = vox[keep]; step_sign = step_sign[keep]

        c_vox = vox // B
        k = flat_dc[c_vox[:, 0] * dc_sx + c_vox[:, 1] * dc_sy + c_vox[:, 2]]
        fine_b = vox + step_sign
        coarse_b = (c_vox + np.where(step_sign == 1, k[:, None], 1 - k[:, None])) * B
        target_b = np.where((k > 0)[:, None], coarse_b, fine_b).astype(np.float32)

        dt = (target_b - pos) * id_act
        dt = np.where(np.abs(d_act) < 1e-7, 1e12, dt)
        dt = np.maximum(dt, 0.0)
        dt0 = dt[:, 0]
        dt1 = dt[:, 1]
        dt2 = dt[:, 2]
        m01 = np.minimum(dt0, dt1)
        min_dt = np.minimum(m01, dt2) + 2e-4
        t_cur += min_dt
        pos = o_act + d_act * t_cur[:, None]

    return occluded


def compute_corner_ao(grid, vox, norm, pos, ignore_mask=None):
    """MagicaVoxel-style corner ambient occlusion on voxel faces."""
    W, H, D = grid.shape
    N = vox.shape[0]
    if N == 0:
        return np.ones(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    front = vox + norm
    frac = np.clip(pos - vox.astype(np.float32), 0.0, 1.0)
    abs_n = np.abs(norm)
    ax = np.argmax(abs_n, axis=1)

    def sample_occ(cx, cy, cz):
        valid = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H) & (cz >= 0) & (cz < D)
        cx_c = np.clip(cx, 0, W - 1)
        cy_c = np.clip(cy, 0, H - 1)
        cz_c = np.clip(cz, 0, D - 1)
        m = grid[cx_c, cy_c, cz_c]
        occ = valid & (m > 0)
        if ignore_mask is not None:
            occ = occ & (~ignore_mask[m])
        return occ.astype(np.float32)

    u = np.zeros(N, dtype=np.float32)
    v = np.zeros(N, dtype=np.float32)
    t1 = np.zeros((N, 3), dtype=np.int32)
    t2 = np.zeros((N, 3), dtype=np.int32)

    m0 = ax == 0
    if np.any(m0):
        t1[m0, 1] = 1; t2[m0, 2] = 1
        u[m0] = frac[m0, 1]; v[m0] = frac[m0, 2]
    m1 = ax == 1
    if np.any(m1):
        t1[m1, 0] = 1; t2[m1, 2] = 1
        u[m1] = frac[m1, 0]; v[m1] = frac[m1, 2]
    m2 = ax == 2
    if np.any(m2):
        t1[m2, 0] = 1; t2[m2, 1] = 1
        u[m2] = frac[m2, 0]; v[m2] = frac[m2, 1]

    n_p1 = sample_occ(front[:, 0] + t1[:, 0], front[:, 1] + t1[:, 1], front[:, 2] + t1[:, 2])
    n_m1 = sample_occ(front[:, 0] - t1[:, 0], front[:, 1] - t1[:, 1], front[:, 2] - t1[:, 2])
    n_p2 = sample_occ(front[:, 0] + t2[:, 0], front[:, 1] + t2[:, 1], front[:, 2] + t2[:, 2])
    n_m2 = sample_occ(front[:, 0] - t2[:, 0], front[:, 1] - t2[:, 1], front[:, 2] - t2[:, 2])

    c_pp = sample_occ(front[:, 0] + t1[:, 0] + t2[:, 0], front[:, 1] + t1[:, 1] + t2[:, 1], front[:, 2] + t1[:, 2] + t2[:, 2])
    c_pm = sample_occ(front[:, 0] + t1[:, 0] - t2[:, 0], front[:, 1] + t1[:, 1] - t2[:, 1], front[:, 2] + t1[:, 2] - t2[:, 2])
    c_mp = sample_occ(front[:, 0] - t1[:, 0] + t2[:, 0], front[:, 1] - t1[:, 1] + t2[:, 1], front[:, 2] - t1[:, 2] + t2[:, 2])
    c_mm = sample_occ(front[:, 0] - t1[:, 0] - t2[:, 0], front[:, 1] - t1[:, 1] - t2[:, 1], front[:, 2] - t1[:, 2] - t2[:, 2])

    def vertex_ao(s1, s2, c):
        occ_cnt = np.where((s1 > 0.5) & (s2 > 0.5), 3.0, s1 + s2 + c)
        return 1.0 - occ_cnt * 0.20

    ao_mm = vertex_ao(n_m1, n_m2, c_mm)
    ao_pm = vertex_ao(n_p1, n_m2, c_pm)
    ao_mp = vertex_ao(n_m1, n_p2, c_mp)
    ao_pp = vertex_ao(n_p1, n_p2, c_pp)

    ao = (
        ao_mm * (1 - u) * (1 - v) +
        ao_pm * u * (1 - v) +
        ao_mp * (1 - u) * v +
        ao_pp * u * v
    )

    s2 = sample_occ(vox[:, 0] + norm[:, 0] * 2, vox[:, 1] + norm[:, 1] * 2, vox[:, 2] + norm[:, 2] * 2)
    s4 = sample_occ(vox[:, 0] + norm[:, 0] * 4, vox[:, 1] + norm[:, 1] * 4, vox[:, 2] + norm[:, 2] * 4)
    ao *= (1.0 - 0.12 * s2 - 0.08 * s4)
    return np.clip(ao, 0.2, 1.0), u, v


def evaluate_sky(dirs, sun_dir, sky_cfg):
    """Panoramic sky gradient, horizon glow, and solar disc."""
    z = np.clip(dirs[:, 2], -1.0, 1.0)
    t_up = np.power(np.clip(z, 0.0, 1.0), 0.55)
    sky = (
        sky_cfg["horizon"][None, :] * (1.0 - t_up[:, None]) +
        sky_cfg["zenith"][None, :] * t_up[:, None]
    )
    below = z < 0
    if np.any(below):
        t_down = np.power(np.clip(-z[below] / 0.22, 0.0, 1.0), 0.65)[:, None]
        sky[below] = sky_cfg["horizon"][None, :] * (1.0 - t_down) + sky_cfg["ground"][None, :] * t_down

    cos_sun = np.clip(dirs @ sun_dir, -1.0, 1.0)
    halo = np.power(np.maximum(cos_sun, 0.0), 16.0) * 0.45 + np.power(np.maximum(cos_sun, 0.0), 160.0) * 1.8
    disc = np.where(cos_sun > 0.9994, 8.0, 0.0)
    sky += sky_cfg["sun_color"][None, :] * (halo + disc)[:, None]
    return sky


def shade_hits(grid, dist_c, mats, hit_t, hit_vox, hit_norm, hit_mat, hit_pos,
               dirs, sun_dir, sky_cfg, gi_vol=None, B=4,
               soft_shadows=1, bevel=0.0, ao_strength=1.0, ignore_water_shadow=True,
               rng_seed=42):
    """Full shading pass: GI bounce, soft shadows, speculars, bevel, and fog."""
    colors = evaluate_sky(dirs, sun_dir, sky_cfg)
    hit_mask = hit_mat > 0
    if not np.any(hit_mask):
        return colors

    hi = np.where(hit_mask)[0]
    hv = hit_vox[hi]
    hn = hit_norm[hi].astype(np.float32)
    hm = hit_mat[hi]
    hp = hit_pos[hi]
    ht = hit_t[hi]
    hd = dirs[hi]

    alb = mats.albedo[hm]
    emit = mats.emit[hm]
    jit = mats.jitter[hm]
    refl = mats.reflect[hm]
    rough = mats.rough[hm]

    h_val = ((hv[:, 0] * 73856093) ^ (hv[:, 1] * 19349663) ^ (hv[:, 2] * 83492791)) & 0xFFFF
    h_flt = (h_val.astype(np.float32) / 65535.0 - 0.5) * 2.0
    alb = np.clip(alb * (1.0 + h_flt[:, None] * jit[:, None]), 0.0, 1.0)

    ignore_m = mats.is_water if ignore_water_shadow else None
    ao, u, v = compute_corner_ao(grid, hv, hit_norm[hi], hp, ignore_mask=ignore_m)
    ao = 1.0 - (1.0 - ao) * ao_strength

    if bevel > 0.0:
        edge_dist = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
        bevel_mask = np.clip((0.09 - edge_dist) / 0.09, 0.0, 1.0)
        top_edge = np.where(hit_norm[hi, 2] > 0, -0.22, -0.32).astype(np.float32)
        rim_catch = np.clip((0.14 - edge_dist) / 0.14, 0.0, 1.0) * np.clip(1.0 - bevel_mask * 1.4, 0.0, 1.0)
        alb = np.clip(alb * (1.0 + bevel * (bevel_mask * top_edge + rim_catch * 0.14)[:, None]), 0.0, 1.0)

    is_w = mats.is_water[hm]
    if np.any(is_w):
        wx = hp[is_w, 0]
        wy = hp[is_w, 1]
        ripple_x = np.sin(wx * 0.55 + wy * 0.30) * 0.008 + np.cos(wx * 1.3 - wy * 0.8) * 0.004
        ripple_y = np.cos(wy * 0.55 - wx * 0.25) * 0.008 + np.sin(wy * 1.0 + wx * 0.7) * 0.004
        hn[is_w, 0] += ripple_x
        hn[is_w, 1] += ripple_y
        hn[is_w] /= np.linalg.norm(hn[is_w], axis=1, keepdims=True)

    ndotl = np.clip(np.sum(hn * sun_dir[None, :], axis=1), 0.0, 1.0)
    lit_idx = np.where(ndotl > 0.005)[0]
    shadow_vis = np.zeros(len(hi), dtype=np.float32)

    if len(lit_idx) > 0:
        orig_s = hp[lit_idx] + hit_norm[hi[lit_idx]].astype(np.float32) * 0.03
        if soft_shadows <= 1:
            s_dirs = np.broadcast_to(sun_dir, (len(lit_idx), 3)).copy()
            occ = raytrace_shadow(grid, dist_c, orig_s, s_dirs, B=B, ignore_mask=ignore_m)
            shadow_vis[lit_idx] = (~occ).astype(np.float32)
        else:
            rng = np.random.default_rng(rng_seed)
            up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(sun_dir[2]) < 0.95 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            st1 = np.cross(sun_dir, up_ref)
            st1 /= np.linalg.norm(st1)
            st2 = np.cross(sun_dir, st1)
            vis_acc = np.zeros(len(lit_idx), dtype=np.float32)
            spread = 0.025
            for _ in range(soft_shadows):
                jx = (rng.random(len(lit_idx), dtype=np.float32) - 0.5) * 2.0 * spread
                jy = (rng.random(len(lit_idx), dtype=np.float32) - 0.5) * 2.0 * spread
                s_dirs = sun_dir[None, :] + jx[:, None] * st1[None, :] + jy[:, None] * st2[None, :]
                s_dirs /= np.linalg.norm(s_dirs, axis=1, keepdims=True)
                occ = raytrace_shadow(grid, dist_c, orig_s, s_dirs, B=B, ignore_mask=ignore_m)
                vis_acc += (~occ).astype(np.float32)
            shadow_vis[lit_idx] = vis_acc / float(soft_shadows)

    up_fac = 0.5 + 0.5 * hn[:, 2]
    ambient = (
        sky_cfg["ambient_ground"][None, :] * (1.0 - up_fac[:, None]) +
        sky_cfg["ambient_sky"][None, :] * up_fac[:, None]
    ) * ao[:, None]

    fill_dir = np.array([-sun_dir[0], -sun_dir[1], 0.35], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)
    fill_fac = np.clip(np.sum(hn * fill_dir[None, :], axis=1), 0.0, 1.0) * 0.14 * ao
    ambient += sky_cfg["horizon"][None, :] * fill_fac[:, None]

    direct = sky_cfg["sun_color"][None, :] * (ndotl * shadow_vis)[:, None]

    half_v = sun_dir[None, :] - hd
    half_v /= (np.linalg.norm(half_v, axis=1, keepdims=True) + 1e-8)
    ndoth = np.clip(np.sum(hn * half_v, axis=1), 0.0, 1.0)
    shininess = np.clip(2.0 / (rough * rough + 1e-3), 8.0, 256.0)
    spec_pow = np.power(ndoth, shininess) * shadow_vis * (0.04 + refl * 0.9) * (shininess * 0.06)
    spec = sky_cfg["sun_color"][None, :] * spec_pow[:, None]

    gi_col = np.zeros_like(alb)
    if gi_vol is not None:
        cw, ch, cd, _ = gi_vol.shape
        gx = np.clip((hp[:, 0] + hn[:, 0] * 1.5) / B, 0.0, cw - 1.001)
        gy = np.clip((hp[:, 1] + hn[:, 1] * 1.5) / B, 0.0, ch - 1.001)
        gz = np.clip((hp[:, 2] + hn[:, 2] * 1.5) / B, 0.0, cd - 1.001)
        x0 = np.floor(gx).astype(np.int32); fx = (gx - x0)[:, None]
        y0 = np.floor(gy).astype(np.int32); fy = (gy - y0)[:, None]
        z0 = np.floor(gz).astype(np.int32); fz = (gz - z0)[:, None]
        x1 = np.minimum(x0 + 1, cw - 1)
        y1 = np.minimum(y0 + 1, ch - 1)
        z1 = np.minimum(z0 + 1, cd - 1)
        c000 = gi_vol[x0, y0, z0]; c100 = gi_vol[x1, y0, z0]
        c010 = gi_vol[x0, y1, z0]; c110 = gi_vol[x1, y1, z0]
        c001 = gi_vol[x0, y0, z1]; c101 = gi_vol[x1, y0, z1]
        c011 = gi_vol[x0, y1, z1]; c111 = gi_vol[x1, y1, z1]
        c00 = c000 * (1 - fx) + c100 * fx; c10 = c010 * (1 - fx) + c110 * fx
        c01 = c001 * (1 - fx) + c101 * fx; c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy;    c1 = c01 * (1 - fy) + c11 * fy
        gi_col = (c0 * (1 - fz) + c1 * fz) * sky_cfg.get("gi_strength", 1.8)

    shaded = alb * (ambient + direct + gi_col) + spec + emit

    fog_density = sky_cfg.get("fog_density", 0.0012)
    if fog_density > 0:
        fog_fac = 1.0 - np.exp(-ht * fog_density)
        fog_h = np.exp(-np.maximum(hp[:, 2], 0.0) * sky_cfg.get("fog_height", 0.006))
        fog_amt = np.clip(fog_fac * (0.35 + 0.65 * fog_h), 0.0, 0.85)[:, None]
        fog_col = sky_cfg.get("fog_color", sky_cfg["horizon"])[None, :]
        shaded = shaded * (1.0 - fog_amt) + fog_col * fog_amt

    colors[hi] = shaded
    return colors


_SHARED_CTX = {}

def _init_spawn_worker(ctx_dict):
    _SHARED_CTX.clear()
    _SHARED_CTX.update(ctx_dict)

def _render_tile_worker(args):
    origins_tile, dirs_tile, seed_off = args
    ctx = _SHARED_CTX
    grid = ctx["grid"]
    dist_c = ctx["dist_c"]
    mats = ctx["mats"]
    sun = ctx["sun"]
    sky_cfg = ctx["sky_cfg"]
    gi_vol = ctx["gi_vol"]
    B = ctx["B"]
    max_steps = ctx["max_steps"]
    soft_shadows = ctx["soft_shadows"]
    bevel = ctx["bevel"]
    ao_strength = ctx["ao_strength"]
    reflections = ctx["reflections"]
    water_refract = ctx["water_refract"]

    M = len(dirs_tile)
    out = np.empty((M, 3), dtype=np.float32)
    chunk = 65536
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        o_c = origins_tile[s:e]
        d_c = dirs_tile[s:e]

        hit_t, hit_vox, hit_norm, hit_mat, hit_pos = raytrace_grid(
            grid, dist_c, o_c, d_c, B=B, max_steps=max_steps
        )
        lin = shade_hits(
            grid, dist_c, mats, hit_t, hit_vox, hit_norm, hit_mat, hit_pos,
            d_c, sun, sky_cfg, gi_vol=gi_vol, B=B,
            soft_shadows=soft_shadows, bevel=bevel, ao_strength=ao_strength,
            rng_seed=42 + seed_off + s
        )

        if water_refract and np.any(mats.is_water[hit_mat]):
            w_idx = np.where(mats.is_water[hit_mat])[0]
            w_orig = hit_pos[w_idx] + d_c[w_idx] * 0.05
            w_dirs_ref = d_c[w_idx].copy()
            w_dirs_ref[:, 2] *= 1.18
            w_dirs_ref /= np.linalg.norm(w_dirs_ref, axis=1, keepdims=True)
            ht2, hv2, hn2, hm2, hp2 = raytrace_grid(
                grid, dist_c, w_orig, w_dirs_ref, B=B, max_steps=28, ignore_mask=mats.is_water
            )
            under_col = shade_hits(
                grid, dist_c, mats, ht2, hv2, hn2, hm2, hp2,
                w_dirs_ref, sun, sky_cfg, gi_vol=gi_vol, B=B,
                soft_shadows=1, bevel=0.0, ao_strength=ao_strength * 0.8
            )
            depth = np.where(hm2 > 0, np.clip(ht2, 0.2, 20.0), 12.0)
            water_tint = mats.albedo[hit_mat[w_idx]]
            trans = np.exp(-depth[:, None] * np.array([0.22, 0.10, 0.06], dtype=np.float32))
            under_tinted = under_col * trans + water_tint * (1.0 - trans) * 0.5
            lin[w_idx] = lin[w_idx] * 0.22 + under_tinted * 0.78

        if reflections:
            refl_val = mats.reflect[hit_mat]
            r_idx = np.where((hit_mat > 0) & (refl_val > 0.02))[0]
            if len(r_idx) > 0:
                rn = hit_norm[r_idx].astype(np.float32)
                is_rw = mats.is_water[hit_mat[r_idx]]
                if np.any(is_rw):
                    wx = hit_pos[r_idx[is_rw], 0]
                    wy = hit_pos[r_idx[is_rw], 1]
                    rn[is_rw, 0] += np.sin(wx * 0.55 + wy * 0.30) * 0.007 + np.cos(wx * 1.3 - wy * 0.8) * 0.003
                    rn[is_rw, 1] += np.cos(wy * 0.55 - wx * 0.25) * 0.007 + np.sin(wy * 1.0 + wx * 0.7) * 0.003
                    rn[is_rw] /= np.linalg.norm(rn[is_rw], axis=1, keepdims=True)
                rd_in = d_c[r_idx]
                dot_rn = np.sum(rd_in * rn, axis=1, keepdims=True)
                r_dirs = rd_in - 2.0 * dot_rn * rn
                gn = hit_norm[r_idx].astype(np.float32)
                dot_gn = np.sum(r_dirs * gn, axis=1)
                flip_fix = dot_gn < 0.02
                if np.any(flip_fix):
                    r_dirs[flip_fix] += gn[flip_fix] * (0.02 - dot_gn[flip_fix])[:, None]
                r_dirs /= np.linalg.norm(r_dirs, axis=1, keepdims=True)
                r_orig = hit_pos[r_idx] + hit_norm[r_idx].astype(np.float32) * 0.05

                ht_r, hv_r, hn_r, hm_r, hp_r = raytrace_grid(
                    grid, dist_c, r_orig, r_dirs, B=B, max_steps=max_steps
                )
                r_col = shade_hits(
                    grid, dist_c, mats, ht_r, hv_r, hn_r, hm_r, hp_r,
                    r_dirs, sun, sky_cfg, gi_vol=gi_vol, B=B,
                    soft_shadows=1, bevel=bevel * 0.5, ao_strength=ao_strength * 0.8
                )
                cos_theta = np.clip(-np.sum(rd_in * rn, axis=1), 0.0, 1.0)
                f0 = refl_val[r_idx]
                fresnel = f0 + (1.0 - f0) * np.power(1.0 - cos_theta, 4.0) * np.where(is_rw, 0.85, 0.35)
                fresnel = np.clip(fresnel, 0.0, 0.92)[:, None]
                lin[r_idx] = lin[r_idx] * (1.0 - fresnel) + r_col * fresnel

        out[s:e] = lin
    return out


def render_scene(grid, mats, cam_pos, target, width=1280, height=800, ssaa=2,
                 fov=0.65, sun_dir=(0.6, -0.5, 0.65), sky_preset="golden",
                 soft_shadows=3, bevel=0.0, ao_strength=1.0, bloom_strength=0.28,
                 exposure=1.05, reflections=True, water_refract=True, max_steps=700,
                 fog_density=None, precomputed=None):
    """Renders high-res anti-aliased HDR frame with tone mapping & bloom."""
    t_start = time.time()
    B = 4
    if precomputed is not None:
        dist_c, gi_vol = precomputed
    else:
        dist_c = build_acceleration_grid(grid, B=B, max_dist=32)
        gi_vol = build_emissive_volume(grid, mats, B=B, blur_iters=9)

    sun = np.array(sun_dir, dtype=np.float32)
    sun /= np.linalg.norm(sun)

    if sky_preset == "golden":
        sky_cfg = {
            "zenith": np.array([0.10, 0.28, 0.76], dtype=np.float32),
            "horizon": np.array([1.15, 0.65, 0.34], dtype=np.float32),
            "ground": np.array([0.18, 0.14, 0.12], dtype=np.float32),
            "sun_color": np.array([2.9, 2.05, 1.25], dtype=np.float32),
            "ambient_sky": np.array([0.38, 0.48, 0.72], dtype=np.float32),
            "ambient_ground": np.array([0.34, 0.22, 0.15], dtype=np.float32),
            "fog_color": np.array([0.95, 0.62, 0.42], dtype=np.float32),
            "fog_density": 0.0011 if fog_density is None else fog_density,
            "fog_height": 0.005,
            "gi_strength": 1.6,
        }
    elif sky_preset == "twilight":
        sky_cfg = {
            "zenith": np.array([0.025, 0.04, 0.14], dtype=np.float32),
            "horizon": np.array([0.38, 0.20, 0.32], dtype=np.float32),
            "ground": np.array([0.03, 0.03, 0.05], dtype=np.float32),
            "sun_color": np.array([1.65, 0.78, 0.48], dtype=np.float32),
            "ambient_sky": np.array([0.14, 0.18, 0.36], dtype=np.float32),
            "ambient_ground": np.array([0.10, 0.07, 0.09], dtype=np.float32),
            "fog_color": np.array([0.28, 0.18, 0.28], dtype=np.float32),
            "fog_density": 0.0010 if fog_density is None else fog_density,
            "fog_height": 0.006,
            "gi_strength": 2.6,
        }
    elif sky_preset == "daylight":
        sky_cfg = {
            "zenith": np.array([0.16, 0.44, 0.92], dtype=np.float32),
            "horizon": np.array([0.72, 0.86, 1.02], dtype=np.float32),
            "ground": np.array([0.22, 0.20, 0.18], dtype=np.float32),
            "sun_color": np.array([2.65, 2.45, 2.15], dtype=np.float32),
            "ambient_sky": np.array([0.45, 0.62, 0.88], dtype=np.float32),
            "ambient_ground": np.array([0.32, 0.28, 0.24], dtype=np.float32),
            "fog_color": np.array([0.72, 0.84, 0.96], dtype=np.float32),
            "fog_density": 0.0008 if fog_density is None else fog_density,
            "fog_height": 0.006,
            "gi_strength": 1.4,
        }
    else:  # fantasy / sunset
        sky_cfg = {
            "zenith": np.array([0.08, 0.25, 0.62], dtype=np.float32),
            "horizon": np.array([0.92, 0.72, 0.84], dtype=np.float32),
            "ground": np.array([0.35, 0.32, 0.48], dtype=np.float32),
            "sun_color": np.array([2.8, 2.25, 1.65], dtype=np.float32),
            "ambient_sky": np.array([0.40, 0.52, 0.82], dtype=np.float32),
            "ambient_ground": np.array([0.32, 0.26, 0.36], dtype=np.float32),
            "fog_color": np.array([0.82, 0.74, 0.88], dtype=np.float32),
            "fog_density": 0.0010 if fog_density is None else fog_density,
            "fog_height": 0.004,
            "gi_strength": 2.2,
        }

    rw, rh = int(round(width * ssaa)), int(round(height * ssaa))
    cam = np.array(cam_pos, dtype=np.float32)
    tgt = np.array(target, dtype=np.float32)
    fwd = tgt - cam
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up_w)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    aspect = rw / float(rh)
    u = np.linspace(-1.0, 1.0, rw, dtype=np.float32) * aspect * fov
    v = np.linspace(1.0, -1.0, rh, dtype=np.float32) * fov
    uu, vv = np.meshgrid(u, v)
    dirs = (
        fwd[None, None, :] +
        uu[:, :, None] * right[None, None, :] +
        vv[:, :, None] * up[None, None, :]
    ).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.broadcast_to(cam, dirs.shape).copy()

    ctx_data = {
        "grid": grid, "dist_c": dist_c, "mats": mats, "sun": sun,
        "sky_cfg": sky_cfg, "gi_vol": gi_vol, "B": B, "max_steps": max_steps,
        "soft_shadows": soft_shadows, "bevel": bevel, "ao_strength": ao_strength,
        "reflections": reflections, "water_refract": water_refract,
    }
    _SHARED_CTX.clear()
    _SHARED_CTX.update(ctx_data)

    total_rays = len(dirs)
    if total_rays >= 80000:
        n_workers = min(4, max(1, os.cpu_count() or 4))
        splits = np.linspace(0, total_rays, 9, dtype=np.int64)
        tasks = [
            (origins[splits[i]:splits[i + 1]], dirs[splits[i]:splits[i + 1]], i * 997)
            for i in range(len(splits) - 1)
        ]
        if "fork" in mp.get_all_start_methods():
            ctx = mp.get_context("fork")
            with ctx.Pool(n_workers) as pool:
                parts = pool.map(_render_tile_worker, tasks)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(n_workers, initializer=_init_spawn_worker, initargs=(ctx_data,)) as pool:
                parts = pool.map(_render_tile_worker, tasks)
        img_lin = np.vstack(parts)
    else:
        img_lin = _render_tile_worker((origins, dirs, 0))
    _SHARED_CTX.clear()

    hdr = img_lin.reshape(rh, rw, 3)

    if ssaa > 1.01:
        hdr = cv2.resize(hdr, (width, height), interpolation=cv2.INTER_AREA)

    if bloom_strength > 0.0:
        bright = np.maximum(hdr - 0.95, 0.0)
        b1 = cv2.GaussianBlur(bright, (0, 0), sigmaX=3.5)
        b2 = cv2.GaussianBlur(bright, (0, 0), sigmaX=12.0)
        b3 = cv2.GaussianBlur(bright, (0, 0), sigmaX=30.0)
        hdr = hdr + (b1 * 0.5 + b2 * 0.35 + b3 * 0.25) * bloom_strength

    x = np.maximum(hdr * exposure, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    tonemapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.power(tonemapped, 1.0 / 2.2)

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    vig = 1.0 - 0.16 * np.clip(nx * nx + ny * ny, 0.0, 2.0)
    srgb *= vig[:, :, None]

    bgr = np.clip(srgb[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    print(f"Rendered {width}x{height} (SSAAx{ssaa}) in {time.time() - t_start:.2f}s")
    return bgr


# ==============================================================================
# SECTION 2: PROCEDURAL VOXEL SHAPES LIBRARY
# ==============================================================================

def fill_box(grid, x0, y0, z0, x1, y1, z1, mat):
    W, H, D = grid.shape
    ix0 = max(0, int(round(min(x0, x1))))
    ix1 = min(W, int(round(max(x0, x1))))
    iy0 = max(0, int(round(min(y0, y1))))
    iy1 = min(H, int(round(max(y0, y1))))
    iz0 = max(0, int(round(min(z0, z1))))
    iz1 = min(D, int(round(max(z0, z1))))
    if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
        grid[ix0:ix1, iy0:iy1, iz0:iz1] = mat


def fill_ellipsoid(grid, cx, cy, cz, rx, ry, rz, mat, hollow=False, thick=1.5):
    W, H, D = grid.shape
    x0 = max(0, int(np.floor(cx - rx - 1)))
    x1 = min(W, int(np.ceil(cx + rx + 2)))
    y0 = max(0, int(np.floor(cy - ry - 1)))
    y1 = min(H, int(np.ceil(cy + ry + 2)))
    z0 = max(0, int(np.floor(cz - rz - 1)))
    z1 = min(D, int(np.ceil(cz + rz + 2)))
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5 - cx) / max(rx, 0.1)
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5 - cy) / max(ry, 0.1)
    zs = (np.arange(z0, z1, dtype=np.float32) + 0.5 - cz) / max(rz, 0.1)
    d2 = xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2
    if not hollow:
        mask = d2 <= 1.0
    else:
        r_min = max(0.0, 1.0 - thick / max(min(rx, ry, rz), 1.0))
        mask = (d2 <= 1.0) & (d2 >= r_min * r_min)
    grid[x0:x1, y0:y1, z0:z1][mask] = mat


def fill_cylinder(grid, cx, cy, z0, z1, r_bot, r_top, mat, hollow=False, thick=1.5):
    W, H, D = grid.shape
    iz0 = max(0, int(np.floor(min(z0, z1))))
    iz1 = min(D, int(np.ceil(max(z0, z1))))
    rmax = max(r_bot, r_top) + 1
    x0 = max(0, int(np.floor(cx - rmax)))
    x1 = min(W, int(np.ceil(cx + rmax + 1)))
    y0 = max(0, int(np.floor(cy - rmax)))
    y1 = min(H, int(np.ceil(cy + rmax + 1)))
    if iz1 <= iz0 or x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) + 0.5 - cx
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5 - cy
    zs = np.arange(iz0, iz1, dtype=np.float32) + 0.5
    t = np.clip((zs - z0) / max(z1 - z0, 1e-4), 0.0, 1.0)
    rr = r_bot * (1.0 - t) + r_top * t
    d = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2)
    if not hollow:
        mask = d <= rr[None, None, :]
    else:
        mask = (d <= rr[None, None, :]) & (d >= rr[None, None, :] - thick)
    grid[x0:x1, y0:y1, iz0:iz1][mask] = mat


def fill_capsule(grid, p0, p1, r0, r1, mat):
    W, H, D = grid.shape
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    rmax = max(r0, r1) + 1.5
    bmin = np.maximum(0, np.floor(np.minimum(p0, p1) - rmax).astype(np.int32))
    bmax = np.minimum([W, H, D], np.ceil(np.maximum(p0, p1) + rmax).astype(np.int32))
    if np.any(bmax <= bmin):
        return
    xs = np.arange(bmin[0], bmax[0], dtype=np.float32) + 0.5
    ys = np.arange(bmin[1], bmax[1], dtype=np.float32) + 0.5
    zs = np.arange(bmin[2], bmax[2], dtype=np.float32) + 0.5
    ab = p1 - p0
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-6:
        fill_ellipsoid(grid, p0[0], p0[1], p0[2], r0, r0, r0, mat)
        return
    px = xs[:, None, None] - p0[0]
    py = ys[None, :, None] - p0[1]
    pz = zs[None, None, :] - p0[2]
    t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / ab2, 0.0, 1.0)
    dx = px - t * ab[0]
    dy = py - t * ab[1]
    dz = pz - t * ab[2]
    rr = r0 * (1.0 - t) + r1 * t
    mask = (dx * dx + dy * dy + dz * dz) <= rr * rr
    grid[bmin[0]:bmax[0], bmin[1]:bmax[1], bmin[2]:bmax[2]][mask] = mat


def carve_arch(grid, axis, cx, cy, z_base, span_half, height_rect, arch_r, depth_min, depth_max, mat=0):
    W, H, D = grid.shape
    z_top = int(np.ceil(z_base + height_rect + arch_r + 2))
    z0 = max(0, int(z_base))
    z1 = min(D, z_top)
    d0 = max(0, int(depth_min))
    d1 = min(W if axis == 'x' else H, int(depth_max))
    if axis == 'x':
        u0 = max(0, int(np.floor(cy - span_half)))
        u1 = min(H, int(np.ceil(cy + span_half + 1)))
        if d1 <= d0 or u1 <= u0 or z1 <= z0:
            return
        us = np.arange(u0, u1, dtype=np.float32) + 0.5 - cy
        zs = np.arange(z0, z1, dtype=np.float32) + 0.5 - (z_base + height_rect)
        in_rect = (np.abs(us)[:, None] <= span_half) & (zs[None, :] <= 0)
        shift = span_half * 0.22
        r_arc = span_half + shift
        dist_arc = ((np.abs(us)[:, None] + shift) ** 2) / (r_arc * r_arc) + (np.maximum(zs[None, :], 0.0) ** 2) / (arch_r * arch_r)
        in_arch = (zs[None, :] > 0) & (dist_arc <= 1.0)
        mask2d = in_rect | in_arch
        grid[d0:d1, u0:u1, z0:z1][:, mask2d] = mat
    else:
        u0 = max(0, int(np.floor(cx - span_half)))
        u1 = min(W, int(np.ceil(cx + span_half + 1)))
        if d1 <= d0 or u1 <= u0 or z1 <= z0:
            return
        us = np.arange(u0, u1, dtype=np.float32) + 0.5 - cx
        zs = np.arange(z0, z1, dtype=np.float32) + 0.5 - (z_base + height_rect)
        in_rect = (np.abs(us)[:, None] <= span_half) & (zs[None, :] <= 0)
        shift = span_half * 0.22
        r_arc = span_half + shift
        dist_arc = ((np.abs(us)[:, None] + shift) ** 2) / (r_arc * r_arc) + (np.maximum(zs[None, :], 0.0) ** 2) / (arch_r * arch_r)
        in_arch = (zs[None, :] > 0) & (dist_arc <= 1.0)
        mask2d = in_rect | in_arch
        sub = grid[u0:u1, d0:d1, z0:z1]
        sub[np.broadcast_to(mask2d[:, None, :], sub.shape)] = mat


def fill_onion_dome(grid, cx, cy, z_base, max_r, height, mat, tip_mat=None):
    W, H, D = grid.shape
    z0 = max(0, int(np.floor(z_base)))
    z1 = min(D, int(np.ceil(z_base + height + 1)))
    x0 = max(0, int(np.floor(cx - max_r - 2)))
    x1 = min(W, int(np.ceil(cx + max_r + 3)))
    y0 = max(0, int(np.floor(cy - max_r - 2)))
    y1 = min(H, int(np.ceil(cy + max_r + 3)))
    if z1 <= z0 or x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) + 0.5 - cx
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5 - cy
    zs = np.arange(z0, z1, dtype=np.float32) + 0.5 - z_base
    t = np.clip(zs / max(height, 1.0), 0.0, 1.0)
    r_prof = np.where(
        t < 0.35,
        max_r * (0.86 + 0.14 * np.sin((t / 0.35) * (np.pi / 2.0))),
        max_r * np.power(np.maximum(np.cos(((t - 0.35) / 0.65) * (np.pi / 2.0)), 0.0), 0.72),
    )
    ogee = np.where(t > 0.86, max_r * 0.22 * np.power(1.0 - (t - 0.86) / 0.14, 1.6), 0.0)
    r_prof = np.maximum(r_prof, ogee)
    d = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2)
    mask = d <= r_prof[None, None, :]
    grid[x0:x1, y0:y1, z0:z1][mask] = mat
    if tip_mat is not None:
        cap_mask = mask & (t[None, None, :] > 0.88)
        grid[x0:x1, y0:y1, z0:z1][cap_mask] = tip_mat


def add_foliage_tree(grid, cx, cy, z_base, height, crown_r, trunk_mat, leaf_mats, rng, style="cypress"):
    if style == "cypress":
        fill_cylinder(grid, cx, cy, z_base, z_base + height * 0.3, 1.2, 0.8, trunk_mat)
        for z in range(int(z_base + 2), int(z_base + height)):
            t = (z - z_base) / max(height, 1.0)
            r = crown_r * np.sin(np.pi * np.power(t, 0.7)) * (0.85 + 0.25 * rng.random())
            if r > 0.5:
                m = leaf_mats[int(rng.integers(0, len(leaf_mats)))]
                fill_cylinder(grid, cx, cy, z, z + 1, r, r, m)
    elif style == "pine":
        fill_cylinder(grid, cx, cy, z_base, z_base + height * 0.75, max(1.0, crown_r * 0.18), 0.8, trunk_mat)
        tiers = max(3, int(height // 6))
        for i in range(tiers):
            ft = i / float(tiers)
            tz = z_base + height * (0.25 + 0.70 * ft)
            tr = crown_r * (1.0 - ft * 0.78)
            th = max(3.0, height * 0.22)
            m = leaf_mats[i % len(leaf_mats)]
            fill_cylinder(grid, cx, cy, tz, tz + th, tr, 0.5, m)
    else:
        fill_cylinder(grid, cx, cy, z_base, z_base + height * 0.55, max(1.2, crown_r * 0.18), max(0.8, crown_r * 0.1), trunk_mat)
        n_blobs = 7
        for i in range(n_blobs):
            ang = i * 2.399 + rng.random() * 0.5
            rad = crown_r * (0.2 if i == 0 else 0.52)
            bx = cx + np.cos(ang) * rad
            by = cy + np.sin(ang) * rad
            bz = z_base + height * (0.78 if i == 0 else 0.62 + rng.random() * 0.22)
            br = crown_r * (0.62 if i == 0 else 0.48 + rng.random() * 0.15)
            m = leaf_mats[int(rng.integers(0, len(leaf_mats)))]
            fill_ellipsoid(grid, bx, by, bz, br, br, br * 0.78, m)


# ==============================================================================
# SECTION 3: ARCHITECTURAL BUILDERS
# ==============================================================================

# ------------------------------------------------------------------------------
# 3.1: The Taj Mahal (Micro-Voxel Model: 300x380x210)
# ------------------------------------------------------------------------------

def build_taj_mahal():
    W, H, D = 300, 380, 210
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats = MaterialRegistry()

    MARBLE       = mats.add(1,  (245, 240, 232), reflect=0.14, rough=0.35, jitter=0.035)
    MARBLE_WARM  = mats.add(2,  (232, 220, 204), reflect=0.10, rough=0.45, jitter=0.04)
    MARBLE_TRIM  = mats.add(3,  (253, 249, 243), reflect=0.18, rough=0.28, jitter=0.02)
    INLAY_DARK   = mats.add(4,  (58, 54, 52),    reflect=0.08, rough=0.50, jitter=0.05)
    SANDSTONE    = mats.add(5,  (186, 88, 62),   reflect=0.03, rough=0.82, jitter=0.06)
    SAND_DARK    = mats.add(6,  (142, 64, 46),   reflect=0.03, rough=0.85, jitter=0.06)
    GOLD         = mats.add(7,  (242, 195, 65),  reflect=0.70, rough=0.16, jitter=0.02)
    WATER        = mats.add(8,  (32, 114, 136),  reflect=0.62, rough=0.05, jitter=0.01, is_water=True)
    POOL_TILE    = mats.add(9,  (46, 138, 148),  reflect=0.10, rough=0.40, jitter=0.04)
    GRASS_1      = mats.add(10, (70, 126, 52),   reflect=0.0,  rough=0.92, jitter=0.08)
    GRASS_2      = mats.add(11, (88, 144, 60),   reflect=0.0,  rough=0.92, jitter=0.08)
    CYPRESS_1    = mats.add(12, (32, 76, 36),    reflect=0.0,  rough=0.90, jitter=0.08)
    CYPRESS_2    = mats.add(13, (44, 92, 44),    reflect=0.0,  rough=0.90, jitter=0.08)
    TRUNK        = mats.add(14, (86, 58, 40),    reflect=0.0,  rough=0.92, jitter=0.07)
    FLOWER_RED   = mats.add(15, (218, 56, 66),   reflect=0.0,  rough=0.80, jitter=0.08)
    FLOWER_GOLD  = mats.add(16, (240, 178, 42),  reflect=0.0,  rough=0.80, jitter=0.08)
    SANCTUM_GLOW = mats.add(17, (255, 196, 110), emit=(2.2, 1.35, 0.55), jitter=0.02)
    LANTERN_GLOW = mats.add(18, (255, 215, 140), emit=(3.5, 2.1, 0.90),  jitter=0.01)
    EARTH        = mats.add(19, (122, 98, 74),   reflect=0.0,  rough=0.95, jitter=0.06)
    JAALI_MARBLE = mats.add(20, (240, 228, 206), reflect=0.12, rough=0.35, jitter=0.03)

    cx, cy = 150, 285

    # 1. Ground, Charbagh Lawn & Yamuna River
    fill_box(grid, 0, 0, 0, W, H, 5, EARTH)
    fill_box(grid, 0, 0, 5, W, 209, 7, GRASS_1)
    gx, gy = np.meshgrid(np.arange(W), np.arange(209), indexing='ij')
    lawn_pat = ((gx // 4 + gy // 4) % 2 == 0)
    grid[0:W, 0:209, 6][lawn_pat] = GRASS_2

    fill_box(grid, 0, 358, 3, W, H, 5, POOL_TILE)
    fill_box(grid, 0, 358, 5, W, H, 7, WATER)

    # Perimeter Garden Walls & Gate Pavilions
    fill_box(grid, 0, 0, 7, 7, 212, 22, SANDSTONE)
    fill_box(grid, 293, 0, 7, 300, 212, 22, SANDSTONE)
    fill_box(grid, 0, 0, 22, 8, 212, 24, MARBLE_WARM)
    fill_box(grid, 292, 0, 22, 300, 212, 24, MARBLE_WARM)
    for wy in range(18, 200, 16):
        carve_arch(grid, 'x', 5, wy, 9, 4, 6, 4, 4, 8, 0)
        carve_arch(grid, 'x', 295, wy, 9, 4, 6, 4, 292, 296, 0)
    for gx_gate in [4, 296]:
        fill_box(grid, gx_gate - 4, 96, 7, gx_gate + 4, 124, 34, SANDSTONE)
        fill_box(grid, gx_gate - 4, 96, 34, gx_gate + 4, 124, 36, MARBLE_WARM)
        fill_onion_dome(grid, gx_gate, 110, 36, 7.5, 11, MARBLE, GOLD)
        carve_arch(grid, 'x', gx_gate, 110, 8, 7, 13, 7, gx_gate - 4, gx_gate + 4, 0)

    # 2. Sandstone Riverfront Terrace
    fill_box(grid, 6, 208, 5, 294, 360, 14, SANDSTONE)
    fill_box(grid, 6, 208, 13, 294, 360, 14, SAND_DARK)
    tx, ty = np.meshgrid(np.arange(6, 294), np.arange(208, 360), indexing='ij')
    tile_m = ((tx % 8 == 0) | (ty % 8 == 0))
    grid[6:294, 208:360, 13][tile_m] = SANDSTONE
    for rx in [12, 288]:
        fill_cylinder(grid, rx, 356, 5, 24, 9, 8.5, SANDSTONE)
        fill_cylinder(grid, rx, 356, 24, 31, 6, 6, SAND_DARK, hollow=True, thick=1.5)
        fill_onion_dome(grid, rx, 356, 31, 7.5, 10, MARBLE, GOLD)

    # 3. Charbagh Walkways & Reflecting Pool
    fill_box(grid, 128, 0, 6, 172, 209, 8, SANDSTONE)
    fill_box(grid, 7, 94, 6, 293, 126, 8, SANDSTONE)
    fill_box(grid, 137, 0, 7, 163, 195, 10, MARBLE_WARM)
    fill_box(grid, 7, 101, 7, 293, 119, 10, MARBLE_WARM)
    fill_box(grid, 128, 88, 7, 172, 132, 10, MARBLE)
    fill_box(grid, 140, 0, 6, 160, 192, 8, POOL_TILE)
    fill_box(grid, 140, 0, 8, 160, 192, 10, WATER)
    fill_box(grid, 7, 104, 6, 293, 116, 8, POOL_TILE)
    fill_box(grid, 7, 104, 8, 293, 116, 10, WATER)
    fill_box(grid, 144, 104, 7, 156, 116, 11, MARBLE_TRIM)
    fill_cylinder(grid, 150, 110, 11, 15, 3.0, 1.2, MARBLE_TRIM)
    fill_cylinder(grid, 150, 110, 15, 18, 0.8, 0.2, WATER)

    rng = np.random.default_rng(101)
    for y_pos in range(28, 196, 18):
        if 84 <= y_pos <= 136:
            continue
        for side_x in [120, 180]:
            add_foliage_tree(grid, side_x, y_pos, 7, 26 + rng.integers(-3, 4), 4.8,
                             TRUNK, [CYPRESS_1, CYPRESS_2], rng, style="cypress")
        for fx in [126, 173]:
            for fy in range(y_pos - 4, y_pos + 5):
                grid[fx:fx + 2, fy, 7] = FLOWER_RED if (fy % 3 == 0) else FLOWER_GOLD
        if y_pos % 36 == 16:
            for lx in [138, 162]:
                fill_box(grid, lx, y_pos, 10, lx + 1, y_pos + 1, 13, MARBLE_WARM)
                grid[lx, y_pos, 13] = LANTERN_GLOW

    for qx in [35, 65, 95, 205, 235, 265]:
        for qy in [35, 65, 155, 185]:
            add_foliage_tree(grid, qx + rng.integers(-4, 5), qy + rng.integers(-4, 5),
                             7, 20 + rng.integers(0, 8), 8 + rng.random() * 2.5,
                             TRUNK, [GRASS_1, GRASS_2, CYPRESS_2], rng, style="broadleaf")

    # 4. Flanking Mosque & Jawab
    for mx_c in [36, 264]:
        fill_box(grid, mx_c - 18, 246, 14, mx_c + 18, 324, 48, SANDSTONE)
        face_x0 = mx_c + 15 if mx_c < 150 else mx_c - 19
        face_x1 = mx_c + 19 if mx_c < 150 else mx_c - 15
        fill_box(grid, face_x0, 271, 14, face_x1, 299, 55, SANDSTONE)
        fill_box(grid, face_x0, 272, 16, face_x1, 298, 54, MARBLE_TRIM)
        fill_box(grid, face_x0, 273, 16, face_x1, 297, 53, SANDSTONE)
        fill_box(grid, mx_c - 19, 245, 46, mx_c + 19, 325, 49, MARBLE_WARM)
        fill_cylinder(grid, mx_c, 285, 49, 53, 12, 12, MARBLE_WARM)
        fill_onion_dome(grid, mx_c, 285, 53, 13.5, 20, MARBLE, GOLD)
        fill_cylinder(grid, mx_c, 285, 72, 78, 0.7, 0.2, GOLD)
        for dy_d in [-25, 25]:
            fill_onion_dome(grid, mx_c, 285 + dy_d, 49, 7.5, 11.5, MARBLE, GOLD)
            fill_cylinder(grid, mx_c, 285 + dy_d, 60, 64, 0.5, 0.2, GOLD)
        for dy_c in [-36, 36]:
            fx_c = mx_c + 14 if mx_c < 150 else mx_c - 14
            fill_cylinder(grid, fx_c, 285 + dy_c, 49, 56, 3.8, 3.8, SANDSTONE, hollow=True, thick=1.2)
            fill_onion_dome(grid, fx_c, 285 + dy_c, 56, 4.2, 6, MARBLE, GOLD)
        fd0 = mx_c + 7 if mx_c < 150 else mx_c - 20
        fd1 = mx_c + 20 if mx_c < 150 else mx_c - 7
        carve_arch(grid, 'x', mx_c, 285, 14, 9.5, 17, 10, fd0, fd1, 0)
        carve_arch(grid, 'x', mx_c, 260, 14, 5.5, 13, 6, fd0, fd1, 0)
        carve_arch(grid, 'x', mx_c, 310, 14, 5.5, 13, 6, fd0, fd1, 0)

    # 5. White Marble Plinth & Forecourt Apron
    fill_box(grid, 74, 209, 14, 226, 361, 27, MARBLE_WARM)
    fill_box(grid, 73, 208, 27, 227, 362, 28, MARBLE_TRIM)
    for px in range(82, 220, 12):
        if 132 <= px <= 168:
            continue
        carve_arch(grid, 'y', px, 209, 15, 3.2, 5, 3.5, 208, 211, 0)
    for py in range(218, 355, 12):
        carve_arch(grid, 'x', 74, py, 15, 3.2, 5, 3.5, 73, 76, 0)
        carve_arch(grid, 'x', 226, py, 15, 3.2, 5, 3.5, 224, 227, 0)
    fill_box(grid, 132, 194, 7, 168, 209, 14, MARBLE_WARM)
    fill_box(grid, 134, 194, 13, 166, 209, 14, MARBLE_TRIM)
    for s in range(14):
        fill_box(grid, 138, 200 + s, 14, 162, 212, 14 + s + 1, MARBLE)
    fill_box(grid, 135, 200, 14, 138, 212, 28, MARBLE_WARM)
    fill_box(grid, 162, 200, 14, 165, 212, 28, MARBLE_WARM)

    # 6. Four Minarets
    for mx, my in [(84, 219), (216, 219), (84, 351), (216, 351)]:
        fill_cylinder(grid, mx, my, 28, 34, 7.8, 7.2, MARBLE_WARM)
        fill_cylinder(grid, mx, my, 34, 122, 6.2, 4.1, MARBLE)
        for bz, br in [(58, 7.6), (86, 6.8), (114, 6.0)]:
            fill_cylinder(grid, mx, my, bz, bz + 2, br, br + 0.5, MARBLE_TRIM)
            fill_cylinder(grid, mx, my, bz + 2, bz + 4, br + 0.5, br + 0.5, MARBLE_WARM, hollow=True, thick=1.0)
        for k in range(8):
            ang = k * np.pi / 4.0
            px = mx + np.cos(ang) * 3.4
            py = my + np.sin(ang) * 3.4
            fill_capsule(grid, (px, py, 118), (px, py, 129), 0.7, 0.7, MARBLE_TRIM)
        fill_cylinder(grid, mx, my, 128, 130, 5.2, 5.0, MARBLE_TRIM)
        fill_onion_dome(grid, mx, my, 130, 4.6, 8.5, MARBLE, GOLD)
        fill_cylinder(grid, mx, my, 138, 144, 0.6, 0.2, GOLD)

    # 7. Mausoleum Body
    half_m = 48
    chamfer = 80
    xs = np.arange(cx - half_m, cx + half_m)
    ys = np.arange(cy - half_m, cy + half_m)
    xx, yy = np.meshgrid(xs - cx + 0.5, ys - cy + 0.5, indexing='ij')
    oct_mask = (np.abs(xx) <= half_m) & (np.abs(yy) <= half_m) & ((np.abs(xx) + np.abs(yy)) <= chamfer)
    inner_mask = (np.abs(xx) <= half_m - 14) & (np.abs(yy) <= half_m - 14) & ((np.abs(xx) + np.abs(yy)) <= chamfer - 16)
    wall_mask = oct_mask & (~inner_mask)
    grid[cx - half_m:cx + half_m, cy - half_m:cy + half_m, 28:88][
        np.broadcast_to(wall_mask[:, :, None], (2 * half_m, 2 * half_m, 60))
    ] = MARBLE
    grid[cx - half_m:cx + half_m, cy - half_m:cy + half_m, 85:89][
        np.broadcast_to(oct_mask[:, :, None], (2 * half_m, 2 * half_m, 4))
    ] = MARBLE_TRIM

    # Inner Sanctum & Perforated Jaali Lattice
    fill_box(grid, cx - 16, cy - 16, 29, cx + 16, cy + 16, 62, INLAY_DARK)
    fill_box(grid, cx - 14, cy - 14, 30, cx + 14, cy + 14, 58, 0)
    fill_cylinder(grid, cx, cy, 36, 46, 3.2, 1.5, SANCTUM_GLOW)
    fill_cylinder(grid, cx, cy, 46, 58, 0.5, 0.5, GOLD)
    for sx_l in [-8, 8]:
        grid[cx + sx_l, cy - half_m + 10, 35:38] = LANTERN_GLOW

    edge_mask = oct_mask & (
        (np.abs(xx) >= half_m - 1.5) | (np.abs(yy) >= half_m - 1.5) | ((np.abs(xx) + np.abs(yy)) >= chamfer - 2.0)
    )
    grid[cx - half_m:cx + half_m, cy - half_m:cy + half_m, 88:91][
        np.broadcast_to(edge_mask[:, :, None], (2 * half_m, 2 * half_m, 3))
    ] = MARBLE_TRIM

    # 8. Four Monumental Pishtaqs
    for sign_y in [-1, 1]:
        py0 = cy + sign_y * (half_m - 2)
        py1 = cy + sign_y * (half_m + 3)
        y_lo, y_hi = min(py0, py1), max(py0, py1)
        fill_box(grid, cx - 19, y_lo, 28, cx + 19, y_hi, 102, MARBLE_TRIM)
        fill_box(grid, cx - 17, y_lo, 30, cx + 17, y_hi, 100, INLAY_DARK)
        fill_box(grid, cx - 16, y_lo, 30, cx + 16, y_hi, 99, MARBLE)
        d_in = cy + sign_y * (half_m - 11)
        d_out = cy + sign_y * (half_m + 4)
        carve_arch(grid, 'y', cx, cy, 28, 12.5, 32, 18, min(d_in, d_out), max(d_in, d_out), 0)
        d_door0 = cy + sign_y * (half_m - 17)
        d_door1 = cy + sign_y * (half_m - 10)
        carve_arch(grid, 'y', cx, cy, 28, 6.0, 15, 8, min(d_door0, d_door1), max(d_door0, d_door1), 0)
        jy_scr = cy + sign_y * (half_m - 12)
        carve_arch(grid, 'y', cx, cy, 48, 5.5, 8, 6, jy_scr, jy_scr + 1, JAALI_MARBLE)
        for jx in range(cx - 4, cx + 5, 2):
            for jz in range(49, 60, 2):
                grid[jx, jy_scr, jz] = 0
        for gx_s in [cx - 19, cx + 19]:
            gy_s = cy + sign_y * (half_m + 1)
            fill_cylinder(grid, gx_s, gy_s, 28, 107, 1.3, 0.9, MARBLE_TRIM)
            fill_onion_dome(grid, gx_s, gy_s, 107, 1.8, 3.2, MARBLE, GOLD)

    for sign_x in [-1, 1]:
        px0 = cx + sign_x * (half_m - 2)
        px1 = cx + sign_x * (half_m + 3)
        x_lo, x_hi = min(px0, px1), max(px0, px1)
        fill_box(grid, x_lo, cy - 19, 28, x_hi, cy + 19, 102, MARBLE_TRIM)
        fill_box(grid, x_lo, cy - 17, 30, x_hi, cy + 17, 100, INLAY_DARK)
        fill_box(grid, x_lo, cy - 16, 30, x_hi, cy + 16, 99, MARBLE)
        d_in = cx + sign_x * (half_m - 11)
        d_out = cx + sign_x * (half_m + 4)
        carve_arch(grid, 'x', cx, cy, 28, 12.5, 32, 18, min(d_in, d_out), max(d_in, d_out), 0)
        d_door0 = cx + sign_x * (half_m - 17)
        d_door1 = cx + sign_x * (half_m - 10)
        carve_arch(grid, 'x', cx, cy, 28, 6.0, 15, 8, min(d_door0, d_door1), max(d_door0, d_door1), 0)
        jx_scr = cx + sign_x * (half_m - 12)
        carve_arch(grid, 'x', cx, cy, 48, 5.5, 8, 6, jx_scr, jx_scr + 1, JAALI_MARBLE)
        for jy in range(cy - 4, cy + 5, 2):
            for jz in range(49, 60, 2):
                grid[jx_scr, jy, jz] = 0
        for gy_s in [cy - 19, cy + 19]:
            gx_s = cx + sign_x * (half_m + 1)
            fill_cylinder(grid, gx_s, gy_s, 28, 107, 1.3, 0.9, MARBLE_TRIM)
            fill_onion_dome(grid, gx_s, gy_s, 107, 1.8, 3.2, MARBLE, GOLD)

    for offset in [-26, 26]:
        for z_tier, rh_t, ar_t in [(30, 13, 6), (60, 13, 6)]:
            carve_arch(grid, 'y', cx + offset, cy, z_tier, 4.5, rh_t, ar_t, cy - half_m - 1, cy - half_m + 5, 0)
            carve_arch(grid, 'y', cx + offset, cy, z_tier, 4.5, rh_t, ar_t, cy + half_m - 5, cy + half_m + 1, 0)
            carve_arch(grid, 'x', cx, cy + offset, z_tier, 4.5, rh_t, ar_t, cx - half_m - 1, cx - half_m + 5, 0)
            carve_arch(grid, 'x', cx, cy + offset, z_tier, 4.5, rh_t, ar_t, cx + half_m - 5, cx + half_m + 1, 0)

    for sx in [-1, 1]:
        for sy in [-1, 1]:
            ccx, ccy = cx + sx * 40, cy + sy * 40
            fill_ellipsoid(grid, ccx, ccy, 41, 4.5, 4.5, 11, 0)
            fill_ellipsoid(grid, ccx, ccy, 70, 4.5, 4.5, 11, 0)
            fill_cylinder(grid, cx + sx * 32, cy + sy * 48, 28, 95, 1.1, 0.8, MARBLE_TRIM)
            fill_cylinder(grid, cx + sx * 48, cy + sy * 32, 28, 95, 1.1, 0.8, MARBLE_TRIM)

    # 9. Grand Central Drum, Onion Dome & Crescent Finial
    fill_cylinder(grid, cx, cy, 88, 109, 25.0, 24.5, MARBLE_WARM)
    fill_cylinder(grid, cx, cy, 104, 106, 25.2, 25.2, INLAY_DARK, hollow=True, thick=1.0)
    fill_cylinder(grid, cx, cy, 107, 109, 25.5, 25.5, MARBLE_TRIM)
    fill_onion_dome(grid, cx, cy, 109, 28.0, 52.0, MARBLE, MARBLE_TRIM)
    fill_cylinder(grid, cx, cy, 160, 184, 1.1, 0.35, GOLD)
    fill_ellipsoid(grid, cx, cy, 163, 3.0, 3.0, 2.3, GOLD)
    fill_ellipsoid(grid, cx, cy, 170, 2.2, 2.2, 1.8, GOLD)
    fill_ellipsoid(grid, cx, cy, 176, 1.5, 1.5, 1.3, GOLD)
    fill_box(grid, cx - 3, cy, 181, cx + 4, cy + 1, 183, GOLD)
    fill_box(grid, cx - 3, cy, 183, cx - 2, cy + 1, 185, GOLD)
    fill_box(grid, cx + 3, cy, 183, cx + 4, cy + 1, 185, GOLD)

    # 10. Four Chhatris
    for dx_c in [-29, 29]:
        for dy_c in [-29, 29]:
            chx, chy = cx + dx_c, cy + dy_c
            fill_cylinder(grid, chx, chy, 88, 90, 9.5, 9.5, MARBLE_WARM)
            for k in range(8):
                ang = k * np.pi / 4.0
                px = chx + np.cos(ang) * 7.2
                py = chy + np.sin(ang) * 7.2
                fill_capsule(grid, (px, py, 90), (px, py, 103), 1.0, 0.9, MARBLE_TRIM)
            fill_cylinder(grid, chx, chy, 102, 104, 10.2, 9.6, MARBLE_TRIM)
            fill_onion_dome(grid, chx, chy, 104, 9.4, 15.0, MARBLE, MARBLE_TRIM)
            fill_cylinder(grid, chx, chy, 118, 124, 0.7, 0.25, GOLD)

    return grid, mats


# ------------------------------------------------------------------------------
# 3.2: The Eiffel Tower (Micro-Voxel Model: 260x290x360)
# ------------------------------------------------------------------------------

def tower_center_offset(z):
    t = np.clip((z - 12.0) / 280.0, 0.0, 1.0)
    offset = 47.0 * np.exp(-3.2 * t) + 0.8 * (1.0 - t)
    half_w = 11.2 * np.exp(-2.25 * t) + 2.0
    return float(offset), float(half_w)


def build_eiffel_tower():
    W, H, D = 260, 290, 360
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats = MaterialRegistry()

    IRON_DARK   = mats.add(1,  (82, 68, 56),    reflect=0.22, rough=0.45, jitter=0.05)
    IRON_BRONZE = mats.add(2,  (132, 102, 74),  reflect=0.30, rough=0.38, jitter=0.04)
    IRON_LIT    = mats.add(3,  (198, 148, 86),  emit=(0.24, 0.14, 0.04), reflect=0.38, rough=0.32, jitter=0.03)
    IRON_GOLD   = mats.add(4,  (228, 178, 92),  emit=(0.12, 0.07, 0.02), reflect=0.48, rough=0.28, jitter=0.03)
    STONE       = mats.add(5,  (192, 182, 168), reflect=0.04, rough=0.80, jitter=0.05)
    STONE_DARK  = mats.add(6,  (136, 128, 118), reflect=0.04, rough=0.82, jitter=0.05)
    PAVING      = mats.add(7,  (166, 156, 142), reflect=0.06, rough=0.76, jitter=0.05)
    GRASS_1     = mats.add(8,  (54, 102, 48),   reflect=0.0,  rough=0.92, jitter=0.07)
    GRASS_2     = mats.add(9,  (68, 118, 58),   reflect=0.0,  rough=0.92, jitter=0.07)
    WATER       = mats.add(10, (22, 68, 96),    reflect=0.70, rough=0.04, jitter=0.01, is_water=True)
    POOL_BED    = mats.add(11, (32, 64, 78),    reflect=0.08, rough=0.50, jitter=0.04)
    TRUNK       = mats.add(12, (74, 52, 38),    reflect=0.0,  rough=0.92, jitter=0.06)
    LEAF_1      = mats.add(13, (44, 86, 44),    reflect=0.0,  rough=0.90, jitter=0.08)
    LEAF_2      = mats.add(14, (62, 106, 52),   reflect=0.0,  rough=0.90, jitter=0.08)
    WARM_LIGHT  = mats.add(15, (255, 214, 130), emit=(3.8, 2.3, 0.90), jitter=0.01)
    SPARKLE     = mats.add(16, (255, 242, 195), emit=(6.5, 4.8, 2.2),  jitter=0.01)
    BEACON      = mats.add(17, (255, 246, 215), emit=(10.0, 7.8, 4.2), jitter=0.0)
    WINDOW_WARM = mats.add(18, (255, 198, 110), emit=(2.6, 1.5, 0.55), jitter=0.02)

    cx, cy = 130, 182
    rng = np.random.default_rng(202)

    # 1. Ground & Champ de Mars Esplanade
    fill_box(grid, 0, 0, 0, W, H, 6, STONE_DARK)
    fill_box(grid, 0, 0, 6, W, H, 8, PAVING)
    px, py = np.meshgrid(np.arange(W), np.arange(H), indexing='ij')
    tile = ((px % 12 == 0) | (py % 12 == 0))
    grid[:, :, 7][tile] = STONE

    fill_box(grid, 8, 8, 7, 74, 260, 9, GRASS_1)
    fill_box(grid, 186, 8, 7, 252, 260, 9, GRASS_1)
    lawn_c = ((px[8:74, 8:260] // 5 + py[8:74, 8:260] // 5) % 2 == 0)
    grid[8:74, 8:260, 8][lawn_c] = GRASS_2
    grid[186:252, 8:260, 8][lawn_c] = GRASS_2
    fill_box(grid, 38, 8, 8, 46, 260, 9, PAVING)
    fill_box(grid, 214, 8, 8, 222, 260, 9, PAVING)

    fill_box(grid, 98, 15, 7, 162, 99, 10, STONE)
    fill_box(grid, 102, 19, 6, 158, 95, 8, POOL_BED)
    fill_box(grid, 102, 19, 8, 158, 95, 10, WATER)
    for jy in [34, 57, 80]:
        fill_cylinder(grid, cx, jy, 9, 13, 2.2, 2.2, STONE)
        fill_cylinder(grid, cx, jy, 13, 17, 0.9, 0.25, WATER)

    for ty in range(24, 262, 24):
        for tx in [22, 60, 200, 238]:
            add_foliage_tree(grid, tx + rng.integers(-2, 3), ty + rng.integers(-2, 3),
                             9, 19 + rng.integers(0, 6), 6.8, TRUNK, [LEAF_1, LEAF_2], rng, style="broadleaf")
    for ly in range(20, 260, 24):
        for lx in [90, 170]:
            fill_cylinder(grid, lx, ly, 8, 18, 0.75, 0.45, IRON_DARK)
            grid[lx, ly, 18:20] = WARM_LIGHT
            grid[lx - 1:lx + 2, ly - 1:ly + 2, 20] = IRON_DARK

    fill_box(grid, 0, 266, 8, W, 270, 12, STONE_DARK)
    fill_box(grid, 0, 266, 12, W, 270, 13, STONE)
    for bx in range(12, 250, 18):
        add_foliage_tree(grid, bx + rng.integers(-2, 3), 278 + rng.integers(-3, 4),
                         8, 20 + rng.integers(0, 8), 8.5, TRUNK, [LEAF_1, LEAF_2], rng, style="broadleaf")

    # 2. Four Stone Anchor Piers
    c0, w0 = tower_center_offset(12)
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            px_c = cx + sx * c0
            py_c = cy + sy * c0
            fill_box(grid, px_c - w0 - 4, py_c - w0 - 4, 8, px_c + w0 + 4, py_c + w0 + 4, 13, STONE_DARK)
            fill_box(grid, px_c - w0 - 2, py_c - w0 - 2, 13, px_c + w0 + 2, py_c + w0 + 2, 16, STONE)
            fx = px_c - sx * (w0 - 2)
            fy = py_c - sy * (w0 - 2)
            grid[int(round(fx)), int(round(fy)), 16:18] = WARM_LIGHT

    # 3. Four Splayed Lattice Legs
    def build_lattice_leg(sx, sy, z_levels, r_main, r_brace):
        for i in range(len(z_levels) - 1):
            z0, z1 = z_levels[i], z_levels[i + 1]
            c_a, w_a = tower_center_offset(z0)
            c_b, w_b = tower_center_offset(z1)
            ax, ay = cx + sx * c_a, cy + sy * c_a
            bx, by = cx + sx * c_b, cy + sy * c_b

            ca = [(ax + u * w_a, ay + v * w_a, z0) for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
            cb = [(bx + u * w_b, by + v * w_b, z1) for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]

            for k in range(4):
                fill_capsule(grid, ca[k], cb[k], r_main, r_main * 0.94, IRON_LIT)
                fill_capsule(grid, ca[k], ca[(k + 1) % 4], r_brace * 1.15, r_brace * 1.15, IRON_BRONZE)
                fill_capsule(grid, ca[k], cb[(k + 1) % 4], r_brace, r_brace, IRON_DARK)
                fill_capsule(grid, ca[(k + 1) % 4], cb[k], r_brace, r_brace, IRON_DARK)

            for k in range(4):
                if rng.random() < 0.55:
                    t_s = rng.random()
                    sp = np.array(ca[k]) * (1 - t_s) + np.array(cb[k]) * t_s
                    ix, iy, iz = int(round(sp[0])), int(round(sp[1])), int(round(sp[2]))
                    if 0 <= ix < W and 0 <= iy < H and 0 <= iz < D:
                        grid[ix, iy, iz] = SPARKLE

    leg_tiers_1 = np.linspace(14, 70, 6)
    leg_tiers_2 = np.linspace(74, 142, 7)
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            build_lattice_leg(sx, sy, leg_tiers_1, 2.0, 1.05)
            build_lattice_leg(sx, sy, leg_tiers_2, 1.65, 0.90)

    # 4. Semicircular Structural Arches
    for side in ['S', 'N', 'W', 'E']:
        n_seg = 30
        for k in range(n_seg):
            a0 = np.pi * k / n_seg
            a1 = np.pi * (k + 1) / n_seg
            for arch_r, z_off, r_t in [(36.0, 16.0, 1.35), (41.0, 16.0, 1.15)]:
                u0 = np.cos(a0) * arch_r
                z0 = z_off + np.sin(a0) * 39.0
                u1 = np.cos(a1) * arch_r
                z1 = z_off + np.sin(a1) * 39.0
                c_at_z, w_at_z = tower_center_offset(0.5 * (z0 + z1))
                inner_span = c_at_z - w_at_z * 0.1
                if abs(u0) > inner_span and abs(u1) > inner_span:
                    continue
                if side in ['S', 'N']:
                    sy_s = -1 if side == 'S' else 1
                    p0 = (cx + u0, cy + sy_s * c_at_z, z0)
                    p1 = (cx + u1, cy + sy_s * c_at_z, z1)
                else:
                    sx_s = -1 if side == 'W' else 1
                    p0 = (cx + sx_s * c_at_z, cy + u0, z0)
                    p1 = (cx + sx_s * c_at_z, cy + u1, z1)
                fill_capsule(grid, p0, p1, r_t, r_t, IRON_GOLD)
                if arch_r > 38.0 and k % 2 == 0 and abs(u0) < (c_at_z - w_at_z) and z0 < 66:
                    p_top = (p0[0], p0[1], 68.0)
                    fill_capsule(grid, p0, p_top, 0.70, 0.70, IRON_BRONZE)

    # 5. Platforms & Galleries
    for z_plat, half_p, h_p in [(68, 43, 8), (140, 24, 7)]:
        fill_box(grid, cx - half_p, cy - half_p, z_plat, cx + half_p, cy + half_p, z_plat + 3, IRON_BRONZE)
        fill_box(grid, cx - half_p + 1, cy - half_p + 1, z_plat + 3, cx + half_p - 1, cy + half_p - 1, z_plat + h_p - 2, WINDOW_WARM)
        for u in range(-half_p + 2, half_p - 1, 5):
            fill_box(grid, cx + u, cy - half_p, z_plat + 2, cx + u + 2, cy - half_p + 2, z_plat + h_p, IRON_DARK)
            fill_box(grid, cx + u, cy + half_p - 2, z_plat + 2, cx + u + 2, cy + half_p, z_plat + h_p, IRON_DARK)
            fill_box(grid, cx - half_p, cy + u, z_plat + 2, cx - half_p + 2, cy + u + 2, z_plat + h_p, IRON_DARK)
            fill_box(grid, cx + half_p - 2, cy + u, z_plat + 2, cx + half_p, cy + u + 2, z_plat + h_p, IRON_DARK)
        fill_box(grid, cx - half_p - 1, cy - half_p - 1, z_plat + h_p - 2, cx + half_p + 1, cy + half_p + 1, z_plat + h_p, IRON_GOLD)
        if half_p > 30:
            fill_box(grid, cx - 22, cy - 22, z_plat, cx + 22, cy + 22, z_plat + h_p + 1, 0)

    # 6. Upper Spire Shaft
    shaft_zs = np.linspace(147, 292, 16)
    for i in range(len(shaft_zs) - 1):
        z0, z1 = shaft_zs[i], shaft_zs[i + 1]
        c0_s, w0_s = tower_center_offset(z0)
        c1_s, w1_s = tower_center_offset(z1)
        hw0 = c0_s + w0_s * 0.72
        hw1 = c1_s + w1_s * 0.72
        ca = [(cx + u * hw0, cy + v * hw0, z0) for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        cb = [(cx + u * hw1, cy + v * hw1, z1) for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        r_m = 1.45 - 0.55 * (i / 15.0)
        r_b = 0.85 - 0.25 * (i / 15.0)
        for k in range(4):
            fill_capsule(grid, ca[k], cb[k], r_m, r_m * 0.95, IRON_LIT)
            fill_capsule(grid, ca[k], ca[(k + 1) % 4], r_b * 1.1, r_b * 1.1, IRON_BRONZE)
            fill_capsule(grid, ca[k], cb[(k + 1) % 4], r_b, r_b, IRON_DARK)
            fill_capsule(grid, ca[(k + 1) % 4], cb[k], r_b, r_b, IRON_DARK)

        if i % 2 == 0:
            grid[cx - 1:cx + 2, cy - 1:cy + 2, int(round(0.5 * (z0 + z1)))] = WARM_LIGHT
        for k in range(4):
            for _ in range(2):
                t_s = rng.random()
                sp = np.array(ca[k]) * (1 - t_s) + np.array(cb[k]) * t_s
                ix, iy, iz = int(round(sp[0])), int(round(sp[1])), int(round(sp[2]))
                if 0 <= ix < W and 0 <= iy < H and 0 <= iz < D:
                    grid[ix, iy, iz] = SPARKLE

    fill_box(grid, cx - 11, cy - 11, 204, cx + 11, cy + 11, 207, IRON_GOLD)

    # 7. Summit Lantern & Beacon Spire
    fill_box(grid, cx - 10, cy - 10, 290, cx + 10, cy + 10, 294, IRON_GOLD)
    fill_box(grid, cx - 8, cy - 8, 294, cx + 8, cy + 8, 300, WINDOW_WARM)
    fill_box(grid, cx - 9, cy - 9, 300, cx + 9, cy + 9, 303, IRON_BRONZE)
    fill_cylinder(grid, cx, cy, 303, 314, 6.2, 3.2, IRON_BRONZE)
    fill_ellipsoid(grid, cx, cy, 317, 3.5, 3.5, 3.5, BEACON)
    fill_cylinder(grid, cx, cy, 320, 352, 2.0, 0.4, IRON_GOLD)
    fill_box(grid, cx - 1, cy - 1, 351, cx + 2, cy + 2, 354, BEACON)

    return grid, mats


# ------------------------------------------------------------------------------
# 3.3: Pyramids of Giza & Sphinx (Big-Block Style: 80x80x52)
# ------------------------------------------------------------------------------

def build_giza_bigblock():
    W, H, D = 80, 80, 52
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats = MaterialRegistry()

    SAND_1      = mats.add(1,  (228, 188, 118), reflect=0.0,  rough=0.92, jitter=0.06)
    SAND_2      = mats.add(2,  (212, 170, 102), reflect=0.0,  rough=0.92, jitter=0.06)
    SAND_DARK   = mats.add(3,  (176, 132, 76),  reflect=0.0,  rough=0.94, jitter=0.06)
    LIMESTONE_1 = mats.add(4,  (214, 184, 132), reflect=0.02, rough=0.82, jitter=0.07)
    LIMESTONE_2 = mats.add(5,  (194, 164, 112), reflect=0.02, rough=0.84, jitter=0.07)
    CAP_WHITE   = mats.add(6,  (246, 240, 224), reflect=0.10, rough=0.40, jitter=0.03)
    GOLD        = mats.add(7,  (255, 182, 24),  reflect=0.78, rough=0.14, jitter=0.02)
    SPHINX_BLUE = mats.add(8,  (34, 82, 168),   reflect=0.08, rough=0.55, jitter=0.04)
    WATER       = mats.add(9,  (28, 146, 168),  reflect=0.58, rough=0.05, jitter=0.02, is_water=True)
    POOL_BED    = mats.add(10, (50, 128, 124),  reflect=0.04, rough=0.65, jitter=0.04)
    GRASS       = mats.add(11, (78, 144, 52),   reflect=0.0,  rough=0.90, jitter=0.08)
    PALM_TRUNK  = mats.add(12, (112, 76, 46),   reflect=0.0,  rough=0.92, jitter=0.07)
    PALM_LEAF_1 = mats.add(13, (58, 128, 46),   reflect=0.0,  rough=0.88, jitter=0.08)
    PALM_LEAF_2 = mats.add(14, (82, 156, 56),   reflect=0.0,  rough=0.88, jitter=0.08)
    CAMEL_TAN   = mats.add(15, (172, 126, 74),  reflect=0.0,  rough=0.88, jitter=0.05)
    CLOTH_RED   = mats.add(16, (206, 48, 44),   reflect=0.0,  rough=0.85, jitter=0.05)
    TORCH_GLOW  = mats.add(17, (255, 195, 95),  emit=(3.2, 1.9, 0.7), jitter=0.02)
    DARK_ENTRY  = mats.add(18, (44, 34, 28),    reflect=0.0,  rough=0.95, jitter=0.04)
    PLINTH_DARK = mats.add(19, (48, 42, 40),    reflect=0.08, rough=0.65, jitter=0.03)

    xs, ys = np.meshgrid(np.arange(W), np.arange(H), indexing='ij')
    h_map = (
        6.0
        + 2.0 * np.sin(xs * 0.14 + ys * 0.06)
        + 1.5 * np.cos(ys * 0.16 - xs * 0.08)
    )
    dist_oasis = np.sqrt((xs - 18.0) ** 2 + (ys - 20.0) ** 2)
    h_map = np.where(dist_oasis < 14.0, np.minimum(h_map, 4.5 + np.maximum(dist_oasis - 8.0, 0.0) * 0.35), h_map)
    h_map = np.where(ys > 26, 6.0 + 0.5 * np.sin(xs * 0.18), h_map)
    h_int = np.clip(np.round(h_map).astype(np.int32), 3, 12)

    for x in range(W):
        for y in range(H):
            hz = h_int[x, y]
            grid[x, y, 0:2] = PLINTH_DARK
            grid[x, y, 2:hz - 1] = SAND_DARK
            grid[x, y, hz - 1:hz] = SAND_1 if ((x + y) % 3 != 0) else SAND_2

    for x in range(6, 31):
        for y in range(8, 32):
            d = np.sqrt(((x - 18.0) / 1.15) ** 2 + (y - 20.0) ** 2)
            if d < 7.2:
                grid[x, y, 2:6] = 0
                grid[x, y, 1:3] = POOL_BED
                grid[x, y, 3:5] = WATER
            elif d < 9.5:
                grid[x, y, 4:6] = GRASS

    def add_chunky_palm(px, py, pz, h, lean_x, lean_y):
        for i in range(h):
            t = i / float(max(h - 1, 1))
            ix = int(round(px + lean_x * t * t))
            iy = int(round(py + lean_y * t * t))
            iz = pz + i
            if 0 <= ix < W and 0 <= iy < H and 0 <= iz < D:
                grid[ix, iy, iz] = PALM_TRUNK
        tx = int(round(px + lean_x))
        ty = int(round(py + lean_y))
        tz = pz + h
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
            max_s = 4 if (dx == 0 or dy == 0) else 3
            for step in range(1, max_s + 1):
                fx = tx + dx * step
                fy = ty + dy * step
                fz = tz + (1 if step <= 1 else (0 if step == 2 else -1))
                if 0 <= fx < W and 0 <= fy < H and 0 <= fz < D:
                    grid[fx, fy, fz] = PALM_LEAF_1 if (step % 2 == 1) else PALM_LEAF_2
        if 0 <= tx < W and 0 <= ty < H and 0 <= tz < D:
            grid[tx, ty, tz] = PALM_LEAF_2

    add_chunky_palm(10, 15, 5, 9, -2, -1)
    add_chunky_palm(25, 13, 5, 11, 2, -2)
    add_chunky_palm(12, 27, 5, 8, -1, 2)
    add_chunky_palm(26, 26, 5, 7, 1, 1)

    def build_chunky_pyramid(cx, cy, z_base, half_base, cap_style="gold", cap_rows=5):
        for step in range(half_base + 1):
            r = half_base - step
            z = z_base + step
            if z >= D or r < 0:
                break
            x0, x1 = cx - r, cx + r + 1
            y0, y1 = cy - r, cy + r + 1
            if step >= half_base - cap_rows + 1:
                mat = GOLD if cap_style == "gold" else CAP_WHITE
            else:
                mat = LIMESTONE_1 if (step % 2 == 0) else LIMESTONE_2
            fill_box(grid, x0, y0, z, x1, y1, z + 1, mat)
        fill_box(grid, cx - 1, cy - half_base + 1, z_base + 2, cx + 2, cy - half_base + 5, z_base + 5, DARK_ENTRY)
        fill_box(grid, cx - 2, cy - half_base + 1, z_base + 5, cx + 3, cy - half_base + 3, z_base + 6, LIMESTONE_1)
        for bx in [cx - 3, cx + 3]:
            grid[bx, cy - half_base - 1, z_base:z_base + 2] = LIMESTONE_2
            grid[bx, cy - half_base - 1, z_base + 2] = TORCH_GLOW

    build_chunky_pyramid(53, 54, 6, 21, cap_style="gold", cap_rows=5)
    build_chunky_pyramid(20, 58, 6, 15, cap_style="white", cap_rows=5)

    sx, sy, sz = 49, 19, 6
    fill_box(grid, sx - 6, sy - 11, sz - 1, sx + 7, sy + 11, sz + 1, SAND_DARK)
    fill_box(grid, sx - 4, sy - 10, sz + 1, sx - 1, sy - 2, sz + 3, LIMESTONE_1)
    fill_box(grid, sx + 2, sy - 10, sz + 1, sx + 5, sy - 2, sz + 3, LIMESTONE_1)
    fill_box(grid, sx - 4, sy - 3, sz + 1, sx + 5, sy + 9, sz + 7, LIMESTONE_2)
    fill_box(grid, sx - 5, sy + 3, sz + 1, sx + 6, sy + 9, sz + 6, LIMESTONE_1)
    fill_box(grid, sx + 5, sy + 6, sz + 2, sx + 6, sy + 10, sz + 4, LIMESTONE_2)
    fill_box(grid, sx - 3, sy - 4, sz + 6, sx + 4, sy + 1, sz + 11, LIMESTONE_1)

    fill_box(grid, sx - 5, sy - 3, sz + 9, sx + 6, sy + 1, sz + 13, LIMESTONE_1)
    fill_box(grid, sx - 4, sy - 4, sz + 11, sx + 5, sy + 2, sz + 15, LIMESTONE_1)
    fill_box(grid, sx - 3, sy - 4, sz + 15, sx + 4, sy + 2, sz + 16, GOLD)
    for hz in [sz + 10, sz + 12, sz + 14]:
        w_l = 5 if hz == sz + 10 else 4
        grid[sx - w_l, sy - 3:sy + 2, hz] = SPHINX_BLUE
        grid[sx + w_l, sy - 3:sy + 2, hz] = SPHINX_BLUE
    grid[sx - 4, sy - 4, sz + 7:sz + 13] = SPHINX_BLUE
    grid[sx - 4, sy - 4, sz + 8:sz + 13:2] = GOLD
    grid[sx + 4, sy - 4, sz + 7:sz + 13] = SPHINX_BLUE
    grid[sx + 4, sy - 4, sz + 8:sz + 13:2] = GOLD
    fill_box(grid, sx - 2, sy - 5, sz + 10, sx + 3, sy - 4, sz + 15, LIMESTONE_1)
    grid[sx - 1, sy - 5, sz + 13] = DARK_ENTRY
    grid[sx + 1, sy - 5, sz + 13] = DARK_ENTRY
    grid[sx, sy - 5, sz + 12] = LIMESTONE_2
    grid[sx, sy - 5, sz + 15:sz + 17] = GOLD
    grid[sx, sy - 5, sz + 8:sz + 10] = LIMESTONE_2

    fill_box(grid, 31, 28, 6, 34, 31, 8, LIMESTONE_2)
    fill_box(grid, 32, 29, 8, 33, 30, 17, LIMESTONE_1)
    grid[32, 29, 17] = GOLD

    for cx_m, cy_m, cz_m in [(31, 14, 6), (36, 17, 6)]:
        grid[cx_m:cx_m + 3, cy_m, cz_m + 1] = CAMEL_TAN
        grid[cx_m + 1, cy_m, cz_m + 2] = CLOTH_RED
        grid[cx_m, cy_m, cz_m] = CAMEL_TAN
        grid[cx_m + 2, cy_m, cz_m] = CAMEL_TAN
        grid[cx_m - 1, cy_m, cz_m + 1:cz_m + 4] = CAMEL_TAN

    return grid, mats


# ------------------------------------------------------------------------------
# 3.4: Big Ben & Westminster (Big-Block vs Micro-Voxel Comparison)
# ------------------------------------------------------------------------------

def create_london_palette():
    mats = MaterialRegistry()
    m = {}
    m["STONE"]        = mats.add(1,  (214, 188, 138), reflect=0.04, rough=0.78, jitter=0.05)
    m["STONE_DARK"]   = mats.add(2,  (168, 144, 102), reflect=0.04, rough=0.82, jitter=0.05)
    m["STONE_TRIM"]   = mats.add(3,  (234, 212, 168), reflect=0.06, rough=0.68, jitter=0.03)
    m["ROOF_SLATE"]   = mats.add(4,  (56, 70, 86),    reflect=0.14, rough=0.48, jitter=0.04)
    m["GOLD"]         = mats.add(5,  (245, 198, 55),  reflect=0.72, rough=0.16, jitter=0.02)
    m["IRON_GREEN"]   = mats.add(6,  (42, 86, 72),    reflect=0.22, rough=0.45, jitter=0.04)
    m["IRON_DARK"]    = mats.add(7,  (48, 50, 54),    reflect=0.25, rough=0.42, jitter=0.03)
    m["CLOCK_GLOW"]   = mats.add(8,  (255, 238, 190), emit=(1.45, 1.20, 0.78), jitter=0.01)
    m["CLOCK_HAND"]   = mats.add(9,  (34, 34, 38),    reflect=0.20, rough=0.40, jitter=0.01)
    m["WINDOW_WARM"]  = mats.add(10, (255, 192, 92),  emit=(1.35, 0.72, 0.22), jitter=0.02)
    m["LANTERN_GLOW"] = mats.add(11, (255, 218, 136), emit=(4.5, 2.8, 1.1),   jitter=0.01)
    m["AYRTON_GLOW"]  = mats.add(12, (255, 232, 165), emit=(6.5, 4.4, 1.9),   jitter=0.0)
    m["BUS_RED"]      = mats.add(13, (212, 34, 36),   reflect=0.28, rough=0.32, jitter=0.02)
    m["GLASS_BLUE"]   = mats.add(14, (130, 178, 212), reflect=0.45, rough=0.15, jitter=0.02)
    m["ROAD"]         = mats.add(15, (64, 66, 72),    reflect=0.06, rough=0.80, jitter=0.04)
    m["SIDEWALK"]     = mats.add(16, (158, 154, 146), reflect=0.05, rough=0.78, jitter=0.04)
    m["WATER"]        = mats.add(17, (24, 64, 88),    reflect=0.68, rough=0.04, jitter=0.01, is_water=True)
    m["RIVER_BED"]    = mats.add(18, (22, 46, 58),    reflect=0.04, rough=0.75, jitter=0.04)
    m["WHITE_LINE"]   = mats.add(19, (238, 238, 234), reflect=0.05, rough=0.65, jitter=0.01)
    m["HEADLIGHT"]    = mats.add(20, (255, 246, 200), emit=(5.0, 4.2, 2.4),   jitter=0.0)
    return mats, m


def build_bigben_bigblock():
    W, H, D = 64, 52, 92
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats, m = create_london_palette()

    fill_box(grid, 0, 0, 0, W, 24, 3, m["RIVER_BED"])
    fill_box(grid, 0, 0, 3, W, 24, 5, m["WATER"])
    fill_box(grid, 0, 24, 0, W, H, 7, m["STONE_DARK"])
    fill_box(grid, 0, 23, 6, W, 25, 8, m["STONE_TRIM"])
    fill_box(grid, 0, 26, 6, W, 34, 7, m["ROAD"])
    for rx in range(2, W, 5):
        grid[rx:rx + 2, 30, 6] = m["WHITE_LINE"]

    fill_box(grid, 5, 0, 6, 15, 26, 8, m["IRON_GREEN"])
    fill_box(grid, 6, 0, 7, 14, 26, 8, m["ROAD"])
    fill_box(grid, 5, 0, 8, 6, 26, 9, m["STONE_TRIM"])
    fill_box(grid, 14, 0, 8, 15, 26, 9, m["STONE_TRIM"])
    for py in [7, 17]:
        fill_box(grid, 5, py, 3, 15, py + 2, 7, m["STONE_DARK"])
        grid[5, py, 9:11] = m["LANTERN_GLOW"]
        grid[14, py, 9:11] = m["LANTERN_GLOW"]

    fill_box(grid, 18, 27, 7, 25, 30, 11, m["BUS_RED"])
    grid[18:25:2, 27, 8] = m["GLASS_BLUE"]
    grid[18:25:2, 27, 10] = m["WINDOW_WARM"]
    grid[18, 27, 7] = m["HEADLIGHT"]
    grid[18, 29, 7] = m["HEADLIGHT"]
    grid[29:31, 25, 7:10] = m["BUS_RED"]

    fill_box(grid, 2, 36, 7, 28, 50, 23, m["STONE"])
    fill_box(grid, 2, 36, 23, 28, 50, 26, m["ROOF_SLATE"])
    for wx in range(5, 27, 4):
        grid[wx, 36, 10:14] = m["WINDOW_WARM"]
        grid[wx, 36, 16:20] = m["WINDOW_WARM"]
        grid[wx - 1, 35, 7:24] = m["STONE_TRIM"]

    cx, cy = 36, 40
    fill_box(grid, cx - 5, cy - 5, 7, cx + 6, cy + 6, 51, m["STONE"])
    for dx in [-5, -2, 2, 5]:
        grid[cx + dx, cy - 5, 10:50] = m["STONE_TRIM"]
    for wz in range(14, 48, 6):
        grid[cx - 3:cx + 4:2, cy - 5, wz:wz + 2] = m["WINDOW_WARM"]

    fill_box(grid, cx - 6, cy - 6, 51, cx + 7, cy + 7, 61, m["STONE_DARK"])
    fill_box(grid, cx - 2, cy - 6, 53, cx + 3, cy - 5, 59, m["CLOCK_GLOW"])
    fill_box(grid, cx - 2, cy + 6, 53, cx + 3, cy + 7, 59, m["CLOCK_GLOW"])
    fill_box(grid, cx - 6, cy - 2, 53, cx - 5, cy + 3, 59, m["CLOCK_GLOW"])
    fill_box(grid, cx + 6, cy - 2, 53, cx + 7, cy + 3, 59, m["CLOCK_GLOW"])
    grid[cx, cy - 6, 56:58] = m["CLOCK_HAND"]
    grid[cx + 1, cy - 6, 56] = m["CLOCK_HAND"]
    grid[cx - 6, cy, 56:58] = m["CLOCK_HAND"]

    fill_box(grid, cx - 5, cy - 5, 61, cx + 6, cy + 6, 63, m["GOLD"])
    fill_box(grid, cx - 4, cy - 4, 63, cx + 5, cy + 5, 68, m["ROOF_SLATE"])
    for k in range(5):
        fill_box(grid, cx - (4 - k // 2), cy - (4 - k // 2), 68 + k * 2,
                 cx + (5 - k // 2), cy + (5 - k // 2), 70 + k * 2, m["ROOF_SLATE"])
    fill_box(grid, cx - 1, cy - 1, 78, cx + 2, cy + 2, 81, m["AYRTON_GLOW"])
    fill_box(grid, cx, cy, 81, cx + 1, cy + 1, 88, m["GOLD"])

    return grid, mats


def build_bigben_micro():
    W, H, D = 256, 208, 368
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats, m = create_london_palette()

    fill_box(grid, 0, 0, 0, W, 96, 12, m["RIVER_BED"])
    fill_box(grid, 0, 0, 12, W, 96, 20, m["WATER"])
    fill_box(grid, 0, 96, 0, W, H, 28, m["STONE_DARK"])
    fill_box(grid, 0, 92, 12, W, 98, 31, m["STONE"])
    fill_box(grid, 0, 91, 29, W, 99, 32, m["STONE_TRIM"])
    fill_box(grid, 0, 96, 26, W, 106, 29, m["SIDEWALK"])
    for lx in range(66, 250, 24):
        fill_cylinder(grid, lx, 95, 31, 44, 1.3, 0.8, m["IRON_DARK"])
        fill_ellipsoid(grid, lx, 95, 45, 1.8, 1.8, 2.2, m["LANTERN_GLOW"])
        fill_cylinder(grid, lx, 95, 47, 49, 1.6, 0.2, m["IRON_DARK"])

    fill_box(grid, 0, 106, 26, W, 138, 28, m["ROAD"])
    for rx in range(6, W, 16):
        fill_box(grid, rx, 121, 27, rx + 8, 123, 28, m["WHITE_LINE"])
    fill_box(grid, 0, 138, 26, W, 146, 29, m["SIDEWALK"])

    fill_box(grid, 20, 0, 26, 60, 106, 30, m["ROAD"])
    fill_box(grid, 18, 0, 26, 24, 106, 31, m["SIDEWALK"])
    fill_box(grid, 56, 0, 26, 62, 106, 31, m["SIDEWALK"])
    fill_box(grid, 17, 0, 23, 20, 106, 35, m["IRON_GREEN"])
    fill_box(grid, 60, 0, 23, 63, 106, 35, m["IRON_GREEN"])
    fill_box(grid, 17, 0, 34, 20, 106, 36, m["GOLD"])
    fill_box(grid, 60, 0, 34, 63, 106, 36, m["GOLD"])
    for ay_c in [14, 48, 80]:
        carve_arch(grid, 'x', 40, ay_c, 16, 13, 2, 9, 17, 63, 0)
    for py in [31, 64, 94]:
        fill_box(grid, 16, py - 4, 10, 64, py + 4, 29, m["STONE_DARK"])
        fill_box(grid, 16, py - 3, 29, 64, py + 3, 31, m["STONE_TRIM"])
        for lx_b in [18, 61]:
            fill_cylinder(grid, lx_b, py, 35, 48, 1.3, 0.8, m["IRON_GREEN"])
            fill_ellipsoid(grid, lx_b, py, 49, 1.9, 1.9, 2.4, m["LANTERN_GLOW"])

    bx0, by0, bz0 = 72, 109, 28
    for wx in [bx0 + 6, bx0 + 27]:
        for wy in [by0, by0 + 11]:
            fill_ellipsoid(grid, wx, wy, bz0 + 2.5, 2.8, 1.2, 2.8, m["IRON_DARK"])
    fill_box(grid, bx0, by0, bz0 + 3, bx0 + 34, by0 + 12, bz0 + 18, m["BUS_RED"])
    fill_box(grid, bx0 + 1, by0 + 1, bz0 + 18, bx0 + 33, by0 + 11, bz0 + 20, m["BUS_RED"])
    for wx in range(bx0 + 5, bx0 + 31, 5):
        fill_box(grid, wx, by0, bz0 + 5, wx + 4, by0 + 12, bz0 + 9, m["WINDOW_WARM"])
        fill_box(grid, wx, by0, bz0 + 12, wx + 4, by0 + 12, bz0 + 16, m["WINDOW_WARM"])
    fill_box(grid, bx0, by0 + 2, bz0 + 5, bx0 + 1, by0 + 10, bz0 + 9, m["GLASS_BLUE"])
    fill_box(grid, bx0, by0 + 2, bz0 + 12, bx0 + 1, by0 + 10, bz0 + 16, m["WINDOW_WARM"])
    grid[bx0, by0 + 2:by0 + 4, bz0 + 4:bz0 + 6] = m["HEADLIGHT"]
    grid[bx0, by0 + 8:by0 + 10, bz0 + 4:bz0 + 6] = m["HEADLIGHT"]

    fill_box(grid, 117, 98, 29, 123, 104, 41, m["BUS_RED"])
    fill_box(grid, 118, 98, 32, 122, 104, 39, m["WINDOW_WARM"])
    fill_box(grid, 117, 98, 39, 123, 104, 42, m["BUS_RED"])

    fill_box(grid, 0, 148, 28, 126, 204, 88, m["STONE"])
    fill_box(grid, 0, 146, 86, 126, 204, 92, m["STONE_TRIM"])
    for rz in range(16):
        fill_box(grid, 0, 148 + rz, 92 + rz, 126, 204 - rz, 93 + rz, m["ROOF_SLATE"])
    fill_box(grid, 0, 174, 108, 126, 178, 111, m["GOLD"])
    for gx in range(14, 122, 14):
        fill_box(grid, gx - 2, 145, 28, gx + 2, 149, 102, m["STONE_TRIM"])
        fill_cylinder(grid, gx, 147, 102, 110, 1.5, 0.2, m["STONE_TRIM"])
        if gx < 110:
            wx_c = gx + 7
            carve_arch(grid, 'y', wx_c, 148, 34, 3.5, 14, 4, 148, 151, m["WINDOW_WARM"])
            carve_arch(grid, 'y', wx_c, 148, 60, 3.5, 14, 4, 148, 151, m["WINDOW_WARM"])
            fill_box(grid, wx_c, 147, 34, wx_c + 1, 149, 51, m["STONE_TRIM"])
            fill_box(grid, wx_c - 3, 147, 42, wx_c + 4, 149, 43, m["STONE_TRIM"])
            fill_box(grid, wx_c, 147, 60, wx_c + 1, 149, 77, m["STONE_TRIM"])
            fill_box(grid, wx_c - 3, 147, 68, wx_c + 4, 149, 69, m["STONE_TRIM"])

    cx, cy = 144, 160
    hw = 21
    fill_box(grid, cx - hw - 2, cy - hw - 2, 28, cx + hw + 2, cy + hw + 2, 36, m["STONE_DARK"])
    fill_box(grid, cx - hw, cy - hw, 36, cx + hw, cy + hw, 204, m["STONE"])

    for u in [-18, -11, -4, 3, 10, 17]:
        fill_box(grid, cx + u, cy - hw - 1, 36, cx + u + 2, cy - hw + 1, 202, m["STONE_TRIM"])
        fill_box(grid, cx + u, cy + hw - 1, 36, cx + u + 2, cy + hw + 1, 202, m["STONE_TRIM"])
        fill_box(grid, cx - hw - 1, cy + u, 36, cx - hw + 1, cy + u + 2, 202, m["STONE_TRIM"])
        fill_box(grid, cx + hw - 1, cy + u, 36, cx + hw + 1, cy + u + 2, 202, m["STONE_TRIM"])

    for z_tier in range(52, 196, 24):
        fill_box(grid, cx - hw - 1, cy - hw - 1, z_tier, cx + hw + 1, cy + hw + 1, z_tier + 3, m["STONE_TRIM"])
        for u in [-14, -7, 0, 7, 14]:
            fill_box(grid, cx + u - 1, cy - hw, z_tier + 6, cx + u + 2, cy - hw + 1, z_tier + 19, m["WINDOW_WARM"])
            fill_box(grid, cx + u - 1, cy + hw - 1, z_tier + 6, cx + u + 2, cy + hw, z_tier + 19, m["WINDOW_WARM"])
            fill_box(grid, cx - hw, cy + u - 1, z_tier + 6, cx - hw + 1, cy + u + 2, z_tier + 19, m["WINDOW_WARM"])
            fill_box(grid, cx + hw - 1, cy + u - 1, z_tier + 6, cx + hw, cy + u + 2, z_tier + 19, m["WINDOW_WARM"])

    fill_box(grid, cx - hw - 4, cy - hw - 4, 204, cx + hw + 4, cy + hw + 4, 210, m["STONE_TRIM"])
    fill_box(grid, cx - hw - 3, cy - hw - 3, 210, cx + hw + 3, cy + hw + 3, 248, m["STONE_DARK"])
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            px_t = cx + sx * (hw + 2)
            py_t = cy + sy * (hw + 2)
            fill_box(grid, px_t - 3, py_t - 3, 204, px_t + 3, py_t + 3, 252, m["STONE_TRIM"])
            fill_cylinder(grid, px_t, py_t, 252, 266, 3.0, 0.4, m["ROOF_SLATE"])
            fill_cylinder(grid, px_t, py_t, 266, 270, 0.5, 0.2, m["GOLD"])

    fill_box(grid, cx - hw - 3, cy - hw - 4, 208, cx + hw + 3, cy + hw + 4, 212, m["GOLD"])
    fill_box(grid, cx - hw - 3, cy - hw - 4, 244, cx + hw + 3, cy + hw + 4, 247, m["GOLD"])

    cz_clk = 228
    r_outer = 14.5
    r_inner = 12.2
    uu, vv = np.meshgrid(np.arange(-16, 17), np.arange(-16, 17), indexing='ij')
    dist_c = np.sqrt(uu ** 2 + vv ** 2)
    dial_2d = np.zeros((33, 33), dtype=np.uint8)
    dial_2d[dist_c <= r_outer] = m["IRON_DARK"]
    dial_2d[(dist_c <= r_outer) & (dist_c >= r_outer - 1.5)] = m["GOLD"]
    dial_2d[dist_c <= r_inner] = m["CLOCK_GLOW"]
    dial_2d[(dist_c <= 9.2) & (dist_c >= 8.4)] = m["GOLD"]
    for hr in range(12):
        ha = hr * np.pi / 6.0
        for rr in [10.0, 11.2]:
            tx = int(round(16 + np.cos(ha) * rr))
            ty = int(round(16 + np.sin(ha) * rr))
            dial_2d[tx, ty] = m["CLOCK_HAND"]
    for t in np.linspace(0, 1, 24):
        hx = int(round(16 - 6.0 * t))
        hz = int(round(16 + 4.4 * t))
        mx = int(round(16 + 9.4 * t))
        mz = int(round(16 + 5.4 * t))
        dial_2d[hx:hx + 2, hz] = m["CLOCK_HAND"]
        dial_2d[mx, mz:mz + 2] = m["CLOCK_HAND"]
    dial_2d[15:18, 15:18] = m["CLOCK_HAND"]

    grid[cx - 16:cx + 17, cy - hw - 4, cz_clk - 16:cz_clk + 17] = np.where(
        dial_2d > 0, dial_2d, grid[cx - 16:cx + 17, cy - hw - 4, cz_clk - 16:cz_clk + 17]
    )
    grid[cx - 16:cx + 17, cy + hw + 3, cz_clk - 16:cz_clk + 17] = np.where(
        dial_2d > 0, dial_2d, grid[cx - 16:cx + 17, cy + hw + 3, cz_clk - 16:cz_clk + 17]
    )
    grid[cx - hw - 4, cy - 16:cy + 17, cz_clk - 16:cz_clk + 17] = np.where(
        dial_2d > 0, dial_2d, grid[cx - hw - 4, cy - 16:cy + 17, cz_clk - 16:cz_clk + 17]
    )
    grid[cx + hw + 3, cy - 16:cy + 17, cz_clk - 16:cz_clk + 17] = np.where(
        dial_2d > 0, dial_2d, grid[cx + hw + 3, cy - 16:cy + 17, cz_clk - 16:cz_clk + 17]
    )

    fill_box(grid, cx - hw - 4, cy - hw - 4, 248, cx + hw + 4, cy + hw + 4, 252, m["STONE_TRIM"])
    fill_box(grid, cx - 16, cy - 16, 252, cx + 16, cy + 16, 274, m["ROOF_SLATE"])
    fill_box(grid, cx - 10, cy - 10, 253, cx + 10, cy + 10, 270, m["WINDOW_WARM"])
    for u in [-10, -4, 3, 9]:
        fill_box(grid, cx + u, cy - 16, 252, cx + u + 2, cy - 13, 274, m["STONE_TRIM"])
        fill_box(grid, cx + u, cy + 13, 252, cx + u + 2, cy + 16, 274, m["STONE_TRIM"])
        fill_box(grid, cx - 16, cy + u, 252, cx - 13, cy + u + 2, 274, m["STONE_TRIM"])
        fill_box(grid, cx + 13, cy + u, 252, cx + 16, cy + u + 2, 274, m["STONE_TRIM"])

    for z in range(274, 305):
        t = (z - 274) / 30.0
        r = int(round(17.0 * (1.0 - t * 0.45)))
        fill_box(grid, cx - r, cy - r, z, cx + r, cy + r, z + 1, m["ROOF_SLATE"])
        if z % 6 == 0:
            grid[cx - r, cy - r, z] = m["GOLD"]
            grid[cx + r - 1, cy - r, z] = m["GOLD"]
            grid[cx - r, cy + r - 1, z] = m["GOLD"]
            grid[cx + r - 1, cy + r - 1, z] = m["GOLD"]

    fill_box(grid, cx - 8, cy - 8, 304, cx + 8, cy + 8, 307, m["GOLD"])
    fill_cylinder(grid, cx, cy, 307, 319, 5.5, 5.5, m["AYRTON_GLOW"])
    for k in range(8):
        ang = k * np.pi / 4.0
        px = cx + np.cos(ang) * 6.0
        py = cy + np.sin(ang) * 6.0
        fill_capsule(grid, (px, py, 306), (px, py, 320), 0.9, 0.9, m["GOLD"])
    fill_box(grid, cx - 7, cy - 7, 319, cx + 7, cy + 7, 322, m["GOLD"])

    fill_cylinder(grid, cx, cy, 322, 348, 6.2, 1.0, m["ROOF_SLATE"])
    fill_cylinder(grid, cx, cy, 348, 362, 1.1, 0.4, m["GOLD"])
    fill_ellipsoid(grid, cx, cy, 353, 2.2, 2.2, 2.2, m["GOLD"])

    return grid, mats


def compose_scale_comparison(img_b, img_m, out_path):
    """Composites Big-Block vs Micro-Voxel comparison sheet with detail crops."""
    h, w, _ = img_b.shape
    pad_top = 86
    pad_bot = 190
    gap = 18
    canvas = np.full((h + pad_top + pad_bot, w * 2 + gap * 3, 3), (22, 20, 28), dtype=np.uint8)

    canvas[pad_top:pad_top + h, gap:gap + w] = img_b
    canvas[pad_top:pad_top + h, gap * 2 + w:gap * 2 + w * 2] = img_m
    cv2.rectangle(canvas, (gap - 1, pad_top - 1), (gap + w, pad_top + h), (130, 120, 145), 2)
    cv2.rectangle(canvas, (gap * 2 + w - 1, pad_top - 1), (gap * 2 + w * 2, pad_top + h), (220, 185, 110), 2)

    cv2.putText(canvas, "VOXEL RESOLUTION & SCALE COMPARISON: ELIZABETH TOWER (BIG BEN)",
                (32, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (245, 238, 224), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Identical camera, sun & twilight lighting - 64x higher voxel density (4x linear resolution)",
                (32, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (185, 182, 205), 1, cv2.LINE_AA)

    y_lbl = pad_top + h + 32
    cv2.putText(canvas, "BIG-BLOCK STYLE  |  64 x 52 x 92 grid  (Beveled Chunky Bricks)",
                (gap + 14, y_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (235, 215, 175), 2, cv2.LINE_AA)
    cv2.putText(canvas, "MICRO-VOXEL STYLE  |  256 x 208 x 368 grid  (2.05M Voxels, 64x Density)",
                (gap * 2 + w + 14, y_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 220, 130), 2, cv2.LINE_AA)

    crop_b_clk = cv2.resize(img_b[int(h * 0.21):int(h * 0.33), int(w * 0.48):int(w * 0.61)], (130, 130), interpolation=cv2.INTER_NEAREST)
    crop_m_clk = cv2.resize(img_m[int(h * 0.21):int(h * 0.33), int(w * 0.48):int(w * 0.61)], (130, 130), interpolation=cv2.INTER_LINEAR)
    crop_b_bus = cv2.resize(img_b[int(h * 0.79):int(h * 0.92), int(w * 0.24):int(w * 0.48)], (240, 130), interpolation=cv2.INTER_NEAREST)
    crop_m_bus = cv2.resize(img_m[int(h * 0.79):int(h * 0.92), int(w * 0.24):int(w * 0.48)], (240, 130), interpolation=cv2.INTER_LINEAR)

    y_crop = y_lbl + 16
    canvas[y_crop:y_crop + 130, gap + 14:gap + 144] = crop_b_clk
    canvas[y_crop:y_crop + 130, gap + 164:gap + 404] = crop_b_bus
    cv2.rectangle(canvas, (gap + 14, y_crop), (gap + 144, y_crop + 130), (160, 150, 175), 1)
    cv2.rectangle(canvas, (gap + 164, y_crop), (gap + 404, y_crop + 130), (160, 150, 175), 1)
    cv2.putText(canvas, "Clock Dial & Bus (Big-Block)", (gap + 422, y_crop + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (195, 190, 210), 1, cv2.LINE_AA)

    rx0 = gap * 2 + w + 14
    canvas[y_crop:y_crop + 130, rx0:rx0 + 130] = crop_m_clk
    canvas[y_crop:y_crop + 130, rx0 + 150:rx0 + 390] = crop_m_bus
    cv2.rectangle(canvas, (rx0, y_crop), (rx0 + 130, y_crop + 130), (220, 185, 110), 1)
    cv2.rectangle(canvas, (rx0 + 150, y_crop), (rx0 + 390, y_crop + 130), (220, 185, 110), 1)
    cv2.putText(canvas, "Roman Ticks, Hands & Bus (Micro-Voxel)", (rx0 + 408, y_crop + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 224, 150), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, canvas)


# ------------------------------------------------------------------------------
# 3.5: Five-Story Japanese Pagoda & Kyoto Zen Garden (280x280x260)
# ------------------------------------------------------------------------------

def fill_curved_pagoda_roof(grid, cx, cy, z_base, inner_r, outer_r, height,
                            roof_mat, ridge_mat, under_mat, gold_mat=None):
    W, H, D = grid.shape
    x0 = max(0, int(np.floor(cx - outer_r - 2)))
    x1 = min(W, int(np.ceil(cx + outer_r + 3)))
    y0 = max(0, int(np.floor(cy - outer_r - 2)))
    y1 = min(H, int(np.ceil(cy + outer_r + 3)))
    if x1 <= x0 or y1 <= y0:
        return

    xs = np.arange(x0, x1, dtype=np.float32) + 0.5 - cx
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5 - cy
    xx, yy = np.meshgrid(xs, ys, indexing='ij')

    ax = np.abs(xx)
    ay = np.abs(yy)
    cheb = np.maximum(ax, ay)
    diag_t = np.minimum(ax, ay) / np.maximum(cheb, 1e-4)
    eff_outer = outer_r * (1.0 + 0.11 * diag_t * diag_t)

    mask_plan = (cheb >= inner_r) & (cheb <= eff_outer)
    if not np.any(mask_plan):
        return

    t = np.clip((cheb - inner_r) / np.maximum(eff_outer - inner_r, 1.0), 0.0, 1.0)
    drop = np.power(t, 0.78) * height
    sori_lift = np.where(t > 0.68, np.power((t - 0.68) / 0.32, 1.8) * (height * 0.24 + 2.8 * diag_t * diag_t), 0.0)
    z_top = z_base + height - drop + sori_lift
    z_bot = z_top - 2.2

    is_hip_ridge = np.abs(ax - ay) < 1.35
    is_tile_rib = ((np.where(ax >= ay, np.round(ay), np.round(ax)).astype(np.int32)) % 3 == 0)

    iz_lo = max(0, int(np.floor(z_bot.min())))
    iz_hi = min(D, int(np.ceil(z_top.max())) + 2)
    zs = np.arange(iz_lo, iz_hi, dtype=np.float32) + 0.5

    sub = grid[x0:x1, y0:y1, iz_lo:iz_hi]
    z_t3 = z_top[:, :, None]
    z_b3 = z_bot[:, :, None]
    zs3 = zs[None, None, :]
    m_3d = mask_plan[:, :, None] & (zs3 >= z_b3) & (zs3 <= z_t3)

    is_top_surf = m_3d & (zs3 >= z_t3 - 1.15)
    is_under = m_3d & (~is_top_surf)

    sub[is_under] = under_mat
    sub[is_top_surf] = roof_mat
    rib_mask = is_top_surf & (is_tile_rib[:, :, None] | is_hip_ridge[:, :, None])
    sub[rib_mask] = ridge_mat

    hip_top = mask_plan & is_hip_ridge & (t > 0.08)
    hx, hy = np.where(hip_top)
    for ix, iy in zip(hx, hy):
        iz_r = int(np.floor(z_top[ix, iy] - iz_lo)) + 1
        if 0 <= iz_r < sub.shape[2]:
            sub[ix, iy, iz_r] = ridge_mat

    if gold_mat is not None:
        for sx in [-1, 1]:
            for sy in [-1, 1]:
                tip_r = outer_r * 1.09
                tx = int(round(cx + sx * tip_r))
                ty = int(round(cy + sy * tip_r))
                tz = int(round(z_base + height * 0.24 + 2.5))
                if 1 <= tx < W - 1 and 1 <= ty < H - 1 and 4 <= tz < D - 3:
                    grid[tx, ty, tz - 1:tz + 2] = ridge_mat
                    grid[tx, ty, tz + 2] = gold_mat
                    grid[tx, ty, tz - 3:tz - 1] = gold_mat


def build_pagoda_garden():
    W, H, D = 280, 280, 260
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats = MaterialRegistry()

    MOSS_1        = mats.add(1,  (72, 118, 48),    reflect=0.0,  rough=0.92, jitter=0.08)
    MOSS_2        = mats.add(2,  (92, 138, 56),    reflect=0.0,  rough=0.92, jitter=0.08)
    GRASS_DARK    = mats.add(3,  (48, 86, 38),     reflect=0.0,  rough=0.92, jitter=0.08)
    STONE_GRAY    = mats.add(4,  (138, 140, 136),  reflect=0.04, rough=0.84, jitter=0.06)
    STONE_LIGHT   = mats.add(5,  (178, 176, 168),  reflect=0.04, rough=0.80, jitter=0.05)
    STONE_DARK    = mats.add(6,  (86, 88, 86),     reflect=0.04, rough=0.86, jitter=0.06)
    GRAVEL_ZEN    = mats.add(7,  (218, 212, 200),  reflect=0.02, rough=0.88, jitter=0.03)
    GRAVEL_RAKE   = mats.add(8,  (186, 180, 168),  reflect=0.02, rough=0.90, jitter=0.03)
    WATER         = mats.add(9,  (24, 108, 118),   reflect=0.66, rough=0.05, jitter=0.01, is_water=True)
    POND_BED      = mats.add(10, (38, 74, 72),     reflect=0.04, rough=0.75, jitter=0.06)
    KOI_ORANGE    = mats.add(11, (238, 92, 32),    reflect=0.10, rough=0.40, jitter=0.03)
    WOOD_VERMIL   = mats.add(12, (192, 42, 32),    reflect=0.10, rough=0.52, jitter=0.04)
    WOOD_DARK     = mats.add(13, (64, 44, 34),     reflect=0.04, rough=0.78, jitter=0.05)
    PLASTER_WHITE = mats.add(14, (242, 236, 224),  reflect=0.04, rough=0.72, jitter=0.02)
    ROOF_SLATE    = mats.add(15, (52, 60, 74),     reflect=0.18, rough=0.42, jitter=0.04)
    ROOF_RIDGE    = mats.add(16, (72, 82, 98),     reflect=0.22, rough=0.38, jitter=0.03)
    GOLD          = mats.add(17, (245, 196, 56),   reflect=0.75, rough=0.16, jitter=0.02)
    SHOJI_GLOW    = mats.add(18, (255, 208, 122),  emit=(2.1, 1.25, 0.46),  jitter=0.02)
    LANTERN_GLOW  = mats.add(19, (255, 218, 134),  emit=(4.2, 2.50, 0.95),  jitter=0.01)
    BARK_DARK     = mats.add(20, (74, 52, 42),     reflect=0.0,  rough=0.92, jitter=0.06)
    SAKURA_DEEP   = mats.add(21, (238, 128, 162),  reflect=0.0,  rough=0.85, jitter=0.06)
    SAKURA_MID    = mats.add(22, (250, 168, 194),  reflect=0.0,  rough=0.85, jitter=0.06)
    SAKURA_PALE   = mats.add(23, (255, 214, 228),  reflect=0.0,  rough=0.85, jitter=0.05)
    MAPLE_RED     = mats.add(24, (198, 46, 38),    reflect=0.0,  rough=0.88, jitter=0.07)
    PINE_1        = mats.add(25, (36, 78, 42),     reflect=0.0,  rough=0.90, jitter=0.07)
    PINE_2        = mats.add(26, (52, 98, 52),     reflect=0.0,  rough=0.90, jitter=0.07)

    cx, cy = 152, 178
    rng = np.random.default_rng(404)

    xs, ys = np.meshgrid(np.arange(W), np.arange(H), indexing='ij')
    pond_curve = 82.0 + 26.0 * np.sin((xs - 60.0) * 0.022)
    pond_dist = np.abs(ys - pond_curve)
    basin_d = np.sqrt(((xs - 115.0) / 1.35) ** 2 + (ys - 76.0) ** 2)
    is_pond = ((pond_dist < 22.0) | (basin_d < 40.0)) & (xs > 10) & (xs < 270) & (ys > 14) & (ys < 145)

    elev = (
        10.0
        + 4.0 * np.clip((ys - 115.0) / 100.0, 0.0, 1.0)
        + 3.5 * np.exp(-((xs - 235.0) ** 2 + (ys - 210.0) ** 2) / 1800.0)
        + 2.5 * np.exp(-((xs - 45.0) ** 2 + (ys - 180.0) ** 2) / 1400.0)
        + 1.2 * np.sin(xs * 0.06) * np.cos(ys * 0.06)
    )
    dist_p = np.maximum(np.abs(xs - cx), np.abs(ys - cy))
    elev = np.where(dist_p < 52.0, 15.0, elev)
    elev = np.where(is_pond, 5.0, elev)
    h_int = np.clip(np.round(elev).astype(np.int32), 4, 24)

    for x in range(W):
        for y in range(H):
            hz = h_int[x, y]
            if is_pond[x, y]:
                grid[x, y, 0:4] = STONE_DARK
                grid[x, y, 4:6] = POND_BED
                grid[x, y, 6:10] = WATER
            else:
                grid[x, y, 0:hz - 2] = STONE_GRAY
                grid[x, y, hz - 2:hz] = MOSS_1 if ((x // 3 + y // 3) % 2 == 0) else MOSS_2

    shore_mask = (~is_pond) & (
        np.roll(is_pond, 2, axis=0) | np.roll(is_pond, -2, axis=0) |
        np.roll(is_pond, 2, axis=1) | np.roll(is_pond, -2, axis=1)
    )
    sx_pts, sy_pts = np.where(shore_mask)
    for k in range(0, len(sx_pts), 14):
        bx, by = int(sx_pts[k]), int(sy_pts[k])
        if 86 <= bx <= 122:
            continue
        if rng.random() < 0.55:
            fill_ellipsoid(
                grid, bx, by, h_int[bx, by] + 0.5,
                1.8 + rng.random() * 1.8, 1.8 + rng.random() * 1.8, 1.3 + rng.random() * 1.0,
                STONE_GRAY if rng.random() < 0.7 else MOSS_2
            )

    for _ in range(14):
        kx = int(rng.integers(55, 175))
        ky = int(rng.integers(52, 102))
        if is_pond[kx, ky]:
            grid[kx:kx + 2, ky, 7] = KOI_ORANGE
    for _ in range(28):
        lx = int(rng.integers(40, 210))
        ly = int(rng.integers(45, 110))
        if is_pond[lx, ly] and abs(lx - 104) > 14:
            fill_cylinder(grid, lx, ly, 9, 10, 2.0 + rng.random(), 2.0, MOSS_2)

    fill_box(grid, 178, 136, 13, 256, 200, 15, WOOD_DARK)
    for x in range(180, 254):
        for y in range(138, 198):
            r_rock = min(np.hypot(x - 206, y - 166), np.hypot(x - 232, y - 178))
            is_rake = ((y % 4 == 0) if r_rock > 13 else (int(round(r_rock)) % 3 == 0))
            grid[x, y, 14] = GRAVEL_RAKE if is_rake else GRAVEL_ZEN
    for rx, ry, rr in [(206, 166, 5.5), (232, 178, 4.2), (218, 154, 3.2)]:
        fill_ellipsoid(grid, rx, ry, 16, rr, rr * 0.8, rr * 0.9, STONE_DARK)
        fill_ellipsoid(grid, rx, ry, 16 + rr * 0.4, rr * 0.7, rr * 0.6, rr * 0.4, MOSS_1)

    for y_p in range(10, 150, 5):
        px_c = int(round(104 + 18 * np.clip((y_p - 108) / 40.0, 0.0, 1.0) * 2.6))
        if 48 <= y_p <= 106:
            continue
        fill_box(grid, px_c - 7, y_p, 10, px_c + 7, y_p + 4, int(h_int[px_c, y_p]) + 1, STONE_LIGHT)

    bx_c = 105
    for y in range(46, 109):
        t = (y - 46) / 62.0
        arch_z = 10.5 + 10.5 * np.sin(np.pi * t)
        iz = int(round(arch_z))
        fill_box(grid, bx_c - 8, y, iz - 2, bx_c + 9, y + 1, iz, WOOD_DARK)
        fill_box(grid, bx_c - 7, y, iz, bx_c + 8, y + 1, iz + 1, STONE_LIGHT if y % 3 != 0 else STONE_GRAY)
        grid[bx_c - 8, y, iz:iz + 5] = WOOD_VERMIL if (y % 6 == 0) else 0
        grid[bx_c + 8, y, iz:iz + 5] = WOOD_VERMIL if (y % 6 == 0) else 0
        grid[bx_c - 8, y, iz + 5] = WOOD_VERMIL
        grid[bx_c + 8, y, iz + 5] = WOOD_VERMIL
        if y % 12 == 0 or y in [46, 108]:
            grid[bx_c - 8, y, iz + 6] = GOLD
            grid[bx_c + 8, y, iz + 6] = GOLD

    ty_g = 36
    for sx_g in [-11, 11]:
        fill_cylinder(grid, bx_c + sx_g, ty_g, 10, 14, 2.3, 2.0, STONE_DARK)
        fill_cylinder(grid, bx_c + sx_g, ty_g, 14, 42, 1.8, 1.5, WOOD_VERMIL)
    fill_box(grid, bx_c - 15, ty_g - 1, 34, bx_c + 16, ty_g + 2, 37, WOOD_VERMIL)
    fill_box(grid, bx_c - 2, ty_g - 1, 36, bx_c + 3, ty_g + 2, 42, WOOD_DARK)
    fill_box(grid, bx_c - 1, ty_g - 1, 37, bx_c + 2, ty_g + 2, 41, GOLD)
    for dx in range(-20, 21):
        curl = int(round(0.012 * dx * dx))
        fill_box(grid, bx_c + dx, ty_g - 2, 41 + curl, bx_c + dx + 1, ty_g + 3, 43 + curl, WOOD_VERMIL)
        fill_box(grid, bx_c + dx, ty_g - 2, 43 + curl, bx_c + dx + 1, ty_g + 3, 45 + curl, WOOD_DARK)

    fill_box(grid, cx - 34, cy - 34, 14, cx + 34, cy + 34, 24, STONE_GRAY)
    fill_box(grid, cx - 35, cy - 35, 24, cx + 35, cy + 35, 26, STONE_LIGHT)
    for s in range(10):
        fill_box(grid, cx - 10, cy - 42 + s, 14, cx + 10, cy - 34, 15 + s, STONE_LIGHT)
    fill_box(grid, cx - 12, cy - 42, 14, cx - 10, cy - 34, 26, STONE_GRAY)
    fill_box(grid, cx + 10, cy - 42, 14, cx + 12, cy - 34, 26, STONE_GRAY)

    tiers = [
        (26,  21, 24, 38, 13),
        (58,  18, 20, 34, 12),
        (86,  15, 18, 30, 11),
        (112, 13, 16, 26, 10),
        (136, 11, 16, 24, 11),
    ]
    for idx_t, (zf, wh, bh, r_out, rh) in enumerate(tiers):
        ver_r = wh + 4
        fill_box(grid, cx - ver_r, cy - ver_r, zf, cx + ver_r, cy + ver_r, zf + 2, WOOD_DARK)
        fill_box(grid, cx - ver_r, cy - ver_r, zf + 4, cx + ver_r, cy - ver_r + 1, zf + 5, WOOD_VERMIL)
        fill_box(grid, cx - ver_r, cy + ver_r - 1, zf + 4, cx + ver_r, cy + ver_r, zf + 5, WOOD_VERMIL)
        fill_box(grid, cx - ver_r, cy - ver_r, zf + 4, cx - ver_r + 1, cy + ver_r, zf + 5, WOOD_VERMIL)
        fill_box(grid, cx + ver_r - 1, cy - ver_r, zf + 4, cx + ver_r, cy + ver_r, zf + 5, WOOD_VERMIL)
        for u in range(-ver_r, ver_r + 1, 4):
            grid[cx + u, cy - ver_r, zf + 2:zf + 5] = WOOD_VERMIL
            grid[cx + u, cy + ver_r - 1, zf + 2:zf + 5] = WOOD_VERMIL
            grid[cx - ver_r, cy + u, zf + 2:zf + 5] = WOOD_VERMIL
            grid[cx + ver_r - 1, cy + u, zf + 2:zf + 5] = WOOD_VERMIL

        fill_box(grid, cx - wh, cy - wh, zf + 2, cx + wh, cy + wh, zf + bh, PLASTER_WHITE)
        win_w = max(4, wh // 2 - 2)
        z_w0, z_w1 = zf + 5, zf + bh - 5
        fill_box(grid, cx - win_w, cy - wh, z_w0, cx + win_w, cy - wh + 1, z_w1, SHOJI_GLOW)
        fill_box(grid, cx - win_w, cy + wh - 1, z_w0, cx + win_w, cy + wh, z_w1, SHOJI_GLOW)
        fill_box(grid, cx - wh, cy - win_w, z_w0, cx - wh + 1, cy + win_w, z_w1, SHOJI_GLOW)
        fill_box(grid, cx + wh - 1, cy - win_w, z_w0, cx + wh, cy + win_w, z_w1, SHOJI_GLOW)
        for wz in range(z_w0 + 3, z_w1, 4):
            fill_box(grid, cx - win_w, cy - wh, wz, cx + win_w, cy - wh + 1, wz + 1, WOOD_DARK)
            fill_box(grid, cx - win_w, cy + wh - 1, wz, cx + win_w, cy + wh, wz + 1, WOOD_DARK)
            fill_box(grid, cx - wh, cy - win_w, wz, cx - wh + 1, cy + win_w, wz + 1, WOOD_DARK)
            fill_box(grid, cx + wh - 1, cy - win_w, wz, cx + wh, cy + win_w, wz + 1, WOOD_DARK)
        for wu in range(-win_w + 3, win_w, 4):
            grid[cx + wu, cy - wh, z_w0:z_w1] = WOOD_DARK
            grid[cx + wu, cy + wh - 1, z_w0:z_w1] = WOOD_DARK
            grid[cx - wh, cy + wu, z_w0:z_w1] = WOOD_DARK
            grid[cxgrid[cx + wh - 1, cy + wu, z_w0:z_w1] = WOOD_DARK

        col_offs = [-wh, -wh // 2, wh // 2, wh - 1]
        for cu in col_offs:
            fill_box(grid, cx + cu, cy - wh - 1, zf + 2, cx + cu + 2, cy - wh + 1, zf + bh, WOOD_VERMIL)
            fill_box(grid, cx + cu, cy + wh - 1, zf + 2, cx + cu + 2, cy + wh + 1, zf + bh, WOOD_VERMIL)
            fill_box(grid, cx - wh - 1, cy + cu, zf + 2, cx - wh + 1, cy + cu + 2, zf + bh, WOOD_VERMIL)
            fill_box(grid, cx + wh - 1, cy + cu, zf + 2, cx + wh + 1, cy + cu + 2, zf + bh, WOOD_VERMIL)

        fill_box(grid, cx - wh - 2, cy - wh - 2, zf + bh - 3, cx + wh + 2, cy + wh + 2, zf + bh, WOOD_VERMIL)
        fill_box(grid, cx - wh - 3, cy - wh - 3, zf + bh, cx + wh + 3, cy + wh + 3, zf + bh + 2, WOOD_DARK)

        z_roof = zf + bh + 1
        next_in = tiers[idx_t + 1][1] - 1 if idx_t < 4 else 0
        fill_curved_pagoda_roof(
            grid, cx, cy, z_roof, next_in, r_out, rh,
            ROOF_SLATE, ROOF_RIDGE, WOOD_VERMIL, gold_mat=GOLD
        )

    # 5. Tall Golden Sorin Spire Finial
    fill_box(grid, cx - 5, cy - 5, 160, cx + 5, cy + 5, 166, ROOF_RIDGE)
    fill_ellipsoid(grid, cx, cy, 167, 4.2, 4.2, 3.0, GOLD)
    fill_cylinder(grid, cx, cy, 169, 222, 1.6, 0.88, GOLD)
    for rz in range(175, 208, 4):
        fill_cylinder(grid, cx, cy, rz, rz + 2, 2.8, 2.8, GOLD)
    fill_ellipsoid(grid, cx, cy, 221, 2.2, 2.2, 3.0, GOLD)

    # 6. Glowing Traditional Stone Lanterns (Tōrō)
    def add_stone_lantern(lx, ly, lz):
        fill_box(grid, lx - 2, ly - 2, lz, lx + 3, ly + 3, lz + 2, STONE_GRAY)
        fill_cylinder(grid, lx + 0.5, ly + 0.5, lz + 2, lz + 8, 1.1, 0.9, STONE_LIGHT)
        fill_box(grid, lx - 1, ly - 1, lz + 8, lx + 2, ly + 2, lz + 9, STONE_GRAY)
        fill_box(grid, lx - 1, ly - 1, lz + 9, lx + 2, ly + 2, lz + 11, LANTERN_GLOW)
        fill_box(grid, lx - 3, ly - 3, lz + 11, lx + 4, ly + 4, lz + 13, STONE_GRAY)
        fill_box(grid, lx - 1, ly - 1, lz + 13, lx + 2, ly + 2, lz + 14, STONE_LIGHT)
        grid[lx, ly, lz + 14] = GOLD

    lantern_locs = [(88, 28), (122, 28), (93, 114), (121, 114), (112, 146), (192, 146), (112, 212), (192, 212)]
    for lx, ly in lantern_locs:
        add_stone_lantern(lx, ly, int(h_int[lx, ly]))

    # 7. Blooming Sakura Cherry Blossom Trees, Crimson Maples & Japanese Black Pines
    def add_sakura_tree(tx, ty, tz, scale=1.0):
        h = 26 * scale
        p_base = (tx, ty, tz)
        p_fork = (tx + rng.uniform(-3, 3), ty + rng.uniform(-3, 3), tz + h * 0.45)
        fill_capsule(grid, p_base, p_fork, 2.4 * scale, 1.6 * scale, BARK_DARK)
        blossom_mats = [SAKURA_DEEP, SAKURA_MID, SAKURA_PALE]
        for b in range(5):
            ang = b * (2 * np.pi / 5.0) + rng.uniform(-0.3, 0.3)
            dist = (8.0 + rng.uniform(2, 6)) * scale
            bx = p_fork[0] + np.cos(ang) * dist
            by = p_fork[1] + np.sin(ang) * dist
            bz = p_fork[2] + (6.0 + rng.uniform(1, 6)) * scale
            fill_capsule(grid, p_fork, (bx, by, bz), 1.3 * scale, 0.7 * scale, BARK_DARK)
            for sub in range(3):
                sx = bx + rng.uniform(-4, 4) * scale
                sy = by + rng.uniform(-4, 4) * scale
                sz = bz + rng.uniform(-1, 3) * scale
                sr = (5.8 + rng.uniform(0, 2.5)) * scale
                fill_ellipsoid(grid, sx, sy, sz, sr, sr, sr * 0.68, blossom_mats[(b + sub) % 3])
        fill_ellipsoid(grid, p_fork[0], p_fork[1], p_fork[2] + 9 * scale, 8.5 * scale, 8.5 * scale, 5.5 * scale, SAKURA_MID)

    sakura_spots = [(46, 56, 1.15), (42, 134, 1.25), (70, 208, 1.3),
                    (226, 62, 1.10), (236, 128, 1.25), (218, 224, 1.35)]
    for sx_t, sy_t, sc in sakura_spots:
        add_sakura_tree(sx_t, sy_t, int(h_int[sx_t, sy_t]), scale=sc)

    for mx_t, my_t in [(30, 232), (246, 238), (195, 114)]:
        add_foliage_tree(grid, mx_t, my_t, int(h_int[mx_t, my_t]), 26, 10.5, BARK_DARK, [MAPLE_RED], rng, style="broadleaf")
    for px_t, py_t in [(24, 178), (94, 244), (186, 248), (256, 190)]:
        add_foliage_tree(grid, px_t, py_t, int(h_int[px_t, py_t]), 32, 11.0, BARK_DARK, [PINE_1, PINE_2], rng, style="pine")

    for _ in range(280):
        px = int(rng.integers(12, W - 12))
        py = int(rng.integers(12, H - 12))
        pz = 9 if is_pond[px, py] else int(h_int[px, py])
        if 0 <= pz < D and grid[px, py, pz] == 0:
            grid[px, py, pz] = SAKURA_PALE if rng.random() < 0.6 else SAKURA_MID
        elif is_pond[px, py]:
            grid[px, py, 9] = SAKURA_PALE

    return grid, mats


# ------------------------------------------------------------------------------
# 3.6: Sky-Citadel of Aethelgard (280x280x310)
# ------------------------------------------------------------------------------

def build_sky_citadel():
    W, H, D = 280, 280, 310
    grid = np.zeros((W, H, D), dtype=np.uint8)
    mats = MaterialRegistry()

    ROCK_DARK     = mats.add(1,  (58, 56, 72),     reflect=0.04, rough=0.90, jitter=0.08)
    ROCK_MID      = mats.add(2,  (88, 84, 102),    reflect=0.04, rough=0.88, jitter=0.08)
    ROCK_LIGHT    = mats.add(3,  (124, 118, 134),  reflect=0.04, rough=0.85, jitter=0.07)
    GRASS_TEAL    = mats.add(4,  (54, 132, 98),    reflect=0.0,  rough=0.90, jitter=0.08)
    GRASS_LUSH    = mats.add(5,  (78, 162, 108),   reflect=0.0,  rough=0.90, jitter=0.08)
    MARBLE_IVORY  = mats.add(6,  (234, 228, 218),  reflect=0.05, rough=0.55, jitter=0.03)
    MARBLE_TRIM   = mats.add(7,  (212, 206, 198),  reflect=0.10, rough=0.48, jitter=0.04)
    SLATE_BLUE    = mats.add(8,  (46, 62, 98),     reflect=0.22, rough=0.36, jitter=0.04)
    ROOF_COBALT   = mats.add(9,  (42, 86, 164),    reflect=0.04, rough=0.58, jitter=0.04)
    GOLD          = mats.add(10, (246, 196, 58),   reflect=0.76, rough=0.15, jitter=0.02)
    WATER         = mats.add(11, (48, 178, 212),   reflect=0.62, rough=0.05, jitter=0.02, is_water=True)
    FOAM_GLOW     = mats.add(12, (218, 248, 255),  emit=(0.45, 0.85, 1.15), jitter=0.04)
    CRYSTAL_CYAN  = mats.add(13, (95, 235, 255),   emit=(1.6, 4.4, 6.2),    reflect=0.45, rough=0.12, jitter=0.03)
    CRYSTAL_CORE  = mats.add(14, (205, 252, 255),  emit=(3.2, 6.5, 8.5),    jitter=0.01)
    WINDOW_WARM   = mats.add(15, (255, 202, 112),  emit=(2.1, 1.18, 0.44),  jitter=0.02)
    GLASS_STAR    = mats.add(16, (108, 186, 248),  emit=(0.45, 0.95, 1.85), reflect=0.55, rough=0.12, jitter=0.02)
    TRUNK         = mats.add(17, (84, 62, 54),     reflect=0.0,  rough=0.92, jitter=0.06)
    BLOSSOM_CYAN  = mats.add(18, (112, 206, 224),  reflect=0.0,  rough=0.84, jitter=0.07)
    BLOSSOM_LILAC = mats.add(19, (186, 148, 234),  reflect=0.0,  rough=0.84, jitter=0.07)
    CLOUD_MIST    = mats.add(20, (226, 224, 244),  reflect=0.0,  rough=0.95, jitter=0.04)

    cx, cy = 148, 152
    z_top = 132
    rng = np.random.default_rng(777)

    # 1. Main Levitating Stratified Rock Sky-Island (z = 44..132)
    xs, ys = np.meshgrid(np.arange(W), np.arange(H), indexing='ij')
    dx = xs - cx
    dy = ys - cy
    ang = np.arctan2(dy, dx)
    r_xy = np.sqrt(dx * dx + dy * dy)

    coast_r = (
        78.0
        + 12.0 * np.sin(ang * 3.0 + 0.5)
        + 7.0 * np.cos(ang * 5.0 - 1.2)
        + 4.0 * np.sin(ang * 9.0 + 2.1)
    )
    norm_r = r_xy / np.maximum(coast_r, 1.0)
    in_island = norm_r <= 1.0
    depth_profile = (
        86.0 * np.power(np.maximum(1.0 - norm_r * norm_r, 0.0), 0.62)
        + 14.0 * np.sin(xs * 0.14) * np.cos(ys * 0.14) * (1.0 - norm_r)
        + 9.0 * np.cos(ang * 7.0 + r_xy * 0.12) * np.maximum(1.0 - norm_r, 0.0)
    )
    top_surf = z_top + np.where(
        r_xy < 44.0, 0.0,
        2.5 * np.sin(xs * 0.08 + ys * 0.06) * np.clip((r_xy - 44.0) / 25.0, 0.0, 1.0)
    )

    z_bot_map = np.round(z_top - np.maximum(depth_profile, 3.0)).astype(np.int32)
    z_top_map = np.round(top_surf).astype(np.int32)

    ix_list, iy_list = np.where(in_island)
    for x, y in zip(ix_list, iy_list):
        zb = max(12, int(z_bot_map[x, y]))
        zt = min(D - 1, int(z_top_map[x, y]))
        if zt > zb:
            for z in range(zb, zt - 2):
                band = (z + int(2 * np.sin(x * 0.07))) % 11
                grid[x, y, z] = ROCK_DARK if band < 4 else (ROCK_MID if band < 8 else ROCK_LIGHT)
            grid[x, y, zt - 2:zt] = GRASS_TEAL if ((x // 4 + y // 4) % 2 == 0) else GRASS_LUSH

    # Arcane Levitation Crystals
    def add_crystal_cluster(px, py, pz, dir_v, length, radius, count=3):
        dv = np.array(dir_v, dtype=np.float32)
        dv /= np.linalg.norm(dv)
        for k in range(count):
            spread = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25)], dtype=np.float32)
            d_k = dv + (spread if k > 0 else 0.0)
            d_k /= np.linalg.norm(d_k)
            L_k = length * (1.0 if k == 0 else rng.uniform(0.55, 0.85))
            R_k = radius * (1.0 if k == 0 else rng.uniform(0.6, 0.85))
            p0 = np.array([px, py, pz], dtype=np.float32)
            p1 = p0 + d_k * L_k
            fill_capsule(grid, p0, p1, R_k, 0.5, CRYSTAL_CYAN)
            fill_capsule(grid, p0, p0 + d_k * (L_k * 0.65), R_k * 0.45, 0.3, CRYSTAL_CORE)

    add_crystal_cluster(cx, cy, 50, (0, 0, -1), 38.0, 6.2, count=5)
    add_crystal_cluster(cx - 42, cy - 28, 92, (-0.5, -0.4, -0.8), 26.0, 4.2, count=4)
    add_crystal_cluster(cx + 44, cy - 26, 94, (0.5, -0.4, -0.8), 24.0, 4.0, count=4)
    add_crystal_cluster(cx + 36, cy + 40, 96, (0.4, 0.5, -0.8), 24.0, 3.8, count=3)
    add_crystal_cluster(cx - 38, cy + 38, 96, (-0.4, 0.5, -0.8), 22.0, 3.6, count=3)

    for isx, isy, isz, isr in [(228, 96, 126, 22), (48, 102, 130, 17)]:
        for x in range(isx - isr, isx + isr + 1):
            for y in range(isy - isr, isy + isr + 1):
                if 0 <= x < W and 0 <= y < H:
                    dd = np.hypot(x - isx, y - isy) / float(isr)
                    if dd <= 1.0:
                        dp = 32.0 * np.power(max(1.0 - dd * dd, 0.0), 0.7) + 4.0 * np.sin(x * 0.3) * np.cos(y * 0.3)
                        zb = max(10, int(round(isz - dp)))
                        grid[x, y, zb:isz - 2] = ROCK_DARK
                        grid[x, y, isz - 2:isz] = GRASS_LUSH
        add_crystal_cluster(isx, isy, isz - 22, (0, 0, -1), 22.0, 3.6, count=3)

    # 2. Sky-Spring Pool & Cascading Sky-Waterfall
    for x in range(cx - 46, cx - 8):
        for y in range(cy - 68, cy - 22):
            d_pool = np.hypot((x - (cx - 26)) / 1.1, y - (cy - 44))
            if d_pool < 18.0 and in_island[x, y]:
                grid[x, y, z_top - 4:z_top + 4] = 0
                grid[x, y, z_top - 5:z_top - 3] = ROCK_LIGHT
                grid[x, y, z_top - 3:z_top] = WATER

    fill_box(grid, cx - 32, cy - 78, z_top - 3, cx - 20, cy - 54, z_top + 4, 0)
    fill_box(grid, cx - 32, cy - 74, z_top - 4, cx - 20, cy - 54, z_top - 3, ROCK_MID)
    fill_box(grid, cx - 32, cy - 74, z_top - 3, cx - 20, cy - 54, z_top, WATER)

    for z in range(36, z_top):
        t_fall = (z_top - z) / float(z_top - 36)
        y_fall = (cy - 74) - 4.5 * np.sqrt(t_fall)
        spread_w = 5.2 + 3.8 * t_fall
        x_w0 = int(round(cx - 26 - spread_w))
        x_w1 = int(round(cx - 26 + spread_w))
        iy = int(round(y_fall))
        for ix in range(x_w0, x_w1 + 1):
            wob = rng.random()
            if z < 56 and wob < 0.72 * (1.0 - (z - 36) / 20.0):
                continue
            mat_wf = FOAM_GLOW if (wob < 0.40 or z > z_top - 4 or z < 52) else WATER
            grid[ix, iy - 1:iy + 2, z] = mat_wf
    fill_ellipsoid(grid, cx - 26, cy - 75, z_top - 2, 7.5, 3.0, 3.0, FOAM_GLOW)

    for mx_c, my_c, mz_c, mrx, mry, mrz in [
        (cx - 26, cy - 78, 38, 12.0, 9.0, 4.5),
        (cx - 16, cy - 82, 41, 8.0, 7.0, 3.5),
        (cx + 58, cy - 52, 62, 16.0, 12.0, 4.5),
        (cx - 64, cy + 12, 68, 15.0, 11.0, 4.0),
        (cx + 25, cy + 68, 54, 18.0, 13.0, 4.5),
    ]:
        fill_ellipsoid(grid, mx_c, my_c, mz_c, mrx, mry, mrz, CLOUD_MIST)

    # 3. Grand Astral Observatory Bastion & Rotunda
    fill_cylinder(grid, cx, cy, z_top, z_top + 6, 46.0, 45.0, MARBLE_TRIM)
    fill_cylinder(grid, cx, cy, z_top + 6, z_top + 10, 42.0, 42.0, MARBLE_IVORY)
    fill_cylinder(grid, cx, cy, z_top + 9, z_top + 11, 43.0, 43.0, GOLD, hollow=True, thick=1.2)
    for s in range(10):
        fill_box(grid, cx - 10, cy - 50 + s, z_top, cx + 10, cy - 41, z_top + s + 1, MARBLE_IVORY)

    z_b = z_top + 10
    fill_cylinder(grid, cx, cy, z_b, z_b + 44, 27.0, 26.5, MARBLE_IVORY, hollow=True, thick=4.0)
    fill_cylinder(grid, cx, cy, z_b, z_b + 4, 24.0, 24.0, SLATE_BLUE)
    fill_cylinder(grid, cx, cy, z_b + 4, z_b + 38, 3.5, 2.0, CRYSTAL_CYAN)

    for k in range(12):
        a = k * (2.0 * np.pi / 12.0)
        ca, sa = np.cos(a), np.sin(a)
        wx = cx + ca * 25.0
        wy = cy + sa * 25.0
        fill_capsule(grid, (wx, wy, z_b + 10), (wx, wy, z_b + 32), 3.0, 2.6, WINDOW_WARM if k % 2 == 0 else GLASS_STAR)
        px_b = cx + ca * 35.0
        py_b = cy + sa * 35.0
        fill_capsule(grid, (px_b, py_b, z_b), (px_b, py_b, z_b + 30), 2.2, 1.8, MARBLE_TRIM)
        fill_cylinder(grid, px_b, py_b, z_b + 30, z_b + 39, 2.2, 0.3, ROOF_COBALT)
        fill_capsule(grid, (px_b, py_b, z_b + 24), (cx + ca * 26.5, cy + sa * 26.5, z_b + 38), 1.3, 1.3, MARBLE_IVORY)

    fill_cylinder(grid, cx, cy, z_b + 43, z_b + 47, 28.5, 28.5, GOLD)

    # Ribbed Starlight Observatory Dome
    dome_z = z_b + 47
    dome_r = 25.5
    xs_d = np.arange(cx - 28, cx + 29, dtype=np.float32) + 0.5 - cx
    ys_d = np.arange(cy - 28, cy + 29, dtype=np.float32) + 0.5 - cy
    zs_d = np.arange(dome_z, dome_z + 32, dtype=np.float32) + 0.5 - dome_z
    dd2 = (
        (xs_d[:, None, None] ** 2 + ys_d[None, :, None] ** 2) / (dome_r ** 2) +
        (zs_d[None, None, :] ** 2) / (28.0 ** 2)
    )
    shell = (dd2 <= 1.0) & (dd2 >= 0.80)
    ang_d = np.arctan2(ys_d[None, :, None], xs_d[:, None, None])
    is_rib = np.abs(np.sin(ang_d * 4.0)) < 0.18
    is_band = (np.abs(zs_d[None, None, :] - 12.0) < 1.2) | (zs_d[None, None, :] < 2.5)
    sub_d = grid[cx - 28:cx + 29, cy - 28:cy + 29, dome_z:dome_z + 32]
    sub_d[shell] = GLASS_STAR
    sub_d[shell & (is_rib | is_band)] = GOLD

    fill_cylinder(grid, cx, cy, dome_z + 27, dome_z + 36, 4.5, 2.0, GOLD)
    fill_capsule(grid, (cx, cy, dome_z + 18), (cx - 22, cy - 20, dome_z + 46), 3.4, 2.5, SLATE_BLUE)
    fill_capsule(grid, (cx - 20, cy - 18, dome_z + 43), (cx - 23, cy - 21, dome_z + 47), 3.1, 3.1, GOLD)
    fill_ellipsoid(grid, cx - 23, cy - 21, dome_z + 47, 2.3, 2.3, 2.3, CRYSTAL_CORE)

    # 4. Four Slender Flanking Towers
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        tx = cx + sx * 30
        ty = cy + sy * 30
        th_top = z_b + 72
        fill_cylinder(grid, tx, ty, z_b - 2, th_top, 7.2, 6.2, MARBLE_IVORY)
        for lz in range(z_b + 12, th_top - 10, 18):
            fill_box(grid, tx - 1, ty - 7, lz, tx + 2, ty + 7, lz + 9, WINDOW_WARM)
            fill_box(grid, tx - 7, ty - 1, lz, tx + 7, ty + 2, lz + 9, WINDOW_WARM)
        fill_cylinder(grid, tx, ty, th_top, th_top + 3, 7.8, 7.8, GOLD)
        fill_cylinder(grid, tx, ty, th_top + 3, th_top + 34, 7.2, 0.6, ROOF_COBALT)
        fill_cylinder(grid, tx, ty, th_top + 34, th_top + 42, 0.8, 0.3, GOLD)
        fill_ellipsoid(grid, tx, ty, th_top + 47, 2.3, 2.3, 2.3, CRYSTAL_CORE)

    # 5. Arched Sky-Bridge & Satellite Crystal Beacon Temple
    p_start = np.array([cx + 34, cy - 26, z_b], dtype=np.float32)
    p_end = np.array([220, 102, 126], dtype=np.float32)
    n_seg = 65
    for i in range(n_seg + 1):
        t = i / float(n_seg)
        pt = p_start * (1 - t) + p_end * t
        pt[2] += 12.0 * np.sin(np.pi * t) - 4.0 * t
        ix, iy, iz = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
        fill_box(grid, ix - 3, iy - 3, iz - 2, ix + 4, iy + 4, iz, MARBLE_TRIM)
        if i % 8 == 0:
            fill_box(grid, ix - 3, iy - 3, iz, ix - 2, iy - 2, iz + 4, GOLD)
            fill_box(grid, ix + 3, iy + 3, iz, ix + 4, iy + 4, iz + 4, GOLD)
            grid[ix - 3, iy - 3, iz + 4] = CRYSTAL_CYAN

    fill_cylinder(grid, 228, 96, 126, 130, 12.0, 11.5, MARBLE_IVORY)
    for k in range(6):
        a = k * np.pi / 3.0
        px = 228 + np.cos(a) * 9.0
        py = 96 + np.sin(a) * 9.0
        fill_capsule(grid, (px, py, 130), (px, py, 150), 1.3, 1.1, MARBLE_TRIM)
    fill_cylinder(grid, 228, 96, 150, 153, 11.5, 11.5, GOLD)
    fill_cylinder(grid, 228, 96, 153, 172, 10.5, 0.8, ROOF_COBALT)
    fill_ellipsoid(grid, 228, 96, 141, 3.2, 3.2, 5.5, CRYSTAL_CORE)

    # 6. Enchanted Blossom Trees
    tree_spots = [(cx - 56, cy + 18), (cx - 46, cy + 48), (cx + 58, cy + 16), (cx + 48, cy + 48), (48, 102)]
    for tx, ty in tree_spots:
        tz = int(z_top_map[tx, ty]) if tx > 70 else 130
        add_foliage_tree(grid, tx, ty, tz, 24, 9.0, TRUNK, [BLOSSOM_CYAN, BLOSSOM_LILAC], rng, style="broadleaf")

    return grid, mats


# ==============================================================================
# SECTION 4: MASTER ORCHESTRATOR & GALLERY POSTER GENERATOR
# ==============================================================================

def generate_all_pngs():
    print("=" * 70)
    print("  VOXEL ARCHITECTURAL MASTERPIECE SUITE — RENDERING ALL HERO SHOTS")
    print("=" * 70)

    # 1. Masterpiece 1: Taj Mahal
    print("\n[1/6] Building & Rendering The Taj Mahal...")
    g_tm, m_tm = build_taj_mahal()
    pre_tm = (build_acceleration_grid(g_tm, B=4, max_dist=32),
              build_emissive_volume(g_tm, m_tm, B=4, blur_iters=9))

    print("  -> Rendering taj_mahal_reflection.png (1120x700, SSAAx1.7)...")
    img_tm1 = render_scene(
        g_tm, m_tm,
        cam_pos=(150, 20, 27), target=(150, 285, 76),
        width=1120, height=700, ssaa=1.7, fov=0.60,
        sun_dir=(-0.82, -0.18, 0.36), sky_preset="golden",
        soft_shadows=2, reflections=True, water_refract=True,
        fog_density=0.00045, exposure=1.06, precomputed=pre_tm
    )
    cv2.imwrite("taj_mahal_reflection.png", img_tm1)

    print("  -> Rendering taj_mahal_aerial.png (1080x680, SSAAx1.6)...")
    img_tm2 = render_scene(
        g_tm, m_tm,
        cam_pos=(56, 36, 76), target=(152, 276, 70),
        width=1080, height=680, ssaa=1.6, fov=0.56,
        sun_dir=(-0.82, -0.18, 0.36), sky_preset="golden",
        soft_shadows=2, reflections=True, water_refract=True,
        fog_density=0.00045, exposure=1.06, precomputed=pre_tm
    )
    cv2.imwrite("taj_mahal_aerial.png", img_tm2)

    print("  -> Rendering taj_mahal_closeup.png (960x720, SSAAx1.7)...")
    img_tm3 = render_scene(
        g_tm, m_tm,
        cam_pos=(104, 152, 62), target=(150, 276, 98),
        width=960, height=720, ssaa=1.7, fov=0.52,
        sun_dir=(-0.82, -0.18, 0.36), sky_preset="golden",
        soft_shadows=2, reflections=True, water_refract=True,
        fog_density=0.00035, exposure=1.06, precomputed=pre_tm
    )
    cv2.imwrite("taj_mahal_closeup.png", img_tm3)

    # 2. Masterpiece 2: Eiffel Tower
    print("\n[2/6] Building & Rendering The Eiffel Tower at Twilight...")
    g_ef, m_ef = build_eiffel_tower()
    pre_ef = (build_acceleration_grid(g_ef, B=4, max_dist=32),
              build_emissive_volume(g_ef, m_ef, B=4, blur_iters=12))

    print("  -> Rendering eiffel_tower_twilight_34.png (880x1040, SSAAx1.7)...")
    img_ef1 = render_scene(
        g_ef, m_ef,
        cam_pos=(20, -68, 44), target=(130, 178, 146),
        width=880, height=1040, ssaa=1.7, fov=0.69,
        sun_dir=(-0.75, 0.35, 0.22), sky_preset="twilight",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.42, exposure=1.18, fog_density=0.00045, precomputed=pre_ef
    )
    cv2.imwrite("eiffel_tower_twilight_34.png", img_ef1)

    print("  -> Rendering eiffel_tower_reflection.png (860x1060, SSAAx1.7)...")
    img_ef2 = render_scene(
        g_ef, m_ef,
        cam_pos=(130, -82, 30), target=(130, 182, 138),
        width=860, height=1060, ssaa=1.7, fov=0.68,
        sun_dir=(-0.75, 0.35, 0.22), sky_preset="twilight",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.42, exposure=1.18, fog_density=0.00045, precomputed=pre_ef
    )
    cv2.imwrite("eiffel_tower_reflection.png", img_ef2)

    # 3. Masterpiece 3: Giza Pyramids & Sphinx
    print("\n[3/6] Building & Rendering Giza Pyramids & Sphinx (Chunky Big-Block)...")
    g_gz, m_gz = build_giza_bigblock()
    pre_gz = (build_acceleration_grid(g_gz, B=4, max_dist=32),
              build_emissive_volume(g_gz, m_gz, B=4, blur_iters=8))

    print("  -> Rendering bigblock_pyramids_sphinx.png (1080x720, SSAAx1.7, bevel=1.2)...")
    img_gz = render_scene(
        g_gz, m_gz,
        cam_pos=(6, -16, 31), target=(40, 38, 16),
        width=1080, height=720, ssaa=1.7, fov=0.56,
        sun_dir=(-0.78, -0.35, 0.44), sky_preset="golden",
        soft_shadows=2, bevel=1.20, reflections=True, water_refract=True,
        fog_density=0.0004, exposure=1.06, precomputed=pre_gz
    )
    cv2.imwrite("bigblock_pyramids_sphinx.png", img_gz)

    # 4. Masterpiece 4: Big Ben Scale Comparison
    print("\n[4/6] Building & Rendering Big Ben Big-Block vs Micro-Voxel Comparison...")
    g_bb_big, m_bb_big = build_bigben_bigblock()
    print("  -> Rendering bigblock_big_ben.png (800x1060, SSAAx1.7, bevel=1.25)...")
    img_b = render_scene(
        g_bb_big, m_bb_big,
        cam_pos=(-2, -16, 20), target=(31, 32, 34),
        width=800, height=1060, ssaa=1.7, fov=0.64,
        sun_dir=(-0.78, 0.25, 0.34), sky_preset="twilight",
        soft_shadows=2, bevel=1.25, reflections=True, water_refract=True,
        bloom_strength=0.32, exposure=1.15, fog_density=0.0004
    )
    cv2.imwrite("bigblock_big_ben.png", img_b)

    g_bb_mic, m_bb_mic = build_bigben_micro()
    print("  -> Rendering microvoxel_big_ben.png (800x1060, SSAAx1.7, bevel=0.0)...")
    img_m = render_scene(
        g_bb_mic, m_bb_mic,
        cam_pos=(-8, -64, 80), target=(124, 128, 136),
        width=800, height=1060, ssaa=1.7, fov=0.64,
        sun_dir=(-0.78, 0.25, 0.34), sky_preset="twilight",
        soft_shadows=2, bevel=0.0, reflections=True, water_refract=True,
        bloom_strength=0.32, exposure=1.15, fog_density=0.0004
    )
    cv2.imwrite("microvoxel_big_ben.png", img_m)

    print("  -> Composing scale_comparison_bigben.png with OpenCV detail crops...")
    compose_scale_comparison(img_b, img_m, "scale_comparison_bigben.png")

    # 5. Masterpiece 5: Five-Story Japanese Pagoda
    print("\n[5/6] Building & Rendering Japanese Pagoda & Kyoto Garden...")
    g_pg, m_pg = build_pagoda_garden()
    pre_pg = (build_acceleration_grid(g_pg, B=4, max_dist=32),
              build_emissive_volume(g_pg, m_pg, B=4, blur_iters=10))

    print("  -> Rendering pagoda_sakura_vista.png (920x1040, SSAAx1.7, golden dawn)...")
    img_pg1 = render_scene(
        g_pg, m_pg,
        cam_pos=(34, -56, 48), target=(142, 158, 98),
        width=920, height=1040, ssaa=1.7, fov=0.60,
        sun_dir=(-0.78, -0.25, 0.34), sky_preset="golden",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.30, exposure=1.08, fog_density=0.00035, precomputed=pre_pg
    )
    cv2.imwrite("pagoda_sakura_vista.png", img_pg1)

    print("  -> Rendering pagoda_zen_twilight.png (1060x780, SSAAx1.6, twilight)...")
    img_pg2 = render_scene(
        g_pg, m_pg,
        cam_pos=(268, -28, 94), target=(142, 154, 96),
        width=1060, height=780, ssaa=1.6, fov=0.61,
        sun_dir=(-0.78, -0.25, 0.34), sky_preset="twilight",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.38, exposure=1.22, fog_density=0.00035, precomputed=pre_pg
    )
    cv2.imwrite("pagoda_zen_twilight.png", img_pg2)

    # 6. Masterpiece 6: Sky-Citadel of Aethelgard
    print("\n[6/6] Building & Rendering Astral Sky-Citadel of Aethelgard...")
    g_sc, m_sc = build_sky_citadel()
    pre_sc = (build_acceleration_grid(g_sc, B=4, max_dist=32),
              build_emissive_volume(g_sc, m_sc, B=4, blur_iters=11))

    print("  -> Rendering sky_citadel_twilight.png (1020x840, SSAAx1.7)...")
    img_sc1 = render_scene(
        g_sc, m_sc,
        cam_pos=(10, -35, 134), target=(148, 148, 142),
        width=1020, height=840, ssaa=1.7, fov=0.68,
        sun_dir=(-0.78, -0.22, 0.32), sky_preset="twilight",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.38, exposure=1.16, fog_density=0.00035, precomputed=pre_sc
    )
    cv2.imwrite("sky_citadel_twilight.png", img_sc1)

    print("  -> Rendering sky_citadel_sunset.png (1020x840, SSAAx1.7, fantasy sky)...")
    img_sc2 = render_scene(
        g_sc, m_sc,
        cam_pos=(272, -26, 174), target=(146, 146, 144),
        width=1020, height=840, ssaa=1.7, fov=0.66,
        sun_dir=(-0.78, -0.22, 0.32), sky_preset="fantasy",
        soft_shadows=2, reflections=True, water_refract=True,
        bloom_strength=0.35, exposure=1.06, fog_density=0.00035, precomputed=pre_sc
    )
    cv2.imwrite("sky_citadel_sunset.png", img_sc2)

    # 7. Master Showcase Gallery Poster
    print("\n[7/7] Composing Master Gallery Poster (voxel_art_gallery_poster.png)...")
    poster_w, poster_h = 2400, 1600
    poster = np.full((poster_h, poster_w, 3), (18, 16, 22), dtype=np.uint8)

    cv2.putText(poster, "VOXEL ARCHITECTURAL GALLERY: BIG-BLOCK & MICRO-VOXEL MASTERPIECES",
                (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (245, 238, 224), 3, cv2.LINE_AA)
    cv2.putText(poster, "Hierarchical L_inf Raytracer | 3D Emissive GI | Soft Shadows | OpenCV HDR Bloom | Pure Python + NumPy + cv2",
                (52, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (185, 175, 195), 2, cv2.LINE_AA)

    cell_w, cell_h = 740, 660
    xs = [50, 830, 1610]
    ys = [140, 860]

    showcase_items = [
        ("taj_mahal_reflection.png", "The Taj Mahal & Charbagh Pool", "2.09M Voxels | SSAAx1.7 | Fresnel Water"),
        ("eiffel_tower_twilight_34.png", "The Eiffel Tower at Twilight", "Parabolic Iron Lattice | 12-Pass GI Glow"),
        ("bigblock_pyramids_sphinx.png", "Giza Pyramids & Great Sphinx", "Big-Block Beveled Style | Tactile Brick Shader"),
        ("scale_comparison_bigben.png", "Elizabeth Tower Scale Study", "Side-by-Side: 64x Density & Tracery"),
        ("pagoda_sakura_vista.png", "Five-Story Japanese Pagoda", "Sori Tiled Roofs | Kumiko Lattice | Zen Garden"),
        ("sky_citadel_twilight.png", "Astral Sky-Citadel of Aethelgard", "Levitation Crystals | Waterfall Mist | Starlight Dome"),
    ]

    for idx, (fname, title, subtitle) in enumerate(showcase_items):
        col = idx % 3
        row = idx // 3
        px = xs[col]
        py = ys[row]

        img_loaded = cv2.imread(fname)
        if img_loaded is not None:
            ih, iw, _ = img_loaded.shape
            scale = min((cell_w - 4) / iw, (cell_h - 70) / ih)
            rw = int(round(iw * scale))
            rh = int(round(ih * scale))
            thumb = cv2.resize(img_loaded, (rw, rh), interpolation=cv2.INTER_AREA)

            off_x = px + (cell_w - rw) // 2
            off_y = py + 8 + ((cell_h - 70) - rh) // 2
            poster[off_y:off_y + rh, off_x:off_x + rw] = thumb
            cv2.rectangle(poster, (off_x - 1, off_y - 1), (off_x + rw, off_y + rh), (110, 100, 125), 1)

            cv2.putText(poster, title, (px + 12, py + cell_h - 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 225, 185), 2, cv2.LINE_AA)
            cv2.putText(poster, subtitle, (px + 12, py + cell_h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 165, 185), 1, cv2.LINE_AA)
            cv2.rectangle(poster, (px, py), (px + cell_w, py + cell_h), (60, 54, 72), 2)

    cv2.imwrite("voxel_art_gallery_poster.png", poster)
    print("  -> Saved voxel_art_gallery_poster.png cleanly!")

    saved_pngs = sorted([f for f in os.listdir(".") if f.endswith(".png")])
    print("\n" + "=" * 70)
    print(f"COMPLETE! {len(saved_pngs)} PNG files generated successfully:")
    for p in saved_pngs:
        sz_kb = os.path.getsize(p) / 1024.0
        print(f"  • {p:<34} ({sz_kb:.1f} KB)")
    print("=" * 70)


if __name__ == "__main__":
    generate_all_pngs()

