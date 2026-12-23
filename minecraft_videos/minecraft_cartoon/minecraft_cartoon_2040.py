#!/usr/bin/env python3
"""
minecraft_cartoon_2040.py - Upgraded 2040 Shader Engine + Neo-Voxel UI Edition
Imports world/rigs/audio from `minecraft_cartoon.py` (no boilerplate duplication)
and upgrades 3D shading (SSAO, DoF, God-Rays, Edge-Bevel AO, Dynamic Point-Lights,
Dutch-Tilt Roll, ACES LUT) + integrates the full `mc_neo_ui.py` YouTube UI/UX suite.

Run:
    python minecraft_cartoon_2040.py --width 1280 --height 720 --fps 24 --out minecraft_cartoon_2040.mp4
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
import time
import shutil
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

import minecraft_cartoon as base
import minecraft_cartoon.mc_neo_ui as ui

# Precomputed ACES-inspired Filmic Tone-Mapping LUT (zero runtime math cost)
_x_lut = np.linspace(0.0, 1.0, 256, dtype=np.float32)
_filmic = np.clip((_x_lut * (2.51 * _x_lut + 0.03)) / (_x_lut * (2.43 * _x_lut + 0.59) + 0.14), 0.0, 1.0)
_FILMIC_LUT = (np.clip(0.55 * _filmic + 0.45 * _x_lut, 0.0, 1.0) * 255.0).astype(np.uint8)

_CHAPTERS = [
    (0.0,  "The Dance-Off",     (80, 235, 255)),
    (16.0, "Golden Carrot",     (60, 215, 255)),
    (22.5, "Anime Boss Battle", (70, 85, 255)),
    (38.0, "The Love Story",    (180, 100, 255)),
    (58.0, "Finale & Outro",    (95, 245, 140)),
]

_LIVE_EVENTS = [
    (0.4,  4.8,  "music_disc",    "PIGSTEP (2040 REMIX) STARTED", (85, 235, 255)),
    (8.0,  12.5, "pig_head",      "PLAYER PIG JOINED THE DANCE!", (180, 115, 255)),
    (16.2, 21.5, "golden_carrot", "MYTHIC CARROT DROPPED!",       (60, 215, 255)),
    (22.5, 27.5, "diamond_sword", "BOSS DUEL MODE ENABLED",       (80, 95, 255)),
    (44.5, 48.5, "love_potion",   "STEVE DISARMED HIMSELF!",      (185, 110, 255)),
    (58.2, 64.5, "crown",         "ALLIANCE FORMED: +1000 XP",    (95, 245, 140)),
]

_KARAOKE_CUES = [
    (0.6,  2.8,  "WAIT UNTIL YOU SEE THIS PIG DANCE!",  (80, 235, 255)),
    (16.3, 18.4, "NO WAY... A MYTHIC GOLDEN CARROT?!",  (60, 215, 255)),
    (28.8, 30.8, "CRITICAL PORKCHOP SLAM!!",            (75, 95, 255)),
    (35.1, 37.3, "BONK! RIGHT IN THE SNOUT!",           (75, 215, 255)),
    (41.0, 44.3, "HOLD ON... THOSE PUPPY EYES?!",       (185, 115, 255)),
    (59.0, 62.5, "PEACE WAS ALWAYS THE REAL TREASURE!", (95, 245, 140)),
]

_HOTBAR_SLOTS = [
    {"icon": "diamond_sword", "enchanted": True},
    {"icon": "golden_carrot", "enchanted": True, "count": 64},
    {"icon": "ender_pearl", "count": 16},
    {"icon": "emerald", "count": 64},
    {"icon": "love_potion", "enchanted": True},
    None, None,
    {"icon": "music_disc"},
    {"icon": "crown"},
]


def get_scene_state_2040(t):
    st = base.get_scene_state(t)
    st["torch_pow"] *= (1.0 + 0.14 * math.sin(t * 17.3) * math.cos(t * 11.7))

    cam_roll, chroma_px, zoom_blur = 0.0, 0.0, 0.0
    dyn_lights = []

    if t < 16.0:
        beat = t * (128.0 / 60.0) * math.pi * 2.0
        cam_roll = math.sin(beat * 0.25) * 0.024 if t >= 9.5 else (math.sin(ui.smoothstep(0.0, 3.2, t) * math.pi) * -0.035 if t < 3.2 else 0.0)
    elif t < 22.5:
        cpos = st["carrot"]["pos"]
        dyn_lights.append((np.array([cpos[0], cpos[1] + 0.35, cpos[2]], np.float32), np.array([0.18, 0.85, 1.15], np.float32), 0.90))
        if 18.6 <= t < 20.1:
            cam_roll = -0.048
        elif 20.1 <= t < 21.5:
            cam_roll = 0.048
        if t >= 21.5:
            dyn_lights.append((np.array([-1.0, 1.6, 0.4], np.float32), np.array([1.15, 0.95, 0.25], np.float32), 0.75))
    elif t < 38.0:
        dyn_lights.append((np.array([st["steve"]["pos"][0], 1.4, 0.3], np.float32), np.array([1.15, 0.85, 0.35], np.float32), 0.65))
        if 23.6 <= t < 25.0:
            cam_roll = -0.055 * ui.smoothstep(23.6, 24.4, t)
        elif 25.0 <= t < 27.5:
            cam_roll = math.sin(ui.smoothstep(25.0, 27.3, t) * math.pi) * 0.055
        elif 27.5 <= t < 28.8:
            cam_roll = -0.045
        elif 28.8 <= t < 32.0:
            dt_i = t - 28.8
            chroma_px = 7.0 * max(0.0, 1.0 - dt_i / 0.24)
            zoom_blur = 0.70 * max(0.0, 1.0 - dt_i / 0.28)
            cam_roll = math.sin(dt_i * 35.0) * 0.065 * max(0.0, 1.0 - dt_i / 0.35)
        elif 33.6 <= t < 35.1:
            cam_roll = 0.048
        elif t >= 35.1:
            dt_i = t - 35.1
            chroma_px = 8.0 * max(0.0, 1.0 - dt_i / 0.26)
            zoom_blur = 0.80 * max(0.0, 1.0 - dt_i / 0.30)
            cam_roll = math.sin(dt_i * 38.0) * -0.072 * max(0.0, 1.0 - dt_i / 0.35)
    elif t < 58.0:
        if 46.8 <= t < 53.0:
            kb = ui.smoothstep(46.8, 48.8, t) * (1.0 - ui.smoothstep(51.2, 52.8, t))
            dyn_lights.append((np.array([2.50, 1.35, 0.3], np.float32), np.array([0.85, 0.45, 1.15], np.float32), 0.95 * kb))
            cam_roll = -0.03 * kb
    else:
        dyn_lights.append((np.array([0.0, 1.45, 0.3], np.float32), np.array([0.25, 0.90, 1.25], np.float32), 0.80))

    st["cam_roll"] = cam_roll
    st["chroma_px"] = chroma_px
    st["zoom_blur"] = zoom_blur
    st["dyn_lights"] = dyn_lights
    return st


def render_3d_pass_2040(all_v, all_n, all_t, all_uvs, all_flags, state, t, sm, lr, lu, lf, tex_list, W, H, xs_all, ys_all, yg, star_yx):
    cam_pos, target, sun_dir = state["cam_pos"], state["target"], state["sun_dir"]
    sky_top, sky_hor, sun_col, amb_col, torch_pow = state["sky_top"], state["sky_hor"], state["sun_col"], state["amb_col"], state["torch_pow"]

    c_right, c_up, c_fwd = base.look_at_basis(cam_pos, target, roll=state.get("cam_roll", 0.0))
    focal = (H * 0.5) / math.tan(math.radians(state["fov"]) * 0.5)

    centers = all_v.mean(axis=1)
    fm = np.einsum("ij,ij->i", centers - cam_pos, all_n) < 0.0
    v_w, n_w, t_id, uv_m, fl_w, c_w = all_v[fm], all_n[fm], all_t[fm], all_uvs[fm], all_flags[fm], centers[fm]

    dv = v_w - cam_pos
    xc, yc, zc = dv @ c_right, dv @ c_up, dv @ c_fwd
    inf = zc.max(axis=1) >= 0.30
    v_w, n_w, t_id, uv_m, fl_w, c_w = v_w[inf], n_w[inf], t_id[inf], uv_m[inf], fl_w[inf], c_w[inf]
    xc, yc, zc = xc[inf], yc[inf], zc[inf]

    v_off = v_w + n_w[:, None, :] * 0.065
    sm_size = sm.shape[0]
    inv_2r = (sm_size - 1) / 32.0
    sm_x, sm_y, lz = (v_off @ lr + 16.0) * inv_2r, (16.0 - v_off @ lu) * inv_2r, v_off @ lf

    sun_dot = np.maximum(0.0, (n_w @ sun_dir + 0.18) / 1.18)
    sky_hemi = 0.5 + 0.5 * n_w[:, 1]

    vdir = cam_pos - c_w
    vdir /= np.maximum(1e-6, np.linalg.norm(vdir, axis=1, keepdims=True))
    hv = vdir + sun_dir[None, :]
    hv /= np.maximum(1e-6, np.linalg.norm(hv, axis=1, keepdims=True))
    spec_l = (np.maximum(0.0, np.einsum("ij,ij->i", n_w, hv)) ** 24) * 0.65

    torch_l = np.zeros(len(v_w), np.float32)
    if torch_pow > 0.02:
        for tp in [np.array([-3.5, 1.85, -3.5], np.float32), np.array([4.5, 1.85, -3.5], np.float32)]:
            tv = tp[None, :] - c_w
            d2 = np.sum(tv * tv, axis=1)
            td = np.maximum(0.15, np.einsum("ij,ij->i", n_w, tv / np.maximum(1e-4, np.sqrt(d2))[:, None]))
            torch_l += (torch_pow * td) / (1.0 + 0.24 * d2)

    dyn_rgb = np.zeros((len(v_w), 3), np.float32)
    for lpos, lcol, lpow in state.get("dyn_lights", []):
        if lpow <= 0.01:
            continue
        tv = lpos[None, :] - c_w
        d2 = np.sum(tv * tv, axis=1)
        td = np.maximum(0.15, np.einsum("ij,ij->i", n_w, tv / np.maximum(1e-4, np.sqrt(d2))[:, None]))
        dyn_rgb += ((lpow * td) / (1.0 + 0.45 * d2))[:, None] * lcol[None, :]

    M = len(v_w)
    su, sv = uv_m[:, 0:1], uv_m[:, 1:2]
    z0s = np.zeros((M, 1), np.float32)
    u_q, v_q = np.concatenate([z0s, su, su, z0s], 1), np.concatenate([z0s, z0s, sv, sv], 1)
    va = np.stack([xc, yc, zc, u_q, v_q, sm_x, sm_y, lz], axis=2)

    cbuf = np.broadcast_to(sky_top * (1.0 - yg) + sky_hor * yg, (H, W, 3)).copy()
    if state["is_night"]:
        sy_s, sx_s = star_yx
        tw = (0.72 + 0.28 * np.sin(t * 4.5 + np.arange(len(sy_s), dtype=np.float32)))[:, None]
        cbuf[sy_s, sx_s] = np.clip(np.array([[1.0, 0.96, 0.92]], np.float32) * tw, 0.0, 1.0)
        cbuf[np.minimum(H - 1, sy_s + 1), sx_s] = np.clip(np.array([[0.85, 0.82, 0.92]], np.float32) * tw, 0.0, 1.0)

    zbuf = np.full((H, W), 1e9, np.float32)
    sm_max, torch_col = sm_size - 2, np.array([0.16, 0.58, 1.05], np.float32)
    xm_vec, ym_vec = xs_all[0], ys_all[:, 0]
    zflat, cflat, sm_f = zbuf.ravel(), cbuf.reshape(-1, 3), sm.ravel()

    def shade_and_write(p0, p1, p2, a0, a1, a2, z_sel, tid, sdot, hemi, flag, tl_v, dlb, dlg, dlr, sp_v, lin_idx):
        tex = tex_list[tid]
        th, tw = tex.shape[:2]
        u_raw = p0 * a0[3] + p1 * a1[3] + p2 * a2[3]
        v_raw = p0 * a0[4] + p1 * a1[4] + p2 * a2[4]
        albedo = tex[(v_raw * th).astype(np.int32) & (th - 1), (u_raw * tw).astype(np.int32) & (tw - 1)]
        if flag == base.MAT_EMISSIVE:
            col = albedo * 1.15
        else:
            smx = np.maximum(0, np.minimum((p0 * a0[5] + p1 * a1[5] + p2 * a2[5]).astype(np.int32), sm_max))
            smy = np.maximum(0, np.minimum((p0 * a0[6] + p1 * a1[6] + p2 * a2[6]).astype(np.int32), sm_max))
            lzp = p0 * a0[7] + p1 * a1[7] + p2 * a2[7]
            sb = smy * sm_size + smx
            in_sun = ((lzp <= sm_f[sb]).view(np.uint8) + (lzp <= sm_f[sb + 1]).view(np.uint8) +
                      (lzp <= sm_f[sb + sm_size]).view(np.uint8) + (lzp <= sm_f[sb + sm_size + 1]).view(np.uint8)).astype(np.float32) * 0.25
            light = (amb_col * (0.78 + 0.34 * hemi))[None, :] + (sun_col * sdot)[None, :] * in_sun[:, None]
            if tl_v > 0.01:
                light += torch_col[None, :] * tl_v
            if dlb > 0.005 or dlg > 0.005 or dlr > 0.005:
                light += np.array([[dlb, dlg, dlr]], np.float32)
            # Micro-bevel voxel edge AO
            fu, fv = u_raw - np.floor(u_raw), v_raw - np.floor(v_raw)
            edge_ao = np.minimum(1.0, 0.89 + np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv)) * 2.2)[:, None]
            col = albedo * light * edge_ao
            if flag == base.MAT_WATER:
                col = col * 0.72 + sky_hor[None, :] * 0.30 + (sp_v * in_sun)[:, None] * sun_col[None, :]
            elif flag == base.MAT_SPECULAR:
                col += (sp_v * in_sun)[:, None] * sun_col[None, :]
            fog = np.minimum(0.70, np.maximum(0.0, (z_sel - 15.0) * (1.0 / 18.0)))[:, None]
            col = col * (1.0 - fog) + sky_hor[None, :] * fog
        np.minimum(col, 1.0, out=col)
        zflat[lin_idx], cflat[lin_idx] = z_sel, col

    all4 = (zc.min(axis=1) >= 0.30)
    if all4.any():
        vq = va[all4]
        iz = 1.0 / vq[:, :, 2]
        sx, sy = W * 0.5 + vq[:, :, 0] * iz * focal, H * 0.5 - vq[:, :, 1] * iz * focal
        area012 = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
        minx, maxx, miny, maxy = sx.min(axis=1), sx.max(axis=1), sy.min(axis=1), sy.max(axis=1)
        idxs = np.where((area012 > 0.5) & (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H))[0]
        idxs = idxs[np.argsort(vq[idxs, :, 2].mean(axis=1))]
        qt, qs, qh, qf, qtl, qsp, qdr = t_id[all4], sun_dot[all4], sky_hemi[all4], fl_w[all4], torch_l[all4], spec_l[all4], dyn_rgb[all4]
        z_mins = vq[:, :, 2].min(axis=1)
        for i in idxs:
            xl, xh = max(0, int(minx[i])), min(W - 1, int(maxx[i]))
            yl, yh = max(0, int(miny[i])), min(H - 1, int(maxy[i]))
            if xh < xl or yh < yl: continue
            zb_sub = zbuf[yl:yh + 1, xl:xh + 1]
            if z_mins[i] >= zb_sub.max(): continue
            x0, x1, x2, x3 = sx[i]; y0, y1, y2, y3 = sy[i]
            xs, ys = xs_all[:, xl:xh + 1], ys_all[yl:yh + 1, :]
            e1 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
            mask = (((x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)) >= 0) & (e1 >= 0) & \
                   (((x3 - x2) * (ys - y2) - (y3 - y2) * (xs - x2)) >= 0) & (((x0 - x3) * (ys - y3) - (y0 - y3) * (xs - x3)) >= 0)
            if not mask.any(): continue
            my_l, mx_l = np.nonzero(mask)
            inv_a = 1.0 / area012[i]
            b0 = e1[my_l, mx_l] * inv_a
            b1 = ((x0 - x2) * (ym_vec[yl + my_l] - y2) - (y0 - y2) * (xm_vec[xl + mx_l] - x2)) * inv_a
            i0, i1, i2 = iz[i, 0], iz[i, 1], iz[i, 2]
            z = 1.0 / (b0 * i0 + b1 * i1 + (1.0 - b0 - b1) * i2)
            zm = z < zb_sub[my_l, mx_l]
            if not zm.any(): continue
            z_sel = z[zm]
            p0, p1 = (b0[zm] * i0) * z_sel, (b1[zm] * i1) * z_sel
            lin_idx = (my_l[zm] + yl) * W + (mx_l[zm] + xl)
            shade_and_write(p0, p1, 1.0 - p0 - p1, vq[i, 0], vq[i, 1], vq[i, 2], z_sel,
                            qt[i], qs[i], qh[i], qf[i], qtl[i], qdr[i, 0], qdr[i, 1], qdr[i, 2], qsp[i], lin_idx)

    part = ~all4
    if part.any():
        vp = va[part]
        t0, t1, t2 = np.concatenate([vp[:, 0], vp[:, 0]], 0), np.concatenate([vp[:, 1], vp[:, 2]], 0), np.concatenate([vp[:, 2], vp[:, 3]], 0)
        dup = lambda a: np.concatenate([a[part], a[part]], 0)
        t0, t1, t2, tid_t, sdot_t, hemi_t, flag_t, torch_t, idx_orig = base.clip_znear(
            t0, t1, t2, dup(t_id), dup(sun_dot), dup(sky_hemi), dup(fl_w), dup(torch_l),
            np.concatenate([np.where(part)[0], np.where(part)[0]], 0).astype(np.float32)
        )
        oi = idx_orig.astype(np.int32)
        dr_t, dg_t, db_t, spec_t = dyn_rgb[oi, 0], dyn_rgb[oi, 1], dyn_rgb[oi, 2], spec_l[oi]
        if len(t0) > 0:
            iz0, iz1, iz2 = 1.0 / t0[:, 2], 1.0 / t1[:, 2], 1.0 / t2[:, 2]
            sx0, sy0 = W * 0.5 + t0[:, 0] * iz0 * focal, H * 0.5 - t0[:, 1] * iz0 * focal
            sx1, sy1 = W * 0.5 + t1[:, 0] * iz1 * focal, H * 0.5 - t1[:, 1] * iz1 * focal
            sx2, sy2 = W * 0.5 + t2[:, 0] * iz2 * focal, H * 0.5 - t2[:, 1] * iz2 * focal
            area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
            minx, maxx = np.minimum(sx0, np.minimum(sx1, sx2)), np.maximum(sx0, np.maximum(sx1, sx2))
            miny, maxy = np.minimum(sy0, np.minimum(sy1, sy2)), np.maximum(sy0, np.maximum(sy1, sy2))
            for i in np.where((area > 0.5) & (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H))[0]:
                x0, y0, x1, y1, x2, y2, a = sx0[i], sy0[i], sx1[i], sy1[i], sx2[i], sy2[i], area[i]
                xl, xh, yl, yh = max(0, int(minx[i])), min(W - 1, int(maxx[i])), max(0, int(miny[i])), min(H - 1, int(maxy[i]))
                if xh < xl or yh < yl: continue
                xs, ys = xs_all[:, xl:xh + 1], ys_all[yl:yh + 1, :]
                w0, w1 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1), (x0 - x2) * (ys - y2) - (y0 - y2) * (xs - x2)
                mask = (w0 >= 0) & (w1 >= 0) & ((a - w0 - w1) >= 0)
                if not mask.any(): continue
                my_l, mx_l = np.nonzero(mask)
                inv_a = 1.0 / a
                b0, b1 = w0[my_l, mx_l] * inv_a, w1[my_l, mx_l] * inv_a
                z = 1.0 / (b0 * iz0[i] + b1 * iz1[i] + (1.0 - b0 - b1) * iz2[i])
                zm = z < zbuf[yl:yh + 1, xl:xh + 1][my_l, mx_l]
                if not zm.any(): continue
                z_sel = z[zm]
                p0, p1 = (b0[zm] * iz0[i]) * z_sel, (b1[zm] * iz1[i]) * z_sel
                lin_idx = (my_l[zm] + yl) * W + (mx_l[zm] + xl)
                shade_and_write(p0, p1, 1.0 - p0 - p1, t0[i], t1[i], t2[i], z_sel,
                                tid_t[i], sdot_t[i], hemi_t[i], flag_t[i], torch_t[i], dr_t[i], dg_t[i], db_t[i], spec_t[i], lin_idx)

    return cbuf, zbuf, c_right, c_up, c_fwd, focal


def apply_post_fx_2040(cbuf, zbuf, state, t, cr, cu, cf, focal, W, H, vignette, audio_env=None, fps=24):
    cam_pos = state["cam_pos"]
    hw, hh = W // 2, H // 2

    # 1. Half-Res Screen-Space Ambient Occlusion (SSAO depth crevice + contact shadows)
    z_half = cv2.resize(np.minimum(zbuf, 60.0), (hw, hh), interpolation=cv2.INTER_NEAREST)
    sky_h = z_half > 55.0
    zb1, zb2 = cv2.boxFilter(z_half, -1, (7, 7)), cv2.boxFilter(z_half, -1, (15, 15))
    dz1, dz2 = z_half - zb1, z_half - zb2
    occ1 = np.clip(dz1 / np.maximum(0.4, z_half * 0.14), 0.0, 1.0) * (dz1 < z_half * 0.38)
    occ2 = np.clip(dz2 / np.maximum(0.6, z_half * 0.22), 0.0, 1.0) * (dz2 < z_half * 0.45)
    ao_h = 1.0 - np.where(sky_h, 0.0, 0.30 * occ1 + 0.20 * occ2)
    ao = cv2.resize(cv2.boxFilter(ao_h.astype(np.float32), -1, (3, 3)), (W, H), interpolation=cv2.INTER_LINEAR)
    img_f = cbuf
    img_f *= ao[:, :, None]

    # 2. Cinematic Depth-of-Field Bokeh (focus locked on 3D camera target)
    focus_d = float(np.linalg.norm(state["target"] - cam_pos))
    coc_h = np.clip((np.abs(z_half - focus_d) - 2.2) / max(3.5, focus_d * 0.80), 0.0, 1.0)
    coc_h[sky_h] = 0.68
    if coc_h.max() > 0.06:
        coc_h = cv2.boxFilter(coc_h, -1, (5, 5))
        blur_h = cv2.GaussianBlur(cv2.resize(img_f, (hw, hh), interpolation=cv2.INTER_AREA), (0, 0), 2.5)
        blur_full = cv2.resize(blur_h, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha_d = cv2.resize(coc_h, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None] * 0.62
        img_f += (blur_full - img_f) * alpha_d

    # 3. Volumetric Sun/Moon Crepuscular God-Rays + Atmospheric Halo
    cel = base.project_point(state["cel_pos"], cam_pos, cr, cu, cf, focal, W, H)
    if cel and -W * 0.35 < cel[0] < W * 1.35 and -H * 0.35 < cel[1] < H * 1.35:
        qw, qh = W // 4, H // 4
        sky_q = cv2.resize((zbuf > 1e6).astype(np.float32), (qw, qh), interpolation=cv2.INTER_AREA)
        cx_q, cy_q = cel[0] * 0.25, cel[1] * 0.25
        rays = np.zeros((qh, qw), np.float32)
        for s_step in range(1, 8):
            sc = 1.0 - s_step * 0.075
            M_r = np.array([[sc, 0, cx_q * (1.0 - sc)], [0, sc, cy_q * (1.0 - sc)]], np.float32)
            rays += cv2.warpAffine(sky_q, M_r, (qw, qh), flags=cv2.INTER_LINEAR) * (1.0 - s_step * 0.08)
        rays_full = cv2.resize(rays * (1.0 / 7.0), (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
        img_f += rays_full * (state["sun_col"] * (0.16 if state["is_night"] else 0.24))[None, None, :]

        yy, xx = np.ogrid[:H:4, :W:4]
        dist2 = ((xx * 4 - cel[0]) ** 2 + (yy * 4 - cel[1]) ** 2).astype(np.float32) / ((W * 0.42) ** 2)
        halo = np.exp(-dist2 * 4.5)[:, :, None] * (state["sun_col"] * (0.26 if state["is_night"] else 0.32))
        img_f += cv2.resize(halo, (W, H), interpolation=cv2.INTER_LINEAR)

    # 4. Bloom + Vignette + Flash + ACES Filmic LUT
    small = cv2.resize(img_f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    np.subtract(small, 0.70, out=small); np.maximum(small, 0.0, out=small); small *= 1.65
    img_f += cv2.resize(cv2.GaussianBlur(small, (0, 0), 6.5), (W, H), interpolation=cv2.INTER_LINEAR) * 0.50
    if state["flash"] > 0.01:
        fl = state["flash"]
        img_f = img_f * (1.0 - fl) + fl
    img_f *= vignette
    np.clip(img_f, 0.0, 1.0, out=img_f)
    img = cv2.LUT((img_f * 255.0).astype(np.uint8), _FILMIC_LUT)

    # 5. Impact Hitstop Radial Zoom Blur + Chromatic Aberration
    if state.get("zoom_blur", 0.0) > 0.02 and state.get("shock_pt") is not None:
        pr_imp = base.project_point(state["shock_pt"], cam_pos, cr, cu, cf, focal, W, H)
        if pr_imp:
            ui.draw_radial_zoom_blur(img, pr_imp[:2], strength=state["zoom_blur"])
    if state.get("chroma_px", 0.0) >= 1.0:
        ui.apply_chromatic_aberration(img, shift_px=int(round(state["chroma_px"])))

    # 6. 3D World Particles (Music notes, Embers, Fireflies, Dizzy Stars, Hearts)
    if t < 16.0 or t >= 58.0:
        cols = [(80, 235, 255), (255, 130, 230), (120, 255, 160), (255, 200, 90)]
        for k in range(5):
            age = (t * 1.3 + k * 0.42) % 2.1
            pr = base.project_point((-3.5 + math.sin(age * 4 + k) * 0.45, 1.15 + age * 1.15, -2.5 + math.cos(age * 3 + k) * 0.35), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.4:
                base.draw_pixel_sprite(img, base.NOTE2_MASK if k % 2 else base.NOTE1_MASK, pr[0], pr[1], max(2, int((6.5 / pr[2]) * H / 720)), cols[k % 4])

    if t >= 36.0:
        for px0, pz0 in [(-3.5, -3.5), (4.5, -3.5)]:
            for k in range(3):
                age = (t * 1.6 + k * 0.5) % 1.5
                pr = base.project_point((px0 + math.sin(age * 8 + k) * 0.14, 1.85 + age * 0.9, pz0), cam_pos, cr, cu, cf, focal, W, H)
                if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.3:
                    cv2.circle(img, (pr[0], pr[1]), max(2, int(4 * H / 720)), (60, 195, 255), -1)
        for k in range(14):
            pr = base.project_point((math.sin(t * 0.7 + k * 1.7) * 5.2, 0.7 + abs(math.sin(t * 1.1 + k * 2.3)) * 2.4, math.cos(t * 0.6 + k * 1.3) * 4.8), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.3:
                rad = max(2, int((2 + 3 * (0.5 + 0.5 * math.sin(t * 6 + k * 2))) * H / 720))
                cv2.circle(img, (pr[0], pr[1]), rad + 3, (40, 140, 160), -1); cv2.circle(img, (pr[0], pr[1]), rad, (140, 255, 255), -1)

    if state["stars_orbit"] > 0.05:
        pp = state["pig"]["pos"]
        for k in range(3):
            ang = t * 5.2 + k * 2.0944
            pr = base.project_point((pp[0] + math.cos(ang) * 0.52, pp[1] + 1.35, pp[2] + math.sin(ang) * 0.52), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H:
                ui.draw_voxel_text(img, "*", (pr[0], pr[1]), px_size=max(3, int(4 * H / 720)), top_bgr=(255, 255, 255), bot_bgr=(50, 240, 255), glow_bgr=(50, 240, 255))

    if 48.6 <= t <= 75.0:
        for k in range(20 if t <= 56.0 else 10):
            age = ((t - 48.6) * (1.1 if t <= 56.0 else 0.75) + k * 0.23) % 2.2
            ang, sp_h = k * 2.39996, 2.1 if t <= 56.0 else 3.4
            pr = base.project_point(((2.50 if t <= 55.0 else 0.0) + math.cos(ang) * (0.2 + age * sp_h * 0.5), 1.0 + age * 1.45,
                                     (0.3 if t <= 55.0 else 0.2) + math.sin(ang) * (0.2 + age * sp_h * 0.5)), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.5:
                base.draw_pixel_sprite(img, base.HEART_MASK, pr[0], pr[1], max(2, int((7.2 / pr[2]) * (H / 720.0) * (1.0 - age * 0.28))), (140, 75, 255) if k % 2 == 0 else (95, 50, 245))

    # 7. Sakuga Combat Layer (Speed Lines + Curved Crescent Sword Slash + Shockwave)
    if state["speed_lines"] > 0.05:
        ui.draw_speed_lines_2040(img, (W // 2, H // 2), state["speed_lines"], t)
    if 23.4 <= t <= 24.8:
        pr_sw = base.project_point((0.95, 1.05, 0.25), cam_pos, cr, cu, cf, focal, W, H)
        if pr_sw:
            ui.draw_arc_slash(img, pr_sw[:2], int(115 * H / 720), -130, 190, (t - 23.4) / 0.65 % 1.0, (255, 225, 85), int(20 * H / 720))
    if 34.4 <= t <= 35.6:
        pr_sw = base.project_point((0.65, 1.15, 0.25), cam_pos, cr, cu, cf, focal, W, H)
        if pr_sw:
            ui.draw_arc_slash(img, pr_sw[:2], int(155 * H / 720), -150, 230, ui.clamp01((t - 34.4) / 0.85), (255, 215, 95), int(26 * H / 720))
    if state["shockwave"] > 0.0 and state["shock_pt"] is not None:
        pr = base.project_point(state["shock_pt"], cam_pos, cr, cu, cf, focal, W, H)
        if pr:
            sw_u = state["shockwave"]
            ui._blend_roi_circle(img, pr[0], pr[1], max(10, int(sw_u * W * 0.36)), (120, 235, 255), max(2, int((1.0 - sw_u) * 14 * H / 720)), 1.0 - sw_u)
            ui._blend_roi_circle(img, pr[0], pr[1], max(6, int(sw_u * W * 0.26)), (255, 255, 255), max(1, int((1.0 - sw_u) * 7 * H / 720)), (1.0 - sw_u) * 0.85)

    if state["letterbox"] > 0.01:
        bh = int(H * 0.088 * state["letterbox"])
        if bh > 0:
            img[:bh, :] = 12; img[H - bh:, :] = 12

    # 8. 2040 Diegetic & YouTube UI Layer (mc_neo_ui)
    sp, pp, cp = state["steve"]["pos"], state["pig"]["pos"], state["carrot"]["pos"]
    pr_steve = base.project_point((sp[0], sp[1] + 2.02, sp[2]), cam_pos, cr, cu, cf, focal, W, H)
    pr_pig = base.project_point((pp[0], pp[1] + 1.32, pp[2]), cam_pos, cr, cu, cf, focal, W, H)
    pr_carrot = base.project_point((cp[0], cp[1] + 0.30, cp[2]), cam_pos, cr, cu, cf, focal, W, H)

    if state["letterbox"] < 0.4:
        ui.draw_chapter_pill(img, t, _CHAPTERS, 75.0, y_ratio=0.025)
    ui.draw_live_event_feed(img, t, _LIVE_EVENTS, pos="top_left")
    ui.draw_kinetic_hook_title(img, t, 0.3, 3.2, ["STEVE", "VS.", "PIG"], subtitle="THE 2040 LOVE STORY", accent_bgr=(75, 228, 255), sub_bgr=(195, 120, 255))

    if pr_pig and 7.4 <= t <= 8.2:
        ui.draw_speech_bubble_3d(img, (pr_pig[0], pr_pig[1] - 12), "WAIT... WHAT IS HE DOING?!", t, 7.4, 8.2, icon="music_disc", accent_bgr=(180, 115, 255))

    if pr_carrot and 16.4 <= t <= 18.6:
        ui.draw_target_lock_reticle(img, pr_carrot[:2], pr_carrot[2], t, 16.4, 18.6, label="MYTHIC DROP")
        ui.draw_item_inspection_card(img, pr_carrot[:2], t, 16.4, 18.6, "Golden Carrot", rarity="MYTHIC", icon="golden_carrot",
                                     stats=[("CHARM", 0.98, "+999", (180, 115, 255)), ("ATTACK", 0.45, "+12", (75, 215, 255)), ("TASTE", 1.00, "MAX", (85, 245, 125))],
                                     lore="1 Bite = True Love", side="right")
    if pr_steve and 18.7 <= t <= 20.1:
        ui.draw_speech_bubble_3d(img, (pr_steve[0], pr_steve[1] - 12), "BACK OFF, THAT CARROT IS MINE!", t, 18.7, 20.1, icon="diamond_sword", accent_bgr=(70, 85, 255))
    if pr_pig and 20.15 <= t <= 21.5:
        ui.draw_speech_bubble_3d(img, (pr_pig[0], pr_pig[1] - 12), "OINK!! NEVER!! MY CARROT!", t, 20.15, 21.5, icon="golden_carrot", accent_bgr=(180, 100, 255))
    if 21.6 <= t <= 22.8:
        ui.draw_vs_clash_banner(img, t, 21.6, 22.8, left_name="STEVE", right_name="LORD PIG")

    if 22.5 <= t < 38.5:
        pig_hp = 100.0 if t < 35.1 else ui.lerp(100.0, 24.0, ui.smoothstep(35.1, 35.9, t))
        pig_ghost = 100.0 if t < 35.1 else ui.lerp(100.0, 24.0, ui.smoothstep(35.5, 36.8, t))
        steve_hp = 20.0 if t < 28.8 else ui.lerp(20.0, 12.0, ui.smoothstep(28.8, 29.3, t))
        steve_ghost = 20.0 if t < 28.8 else ui.lerp(20.0, 12.0, ui.smoothstep(29.2, 30.2, t))
        ui.draw_boss_bar_hud(img, t, "LORD PORKCHOP - THE CARROT GUARDIAN", pig_hp, 100.0, ghost_hp=pig_ghost, y_ratio=0.092)
        ui.draw_poll_or_alert_card(img, t, 23.0, 28.2, question="TEAM STEVE OR TEAM PIG?", left_pct=0.47, pos="top_right")

        if pr_steve:
            ui.draw_diegetic_health_plate(img, (pr_steve[0], pr_steve[1] - 8), pr_steve[2], "STEVE", steve_hp, 20.0, ghost_hp=steve_ghost,
                                         status="HURT!" if 28.8 <= t <= 31.0 else "CHARGED",
                                         status_bgr=(75, 85, 255) if 28.8 <= t <= 31.0 else (85, 235, 255),
                                         avatar="steve_head", t=t, hit_flash=1.0 if 28.8 <= t <= 29.2 else 0.0)
        if pr_pig:
            ui.draw_diegetic_health_plate(img, (pr_pig[0], pr_pig[1] - 12), pr_pig[2], "LORD PIG", pig_hp / 5.0, 20.0, ghost_hp=pig_ghost / 5.0,
                                         status="DIZZY" if t >= 35.1 else "ANGRY",
                                         status_bgr=(50, 230, 255) if t >= 35.1 else (180, 95, 255),
                                         avatar="pig_head", t=t, hit_flash=1.0 if 35.1 <= t <= 35.5 else 0.0)

        if pr_pig and 23.9 <= t <= 24.9:
            ui.draw_damage_crit_popup(img, (pr_pig[0] + int(35 * H / 720), pr_pig[1] - int(68 * H / 720)), "DODGE!", t, 23.9, duration=0.95, style="dodge")
        if pr_steve and 28.8 <= t <= 30.6:
            ui.draw_damage_crit_popup(img, (pr_steve[0] + int(135 * H / 720), pr_steve[1] - int(24 * H / 720)), "POW!! -8", t, 28.8, duration=1.4, style="crit", icon="pig_head")
            ui.draw_combo_counter(img, t, 3, 28.8, pos="top_right", accent_bgr=(180, 95, 255))
        if pr_pig and 35.1 <= t <= 37.5:
            ui.draw_damage_crit_popup(img, (pr_pig[0] - int(35 * H / 720), pr_pig[1] - int(82 * H / 720)), "BONK! -15", t, 35.1, duration=1.6, style="crit", icon="diamond_sword")
            ui.draw_combo_counter(img, t, 7, 35.1, pos="top_right", accent_bgr=(75, 215, 255))

    if pr_steve and 43.2 <= t <= 45.8:
        ui.draw_speech_bubble_3d(img, (pr_steve[0], pr_steve[1] - 12), "WAIT... WHAT HAVE I DONE?!", t, 43.2, 45.8, icon="heart_full", accent_bgr=(185, 110, 255))
    if 48.7 <= t <= 52.0:
        pr_mid = base.project_point((2.50, 1.75, 0.3), cam_pos, cr, cu, cf, focal, W, H)
        if pr_mid:
            ui.draw_damage_crit_popup(img, (pr_mid[0], pr_mid[1] - 16), "*SMOOCH!*", t, 48.75, duration=2.2, style="love", icon="heart_full")
    ui.draw_advancement_toast(img, t, 49.0, 54.5, "True Love Unlocked!", "Peace was always an option", icon="heart_full", accent_bgr=(185, 100, 255), pos="top_right")

    ui.draw_karaoke_captions(img, t, _KARAOKE_CUES, hotbar_safe=(t < 69.0))
    ui.draw_audio_spectrum(img, t, bpm=128.0, active=(t < 16.0 or t >= 58.0), label="PIGSTEP 2040", pos="bottom_left", envelope=audio_env, fps=fps)

    if t < 69.0:
        if t < 21.6:
            act_i, prev_i, sw_t, lbl = 1, 1, 0.0, "MYTHIC GOLDEN CARROT"
        elif t < 44.8:
            act_i, prev_i, sw_t, lbl = 0, 1, 21.6, "ENCHANTED DIAMOND SWORD"
        elif t < 48.5:
            act_i, prev_i, sw_t, lbl = 1, 0, 44.8, "MYTHIC GOLDEN CARROT"
        elif t < 56.0:
            act_i, prev_i, sw_t, lbl = 4, 1, 48.5, "POTION OF TRUE LOVE"
        else:
            act_i, prev_i, sw_t, lbl = 1, 4, 56.0, "MYTHIC GOLDEN CARROT"
        in_love = (48.7 <= t < 69.0)
        hp_val = 20.0 if (t < 28.8 or t >= 48.7) else ui.lerp(12.0, 20.0, ui.smoothstep(45.0, 48.7, t))
        ui.draw_hotbar_hud(img, t, _HOTBAR_SLOTS, active_idx=act_i, prev_idx=prev_i, switch_t=sw_t,
                           hp=hp_val, max_hp=20.0, xp_level=43 if in_love else 42, xp_frac=0.92 if in_love else 0.72,
                           item_label=lbl, damage_t=28.8, alpha=0.95 if state["letterbox"] < 0.5 else 0.82)

    if t >= 69.5:
        ui.draw_outro_subscribe_cta(img, t, 69.5, channel_name="STEVE & PIG", sub_start=999997, sub_end=1000000, next_title="EP. 2: THE NETHER DATE")
    return img


_G = {}


def _init_worker(w, h, fps, audio_env=None):
    tid_map, tex_list = base.build_textures()
    vox = base.build_world_voxels()
    tv, tn, tt, tuv, tfl, water_idx = base.greedy_mesh_voxels(vox, tid_map, max_merge=4)
    yv = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xv = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = (1.0 - 0.24 * (xv * xv * 0.65 + yv * yv))[:, :, None].astype(np.float32)
    rng_s = np.random.default_rng(99)
    star_yx = (rng_s.integers(0, int(h * 0.56), 160), rng_s.integers(0, w, 160))
    _G.update({
        "W": w, "H": h, "fps": fps, "audio_env": audio_env, "tid_map": tid_map, "tex_list": tex_list,
        "tv": tv, "tn": tn, "tt": tt, "tuv": tuv, "tfl": tfl, "water_idx": water_idx,
        "water_tids": np.array([tid_map[f"water_{k}"] for k in range(8)], np.int32),
        "xs_all": np.arange(w, dtype=np.float32)[None, :], "ys_all": np.arange(h, dtype=np.float32)[:, None],
        "yg": np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None],
        "vignette": vignette, "star_yx": star_yx, "sm_key": None, "sm_static": None, "lbasis": None,
    })


def render_single_frame(frame_idx):
    W, H, fps = _G["W"], _G["H"], _G["fps"]
    t = frame_idx / float(fps)
    t_anim = 28.82 if abs(t - 28.85) < 0.045 else (35.12 if abs(t - 35.15) < 0.045 else t)
    st, tm = get_scene_state_2040(t_anim), _G["tid_map"]
    tt = _G["tt"].copy()
    tt[_G["water_idx"]] = _G["water_tids"][int(t * 6.0) % 8]

    jbp = 1.0 + (0.08 * abs(math.sin(t * (128.0 / 60.0) * math.pi)) if (t < 16.0 or t >= 58.0) else 0.0)
    dyn = [
        base.emit_box(base.mat_trans(-3.5, 0.5 * jbp, -2.5), 2.0 - jbp, jbp, 2.0 - jbp, [tm["jukebox_side"]] * 4 + [tm["jukebox_top"], tm["jukebox_side"]]),
        base.build_steve(st["steve"], tm),
        base.build_pig(st["pig"], tm),
    ]
    if st["carrot"]["visible"]:
        c = st["carrot"]
        dyn.append(base.build_golden_carrot(c["pos"], c["yaw"], c["pitch"], c["scale"], tm))
    if st["ground_sword"]["visible"]:
        gs = st["ground_sword"]
        dyn.append(base.build_diamond_sword(base.mat_trans(*gs["pos"]) @ base.mat_rot_y(gs["yaw"]) @ base.mat_rot_x(gs["pitch"]), tm, glow=True))

    cast_v, cast_n = np.concatenate([d[0] for d in dyn], 0), np.concatenate([d[1] for d in dyn], 0)
    for cx, cy, cz, sx, sy, sz in [(-9, 13.8, -6, 4.2, 0.85, 2.5), (4, 14.5, -9, 5.0, 0.9, 3.0),
                                   (-3, 13.5, 5, 3.6, 0.8, 2.2), (9, 14.2, 3.5, 4.0, 0.85, 2.6)]:
        dyn.append(base.emit_box(base.mat_trans(((cx + t * 0.22 + 16.0) % 32.0) - 16.0, cy, cz), sx, sy, sz, [tm["cloud"]] * 6, base.MAT_EMISSIVE))
    csz = 2.6 if st["is_night"] else 3.4
    dyn.append(base.emit_box(base.mat_trans(*st["cel_pos"]), csz, csz, csz, [tm["moon_tex" if st["is_night"] else "sun_tex"]] * 6, base.MAT_EMISSIVE))

    dv, dn, dt, dfl = (np.concatenate([d[k] for d in dyn], 0) for k in range(4))
    duv = np.ones((len(dv), 2), np.float32)

    sd = st["sun_dir"]
    skey = (round(float(sd[0]), 2), round(float(sd[1]), 2), round(float(sd[2]), 2))
    if _G["sm_key"] != skey:
        lr, lu, lf = base.compute_light_basis(sd)
        sm_s = np.full((512, 512), 1e9, np.float32)
        base.rasterize_shadow(sm_s, *base.project_shadow_tris(_G["tv"], _G["tn"], sd, lr, lu, lf))
        _G["sm_static"], _G["lbasis"], _G["sm_key"] = sm_s, (lr, lu, lf), skey

    lr, lu, lf = _G["lbasis"]
    sm = _G["sm_static"].copy()
    base.rasterize_shadow(sm, *base.project_shadow_tris(cast_v, cast_n, sd, lr, lu, lf))

    cbuf, zbuf, cr, cu, cf, focal = render_3d_pass_2040(
        np.concatenate([_G["tv"], dv], 0), np.concatenate([_G["tn"], dn], 0),
        np.concatenate([tt, dt], 0), np.concatenate([_G["tuv"], duv], 0),
        np.concatenate([_G["tfl"], dfl], 0), st, t, sm, lr, lu, lf, _G["tex_list"],
        W, H, _G["xs_all"], _G["ys_all"], _G["yg"], _G["star_yx"]
    )
    return apply_post_fx_2040(cbuf, zbuf, st, t, cr, cu, cf, focal, W, H, _G["vignette"], _G["audio_env"], fps)


def main():
    p = argparse.ArgumentParser(description="Render 2040 3D Minecraft Cartoon (Steve vs Pig)")
    p.add_argument("--out", default="minecraft_cartoon_2040.mp4")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=75.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--no-audio", action="store_true")
    args = p.parse_args()

    W, H, fps, dur = args.width, args.height, args.fps, args.duration
    f0, nf = int(round(args.start * fps)), int(round(dur * fps))
    workers = args.workers if args.workers > 0 else max(1, min(4, os.cpu_count() or 1))
    ffmpeg = shutil.which("ffmpeg")
    has_audio = bool(ffmpeg) and (not args.no_audio)
    tmp_v, tmp_w = (args.out + ".silent.mp4" if ffmpeg else args.out), args.out + ".audio.wav"

    print(f"=== STEVE vs. PIG 2040 ({W}x{H} @ {fps}fps, frames {f0}..{f0 + nf - 1}, {dur:.1f}s, workers={workers}) ===")
    t0 = time.perf_counter()
    base.synthesize_audio(tmp_w, duration=args.start + dur)
    audio_env = ui.extract_audio_spectrum(tmp_w, fps=fps, n_bars=12)

    if ffmpeg:
        cmd_enc = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
                   "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", "-pix_fmt", "yuv420p"]
        if not has_audio:
            cmd_enc.extend(["-movflags", "+faststart"])
        cmd_enc.append(tmp_v if has_audio else args.out)
        enc_proc = subprocess.Popen(cmd_enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        write_fn = lambda fr: enc_proc.stdin.write(fr.tobytes())
    else:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter for {args.out}")
        write_fn = writer.write

    if workers == 1:
        _init_worker(W, H, fps, audio_env)
        for idx in range(nf):
            write_fn(render_single_frame(f0 + idx))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(W, H, fps, audio_env)) as ex:
            for idx, frame in enumerate(ex.map(render_single_frame, range(f0, f0 + nf), chunksize=2)):
                write_fn(frame)
                if (idx + 1) % (fps * 5) == 0 or idx + 1 == nf:
                    print(f"  Rendered {idx + 1}/{nf} ({(idx + 1) / nf * 100:.0f}%) in {time.perf_counter() - t0:.1f}s", flush=True)

    if ffmpeg:
        enc_proc.stdin.flush(); enc_proc.stdin.close()
        err = enc_proc.stderr.read(); enc_proc.wait()
        if enc_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed:\n{err.decode(errors='ignore')}")
        if has_audio:
            res = subprocess.run([ffmpeg, "-y", "-i", tmp_v, "-ss", f"{args.start:.3f}", "-i", tmp_w,
                                  "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", args.out],
                                 capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg mux failed:\n{res.stderr}")
            os.remove(tmp_v)
    if os.path.exists(tmp_w):
        os.remove(tmp_w)
    if not ffmpeg:
        writer.release()
    print(f"DONE! {args.out} ({os.path.getsize(args.out) / 1048576:.2f} MB) in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

