
import cv2
import numpy as np
import math
import time


# ==============================================================================
# Configuration
# ==============================================================================
WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION_SEC = 30
TOTAL_FRAMES = FPS * DURATION_SEC  # 900 frames (exact 30.00 seconds)
OUTPUT_FILE = "beatles_rooftop_concert_30s.mp4"


# ==============================================================================
# Geometry & Compositing Helpers
# ==============================================================================
def lerp(a, b, t):
    return a + (b - a) * t


def rot_pt(px, py, cx, cy, angle):
    ca = math.cos(angle)
    sa = math.sin(angle)
    dx = px - cx
    dy = py - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def rot_pts(pts, cx, cy, angle):
    ca = math.cos(angle)
    sa = math.sin(angle)
    out = []
    for px, py in pts:
        dx = px - cx
        dy = py - cy
        out.append([int(round(cx + dx * ca - dy * sa)), int(round(cy + dx * sa + dy * ca))])
    return np.array(out, dtype=np.int32)


def quad_bezier_pts(p0, p1, p2, steps=8):
    pts = []
    for k in range(steps + 1):
        t = k / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append([int(round(x)), int(round(y))])
    return np.array(pts, dtype=np.int32)


def blend_sprite(dst, sprite_bgr, sprite_alpha, cx, cy, alpha_mul=1.0):
    """Fast ROI alpha-blend of a sprite centered at (cx, cy) onto dst."""
    sh, sw = sprite_alpha.shape[:2]
    x1 = int(round(cx - sw * 0.5))
    y1 = int(round(cy - sh * 0.5))
    x2 = x1 + sw
    y2 = y1 + sh

    if x2 <= 0 or y2 <= 0 or x1 >= dst.shape[1] or y1 >= dst.shape[0]:
        return

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    sx2 = sw - max(0, x2 - dst.shape[1])
    sy2 = sh - max(0, y2 - dst.shape[0])

    dx1 = max(0, x1)
    dy1 = max(0, y1)
    dx2 = dx1 + (sx2 - sx1)
    dy2 = dy1 + (sy2 - sy1)

    roi = dst[dy1:dy2, dx1:dx2]
    sb = sprite_bgr[sy1:sy2, sx1:sx2]
    sa = sprite_alpha[sy1:sy2, sx1:sx2]
    if alpha_mul != 1.0:
        sa = sa * alpha_mul

    blended = roi.astype(np.float32) * (1.0 - sa) + sb.astype(np.float32) * sa
    dst[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)


# ==============================================================================
# Pre-rendered Static Layers & Sprites
# ==============================================================================
def build_static_sky_and_cityscape():
    """Create 1280x720 golden-hour London sky, sun halo, and multi-depth skyline."""
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    sky_h = 472
    top_col = np.array([210.0, 136.0, 56.0], dtype=np.float32)
    mid_col = np.array([235.0, 195.0, 128.0], dtype=np.float32)
    hor_col = np.array([184.0, 224.0, 252.0], dtype=np.float32)

    t_arr = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)[:, None]
    sky_rows = np.zeros((sky_h, 1, 3), dtype=np.float32)
    up_mask = (t_arr < 0.56).flatten()
    t_up = t_arr[up_mask] / 0.56
    t_lo = (t_arr[~up_mask] - 0.56) / 0.44
    sky_rows[up_mask, 0, :] = top_col * (1.0 - t_up) + mid_col * t_up
    sky_rows[~up_mask, 0, :] = mid_col * (1.0 - t_lo) + hor_col * t_lo

    sky_full = np.repeat(sky_rows, WIDTH, axis=1)

    # Radial golden sun halo around (245, 118)
    sun_x, sun_y = 245.0, 118.0
    yy, xx = np.mgrid[0:sky_h, 0:WIDTH].astype(np.float32)
    dist = np.sqrt((xx - sun_x) ** 2 + (yy - sun_y) ** 2)
    halo1 = np.exp(-(dist ** 2) / (2.0 * 195.0 ** 2))[:, :, None]
    halo2 = np.exp(-(dist ** 2) / (2.0 * 68.0 ** 2))[:, :, None]
    sun_warm = np.array([175.0, 236.0, 255.0], dtype=np.float32)
    sun_core = np.array([228.0, 250.0, 255.0], dtype=np.float32)
    sky_full = sky_full * (1.0 - 0.45 * halo1) + sun_warm * (0.45 * halo1)
    sky_full = sky_full * (1.0 - 0.68 * halo2) + sun_core * (0.68 * halo2)

    # Subtle diagonal sunbeams fanning down-right from sun
    dx = xx - sun_x
    dy = yy - sun_y
    angle_field = np.arctan2(dy, dx)
    rays = np.maximum(0.0, np.sin(angle_field * 7.0 + 0.4)) ** 3
    ray_mask = (dist > 25.0) * np.exp(-dist / 420.0) * (dy > -40.0)
    ray_boost = (rays * ray_mask * 0.14)[:, :, None]
    sky_full = sky_full * (1.0 - ray_boost) + sun_core * ray_boost

    canvas[:sky_h] = np.clip(sky_full, 0, 255).astype(np.uint8)

    # Crisp luminous sun disc
    cv2.circle(canvas, (int(sun_x), int(sun_y)), 28, (220, 248, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(sun_x), int(sun_y)), 19, (242, 253, 255), -1, cv2.LINE_AA)

    # Far hazy London skyline silhouettes (Big Ben, St. Paul's Cathedral, rooftops)
    far_color = (176, 174, 170)
    far_pts = [
        (0, 470), (0, 396), (62, 396), (62, 378), (110, 378), (110, 405),
        (165, 405), (165, 385), (195, 385),
        # Elizabeth Tower / Big Ben silhouette
        (206, 385), (206, 324), (202, 324), (208, 309), (213, 286),
        (218, 309), (224, 324), (220, 324), (220, 385),
        (252, 385), (252, 398), (315, 398), (334, 372), (352, 398), (392, 398),
        (392, 382), (440, 382), (440, 396),
        # St. Paul's dome base
        (465, 396), (465, 366), (475, 355), (492, 355), (502, 366), (502, 396),
        (536, 396), (536, 384), (605, 384), (605, 402), (665, 402), (665, 376),
        (725, 376), (725, 395), (790, 395), (790, 370), (835, 370), (835, 392),
        (900, 392), (918, 366), (936, 392), (985, 392), (985, 374), (1055, 374),
        (1055, 390), (1140, 390), (1140, 368), (1215, 368), (1215, 388),
        (1280, 388), (1280, 470),
    ]
    cv2.fillPoly(canvas, [np.array(far_pts, dtype=np.int32)], far_color, cv2.LINE_AA)
    cv2.ellipse(canvas, (483, 356), (16, 17), 0, 180, 360, far_color, -1, cv2.LINE_AA)
    cv2.line(canvas, (483, 339), (483, 326), far_color, 2, cv2.LINE_AA)

    # Distant background treeline peeking behind buildings
    bg_tree_col = (98, 136, 110)
    for tx, ty, rx, ry in [
        (80, 430, 55, 34), (305, 435, 65, 38), (440, 438, 52, 32),
        (685, 432, 70, 40), (890, 435, 58, 35), (1205, 432, 62, 36),
    ]:
        cv2.ellipse(canvas, (tx, ty), (rx, ry), 0, 0, 360, bg_tree_col, -1, cv2.LINE_AA)

    # Mid-distant Savile Row / Georgian London buildings with pitched roofs & chimneys
    mid_buildings = [
        (122, 356, 224, 470, (124, 132, 148), (94, 102, 118)),
        (242, 372, 358, 470, (136, 144, 160), (104, 112, 128)),
        (522, 364, 652, 470, (130, 138, 154), (100, 108, 124)),
        (748, 368, 882, 470, (134, 142, 158), (106, 114, 130)),
        (916, 352, 1052, 470, (120, 128, 144), (92, 100, 116)),
        (1062, 338, 1188, 470, (114, 122, 138), (86, 94, 110)),
    ]
    for bx1, by1, bx2, by2, wall_c, roof_c in mid_buildings:
        roof_pts = np.array([
            [bx1 + 8, by1 - 14], [bx2 - 8, by1 - 14], [bx2 + 3, by1], [bx1 - 3, by1]
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [roof_pts], roof_c, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx1 + 18, by1 - 24), (bx1 + 32, by1 - 12), roof_c, -1)
        cv2.rectangle(canvas, (bx1 + 20, by1 - 29), (bx1 + 24, by1 - 24), (108, 116, 132), -1)
        cv2.rectangle(canvas, (bx1 + 26, by1 - 29), (bx1 + 30, by1 - 24), (108, 116, 132), -1)

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), wall_c, -1)
        cv2.rectangle(canvas, (bx1 - 3, by1 - 2), (bx2 + 3, by1 + 4), roof_c, -1)
        for wx in range(bx1 + 14, bx2 - 14, 24):
            for wy in range(by1 + 16, by2 - 20, 30):
                cv2.rectangle(canvas, (wx, wy), (wx + 11, wy + 18), (86, 92, 108), -1)
                cv2.rectangle(canvas, (wx + 2, wy + 2), (wx + 9, wy + 16), (168, 188, 206), -1)

    return canvas


def build_cloud_sprite(w, h, puffs, base_col=(246, 250, 255), shade_col=(208, 215, 232)):
    """Pre-render a soft fluffy cloud sprite (BGR + Alpha)."""
    pad = 20
    cw, ch = w + 2 * pad, h + 2 * pad
    bgr = np.zeros((ch, cw, 3), dtype=np.uint8)
    alpha = np.zeros((ch, cw), dtype=np.float32)

    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad + 6), (rx, ry), 0, 0, 360, shade_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad + 6), (rx, ry), 0, 0, 360, 0.85, -1, cv2.LINE_AA)

    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad), (rx, ry), 0, 0, 360, base_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad), (rx, ry), 0, 0, 360, 0.94, -1, cv2.LINE_AA)

    bgr = cv2.GaussianBlur(bgr, (15, 15), 4.5)
    alpha = cv2.GaussianBlur(alpha, (19, 19), 5.5)[:, :, None]
    return bgr, alpha


def build_smoke_sprites(sizes=(26, 34, 44, 56, 70)):
    """Pre-render multi-size soft smoke puff sprites."""
    sprites = []
    for size in sizes:
        bgr = np.full((size, size, 3), 245, dtype=np.uint8)
        alpha = np.zeros((size, size), dtype=np.float32)
        cv2.circle(alpha, (size // 2, size // 2), size // 3, 1.0, -1, cv2.LINE_AA)
        k = max(9, (size // 3) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), size / 9.0)[:, :, None]
        sprites.append((bgr, alpha))
    return sprites


def build_rooftop_stage_layer():
    """Pre-render weathered brick parapet wall, side brick chimneys, and oak rooftop deck."""
    layer = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # 1. Weathered London Brick Parapet Wall (y = 462 .. 542)
    wall_top, wall_bot = 462, 542
    cv2.rectangle(layer, (0, wall_top), (WIDTH, wall_bot), (46, 52, 74), -1)

    rng = np.random.default_rng(1969)
    brick_h, brick_w = 12, 28
    for row, by in enumerate(range(wall_top + 4, wall_bot, brick_h)):
        offset = (brick_w // 2) if (row % 2 == 1) else 0
        for bx in range(-offset, WIDTH, brick_w):
            v = int(rng.integers(-12, 13))
            bc = (max(26, 48 + v), max(30, 56 + v), min(145, 92 + v))
            cv2.rectangle(layer, (bx + 1, by + 1),
                          (bx + brick_w - 2, min(wall_bot - 1, by + brick_h - 2)), bc, -1)
            cv2.line(layer, (bx + 2, by + 1), (bx + brick_w - 3, by + 1),
                     (bc[0] + 8, bc[1] + 9, bc[2] + 12), 1)

    # Limestone coping ledge
    cv2.rectangle(layer, (0, 452), (WIDTH, 465), (164, 174, 186), -1)
    cv2.line(layer, (0, 452), (WIDTH, 452), (206, 215, 226), 2)
    cv2.line(layer, (0, 465), (WIDTH, 465), (96, 102, 112), 2)

    # 2. Left & Right Brick Chimney Stacks
    chimney_patches = []
    chimneys = [
        (0, 275, 92, 466, [(26, 248), (64, 248)]),
        (1188, 265, 1280, 466, [(1216, 238), (1254, 238)]),
    ]
    for cx1, cy1, cx2, cy2, pots in chimneys:
        px1 = max(0, cx1 - 8)
        px2 = min(WIDTH, cx2 + 8)
        py1, py2 = 225, 466
        patch = np.zeros((py2 - py1, px2 - px1, 3), dtype=np.uint8)
        pmask = np.zeros((py2 - py1, px2 - px1), dtype=bool)

        lx1, lx2 = cx1 - px1, cx2 - px1
        ly1, ly2 = cy1 - py1, cy2 - py1
        cv2.rectangle(patch, (lx1, ly1), (lx2, ly2), (46, 52, 74), -1)
        pmask[ly1:ly2, lx1:lx2] = True

        for row, by in enumerate(range(ly1 + 6, ly2, 12)):
            off = 12 if (row % 2 == 1) else 0
            for bx in range(lx1 - off, lx2, 26):
                v = int(rng.integers(-11, 12))
                bc = (48 + v, 56 + v, 94 + v)
                xa = max(lx1 + 1, bx + 1)
                xb = min(lx2 - 1, bx + 24)
                if xb > xa:
                    cv2.rectangle(patch, (xa, by + 1), (xb, min(ly2 - 1, by + 10)), bc, -1)

        cap_x1 = max(0, lx1 - 6)
        cap_x2 = min(px2 - px1, lx2 + 6)
        cv2.rectangle(patch, (cap_x1, ly1 - 10), (cap_x2, ly1 + 4), (164, 174, 186), -1)
        pmask[ly1 - 10:ly1 + 4, cap_x1:cap_x2] = True
        cv2.line(patch, (cap_x1, ly1 - 10), (cap_x2, ly1 - 10), (206, 215, 226), 2)

        for pot_x, pot_y in pots:
            lpx, lpy = pot_x - px1, pot_y - py1
            pts = np.array([
                [lpx - 10, ly1 - 10], [lpx - 8, lpy], [lpx + 8, lpy], [lpx + 10, ly1 - 10]
            ], dtype=np.int32)
            cv2.fillPoly(patch, [pts], (64, 84, 138), cv2.LINE_AA)
            cv2.rectangle(patch, (lpx - 10, lpy - 5), (lpx + 10, lpy + 2), (72, 94, 152), -1)
            tmp_m = np.zeros_like(pmask, dtype=np.uint8)
            cv2.fillPoly(tmp_m, [pts], 255)
            cv2.rectangle(tmp_m, (lpx - 10, lpy - 5), (lpx + 10, lpy + 2), 255, -1)
            pmask |= (tmp_m > 0)

        chimney_patches.append((py1, py2, px1, px2, patch, pmask))

    # 3. Weathered Rooftop Timber Deck (y = 540 .. 720)
    deck_top = 540
    plank_ys = [540, 553, 568, 585, 605, 628, 654, 684, 720]
    for idx in range(len(plank_ys) - 1):
        y_a, y_b = plank_ys[idx], plank_ys[idx + 1]
        base = [(58, 68, 84), (64, 75, 92), (54, 63, 78)][idx % 3]
        cv2.rectangle(layer, (0, y_a), (WIDTH, y_b), base, -1)
        cv2.line(layer, (0, y_a), (WIDTH, y_a), (38, 45, 56), 2)
        cv2.line(layer, (0, y_a + 2), (WIDTH, y_a + 2), (78, 90, 108), 1)

    vx, vy = 640.0, 260.0
    for gx in range(-280, WIDTH + 320, 115):
        t_bot = (HEIGHT - vy) / (deck_top - vy)
        bx = vx + (gx - vx) * t_bot
        cv2.line(layer, (int(round(gx)), deck_top), (int(round(bx)), HEIGHT), (40, 48, 60), 2, cv2.LINE_AA)

    for dy in range(12):
        alpha = 0.35 * (1.0 - dy / 12.0)
        row_y = deck_top + dy
        layer[row_y] = np.clip(layer[row_y].astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    # 4. Persian Rug under Ringo's drum kit
    rug_pts = np.array([[648, 550], [832, 550], [858, 606], [622, 606]], dtype=np.int32)
    cv2.fillPoly(layer, [rug_pts], (38, 34, 128), cv2.LINE_AA)
    inner1 = np.array([[662, 556], [818, 556], [839, 599], [641, 599]], dtype=np.int32)
    cv2.polylines(layer, [inner1], True, (76, 148, 198), 2, cv2.LINE_AA)
    inner2 = np.array([[676, 563], [804, 563], [820, 592], [660, 592]], dtype=np.int32)
    cv2.fillPoly(layer, [inner2], (58, 42, 108), cv2.LINE_AA)
    cv2.polylines(layer, [inner2], True, (110, 178, 220), 1, cv2.LINE_AA)
    for fx in range(626, 858, 7):
        cv2.line(layer, (fx, 606), (fx, 612), (205, 208, 215), 1)

    # 5. Coiled Instrument Cables & Floor Monitor Wedge
    for pts in [
        [[235, 578], [275, 622], [320, 650], [360, 648]],
        [[225, 582], [385, 668], [490, 672], [538, 655]],
        [[935, 652], [995, 656], [1055, 615], [1065, 582]],
    ]:
        cv2.polylines(layer, [np.array(pts, dtype=np.int32)], False, (22, 22, 26), 3, cv2.LINE_AA)

    mon_pts = np.array([[982, 622], [1032, 615], [1044, 646], [990, 656]], dtype=np.int32)
    cv2.fillPoly(layer, [mon_pts], (32, 34, 38), cv2.LINE_AA)
    cv2.polylines(layer, [mon_pts], True, (68, 72, 78), 2, cv2.LINE_AA)
    cv2.fillPoly(layer, [np.array([[990, 626], [1026, 620], [1034, 640], [995, 647]], dtype=np.int32)],
                 (52, 54, 58), cv2.LINE_AA)

    return layer[452:720].copy(), chimney_patches


# ==============================================================================
# Dynamic Scene Elements
# ==============================================================================
def draw_bird(img, cx, cy, scale, wing_angle, tilt=0.0, color=(48, 52, 66)):
    span = 18.0 * scale
    lift = -11.0 * scale * wing_angle
    mid_lift = -7.0 * scale * wing_angle

    l_tip = rot_pt(cx - span, cy + lift, cx, cy, tilt)
    l_mid = rot_pt(cx - span * 0.48, cy + mid_lift - 2.0 * scale, cx, cy, tilt)
    r_tip = rot_pt(cx + span, cy + lift, cx, cy, tilt)
    r_mid = rot_pt(cx + span * 0.48, cy + mid_lift - 2.0 * scale, cx, cy, tilt)

    l_pts = quad_bezier_pts((cx, cy), l_mid, l_tip, steps=6)
    r_pts = quad_bezier_pts((cx, cy), r_mid, r_tip, steps=6)

    thick = max(1, int(round(2.1 * scale)))
    cv2.polylines(img, [l_pts], False, color, thick, cv2.LINE_AA)
    cv2.polylines(img, [r_pts], False, color, thick, cv2.LINE_AA)
    cv2.circle(img, (int(round(cx)), int(round(cy))), max(1, int(round(1.8 * scale))), color, -1, cv2.LINE_AA)


def draw_swaying_tree(img, base_x, base_y, height, width, sway_px, seed=1):
    trunk_top_x = int(round(base_x + sway_px * 0.45))
    trunk_top_y = int(round(base_y - height * 0.62))
    trunk_pts = np.array([
        [base_x - int(width * 0.10), base_y],
        [base_x + int(width * 0.10), base_y],
        [trunk_top_x + int(width * 0.05), trunk_top_y],
        [trunk_top_x - int(width * 0.05), trunk_top_y],
    ], dtype=np.int32)
    cv2.fillPoly(img, [trunk_pts], (42, 56, 78), cv2.LINE_AA)

    cv2.line(img, (trunk_top_x, trunk_top_y + 20),
             (int(round(trunk_top_x - width * 0.25 + sway_px * 0.7)), int(round(base_y - height * 0.72))),
             (42, 56, 78), max(3, int(width * 0.06)), cv2.LINE_AA)
    cv2.line(img, (trunk_top_x, trunk_top_y + 15),
             (int(round(trunk_top_x + width * 0.24 + sway_px * 0.75)), int(round(base_y - height * 0.74))),
             (42, 56, 78), max(3, int(width * 0.06)), cv2.LINE_AA)

    clusters = [
        (-0.28, 0.56, 0.30, 0.23, 0.75),
        (0.28, 0.58, 0.29, 0.22, 0.75),
        (-0.34, 0.72, 0.26, 0.20, 0.90),
        (0.32, 0.73, 0.27, 0.21, 0.90),
        (0.0, 0.68, 0.34, 0.25, 0.85),
        (-0.18, 0.86, 0.25, 0.19, 1.05),
        (0.18, 0.87, 0.24, 0.19, 1.05),
        (0.0, 0.95, 0.28, 0.20, 1.15),
    ]

    for ox, oy, rx, ry, sw_mul in clusters:
        cx = int(round(base_x + ox * width + sway_px * sw_mul))
        cy = int(round(base_y - oy * height + abs(sway_px) * 0.08))
        cv2.ellipse(img, (cx + 4, cy + 5), (int(width * rx), int(height * ry)),
                    0, 0, 360, (34, 78, 42), -1, cv2.LINE_AA)

    for idx, (ox, oy, rx, ry, sw_mul) in enumerate(clusters):
        cx = int(round(base_x + ox * width + sway_px * sw_mul))
        cy = int(round(base_y - oy * height))
        col = (46, 114, 58) if (idx + seed) % 2 == 0 else (52, 124, 68)
        cv2.ellipse(img, (cx, cy), (int(width * rx * 0.94), int(height * ry * 0.94)),
                    0, 0, 360, col, -1, cv2.LINE_AA)

    for ox, oy, rx, ry, sw_mul in clusters:
        cx = int(round(base_x + ox * width + sway_px * sw_mul - width * 0.05))
        cy = int(round(base_y - oy * height - height * 0.04))
        cv2.ellipse(img, (cx, cy), (int(width * rx * 0.58), int(height * ry * 0.54)),
                    -10, 0, 360, (74, 162, 95), -1, cv2.LINE_AA)


def draw_vox_amp(img, cx, base_y, scale=1.0, pulse=0.5):
    w = int(round(78 * scale))
    h = int(round(62 * scale))
    x1, y1 = cx - w // 2, base_y - h
    x2, y2 = cx + w // 2, base_y

    cv2.ellipse(img, (cx + 4, base_y + 2), (w // 2 + 6, 7), 0, 0, 360, (28, 34, 44), -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 34), -1)

    gx1, gy1 = x1 + 6, y1 + int(14 * scale)
    gx2, gy2 = x2 - 6, y2 - 6
    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (56, 68, 86), -1)
    step = max(6, int(round(8 * scale)))
    for d in range(-h, w + h, step):
        cv2.line(img, (gx1 + d, gy1), (gx1 + d - (gy2 - gy1), gy2), (82, 102, 128), 1, cv2.LINE_AA)
        cv2.line(img, (gx1 + d, gy1), (gx1 + d + (gy2 - gy1), gy2), (82, 102, 128), 1, cv2.LINE_AA)

    cv2.rectangle(img, (x1, y1), (gx1, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (gx2, y1), (x2, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (x1, gy2), (x2, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (x1, y1), (x2, gy1), (36, 36, 42), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (76, 78, 86), 2)

    cv2.line(img, (x1 + 3, gy1), (x2 - 3, gy1), (88, 175, 222), 2)
    cv2.rectangle(img, (cx - 12, gy1 + 4), (cx + 12, gy1 + 12), (96, 178, 225), -1)
    for kx in range(x1 + 12, x2 - 18, 9):
        cv2.circle(img, (kx, y1 + 7), 2, (165, 168, 175), -1, cv2.LINE_AA)
    glow_r = int(round(40 + 40 * pulse))
    cv2.circle(img, (x2 - 10, y1 + 7), 4, (35, 35, 175 + glow_r), -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - 10, y1 + 7), 2, (120, 120, 255), -1, cv2.LINE_AA)


def draw_boom_mic_stand(img, base_x, base_y, joint_y, mic_x, mic_y):
    """Draw a vintage chrome boom microphone stand cleanly offset from the player."""
    cv2.ellipse(img, (base_x, base_y + 1), (18, 5), 0, 0, 360, (28, 32, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (base_x, base_y), (16, 4), 0, 0, 360, (68, 72, 80), -1, cv2.LINE_AA)

    cv2.line(img, (base_x, base_y), (base_x, joint_y), (172, 178, 186), 3, cv2.LINE_AA)
    cv2.line(img, (base_x - 1, base_y), (base_x - 1, joint_y), (225, 232, 238), 1, cv2.LINE_AA)

    mid_y = int(lerp(base_y, joint_y, 0.45))
    cv2.line(img, (base_x, mid_y - 6), (base_x, mid_y + 6), (48, 52, 58), 5, cv2.LINE_AA)
    cv2.circle(img, (base_x, joint_y), 4, (45, 48, 55), -1, cv2.LINE_AA)

    dx = mic_x - base_x
    dy = mic_y - joint_y
    tail_x = int(round(base_x - dx * 0.24))
    tail_y = int(round(joint_y - dy * 0.24))
    cv2.line(img, (tail_x, tail_y), (mic_x, mic_y), (178, 184, 192), 2, cv2.LINE_AA)
    cv2.circle(img, (tail_x, tail_y), 3, (40, 42, 48), -1, cv2.LINE_AA)

    cv2.circle(img, (mic_x, mic_y), 5, (152, 158, 166), -1, cv2.LINE_AA)
    cv2.circle(img, (mic_x - 1, mic_y - 1), 2, (234, 238, 244), -1, cv2.LINE_AA)


def draw_guitar_instrument(img, cx, cy, angle, style="casino"):
    """Draw iconic Beatles guitars & left-handed Hofner violin bass."""
    if style == "hofner":
        b_pts = [
            (-18, -8), (-22, -2), (-16, 4), (-22, 11), (-16, 17),
            (-2, 19), (12, 16), (17, 9), (13, 3), (18, -3), (12, -10), (-4, -11)
        ]
        body = rot_pts([(cx + x, cy + y) for x, y in b_pts], cx, cy, angle)
        cv2.fillPoly(img, [body], (34, 62, 118), cv2.LINE_AA)
        inner_b = rot_pts([(cx + x * 0.65, cy + y * 0.65 + 2) for x, y in b_pts], cx, cy, angle)
        cv2.fillPoly(img, [inner_b], (62, 128, 192), cv2.LINE_AA)
        cv2.polylines(img, [body], True, (26, 36, 62), 2, cv2.LINE_AA)

        pg = rot_pts([(cx - 4, cy + 5), (cx + 12, cy + 4), (cx + 10, cy + 12), (cx - 4, cy + 12)], cx, cy, angle)
        cv2.fillPoly(img, [pg], (218, 228, 235), cv2.LINE_AA)

        n1 = rot_pt(cx + 14, cy - 2, cx, cy, angle)
        n2 = rot_pt(cx + 76, cy - 2, cx, cy, angle)
        cv2.line(img, (int(n1[0]), int(n1[1])), (int(n2[0]), int(n2[1])), (44, 64, 102), 6, cv2.LINE_AA)
        for sy in (-3, -1, 1):
            s1 = rot_pt(cx - 10, cy + sy, cx, cy, angle)
            s2 = rot_pt(cx + 76, cy - 2 + sy * 0.5, cx, cy, angle)
            cv2.line(img, (int(s1[0]), int(s1[1])), (int(s2[0]), int(s2[1])), (195, 200, 208), 1, cv2.LINE_AA)

        hs = rot_pts([(cx + 75, cy - 6), (cx + 89, cy - 7), (cx + 89, cy + 3), (cx + 75, cy + 2)], cx, cy, angle)
        cv2.fillPoly(img, [hs], (38, 52, 84), cv2.LINE_AA)
        for px in (79, 85):
            for py in (-9, 5):
                tp = rot_pt(cx + px, cy + py, cx, cy, angle)
                cv2.circle(img, (int(tp[0]), int(tp[1])), 2, (210, 215, 222), -1, cv2.LINE_AA)
        for pkx in (-3, 7):
            p1 = rot_pt(cx + pkx, cy - 7, cx, cy, angle)
            p2 = rot_pt(cx + pkx, cy + 5, cx, cy, angle)
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (195, 200, 208), 3, cv2.LINE_AA)
        return

    if style == "casino":
        body_col, rim_col, neck_col = (94, 174, 220), (68, 134, 182), (72, 132, 176)
        b_pts = [
            (-18, -11), (-24, -18), (-16, -22), (-4, -15), (14, -18),
            (24, -8), (24, 9), (14, 19), (-4, 15), (-16, 20), (-24, 14), (-18, 8)
        ]
    else:
        body_col, rim_col, neck_col = (48, 68, 134), (28, 40, 84), (38, 52, 98)
        b_pts = [
            (-18, -10), (-20, -17), (-10, -17), (14, -17),
            (23, -10), (23, 10), (14, 17), (-14, 17), (-20, 11), (-16, 6)
        ]

    body = rot_pts([(cx + x, cy + y) for x, y in b_pts], cx, cy, angle)
    cv2.fillPoly(img, [body], body_col, cv2.LINE_AA)
    cv2.polylines(img, [body], True, rim_col, 2, cv2.LINE_AA)

    if style == "casino":
        pg = rot_pts([(cx - 12, cy + 4), (cx + 8, cy + 5), (cx + 8, cy + 13), (cx - 12, cy + 11)], cx, cy, angle)
        cv2.fillPoly(img, [pg], (228, 232, 236), cv2.LINE_AA)
        for fy in (-10, 11):
            fp1 = rot_pt(cx + 2, cy + fy, cx, cy, angle)
            fp2 = rot_pt(cx + 12, cy + fy, cx, cy, angle)
            cv2.line(img, (int(fp1[0]), int(fp1[1])), (int(fp2[0]), int(fp2[1])), (35, 42, 54), 2, cv2.LINE_AA)
    else:
        pg = rot_pts([(cx - 14, cy + 2), (cx + 2, cy + 2), (cx + 2, cy + 13), (cx - 14, cy + 12)], cx, cy, angle)
        cv2.fillPoly(img, [pg], (26, 28, 32), cv2.LINE_AA)
        cp = rot_pts([(cx + 6, cy + 9), (cx + 18, cy + 9), (cx + 18, cy + 14), (cx + 6, cy + 14)], cx, cy, angle)
        cv2.fillPoly(img, [cp], (195, 200, 208), cv2.LINE_AA)

    for pkx in (-5, 7, 15):
        p1 = rot_pt(cx + pkx, cy - 6, cx, cy, angle)
        p2 = rot_pt(cx + pkx, cy + 6, cx, cy, angle)
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (195, 200, 208), 3, cv2.LINE_AA)

    n1 = rot_pt(cx - 16, cy - 1, cx, cy, angle)
    n2 = rot_pt(cx - 72, cy - 1, cx, cy, angle)
    cv2.line(img, (int(n1[0]), int(n1[1])), (int(n2[0]), int(n2[1])), neck_col, 6, cv2.LINE_AA)
    for sy in (-3, 0, 3):
        s1 = rot_pt(cx + 14, cy + sy, cx, cy, angle)
        s2 = rot_pt(cx - 72, cy - 1 + sy * 0.5, cx, cy, angle)
        cv2.line(img, (int(s1[0]), int(s1[1])), (int(s2[0]), int(s2[1])), (190, 195, 205), 1, cv2.LINE_AA)

    hs = rot_pts([(cx - 71, cy - 5), (cx - 86, cy - 6), (cx - 86, cy + 4), (cx - 71, cy + 3)], cx, cy, angle)
    cv2.fillPoly(img, [hs], neck_col, cv2.LINE_AA)
    for px in (-75, -80, -84):
        tp = rot_pt(cx + px, cy - 7, cx, cy, angle)
        cv2.circle(img, (int(tp[0]), int(tp[1])), 2, (205, 210, 218), -1, cv2.LINE_AA)


def draw_standing_beatle(img, who, base_x, base_y, u):
    """Draw John, Paul, or George swaying back & forth, playing guitar & singing."""
    tau = 2.0 * math.pi
    if who == "john":
        sway_x = 13.0 * math.sin(tau * 15 * u)
        bounce_y = 4.5 * abs(math.sin(tau * 30 * u))
        lean_ang = 0.08 * math.sin(tau * 15 * u)
        head_nod = 0.09 * math.sin(tau * 60 * u + 0.4)
        strum = math.sin(tau * 120 * u)
        fret_shift = 4.0 * math.sin(tau * 15 * u + 1.0)
        sing_open = max(0.0, math.sin(tau * 30 * u + 0.3)) * (0.5 + 0.5 * math.sin(tau * 6 * u))
        coat_col, coat_hi, coat_dark = (54, 102, 158), (82, 134, 194), (34, 62, 98)
        pants_col = (28, 28, 34)
        hair_col = (46, 82, 126)
        skin_col = (176, 198, 232)
        guitar_style = "casino"
        guitar_angle = 0.34 + 0.07 * math.sin(tau * 15 * u)
        is_lefty = False
    elif who == "paul":
        sway_x = 15.0 * math.sin(tau * 30 * u + 0.7)
        bounce_y = 6.0 * abs(math.sin(tau * 60 * u))
        lean_ang = 0.09 * math.sin(tau * 30 * u + 0.7)
        head_nod = 0.12 * math.sin(tau * 60 * u + 1.1)
        strum = math.sin(tau * 120 * u + 0.8)
        fret_shift = 5.0 * math.sin(tau * 30 * u + 0.5)
        sing_open = max(0.0, math.sin(tau * 30 * u + 1.6)) * (0.55 + 0.45 * math.cos(tau * 5 * u))
        coat_col, coat_hi, coat_dark = (42, 34, 32), (76, 66, 62), (22, 18, 18)
        pants_col = (30, 26, 24)
        hair_col = (34, 42, 56)
        skin_col = (176, 196, 232)
        guitar_style = "hofner"
        guitar_angle = -0.36 + 0.08 * math.sin(tau * 30 * u + 0.5)
        is_lefty = True
    else:
        sway_x = 12.0 * math.sin(tau * 15 * u + 2.2)
        bounce_y = 4.5 * abs(math.sin(tau * 30 * u + 1.1))
        lean_ang = 0.07 * math.sin(tau * 15 * u + 2.2)
        head_nod = 0.08 * math.sin(tau * 60 * u + 2.0)
        strum = math.sin(tau * 90 * u + 1.4)
        fret_shift = 4.0 * math.sin(tau * 15 * u + 2.5)
        sing_open = 0.25 * max(0.0, math.sin(tau * 15 * u + 2.0))
        coat_col, coat_hi, coat_dark = (36, 40, 48), (68, 74, 84), (20, 22, 28)
        pants_col = (58, 136, 52)
        hair_col = (34, 46, 66)
        skin_col = (172, 194, 228)
        guitar_style = "tele"
        guitar_angle = 0.32 + 0.07 * math.sin(tau * 15 * u + 1.8)
        is_lefty = False

    cv2.ellipse(img, (int(base_x + sway_x * 0.2), base_y + 4), (36, 9), 0, 0, 360, (28, 34, 44), -1, cv2.LINE_AA)

    hip_x = base_x + sway_x * 0.72
    hip_y = base_y - 98 + bounce_y
    toe_tap = -3.0 * max(0.0, math.sin(tau * 60 * u))
    l_foot = (base_x - 16, base_y)
    r_foot = (base_x + 16, base_y + toe_tap * 0.4)
    l_hip = (hip_x - 11, hip_y)
    r_hip = (hip_x + 11, hip_y)
    l_knee = ((l_hip[0] + l_foot[0]) * 0.5 - 3 + sway_x * 0.15, (l_hip[1] + l_foot[1]) * 0.5 + bounce_y * 0.4)
    r_knee = ((r_hip[0] + r_foot[0]) * 0.5 + 3 + sway_x * 0.15, (r_hip[1] + r_foot[1]) * 0.5 + bounce_y * 0.4)

    for h_pt, k_pt, f_pt in [(l_hip, l_knee, l_foot), (r_hip, r_knee, r_foot)]:
        cv2.line(img, (int(h_pt[0]), int(h_pt[1])), (int(k_pt[0]), int(k_pt[1])), pants_col, 15, cv2.LINE_AA)
        cv2.line(img, (int(k_pt[0]), int(k_pt[1])), (int(f_pt[0]), int(f_pt[1])), pants_col, 13, cv2.LINE_AA)
        cv2.ellipse(img, (int(f_pt[0]) + (3 if f_pt == r_foot else -3), int(f_pt[1]) + 2),
                    (11, 5), 0, 0, 360, (18, 18, 22), -1, cv2.LINE_AA)

    chest_pt = rot_pt(hip_x, hip_y - 58, hip_x, hip_y, lean_ang)
    sh_l = rot_pt(hip_x - 24, hip_y - 62, hip_x, hip_y, lean_ang)
    sh_r = rot_pt(hip_x + 24, hip_y - 62, hip_x, hip_y, lean_ang)

    if who == "john":
        torso_pts = rot_pts([
            (hip_x - 28, hip_y + 12), (hip_x + 28, hip_y + 12),
            (hip_x + 27, hip_y - 60), (hip_x + 12, hip_y - 70),
            (hip_x - 12, hip_y - 70), (hip_x - 27, hip_y - 60),
        ], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [torso_pts], coat_col, cv2.LINE_AA)
        lapel = rot_pts([(hip_x - 12, hip_y - 68), (hip_x + 12, hip_y - 68), (hip_x, hip_y - 36)], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [lapel], coat_hi, cv2.LINE_AA)
        cv2.polylines(img, [torso_pts], True, coat_dark, 2, cv2.LINE_AA)
    elif who == "paul":
        torso_pts = rot_pts([
            (hip_x - 20, hip_y + 8), (hip_x + 20, hip_y + 8),
            (hip_x + 24, hip_y - 60), (hip_x + 10, hip_y - 69),
            (hip_x - 10, hip_y - 69), (hip_x - 24, hip_y - 60),
        ], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [torso_pts], coat_col, cv2.LINE_AA)
        cv2.polylines(img, [torso_pts], True, coat_dark, 2, cv2.LINE_AA)
        shirt = rot_pts([(hip_x - 8, hip_y - 68), (hip_x + 8, hip_y - 68), (hip_x, hip_y - 42)], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [shirt], (232, 236, 240), cv2.LINE_AA)
        tie = rot_pts([(hip_x - 2, hip_y - 66), (hip_x + 2, hip_y - 66), (hip_x, hip_y - 44)], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [tie], (26, 28, 34), cv2.LINE_AA)
    else:
        torso_pts = rot_pts([
            (hip_x - 24, hip_y + 10), (hip_x + 24, hip_y + 10),
            (hip_x + 25, hip_y - 60), (hip_x + 11, hip_y - 69),
            (hip_x - 11, hip_y - 69), (hip_x - 25, hip_y - 60),
        ], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [torso_pts], coat_col, cv2.LINE_AA)
        cv2.polylines(img, [torso_pts], True, coat_dark, 2, cv2.LINE_AA)
        red_center = rot_pts([
            (hip_x - 10, hip_y - 69), (hip_x + 10, hip_y - 69),
            (hip_x + 9, hip_y + 8), (hip_x - 9, hip_y + 8),
        ], hip_x, hip_y, lean_ang)
        cv2.fillPoly(img, [red_center], (42, 46, 205), cv2.LINE_AA)
        cv2.line(img, (int(sh_l[0]) + 10, int(sh_l[1])), (int(hip_x - 9), int(hip_y)), (96, 88, 84), 4, cv2.LINE_AA)
        cv2.line(img, (int(sh_r[0]) - 10, int(sh_r[1])), (int(hip_x + 9), int(hip_y)), (96, 88, 84), 4, cv2.LINE_AA)

    strap_top = sh_l if not is_lefty else sh_r
    strap_bot = rot_pt(hip_x + (14 if not is_lefty else -14), hip_y - 22, hip_x, hip_y, lean_ang)
    cv2.line(img, (int(strap_top[0]), int(strap_top[1])), (int(strap_bot[0]), int(strap_bot[1])), (28, 28, 32), 4, cv2.LINE_AA)

    neck_pt = rot_pt(hip_x, hip_y - 72, hip_x, hip_y, lean_ang)
    head_cx = neck_pt[0] + math.sin(head_nod) * 5.0
    head_cy = neck_pt[1] - 20.0

    cv2.line(img, (int(neck_pt[0]), int(neck_pt[1]) + 4), (int(head_cx), int(head_cy + 12)), skin_col, 11, cv2.LINE_AA)
    if who == "george":
        cv2.line(img, (int(neck_pt[0]), int(neck_pt[1]) + 3), (int(neck_pt[0]), int(neck_pt[1]) - 6), (42, 46, 205), 14, cv2.LINE_AA)

    if who in ("john", "george"):
        hx, hy = int(head_cx), int(head_cy)
        hair_drift = int(round(sway_x * 0.18))
        back_hair = np.array([
            [hx - 20, hy - 8], [hx + 20, hy - 8],
            [hx + 24 + hair_drift, hy + 28], [hx + 12 + hair_drift, hy + 32],
            [hx - 12 + hair_drift, hy + 32], [hx - 24 + hair_drift, hy + 28],
        ], dtype=np.int32)
        cv2.fillPoly(img, [back_hair], hair_col, cv2.LINE_AA)

    hx, hy = int(round(head_cx)), int(round(head_cy))
    cv2.ellipse(img, (hx, hy), (15, 19), math.degrees(head_nod * 0.5), 0, 360, skin_col, -1, cv2.LINE_AA)

    if who == "john":
        cv2.ellipse(img, (hx - 9, hy - 11), (10, 12), 18, 120, 320, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx + 9, hy - 11), (10, 12), -18, 220, 420, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy - 14), (16, 9), 0, 180, 360, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + 14), (10, 6), 0, 0, 180, (52, 84, 124), -1, cv2.LINE_AA)
        cv2.circle(img, (hx - 6, hy - 2), 2, (36, 40, 48), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 6, hy - 2), 2, (36, 40, 48), -1, cv2.LINE_AA)
        cv2.circle(img, (hx - 6, hy - 2), 6, (90, 145, 175), 1, cv2.LINE_AA)
        cv2.circle(img, (hx + 6, hy - 2), 6, (90, 145, 175), 1, cv2.LINE_AA)
        cv2.line(img, (hx - 1, hy - 2), (hx + 1, hy - 2), (90, 145, 175), 1, cv2.LINE_AA)
    elif who == "paul":
        cv2.ellipse(img, (hx, hy - 12), (17, 11), 0, 175, 365, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx - 13, hy - 4), (4, 9), 0, 0, 360, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx + 13, hy - 4), (4, 9), 0, 0, 360, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + 9), (14, 12), 0, 0, 180, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + 5), (9, 3), 0, 0, 360, hair_col, -1, cv2.LINE_AA)
        cv2.circle(img, (hx - 5, hy - 3), 2, (32, 34, 42), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 5, hy - 3), 2, (32, 34, 42), -1, cv2.LINE_AA)
        cv2.line(img, (hx - 8, hy - 7), (hx - 2, hy - 6), hair_col, 2, cv2.LINE_AA)
        cv2.line(img, (hx + 2, hy - 6), (hx + 8, hy - 7), hair_col, 2, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (hx, hy - 12), (17, 11), 0, 175, 365, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + 11), (12, 9), 0, 0, 180, hair_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + 5), (9, 3), 0, 0, 360, hair_col, -1, cv2.LINE_AA)
        cv2.circle(img, (hx - 5, hy - 2), 2, (32, 34, 42), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 5, hy - 2), 2, (32, 34, 42), -1, cv2.LINE_AA)

    cv2.line(img, (hx, hy - 1), (hx + 1, hy + 3), (138, 156, 190), 1, cv2.LINE_AA)
    mouth_h = max(1, int(round(1 + 4.5 * sing_open)))
    if sing_open > 0.15:
        cv2.ellipse(img, (hx, hy + 9), (4, mouth_h), 0, 0, 360, (48, 38, 86), -1, cv2.LINE_AA)
    else:
        cv2.line(img, (hx - 4, hy + 8), (hx + 4, hy + 8), (78, 62, 96), 2, cv2.LINE_AA)

    guitar_cx = hip_x + (12 if not is_lefty else -12) + sway_x * 0.12
    guitar_cy = chest_pt[1] + 24
    draw_guitar_instrument(img, guitar_cx, guitar_cy, guitar_angle, style=guitar_style)

    sleeve_col = coat_col
    if not is_lefty:
        fret_target = rot_pt(guitar_cx - 46 + fret_shift, guitar_cy - 1, guitar_cx, guitar_cy, guitar_angle)
        l_elbow = (sh_l[0] - 11, sh_l[1] + 24)
        cv2.line(img, (int(sh_l[0]), int(sh_l[1])), (int(l_elbow[0]), int(l_elbow[1])), sleeve_col, 12, cv2.LINE_AA)
        cv2.line(img, (int(l_elbow[0]), int(l_elbow[1])), (int(fret_target[0]), int(fret_target[1])), sleeve_col, 10, cv2.LINE_AA)
        cv2.circle(img, (int(fret_target[0]), int(fret_target[1])), 5, skin_col, -1, cv2.LINE_AA)

        strum_target = rot_pt(guitar_cx + 4, guitar_cy + 7 * strum, guitar_cx, guitar_cy, guitar_angle)
        r_elbow = (sh_r[0] + 12, sh_r[1] + 21)
        cv2.line(img, (int(sh_r[0]), int(sh_r[1])), (int(r_elbow[0]), int(r_elbow[1])), sleeve_col, 12, cv2.LINE_AA)
        cv2.line(img, (int(r_elbow[0]), int(r_elbow[1])), (int(strum_target[0]), int(strum_target[1])), sleeve_col, 10, cv2.LINE_AA)
        cv2.circle(img, (int(strum_target[0]), int(strum_target[1])), 5, skin_col, -1, cv2.LINE_AA)
    else:
        fret_target = rot_pt(guitar_cx + 48 + fret_shift, guitar_cy - 1, guitar_cx, guitar_cy, guitar_angle)
        r_elbow = (sh_r[0] + 11, sh_r[1] + 24)
        cv2.line(img, (int(sh_r[0]), int(sh_r[1])), (int(r_elbow[0]), int(r_elbow[1])), sleeve_col, 11, cv2.LINE_AA)
        cv2.line(img, (int(r_elbow[0]), int(r_elbow[1])), (int(fret_target[0]), int(fret_target[1])), sleeve_col, 9, cv2.LINE_AA)
        cv2.circle(img, (int(fret_target[0]), int(fret_target[1])), 5, skin_col, -1, cv2.LINE_AA)

        pluck_target = rot_pt(guitar_cx - 3, guitar_cy + 6 * strum, guitar_cx, guitar_cy, guitar_angle)
        l_elbow = (sh_l[0] - 12, sh_l[1] + 21)
        cv2.line(img, (int(sh_l[0]), int(sh_l[1])), (int(l_elbow[0]), int(l_elbow[1])), sleeve_col, 11, cv2.LINE_AA)
        cv2.line(img, (int(l_elbow[0]), int(l_elbow[1])), (int(pluck_target[0]), int(pluck_target[1])), sleeve_col, 9, cv2.LINE_AA)
        cv2.circle(img, (int(pluck_target[0]), int(pluck_target[1])), 5, skin_col, -1, cv2.LINE_AA)


def draw_ringo_and_drums(img, cx, base_y, u):
    """Draw Ringo Starr in his iconic red raincoat behind his Ludwig drum kit."""
    tau = 2.0 * math.pi
    head_bob = 5.0 * math.sin(tau * 60 * u)
    torso_sway = 5.0 * math.sin(tau * 30 * u)
    l_hit = abs(math.sin(tau * 60 * u))
    r_hit = abs(math.sin(tau * 60 * u + math.pi * 0.5))
    cym_wobble = 0.08 * math.sin(tau * 30 * u)
    kick_pulse = 1.5 * (max(0.0, math.sin(tau * 60 * u)) ** 2)

    rx = int(round(cx + torso_sway))
    ry = int(round(base_y - 78))

    coat_col = (34, 38, 212)
    coat_dark = (22, 24, 155)
    coat_pts = np.array([
        [rx - 26, ry + 24], [rx + 26, ry + 24],
        [rx + 23, ry - 26], [rx + 10, ry - 34],
        [rx - 10, ry - 34], [rx - 23, ry - 26],
    ], dtype=np.int32)
    cv2.fillPoly(img, [coat_pts], coat_col, cv2.LINE_AA)
    cv2.line(img, (rx - 14, ry - 26), (rx - 16, ry + 12), (82, 88, 242), 3, cv2.LINE_AA)
    cv2.line(img, (rx, ry - 30), (rx, ry + 16), coat_dark, 2, cv2.LINE_AA)

    hx = int(round(rx + torso_sway * 0.25))
    hy = int(round(ry - 50 + head_bob))
    skin_col = (174, 196, 230)
    hair_col = (34, 42, 54)
    cv2.line(img, (rx, ry - 30), (hx, hy + 12), skin_col, 10, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy), (14, 17), 0, 0, 360, skin_col, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy - 11), (16, 10), 0, 175, 365, hair_col, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 4), (9, 3), 0, 0, 360, hair_col, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 10), (10, 7), 0, 0, 180, hair_col, -1, cv2.LINE_AA)
    cv2.circle(img, (hx - 5, hy - 2), 2, (32, 34, 42), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 5, hy - 2), 2, (32, 34, 42), -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 7), (4, 2), 0, 0, 180, (70, 58, 95), 2, cv2.LINE_AA)

    sh_l, sh_r = (rx - 22, ry - 22), (rx + 22, ry - 22)
    l_hand = (cx - 26, base_y - 54 - int(18 * l_hit))
    r_hand = (cx + 28, base_y - 56 - int(20 * r_hit))
    for sh, hand in [(sh_l, l_hand), (sh_r, r_hand)]:
        elb = ((sh[0] + hand[0]) // 2 + (-8 if sh == sh_l else 8), (sh[1] + hand[1]) // 2 + 8)
        cv2.line(img, sh, elb, coat_col, 11, cv2.LINE_AA)
        cv2.line(img, elb, hand, coat_col, 9, cv2.LINE_AA)
        cv2.circle(img, hand, 4, skin_col, -1, cv2.LINE_AA)

    l_tip = (cx - 18, base_y - 44 + int(8 * (1.0 - l_hit)))
    r_tip = (cx + 42, base_y - 68 + int(12 * (1.0 - r_hit)))
    cv2.line(img, l_hand, l_tip, (175, 208, 236), 2, cv2.LINE_AA)
    cv2.line(img, r_hand, r_tip, (175, 208, 236), 2, cv2.LINE_AA)

    for sx, sy_top in [(cx - 58, base_y - 102), (cx - 66, base_y - 78), (cx + 58, base_y - 96)]:
        cv2.line(img, (sx, base_y - 4), (sx, sy_top), (175, 182, 190), 2, cv2.LINE_AA)
        cv2.line(img, (sx, base_y - 14), (sx - 10, base_y + 2), (160, 166, 174), 2, cv2.LINE_AA)
        cv2.line(img, (sx, base_y - 14), (sx + 10, base_y + 2), (160, 166, 174), 2, cv2.LINE_AA)

    cv2.rectangle(img, (cx - 42, base_y - 76), (cx - 12, base_y - 48), (105, 148, 188), -1)
    cv2.rectangle(img, (cx - 42, base_y - 76), (cx - 12, base_y - 48), (210, 214, 220), 2)
    cv2.ellipse(img, (cx - 27, base_y - 76), (15, 5), 0, 0, 360, (228, 232, 236), -1, cv2.LINE_AA)

    cv2.rectangle(img, (cx + 28, base_y - 52), (cx + 62, base_y - 8), (105, 148, 188), -1)
    cv2.rectangle(img, (cx + 28, base_y - 52), (cx + 62, base_y - 8), (210, 214, 220), 2)
    cv2.ellipse(img, (cx + 45, base_y - 52), (17, 5), 0, 0, 360, (228, 232, 236), -1, cv2.LINE_AA)

    cv2.rectangle(img, (cx - 38, base_y - 50), (cx - 10, base_y - 36), (185, 190, 198), -1)
    cv2.ellipse(img, (cx - 24, base_y - 50), (14, 4), 0, 0, 360, (236, 238, 242), -1, cv2.LINE_AA)

    c_l1 = rot_pt(cx - 80, base_y - 102, cx - 58, base_y - 102, cym_wobble)
    c_l2 = rot_pt(cx - 36, base_y - 102, cx - 58, base_y - 102, cym_wobble)
    cv2.line(img, (int(c_l1[0]), int(c_l1[1])), (int(c_l2[0]), int(c_l2[1])), (72, 178, 226), 4, cv2.LINE_AA)
    cv2.line(img, (int(c_l1[0]), int(c_l1[1])), (int(c_l2[0]), int(c_l2[1])), (132, 230, 252), 1, cv2.LINE_AA)

    cv2.ellipse(img, (cx - 66, base_y - 78), (16, 4), 0, 0, 360, (78, 184, 230), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx - 66, base_y - 82 - int(2 * l_hit)), (16, 4), 0, 0, 360, (98, 204, 245), -1, cv2.LINE_AA)

    c_r1 = rot_pt(cx + 34, base_y - 96, cx + 58, base_y - 96, -cym_wobble * 1.2)
    c_r2 = rot_pt(cx + 84, base_y - 96, cx + 58, base_y - 96, -cym_wobble * 1.2)
    cv2.line(img, (int(c_r1[0]), int(c_r1[1])), (int(c_r2[0]), int(c_r2[1])), (72, 178, 226), 4, cv2.LINE_AA)
    cv2.line(img, (int(c_r1[0]), int(c_r1[1])), (int(c_r2[0]), int(c_r2[1])), (132, 230, 252), 1, cv2.LINE_AA)

    bd_r = int(round(34 + kick_pulse))
    bd_cy = base_y - 31
    cv2.line(img, (cx - 26, bd_cy + 16), (cx - 36, base_y + 2), (180, 185, 192), 3, cv2.LINE_AA)
    cv2.line(img, (cx + 26, bd_cy + 16), (cx + 36, base_y + 2), (180, 185, 192), 3, cv2.LINE_AA)
    cv2.circle(img, (cx, bd_cy), bd_r + 3, (95, 138, 182), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, bd_cy), bd_r + 3, (215, 220, 226), 2, cv2.LINE_AA)
    cv2.circle(img, (cx, bd_cy), bd_r - 2, (226, 232, 236), -1, cv2.LINE_AA)

    for k in range(8):
        ang = k * math.pi / 4.0
        lx = int(round(cx + (bd_r + 1) * math.cos(ang)))
        ly = int(round(bd_cy + (bd_r + 1) * math.sin(ang)))
        cv2.circle(img, (lx, ly), 2, (240, 244, 248), -1, cv2.LINE_AA)

    cv2.putText(img, "THE", (cx - 10, bd_cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (32, 34, 40), 1, cv2.LINE_AA)
    cv2.putText(img, "BEATLES", (cx - 24, bd_cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (28, 30, 36), 1, cv2.LINE_AA)
    cv2.line(img, (cx - 18, bd_cy + 11), (cx + 18, bd_cy + 11), (55, 58, 66), 1, cv2.LINE_AA)


def draw_music_note(img, cx, cy, scale, alpha_val, kind=0):
    if alpha_val <= 0.02:
        return
    r = int(round(18 * scale))
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(img.shape[1], cx + r), min(img.shape[0], cy + r)
    if x2 <= x1 or y2 <= y1:
        return

    patch = img[y1:y2, x1:x2].copy()
    lcx, lcy = cx - x1, cy - y1
    col = (242, 248, 255)
    head_r = max(3, int(round(4.5 * scale)))
    stem_h = int(round(14 * scale))

    if kind == 0:
        cv2.ellipse(patch, (lcx - 2, lcy + 4), (head_r, int(head_r * 0.72)), -22, 0, 360, col, -1, cv2.LINE_AA)
        cv2.line(patch, (lcx + head_r - 3, lcy + 3), (lcx + head_r - 3, lcy + 3 - stem_h), col, 2, cv2.LINE_AA)
        flag = np.array([[lcx + head_r - 3, lcy + 3 - stem_h],
                         [lcx + head_r + 4, lcy + 6 - stem_h],
                         [lcx + head_r + 2, lcy + 11 - stem_h]], dtype=np.int32)
        cv2.polylines(patch, [flag], False, col, 2, cv2.LINE_AA)
    else:
        d = int(round(6 * scale))
        cv2.ellipse(patch, (lcx - d, lcy + 5), (head_r, int(head_r * 0.7)), -22, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(patch, (lcx + d - 2, lcy + 3), (head_r, int(head_r * 0.7)), -22, 0, 360, col, -1, cv2.LINE_AA)
        s1_x = lcx - d + head_r - 2
        s2_x = lcx + d - 2 + head_r - 2
        cv2.line(patch, (s1_x, lcy + 4), (s1_x, lcy + 4 - stem_h), col, 2, cv2.LINE_AA)
        cv2.line(patch, (s2_x, lcy + 2), (s2_x, lcy + 2 - stem_h), col, 2, cv2.LINE_AA)
        cv2.line(patch, (s1_x, lcy + 4 - stem_h), (s2_x, lcy + 2 - stem_h), col, 3, cv2.LINE_AA)

    img[y1:y2, x1:x2] = cv2.addWeighted(patch, alpha_val, img[y1:y2, x1:x2], 1.0 - alpha_val, 0)


# ==============================================================================
# Scene Assembly & Frame Renderer
# ==============================================================================
def build_scene_assets():
    sky_city = build_static_sky_and_cityscape()
    deck_and_wall, chimney_patches = build_rooftop_stage_layer()

    cloud_specs = [
        (160, 68, [(40, 42, 30, 20), (74, 32, 36, 26), (112, 42, 30, 20), (84, 46, 46, 18)]),
        (210, 82, [(44, 52, 36, 22), (88, 36, 44, 30), (138, 44, 38, 24), (168, 54, 28, 18), (105, 56, 56, 20)]),
        (135, 56, [(32, 36, 24, 16), (64, 26, 32, 22), (98, 36, 26, 16)]),
    ]
    cloud_sprites = [build_cloud_sprite(w, h, puffs) for w, h, puffs in cloud_specs]
    smoke_sprites = build_smoke_sprites((26, 34, 44, 56, 70))

    clouds = [
        {"x0": 90,   "y0": 88,  "laps": 1, "bob": 2, "amp_y": 5, "sprite": 0, "phase": 0.2},
        {"x0": 420,  "y0": 135, "laps": 1, "bob": 3, "amp_y": 4, "sprite": 2, "phase": 1.5},
        {"x0": 710,  "y0": 72,  "laps": 1, "bob": 2, "amp_y": 6, "sprite": 1, "phase": 2.8},
        {"x0": 1080, "y0": 148, "laps": 1, "bob": 2, "amp_y": 4, "sprite": 0, "phase": 4.1},
        {"x0": 260,  "y0": 202, "laps": 2, "bob": 3, "amp_y": 5, "sprite": 2, "phase": 0.9},
        {"x0": 920,  "y0": 188, "laps": 2, "bob": 2, "amp_y": 5, "sprite": 1, "phase": 3.3},
    ]

    birds = []
    for k in range(5):
        row_off = abs(k - 2)
        birds.append({
            "x0": 140 - row_off * 24,
            "y0": 115 + (k - 2) * 14,
            "laps": 2, "amp_y": 7, "bob": 4, "flaps": 42, "glide": 3,
            "scale": 0.72, "phase": k * 0.45, "color": (56, 62, 78),
        })
    solo_specs = [
        (520,  165, 2, 10, 3, 38, 2, 0.95, 1.1, (44, 48, 62)),
        (860,  95,  3, 12, 4, 48, 3, 0.85, 2.4, (48, 52, 68)),
        (1140, 210, 2, 8,  3, 36, 2, 1.05, 0.3, (40, 44, 58)),
        (310,  245, 2, 9,  2, 40, 3, 0.80, 3.8, (54, 58, 74)),
        (730,  228, 1, 7,  3, 32, 2, 0.65, 1.9, (64, 68, 82)),
        (1010, 130, 2, 11, 3, 44, 2, 0.92, 4.7, (46, 50, 64)),
    ]
    for x0, y0, laps, ay, bob, fl, gl, sc, ph, col in solo_specs:
        birds.append({
            "x0": x0, "y0": y0, "laps": laps, "amp_y": ay, "bob": bob,
            "flaps": fl, "glide": gl, "scale": sc, "phase": ph, "color": col
        })

    rng = np.random.default_rng(19690130)
    motes = [
        {
            "cx": float(rng.integers(80, WIDTH - 80)),
            "cy": float(rng.integers(140, 580)),
            "rx": float(rng.uniform(10, 26)),
            "ry": float(rng.uniform(6, 16)),
            "cycles": int(rng.integers(2, 5)),
            "phase": float(rng.uniform(0, 2 * math.pi)),
            "r": int(rng.integers(1, 3)),
        }
        for _ in range(28)
    ]

    leaves = [
        {"x0": 150, "y0": 265, "laps": 2, "bob": 4, "amp_y": 24, "phase": 0.4, "col": (56, 148, 82)},
        {"x0": 620, "y0": 310, "laps": 2, "bob": 3, "amp_y": 20, "phase": 2.1, "col": (66, 162, 115)},
        {"x0": 980, "y0": 250, "laps": 2, "bob": 5, "amp_y": 22, "phase": 4.2, "col": (52, 138, 168)},
    ]

    notes = [
        {"x": 360, "y": 412, "cycles": 6, "phase": 0.00, "kind": 0, "scale": 1.0},
        {"x": 405, "y": 424, "cycles": 6, "phase": 0.50, "kind": 1, "scale": 0.9},
        {"x": 550, "y": 416, "cycles": 6, "phase": 0.20, "kind": 1, "scale": 1.05},
        {"x": 595, "y": 428, "cycles": 6, "phase": 0.72, "kind": 0, "scale": 0.9},
        {"x": 740, "y": 400, "cycles": 6, "phase": 0.35, "kind": 0, "scale": 1.0},
        {"x": 902, "y": 416, "cycles": 6, "phase": 0.12, "kind": 1, "scale": 1.0},
        {"x": 946, "y": 426, "cycles": 6, "phase": 0.62, "kind": 0, "scale": 0.9},
    ]

    return {
        "sky_city": sky_city,
        "deck_and_wall": deck_and_wall,
        "chimney_patches": chimney_patches,
        "cloud_sprites": cloud_sprites,
        "smoke_sprites": smoke_sprites,
        "clouds": clouds,
        "birds": birds,
        "motes": motes,
        "leaves": leaves,
        "notes": notes,
    }


def render_frame(u, assets):
    """Render one frame at normalized loop parameter u in [0, 1)."""
    tau = 2.0 * math.pi
    frame = assets["sky_city"].copy()

    # 1. Drifting Clouds
    cloud_wrap = WIDTH + 320
    for c in assets["clouds"]:
        cx = ((c["x0"] + c["laps"] * cloud_wrap * u) % cloud_wrap) - 160.0
        cy = c["y0"] + c["amp_y"] * math.sin(tau * c["bob"] * u + c["phase"])
        sbgr, sa = assets["cloud_sprites"][c["sprite"]]
        blend_sprite(frame, sbgr, sa, cx, cy)

    # 2. Flying Birds
    bird_wrap = WIDTH + 180
    for b in assets["birds"]:
        bx = ((b["x0"] + b["laps"] * bird_wrap * u) % bird_wrap) - 90.0
        by = b["y0"] + b["amp_y"] * math.sin(tau * b["bob"] * u + b["phase"])
        glide_factor = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(tau * b["glide"] * u + b["phase"]))
        wing_ang = glide_factor * math.sin(tau * b["flaps"] * u + b["phase"])
        tilt = 0.08 * math.cos(tau * b["bob"] * u + b["phase"])
        draw_bird(frame, bx, by, b["scale"], wing_ang, tilt=tilt, color=b["color"])

    # 3. Swaying Lush Trees behind parapet wall
    trees = [
        (110,  470, 275, 195, 1.0, 0.0),
        (248,  472, 225, 175, 0.85, 0.9),
        (365,  474, 175, 145, 0.70, 1.8),
        (600,  474, 165, 140, 0.68, 2.7),
        (815,  474, 178, 150, 0.72, 3.5),
        (985,  472, 232, 180, 0.88, 1.4),
        (1140, 470, 285, 200, 1.0, 2.3),
    ]
    for idx, (tx, ty, th, tw, sw_k, ph) in enumerate(trees):
        sway = (7.5 * math.sin(tau * 4 * u + ph) + 2.8 * math.sin(tau * 9 * u + ph * 1.5)) * sw_k
        draw_swaying_tree(frame, tx, ty, th, tw, sway, seed=idx)

    # Drifting breeze leaves
    leaf_wrap = WIDTH + 100
    for lf in assets["leaves"]:
        lx = int(round(((lf["x0"] + lf["laps"] * leaf_wrap * u) % leaf_wrap) - 50.0))
        ly = int(round(lf["y0"] + lf["amp_y"] * math.sin(tau * lf["bob"] * u + lf["phase"])))
        ang = math.degrees(0.6 * math.sin(tau * 12 * u + lf["phase"]))
        cv2.ellipse(frame, (lx, ly), (5, 2), ang, 0, 360, lf["col"], -1, cv2.LINE_AA)

    # 4. Rooftop Parapet Wall, Wooden Stage Deck & Side Brick Chimneys
    frame[452:720] = assets["deck_and_wall"]
    for py1, py2, px1, px2, patch, pmask in assets["chimney_patches"]:
        roi = frame[py1:py2, px1:px2]
        roi[pmask] = patch[pmask]

    # 5. Seamless Curling Chimney Smoke
    smoke_sprites = assets["smoke_sprites"]
    n_smoke_sizes = len(smoke_sprites)
    for pot_x, pot_y, ph in [(1216, 233, 0.0), (1254, 233, 0.45), (64, 243, 0.25)]:
        n_puffs = 8
        for j in range(n_puffs):
            p = (u * 5.0 + j / n_puffs + ph) % 1.0
            sx = pot_x + p * 68.0 + 9.0 * math.sin(tau * p * 2.0 + ph)
            sy = pot_y - p * 115.0
            s_idx = min(n_smoke_sizes - 1, int(p * n_smoke_sizes))
            sb, sa = smoke_sprites[s_idx]
            blend_sprite(frame, sb, sa, sx, sy, alpha_mul=0.36 * math.sin(math.pi * p))

    # 6. Vintage VOX Amps on Rooftop Stage
    amp_pulse = 0.5 + 0.5 * math.sin(tau * 30 * u)
    draw_vox_amp(frame, 195, 582, scale=1.08, pulse=amp_pulse)
    draw_vox_amp(frame, 1085, 582, scale=1.05, pulse=amp_pulse)

    # 7. Ringo Starr & Ludwig Drum Kit (upstage center on Persian rug)
    draw_ringo_and_drums(frame, 740, 584, u)

    # 8. Standing Beatles (John, Paul, George) & Boom Mic Stands
    draw_standing_beatle(frame, "john", 345, 656, u)
    draw_boom_mic_stand(frame, 396, 666, 502, 366, 474)

    draw_standing_beatle(frame, "paul", 535, 662, u)
    draw_boom_mic_stand(frame, 484, 672, 506, 514, 478)

    draw_standing_beatle(frame, "george", 930, 656, u)
    draw_boom_mic_stand(frame, 982, 666, 502, 950, 474)

    # 9. Floating Sunlit Dust Motes & Subtle Rising Musical Notes
    for m in assets["motes"]:
        mx = int(round(m["cx"] + m["rx"] * math.cos(tau * m["cycles"] * u + m["phase"])))
        my = int(round(m["cy"] + m["ry"] * math.sin(tau * m["cycles"] * u + m["phase"])))
        cv2.circle(frame, (mx, my), m["r"], (215, 245, 255), -1, cv2.LINE_AA)

    for n in assets["notes"]:
        p = (u * n["cycles"] + n["phase"]) % 1.0
        nx = int(round(n["x"] + 12.0 * math.sin(tau * p)))
        ny = int(round(n["y"] - p * 85.0))
        na = 0.68 * math.sin(math.pi * p)
        draw_music_note(frame, nx, ny, n["scale"], na, kind=n["kind"])

    return frame


def main():
    t0 = time.time()
    print("Building scene assets...")
    assets = build_scene_assets()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_FILE, fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {OUTPUT_FILE}")

    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION_SEC}s @ {FPS} FPS) -> {OUTPUT_FILE}")
    first_frame = None
    last_frame = None

    for i in range(TOTAL_FRAMES):
        # Exact u = 0.0 on first & last frame ensures pixel-identical start/end frames!
        u = 0.0 if i == TOTAL_FRAMES - 1 else i / (TOTAL_FRAMES - 1)
        frame = render_frame(u, assets)
        writer.write(frame)

        if i == 0:
            first_frame = frame.copy()
        elif i == TOTAL_FRAMES - 1:
            last_frame = frame.copy()

        if (i + 1) % 150 == 0 or i == TOTAL_FRAMES - 1:
            elapsed = time.time() - t0
            print(f"  Frame {i + 1}/{TOTAL_FRAMES} ({100.0 * (i + 1) / TOTAL_FRAMES:.1f}%) - {elapsed:.1f}s elapsed")

    writer.release()
    identical = np.array_equal(first_frame, last_frame)
    print(f"Done in {time.time() - t0:.2f}s! First & last frame pixel-identical: {identical}")


if __name__ == "__main__":
    main()