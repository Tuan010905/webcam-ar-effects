# -*- coding: utf-8 -*-
"""Lông vẽ từng sợi: vải lông mặt, tai, mắt mèo, đuôi. Sprite BGRA premultiplied."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .art import Layer, bgr, grid, ss

f32 = np.float32
MESH = np.load(os.path.join(os.path.dirname(__file__), "facemesh.npy"))     # lưới mặt chuẩn (bề rộng mặt = 1)
FN, FX, FY = 440, 1.0, 1.1                # px / đơn vị, nửa rộng, nửa cao của vải mặt
CY = .08                                  # tâm mặt


@dataclass(frozen=True)
class Breed:
    name: str
    kind: str
    base: tuple
    light: tuple
    dark: tuple
    nose: tuple
    inner: tuple
    iris: tuple           # ((ngoài, trong) trái, phải)
    hair: tuple
    dye: float
    glow: tuple


G = ((150, 170, 60), (222, 196, 70))
BREEDS = (
    Breed("MÈO VẰN CAM", "tabby", (214, 138, 70), (252, 232, 206), (150, 78, 30), (214, 122, 112), (236, 172, 156),
          (((120, 150, 50), (226, 190, 70)),) * 2, (176, 98, 44), .62, (255, 190, 110)),
    Breed("MÈO TAM THỂ", "calico", (246, 238, 226), (255, 252, 246), (58, 48, 46), (226, 140, 138), (240, 182, 170),
          (((104, 140, 60), (200, 208, 96)),) * 2, (120, 72, 40), .40, (255, 214, 170)),
    Breed("MÈO XÁM ANH", "plain", (132, 138, 150), (184, 188, 198), (84, 88, 100), (92, 88, 100), (176, 150, 156),
          (((196, 110, 24), (252, 190, 60)),) * 2, (134, 140, 154), .60, (190, 210, 255)),
    Breed("MÈO MUN", "plain", (44, 42, 48), (84, 80, 90), (18, 17, 20), (48, 40, 44), (104, 76, 84),
          (((120, 150, 30), (226, 226, 60)),) * 2, (26, 25, 30), .30, (210, 230, 110)),
    Breed("MÈO XIÊM", "siamese", (236, 220, 196), (252, 244, 230), (92, 66, 54), (76, 54, 50), (176, 136, 128),
          (((36, 92, 190), (128, 200, 255)),) * 2, (112, 80, 62), .45, (150, 205, 255)),
    Breed("MÈO TUYẾT HAI MÀU MẮT", "plain", (240, 240, 244), (255, 255, 255), (196, 198, 210), (236, 158, 166),
          (246, 190, 194), (((30, 110, 200), (140, 214, 255)), ((190, 120, 20), (250, 200, 70))), (222, 222, 232), .72,
          (205, 225, 255)),
)


CACHE = os.path.join(os.path.dirname(__file__), "cache")


def stored(fn):
    """Lưu kết quả vẽ lông ra đĩa (xoá thư mục mochi/cache để vẽ lại)."""
    @lru_cache(None)
    def wrap(*a):
        path = os.path.join(CACHE, "_".join([fn.__name__, *map(str, a)]) + ".npz")
        try:
            with np.load(path) as z:
                r = [z[k] for k in z.files]
        except Exception:
            r = fn(*a)
            r = list(r) if isinstance(r, tuple) else [r]
            os.makedirs(CACHE, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, *r)
            os.replace(tmp, path)
        return tuple(r) if len(r) > 1 else r[0]
    return wrap


def vnoise(x, y, scale, seed):
    r = np.random.default_rng(seed).random((48, 48)).astype(f32)
    n = len(x)
    m = -(-n // 256) * 256                                   # xếp thành lưới (giới hạn của remap)
    g = lambda v: np.pad(((v * scale) % 47).astype(f32), (0, m - n)).reshape(-1, 256)
    return cv2.remap(r, g(x), g(y), cv2.INTER_CUBIC).ravel()[:n]


def coat_color(b: Breed, x, y, rng):
    """Màu lông (RGB) tại vị trí gốc sợi trên mặt."""
    n = len(x)
    col = np.tile(np.array(b.base, f32), (n, 1))
    L, D = np.array(b.light, f32), np.array(b.dark, f32)
    ax = np.abs(x)

    def blend(to, a):
        nonlocal col
        col = col + (to - col) * np.clip(a, 0, 1)[:, None]

    w = (vnoise(x + 3, y + 3, 9, 2) - .5) * .10
    if b.kind == "tabby":
        blend(L, ss(.18, .40, y + w) * ss(.60, .36, ax + w))                      # cằm, mõm sáng
        blend(L, .5 * ss(.10, .30, y + w) * ss(.30, .5, ax))
        for c, sl in ((0, 0), (.13, .16), (.27, .34)):                            # chữ M trên trán
            blend(D, .85 * ss(.034, .014, np.abs(ax - c - sl * (-.42 - y) + w * .5)) * ss(-.36, -.44, y))
        for k in range(4):                                                        # vằn má
            blend(D, .75 * ss(.038, .016, np.abs(y - (-.08 + k * .15) - .25 * (ax - .4) + w)) * ss(.36, .44, ax))
    elif b.kind == "calico":
        blend(np.array((206, 120, 52), f32), ss(.02, -.02, x + .10 + w * 2 + .05 * np.sin(y * 9)) * ss(.16, .04, y + w * 2))
        blend(D, ss(-.02, .02, x - .12 - w * 2) * ss(-.08, -.20, y + w * 3 - .1 * x))
        blend(D, ss(.02, -.02, np.hypot(x - .50, y - .30) - .15 - w))
        blend(L, ss(.16, .08, ax + w) * ss(-.65, -.2, y) * .9)
    elif b.kind == "siamese":
        blend(D, .95 * ss(.62, .30, np.hypot(x * 1.15, y - .10) + w))
        blend(D * 1.2, .45 * ss(-.40, -.62, y + w))
    else:
        blend(L, .55 * ss(.25, .6, y + w) + .25 * ss(.40, .55, ax))
        blend(D, .35 * ss(-.35, -.7, y + w) * ss(.10, .0, np.abs(ax - .16) + w))
    col *= rng.normal(1, .075, (n, 1)).astype(f32)
    col += rng.normal(0, 3, (n, 3)).astype(f32)
    return np.clip(col, 0, 255)


def strands(img, root, ang, length, cols, rng, curl=.25, thick=2, tip=1.16, base=.62):
    """Vẽ sợi lông vuốt nhọn: gốc tối, ngọn sáng."""
    a2 = ang + rng.normal(0, curl, len(ang))
    d1 = np.stack([np.cos(ang), np.sin(ang)], 1)
    d2 = np.stack([np.cos(a2), np.sin(a2)], 1)
    u = np.array([0, .25, .5, .75, 1.0])
    P = root[:, None] + (d1[:, None] * u[None, :, None] + (d2 - d1)[:, None] * (u ** 2)[None, :, None]) * length[:, None, None]
    Q = np.round(P * 16).astype(int)
    for k in range(len(root)):
        c = cols[k][::-1]
        for j in range(4):
            g = base + (tip - base) * ((j + .5) / 4)
            cc = np.clip(c * g, 0, 255)
            th = thick if j < 2 else max(1, thick - 1)
            cv2.line(img, (int(Q[k, j, 0]), int(Q[k, j, 1])), (int(Q[k, j + 1, 0]), int(Q[k, j + 1, 1])),
                     (float(cc[0]), float(cc[1]), float(cc[2]), 255.), th, cv2.LINE_AA, 4)


def edge_dist(x, y):
    """0 ở tâm mặt, 1 đúng đường viền mặt."""
    yy = y - .04
    return np.hypot(x / .50, yy / np.where(yy < 0, .62, .62))


@stored
def face_fur(i: int, lvl: int = 0):
    """-> (BGRA lông, bản đồ trễ 0..1 để lông mọc dần)."""
    b = BREEDS[i]
    rng = np.random.default_rng(40 + i)
    k = 1.5
    W, H = int(FN * 2 * FX * k), int(FN * 2 * FY * k)
    img = np.zeros((H, W, 4), np.uint8)
    x = rng.uniform(-.66, .66, 34000).astype(f32)
    y = rng.uniform(-.72, .80, 34000).astype(f32)
    e = edge_dist(x, y)
    cheek = ss(-.10, .20, y)
    inner = .80 + .05 * cheek + .04 * vnoise(x + 2, y + 2, 14, 5)      # ranh giới lông / da
    brow = ss(-.40, -.50, y) * ss(.44, .30, np.abs(x))                  # trán: lông xuống gần chân mày
    inner = inner - .07 * brow
    chin = ss(.26, .10, np.abs(x)) * ss(.40, .55, y)                    # chừa cằm và hàm để còn là mặt mình
    inner = inner + (.10, .035, -.03)[lvl] + chin * (.42, .22, .0)[lvl] + (.05, .02, 0)[lvl] * ss(.30, .55, y)
    widow = ss(.075, .02, np.abs(x)) * ss(-.34, -.42, y)                # chóp giữa trán
    inner = inner - (.05, .10, .13)[lvl] * widow
    p = np.clip((e - inner + .05) / .22, 0, 1)
    keep = (rng.random(len(x)) < p ** 1.5 * 1.1) & (e < 1.10)
    x, y, e, p = x[keep], y[keep], e[keep], p[keep]
    vx, vy = x, y - CY
    ang = np.arctan2(vy * .95 + .10 * ss(0, .5, y) - .12 * ss(-.2, -.6, y), vx)
    ang = ang + rng.normal(0, .20, len(x))
    L = (.022 + .105 * p) * (1 + .85 * ss(.30, .46, np.abs(x)) * ss(-.12, .12, y) * ss(.62, .30, y))   # ria má dài
    L = L * np.where(y < -.42, 1.25, 1) * rng.uniform(.65, 1.2, len(x))
    col = coat_color(b, x, y, rng)
    order = np.argsort(-e + rng.normal(0, .03, len(e)))
    root = np.stack([(x + FX) * FN * k, (y + FY) * FN * k], 1)
    # lớp lông tơ lót
    gx, gy = np.meshgrid((np.arange(W) + .5) / (FN * k) - FX, (np.arange(H) + .5) / (FN * k) - FY)
    ge = edge_dist(gx, gy)
    a = ss(.90, 1.0, ge) * ss(1.05, .99, ge) * (.45, .55, .62)[lvl]
    a = a * (1 - (.95, .6, 0)[lvl] * ss(.34, .14, np.abs(gx)) * ss(.34, .52, gy))
    sm = (np.linspace(0, W - 1, 120).astype(int), np.linspace(0, H - 1, 132).astype(int))
    cx, cy = gx[np.ix_(sm[1], sm[0])], gy[np.ix_(sm[1], sm[0])]
    uc = coat_color(b, cx.ravel().astype(f32), cy.ravel().astype(f32), rng).reshape(132, 120, 3)
    uc = cv2.resize(cv2.GaussianBlur(uc, (0, 0), 1.2), (W, H))[..., ::-1] * .62
    img[..., :3] = uc * a[..., None]
    img[..., 3] = a * 255
    strands(img, root[order], ang[order], L[order] * FN * k, col[order], rng)
    out = cv2.resize(img, (int(FN * 2 * FX), int(FN * 2 * FY)), interpolation=cv2.INTER_AREA)
    h, w = out.shape[:2]
    gx, gy = np.meshgrid((np.arange(w) + .5) / FN - FX, (np.arange(h) + .5) / FN - FY)
    ge = edge_dist(gx, gy)
    nz = cv2.resize(np.random.default_rng(1).random((h // 9, w // 9)).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
    delay = np.clip((1.12 - ge) * 1.5, 0, .75) + .25 * np.clip(nz, 0, 1)
    return out, np.round(delay * 255).astype(np.uint8)


@stored
def face_paint(i: int):
    """Mũi mèo, rãnh mũi, chấm ria, kẻ mắt, má hồng (bám da, giữ nét mặt thật)."""
    b = BREEDS[i]
    k = 2
    W, H = int(FN * 2 * FX * k), int(FN * 2 * FY * k)
    x, y = np.meshgrid(((np.arange(W) + .5) / (FN * k) - FX).astype(f32), ((np.arange(H) + .5) / (FN * k) - FY).astype(f32))
    L = Layer(H, W)
    for s in (-1, 1):                                                              # má ửng nhẹ
        L.over((128, 110, 240), np.exp(-((x - s * .30) / .11) ** 2 - ((y - .06) / .07) ** 2) * .20)
    L.over(bgr(b.light), np.exp(-(((np.abs(x) - .085) / .085) ** 2 + ((y - .145) / .055) ** 2) ** 1.4) * (.34 if b.kind != "siamese" else .0))
    nose = bgr(b.nose)
    ax = np.abs(x)
    top = -.045 - .012 * np.cos(x * 22)                                            # tam giác bo tròn
    half = np.interp(y, [-.07, -.04, .0, .03, .055, .08], [.0, .085, .105, .082, .045, .0]).astype(f32)
    d = half - ax
    m = ss(-.004, .022, d) * ss(top - .012, top + .014, y)
    L.over(nose * .45, ss(-.03, .0, d) * ss(-.065, -.03, y) * ss(.09, .06, y) * .22)
    t = ss(-.06, .07, y)[..., None]
    L.over(np.clip(nose * (1.10 - .34 * t), 0, 255), m * .86)
    for s in (-1, 1):
        L.over(nose * .22, np.exp(-(((x - s * .052) / .022) ** 2 + ((y - .035 + s * 0) / .012) ** 2)) * m * .75)
    L.over((255, 255, 255), np.exp(-(((x + .012) / .040) ** 2 + ((y + .030) / .010) ** 2)) * m * .42)
    L.over(nose * .30, ss(.0075, .002, ax) * ss(.055, .075, y) * ss(.19, .15, y) * .75)                   # rãnh
    sm = np.abs(y - (.178 - .16 * ax + 1.15 * ax * ax + .0)) - .0015
    L.over(nose * .30, ss(.006, .001, sm) * ss(.115, .05, ax) * .45)
    dots = [(.13, .105), (.175, .098), (.22, .10), (.145, .14), (.19, .138), (.16, .172), (.205, .17)]
    for s in (-1, 1):
        for dx, dy in dots:
            L.over(bgr(b.dark) * .6, np.exp(-(np.hypot(x - s * dx, y - dy) / .0075) ** 2) * .75)
    # kẻ mắt mèo: ôm mi trên, đuôi xếch; đường trong chảy xuống mũi
    for s in (-1, 1):
        X = x * s
        pts = np.array([[.118, -.212], [.135, -.232], [.175, -.258], [.228, -.268], [.285, -.258], [.330, -.234], [.385, -.270]], f32)
        a8 = np.zeros((H, W), np.uint8)
        q = np.stack([(pts[:, 0] * s + FX) * FN * k, (pts[:, 1] + FY) * FN * k], 1)
        for j, th in enumerate((3, 4, 5, 6, 8, 5)):
            cv2.line(a8, tuple((q[j] * 16).astype(int)), tuple((q[j + 1] * 16).astype(int)), 255, th, cv2.LINE_AA, 4)
        L.over((16, 12, 14), cv2.GaussianBlur(a8, (0, 0), 1.6).astype(f32) / 255 * .80)
        lo = np.array([[.330, -.232], [.275, -.205], [.215, -.200], [.150, -.208], [.112, -.196]], f32)
        a8[:] = 0
        q = np.stack([(lo[:, 0] * s + FX) * FN * k, (lo[:, 1] + FY) * FN * k], 1)
        cv2.polylines(a8, [(q * 16).astype(np.int32)], False, 255, 3, cv2.LINE_AA, 4)
        L.over((16, 12, 14), cv2.GaussianBlur(a8, (0, 0), 1.8).astype(f32) / 255 * .42)
    return L.out((W // k, H // k))


@stored
def cat_ear(i: int, side: int):
    """Tai thật: lông ngoài, da hồng trong, túm lông dài. Gốc ở cạnh dưới, mờ dần vào tóc."""
    b = BREEDS[i]
    rng = np.random.default_rng(90 + i * 2 + (side > 0))
    W, H = 900, 940
    img = np.zeros((H, W, 4), np.uint8)
    base, lt, dk = (np.array(v, f32) for v in (b.base, b.light, b.dark))
    if b.kind == "calico":
        base = np.array((204, 118, 52), f32) if side < 0 else dk * 1.1
        dk = base * .62
    if b.kind == "siamese":
        base, dk = dk * 1.05, dk * .7
    tip = np.array([450 + 70 * side, 70.])
    bl, br = np.array([110., 900.]), np.array([790., 900.])
    if side < 0:
        cl, cr = np.array([150., 420.]), np.array([650., 380.])
    else:
        cl, cr = np.array([250., 380.]), np.array([750., 420.])

    def bez(a, c, d, t):
        t = t[:, None]
        return (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * d

    t = np.linspace(0, 1, 60)
    le, ri = bez(bl, cl, tip, t), bez(br, cr, tip, t)
    poly = np.vstack([le, ri[::-1]])
    # hình nền tai
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 255, cv2.LINE_AA)
    img[..., :3] = (dk[::-1] * .7 * (m[..., None] / 255.)).astype(np.uint8)
    img[..., 3] = m
    # lông ngoài mọc từ gốc lên chóp, viền tràn ra ngoài
    n = 9000
    v = rng.beta(1, 1.15, n)
    u = rng.uniform(0, 1, n)
    li, rp = bez(bl, cl, tip, v), bez(br, cr, tip, v)
    root = li + (rp - li) * u[:, None]
    up = math.pi * 1.5
    ang = up + (u - .5) * (1.1 - .5 * v) + rng.normal(0, .16, n) + .16 * side * v
    ln = rng.uniform(34, 74, n) * (1 - .35 * v)
    edge = np.minimum(u, 1 - u)
    colr = base + (dk - base) * (ss(.5, 1.0, v) * .45)[:, None]
    colr = colr + (lt - colr) * (ss(.10, .0, edge) * .30)[:, None]
    if b.kind == "tabby":
        colr = colr + (dk - colr) * (.55 * ss(.6, .9, np.sin(v * 22 + u * 3)))[:, None]
    colr = np.clip(colr * rng.normal(1, .10, (n, 1)), 0, 255)
    o = np.argsort(-v)[::-1]
    strands(img, root[o], ang[o], ln[o], colr[o], rng, .2, 3)
    # lòng tai
    ctr = np.array([(bl[0] + br[0]) / 2 + 20 * side, 900.])
    inn = (poly - ctr) * np.array([.66, .80]) + ctr + np.array([0, 18.])
    mi = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mi, [inn.astype(np.int32)], 255, cv2.LINE_AA)
    dist = cv2.distanceTransform((mi > 128).astype(np.uint8), cv2.DIST_L2, 5)
    a = cv2.GaussianBlur(mi, (0, 0), 5).astype(f32) / 255
    yy = np.mgrid[0:H, 0:W][0].astype(f32)
    xx = np.mgrid[0:H, 0:W][1].astype(f32)
    depth = ss(0, 130, dist)
    pink = np.array(b.inner, f32)[::-1]
    c3 = pink * (1.06 - .42 * depth * ss(250, 800, yy))[..., None]
    vein = np.abs(np.sin(xx * .022 + yy * .010 + 2 * np.sin(yy * .012)))
    c3 = c3 * (1 - .10 * ss(.06, .0, vein) * depth)[..., None]
    c3 = np.clip(c3, 0, 255)
    img[..., :3] = (img[..., :3] * (1 - a[..., None]) + c3 * a[..., None]).astype(np.uint8)
    img[..., 3] = np.maximum(img[..., 3], (a * 255).astype(np.uint8))
    # lông mảnh che mép trong
    for E, s in ((inn[:60], 1), (inn[60:][::-1], -1)):
        n2 = 800
        q = rng.uniform(0, .97, n2)
        r0 = np.stack([np.interp(q, t, E[:, 0]), np.interp(q, t, E[:, 1])], 1) + rng.normal(0, 7, (n2, 2))
        an = up + s * rng.uniform(.10, .55, n2)
        cc = (base + (lt - base) * .45) * rng.normal(1, .09, (n2, 1))
        strands(img, r0, an, rng.uniform(40, 95, n2), np.clip(cc, 0, 255), rng, .3, 2)
    # túm lông dài trắng từ mép trong phía mặt
    n3 = 620
    inner_side = -side
    E = inn[:60] if inner_side < 0 else inn[60:][::-1]
    q = rng.beta(1.1, 1.7, n3) * .72
    r0 = np.stack([np.interp(q, t, E[:, 0]), np.interp(q, t, E[:, 1])], 1) + rng.normal(0, 9, (n3, 2))
    an = up + (-inner_side) * rng.uniform(.30, .85, n3)
    cc = np.clip((lt * .85 + base * .15) * rng.normal(1, .06, (n3, 1)), 0, 255)
    strands(img, r0, an, rng.uniform(110, 270, n3) * (1 - q * .6), cc, rng, .35, 2, 1.1, .8)
    # gốc tan vào tóc theo từng sợi
    nz = cv2.resize(rng.random((24, 130)).astype(f32), (W, H), interpolation=cv2.INTER_LINEAR)
    fade = ss(935, 730, yy + (nz - .5) * 190)
    out = (img.astype(f32) * fade[..., None]).astype(np.uint8)
    return cv2.resize(out, (300, int(300 * H / W)), interpolation=cv2.INTER_AREA)


N_PUP = 7


@lru_cache(None)
def cat_iris(i: int, side: int, pup: int):
    b = BREEDS[i]
    outer, inner = b.iris[side]
    n = 512
    x, y = grid(n, 1.0)
    r, a = np.hypot(x, y), np.arctan2(y, x)
    L = Layer(n, n)
    rng = np.random.default_rng(5)
    fib = np.interp((a + math.pi) / (2 * math.pi), np.linspace(0, 1, 240), np.convolve(rng.random(240), [.25, .5, .25], "same"))
    t = ss(.22, .92, r + (fib - .5) * .30)[..., None]
    c = bgr(inner) * (1 - t) + bgr(outer) * t
    c = c * (.80 + .42 * fib)[..., None]
    c = c * (1 - .62 * ss(.80, 1.0, r))[..., None]
    c = c * (.82 + .30 * ss(-.5, .7, y))[..., None]                 # phần dưới bắt sáng
    L.over(np.clip(c * 1.12, 0, 255), ss(1.0, .93, r))
    w = .07 + .55 * pup / (N_PUP - 1)                               # khe mảnh -> tròn
    px = w * np.clip(1 - np.abs(y / .84) ** 1.7, 0, 1)
    L.over((8, 8, 10), ss(.025, -.025, np.abs(x) - px))
    return L.out((128, 128))


# ---------------------------------------------------------------- đuôi từng sợi (vẽ trực tiếp)
class Tail:
    N = 3000

    def __init__(self):
        rng = np.random.default_rng(12)
        self.u = np.sort(rng.random(self.N))                        # 0 gốc .. 1 chóp
        self.v = rng.uniform(-1, 1, self.N)
        self.l = rng.uniform(.6, 1.15, self.N)
        self.j = rng.normal(0, .20, self.N)
        self.k = rng.normal(1, .10, self.N)
        self.cache = {}

    def colors(self, i):
        if i not in self.cache:
            b = BREEDS[i]
            base, lt, dk = (np.array(v, f32) for v in (b.base, b.light, b.dark))
            c = np.tile(base, (self.N, 1))
            if b.kind == "tabby":
                c += (dk - c) * (ss(-.1, .4, np.sin(self.u * 34)) * .85)[:, None]
                c += (dk - c) * ss(.88, .96, self.u)[:, None]
            elif b.kind == "calico":
                c += (np.array((204, 118, 52), f32) - c) * ss(.25, .32, self.u)[:, None]
                c += (dk - c) * ss(.62, .70, self.u)[:, None]
            elif b.kind == "siamese":
                c += (dk - c) * ss(.0, .4, self.u)[:, None]
            else:
                c += (lt - c) * (ss(.80, 1, self.u) * .5)[:, None]
            sh = .74 + .34 * ss(.9, -.8, self.v)                     # sáng từ bên trái
            c = np.clip(c * (sh * self.k)[:, None], 0, 255)
            self.cache[i] = c
        return self.cache[i]

    def draw(self, dst, i, base, scale, t, side, grow, gain, wag):
        n = 48
        uu = np.linspace(0, 1, n)
        bend = side * (.45 - 2.2 * uu + 3.3 * uu ** 3)
        sway = side * wag * uu * np.sin(t * 2.1 - uu * 2.8) * .75
        ang = -math.pi / 2 + side * .12 + bend * .80 + sway
        step = scale * 2.1 * grow / n
        P = np.array(base) + np.cumsum(np.stack([np.cos(ang), np.sin(ang)], 1) * step, 0)
        f = self.u * (n - 1)
        ip = lambda a: np.interp(f, np.arange(n), a)
        c, a = np.stack([ip(P[:, 0]), ip(P[:, 1])], 1), ip(ang)
        rad = scale * (.10 + .07 * np.sin(np.pi * np.clip(self.u * .92 + .05, 0, 1))) * (.4 + .6 * grow)
        rad = rad * np.where(self.u > .9, np.sqrt(np.clip((1.02 - self.u) / .12, .04, 1)), 1)
        nrm = np.stack([-np.sin(a), np.cos(a)], 1)
        root = c + nrm * (self.v * rad * .70)[:, None]
        d = a + self.v * .62 + self.j
        tip = root + np.stack([np.cos(d), np.sin(d)], 1) * (scale * .17 * self.l * (.4 + .6 * grow))[:, None]
        mid = (root + tip) / 2
        col = self.colors(i)[:, ::-1] * np.asarray(gain, f32)
        # lõi
        core = np.clip(col[::63] * .62, 0, 255)
        ci, rr = c[::63], rad[::63]
        for k in range(len(ci)):
            cv2.circle(dst, (int(ci[k, 0]), int(ci[k, 1])), max(1, int(rr[k] * .95)), tuple(core[k].tolist()), -1, cv2.LINE_AA)
        R, M, T = ((q * 16).astype(int).tolist() for q in (root, mid, tip))
        C0, C1 = np.clip(col * .80, 0, 255).tolist(), np.clip(col * 1.12, 0, 255).tolist()
        th = 2 if scale > 170 else 1
        for k in range(self.N):
            cv2.line(dst, R[k], M[k], C0[k], th, cv2.LINE_AA, 4)
            cv2.line(dst, M[k], T[k], C1[k], 1, cv2.LINE_AA, 4)
