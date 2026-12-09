# -*- coding: utf-8 -*-
"""Vẽ toàn bộ hình ảnh của Mochi bằng toán học (numpy), không dùng file ảnh nào.
Sprite là BGRA uint8, màu đã nhân sẵn alpha (premultiplied)."""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from .config import COATS

f32 = np.float32
TEX_N, TEX_EXT = 840, 1.45        # vải da đầu mèo: không gian thiết kế [-1.45, 1.45]
HEAD_N, HEAD_EXT = 660, 1.12      # ảnh nhìn thẳng của đầu
HEAD_B = 0.86                     # chiều cao / chiều rộng đầu


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def grid(n, ext, m=None):
    m = m or n
    ax = (np.arange(n, dtype=f32) + .5) / n * 2 - 1
    ay = (np.arange(m, dtype=f32) + .5) / m * 2 - 1
    return np.meshgrid(ax * ext, ay * ext * m / n)


def bgr(c):
    return np.array(c[::-1], f32)


def mix(img, col, a):
    """Tô màu col lên img (float BGR) với độ phủ a."""
    img += (np.asarray(col, f32) - img) * a[..., None]


def noise(n, cells, seed, m=None):
    r = np.random.default_rng(seed).random((max(2, int(cells * (m or n) / n)), cells)).astype(f32)
    return cv2.resize(r, (n, m or n), interpolation=cv2.INTER_CUBIC)


class Layer:
    """Canvas float premultiplied để vẽ chồng."""

    def __init__(self, h, w):
        self.c = np.zeros((h, w, 3), f32)
        self.a = np.zeros((h, w), f32)

    def over(self, col, a):
        col = np.asarray(col, f32)
        self.c = self.c * (1 - a)[..., None] + col * a[..., None]
        self.a = self.a * (1 - a) + a

    def add(self, col, a):                      # cộng sáng bên trong hình
        self.c += np.asarray(col, f32) * (a * self.a)[..., None]

    def shadow(self, col, a):                   # bóng chỉ nằm trong hình
        self.c += (np.asarray(col, f32) * self.a[..., None] - self.c) * a[..., None]

    def out(self, size=None):
        s = np.dstack([np.clip(self.c, 0, 255), np.clip(self.a, 0, 1) * 255])
        if size:
            s = cv2.resize(s, size, interpolation=cv2.INTER_AREA)
        s[..., :3] = np.minimum(s[..., :3], s[..., 3:])
        return (s + .5).astype(np.uint8)


def fur(ang, rad, seed, n_ang=900, n_rad=26):
    """Nhiễu kéo dài theo hướng bán kính -> sợi lông."""
    r = np.random.default_rng(seed).random((n_rad, n_ang)).astype(f32)
    r[:, -1] = r[:, 0]
    u = (ang / (2 * math.pi) + .5) * (n_ang - 1)
    v = np.mod(rad * 9, n_rad - 1)
    return cv2.remap(r, u.astype(f32), v.astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- đầu
def head_xy(x, y):
    """Toạ độ ảnh -> (X, Y) trên đĩa đơn vị của khối cầu, má phúng phính."""
    A = 0.965 + 0.06 * np.tanh((y - 0.05) * 2.6)
    X, Y = x / A, y / HEAD_B
    r = (np.abs(X) ** 2.35 + np.abs(Y) ** 2.35) ** (1 / 2.35)
    k = r / (np.hypot(X, Y) + 1e-6)
    return X * k, Y * k, r


@lru_cache(None)
def head_geom():
    """Alpha viền lông, lớp tô bóng nhân và lớp sáng cộng thêm của đầu."""
    x, y = grid(HEAD_N, HEAD_EXT)
    X, Y, r = head_xy(x, y)
    ang = np.arctan2(y, x)
    f = fur(ang, r * .35, 5, 620) * .6 + fur(ang, r * .3, 8, 260) * .4
    alpha = 1 - ss(.952, .982, r + (f - .5) * .075)
    z = np.sqrt(np.clip(1 - np.minimum(r, .999) ** 2, 0, 1))
    L = np.array([-.42, -.62, .66], f32)
    lam = np.clip(X * L[0] + Y * L[1] + z * L[2], -1, 1) * .5 + .5
    sh = .66 + .34 * ss(.12, .95, lam)
    ao = ss(.35, 1.0, Y) * .12 + ss(.8, 1.0, r) * .10
    sh = sh - ao
    # bóng ngả hồng/tím chứ không xám
    mul = np.stack([sh + (1 - sh) * .34, sh + (1 - sh) * .04, sh + (1 - sh) * .40], -1)
    spec = np.clip(lam, 0, 1) ** 10 * .05 + ss(.80, .99, r) * ss(-.2, .7, X - Y * .3) * .22
    return alpha, mul.astype(f32), spec.astype(f32), X, Y, r


def head_texture(i: int):
    """Bộ lông (chưa có mắt mũi miệng) trong không gian thiết kế."""
    c = COATS[i]
    x, y = grid(TEX_N, TEX_EXT)
    img = np.empty((TEX_N, TEX_N, 3), f32)
    img[:] = bgr(c.base)
    n1, n2 = noise(TEX_N, 11, 3) - .5, noise(TEX_N, 130, 4) - .5
    w = n1 * .10 + n2 * .035
    ang, rad = np.arctan2(y - .28, x), np.hypot(x, y - .28)
    # mảng lông loang quanh tai + mắt
    da = np.hypot((x + .58) / .56, (y + .42) / .62) + w * 1.2
    mix(img, bgr(c.patch_a), (1 - ss(.86, 1.02, da)) * .96)
    db = np.hypot((x - .70) / .44, (y + .60) / .50) + w * 1.2
    mix(img, bgr(c.patch_b), (1 - ss(.84, 1.02, db)) * .94)
    # vệt trán + mõm sáng
    blaze = np.abs(x + .02) / (.055 + .13 * ss(-.8, .3, y)) + w * 2
    mix(img, bgr(c.belly), (1 - ss(.7, 1.1, blaze)) * ss(-.62, -.3, y))
    muz = np.hypot(x / .47, (y - .42) / .31) + w
    mix(img, bgr(c.belly), 1 - ss(.70, 1.02, muz))
    # ba sọc nhỏ trên trán
    for k in (-1, 0, 1):
        d = np.hypot((x - k * .12 + k * .05 * (y + .6)) / .026, (y + .52 - abs(k) * .03) / .12) + w
        mix(img, bgr(c.patch_a) * .88, (1 - ss(.5, 1.05, d)) * .60)
    if c.stars:
        neb = noise(TEX_N, 6, 31)
        mix(img, (200, 80, 190), ss(.50, .95, neb) * .40)
        mix(img, (235, 150, 70), ss(.55, .95, noise(TEX_N, 7, 32)) * .34)
        rng = np.random.default_rng(9)
        for _ in range(170):
            p = rng.integers(0, TEX_N, 2)
            cv2.circle(img, (int(p[0]) * 8, int(p[1]) * 8), int(rng.choice([6, 8, 13])), (255, 246, 226), -1,
                       cv2.LINE_AA, 3)
    strands = fur(ang, rad, 11, 1100) - .5
    img *= (1 + strands * .10 + (fur(ang, rad, 12, 380) - .5) * .06)[..., None]
    # má hồng
    for s in (-1, 1):
        d = np.hypot((x - s * .66) / .21, (y - .37) / .135)
        mix(img, (164, 124, 255), np.exp(-d * d * 1.4) * (.62 if not c.stars else .5))
        for k in (-1, 0, 1):
            q = np.abs((x - s * .66 - k * .075) + (y - .37) * .45)
            mix(img, (126, 92, 244), (1 - ss(.006, .014, q)) * (1 - ss(.030, .042, np.abs(y - .37))) * .55)
    # quầng tối nhẹ quanh mắt cho có khối
    for s in (-1, 1):
        d = np.hypot((x - s * .40) / .33, (y - .09) / .36)
        img *= (1 - .10 * np.exp(-(d ** 4)))[..., None]
    # bóng dưới mõm
    d = np.hypot(x / .33, (y - .74) / .10)
    img *= (1 - .10 * np.exp(-d * d))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- mắt
EYE_N, EYE_EXT = 200, .345
N_EYE = 11


@lru_cache(None)
def eye(i: int, lvl: int, gx: int, gy: int, side: int):
    """Mắt trong không gian thiết kế. lvl 0 (nhắm cười) .. 10 (mở to)."""
    c = COATS[i]
    n = EYE_N * 2
    x, y = grid(n, EYE_EXT)
    x = x * side                                # side=+1: khoé ngoài về phía +x
    line = bgr(c.line)
    L = Layer(n, n)
    px = EYE_EXT * 2 / n
    e = lvl / (N_EYE - 1)
    if lvl <= 1:                                # cung cười ^
        yy = .075 - .13 * (1 - (x / .24) ** 2)
        d = np.abs(y - yy) * .86
        th = .024 * np.sqrt(np.clip(1.06 - (x / .245) ** 2, 0, 1))
        L.over(line, (1 - ss(th - px, th + px, d)) * (np.abs(x) < .25))
        for k in range(2):
            x0, y0 = .215 + k * .02, .03 - k * .055
            d = np.abs((y - y0) + (x - x0) * .55)
            L.over(line, (1 - ss(.010, .016, d)) * ss(x0 - .03, x0, x) * (1 - ss(x0 + .05, x0 + .06, x)))
        return L.out((EYE_N, EYE_N))
    rx, ry = .218, .262
    lid = -.27 + (1 - e) * .40 + .10 * (x / rx) ** 2 * (1 - .4 * e) - .035 * x / rx
    r = np.hypot(x / rx, y / ry)
    inside = (1 - ss(1 - .012, 1 + .012, r)) * ss(-px * 1.5, px * 1.5, y - lid)
    # tròng mắt phủ gần kín -> long lanh
    L.over((250, 246, 250), inside)
    ix, iy = x - gx * .020 * side, y - gy * .020
    ir = np.hypot(ix / (rx * .92), iy / (ry * .95))
    t = ss(-.20, .22, iy)[..., None]
    iris = bgr(c.iris_top) * (1 - t) + bgr(c.iris_low) * t
    a = np.arctan2(iy, ix)
    ray = .5 + .5 * np.sin(a * 34 + 2 * np.sin(a * 7))
    iris = iris * (1 + (ray * .16 * ss(.35, .8, ir))[..., None])
    iris = iris * (1 - .55 * ss(.80, 1.0, ir)[..., None])
    iris_a = inside * (1 - ss(.975, 1.0, ir))
    L.over(np.clip(iris, 0, 255), iris_a)
    pr = np.hypot(ix / .098, (iy + .012) / .128)
    L.over(bgr(c.line) * .35, inside * (1 - ss(.86, 1.06, pr)) * .97)
    glow = np.exp(-(np.hypot(ix / .12, (iy - .145) / .065) ** 2) * 1.2)
    L.add(np.clip(bgr(c.iris_low) * .7 + 70, 0, 255), glow * iris_a * .85)
    L.shadow(bgr(c.line) * .5, np.exp(-np.clip(y - lid, 0, 1) / .055) * .55)
    sx = x * side                               # ánh sáng luôn cùng phía trên màn hình
    hl = lambda cx, cy, a_, b_: 1 - ss(.88, 1.06, np.hypot((sx - cx) / a_, (y - cy) / b_))
    L.over((255, 255, 255), hl(-.072 + gx * .008, -.098, .070, .082) * inside)
    L.over((255, 255, 255), hl(.082, .098, .034, .038) * inside * .95)
    L.over((255, 255, 255), hl(-.03, .150, .016, .016) * inside * .9)
    s4 = np.abs(sx - .088) ** .55 + np.abs(y + .07) ** .55          # ngôi sao 4 cánh
    L.over((255, 250, 255), (1 - ss(.185, .225, s4)) * inside)
    # viền + mi trên
    up = (1 - ss(.016, .022, np.abs(y - np.maximum(lid, -ry * np.sqrt(np.clip(1 - (x / rx) ** 2, 0, 1))))))
    ring = (1 - ss(.012, .042, np.abs(r - 1.0))) * ss(-.02, .0, y - lid)
    L.over(line, np.clip(ring * (.35 + .65 * (1 - ss(-.10, .12, y))), 0, 1))
    L.over(line, up * (np.abs(x) < rx * 1.02))
    top = np.maximum(lid, -ry * np.sqrt(np.clip(1 - (x / rx) ** 2, 0, 1)))
    th = .016 * (1 - (x / (rx * 1.12)) ** 2) + .008
    L.over(line, (1 - ss(th, th + .010, np.abs(y - top + .010))) * (np.abs(x) < rx * 1.0))
    base_y = float(np.interp(e, [0, 1], [.06, -.135]))
    for k in range(3):                          # lông mi cong
        x0, y0 = .188 + k * .010, base_y + k * .060
        s = (x - x0) / .085
        d = np.abs(y - (y0 - .055 * s - .030 * s * s))
        tw = .015 * (1 - np.clip(s, 0, 1))
        L.over(line, (1 - ss(tw, tw + .007, d)) * ss(-.25, 0, s) * (1 - ss(.94, 1.0, s)))
    return L.out((EYE_N, EYE_N))


# ---------------------------------------------------------------- mũi miệng
MO_N, MO_EXT, N_MOUTH = 220, .34, 11


@lru_cache(None)
def mouth(i: int, lvl: int):
    c = COATS[i]
    n = MO_N * 2
    x, y = grid(n, MO_EXT)
    L = Layer(n, n)
    line = bgr(c.line)
    o = lvl / (N_MOUTH - 1)
    yb = -.055                                   # chỗ hai cung gặp nhau
    if lvl > 0:
        h = .05 + .19 * o
        w = .105 + .03 * o
        yy = y - (yb - .01)
        rr = np.where(yy > 0, np.hypot(x / w, yy / h), 9)
        wv = np.clip(1 - rr, -1, 1)
        m = ss(-.04, .03, wv)
        L.over((54, 26, 112), m)
        L.over((150, 118, 255), m * (1 - ss(.82, 1.0, np.hypot(x / (w * .78), (yy - h * .95) / (h * .48)))))
        L.add((60, 50, 40), m * np.exp(-(np.hypot(x / (w * .4), (yy - h * .7) / (h * .12)) ** 2)))
        if o > .3:
            for s in (-1, 1):
                d = np.abs(x - s * w * .58) / .022 + yy / .052
                L.over((255, 253, 252), m * (1 - ss(.85, 1.05, d)) * ss(0, .01, yy))
        L.over(line, (1 - ss(.10, .16 + .05 * (1 - o), np.abs(rr - 1))) * ss(-.004, .01, yy))
    # ω: hai cung tròn
    for s in (-1, 1):
        cx, r0 = s * .085, .085
        d = np.abs(np.hypot(x - cx, (y - (yb - .035)) * 1.12) - r0)
        a = (1 - ss(.0105, .0165, d)) * ss(-.01, .015, y - (yb - .035))
        L.over(line, a)
        L.over(line, 1 - ss(.010, .016, np.hypot(x - s * .170, y - (yb - .035))))
    L.over(line, (1 - ss(.008, .014, np.abs(x))) * ((y > -.135) & (y < yb - .02)))
    # mũi hình giọt bo tròn
    ny = y + .185
    d = np.hypot(x / .082, ny / .056)
    d = d + .38 * ss(-.02, .06, ny) * np.abs(x) / .08
    na = 1 - ss(.95, 1.02, d)
    L.over(line * .5 + np.array((150, 100, 250), f32) * .5, 1 - ss(1.08, 1.16, d))
    t = ss(-.05, .05, ny)[..., None]
    L.over(np.array((186, 160, 255), f32) * (1 - t) + np.array((136, 96, 240), f32) * t, na)
    L.over((255, 250, 255), (1 - ss(.7, 1.05, np.hypot((x + .026) / .027, (ny + .022) / .012))) * .92)
    return L.out((MO_N, MO_N))


# ---------------------------------------------------------------- tai
@lru_cache(None)
def ear(i: int, side: int):
    """Tai: gốc ở giữa cạnh dưới ảnh. side -1 trái, +1 phải."""
    c = COATS[i]
    n = 520
    x, y = grid(n, 1.0)
    x = x * side
    col = bgr(c.patch_a if side < 0 else c.patch_b)
    if c.stars:
        col = col * 1.1
    L = Layer(n, n)
    f = (noise(n, 90, 7) - .5)

    def tri(top, w, tip):
        t = np.clip((y - top) / (1.1 - top), 0, 1)
        half = w * np.sqrt(t + 1e-4) * (1 - .12 * t)
        cx = tip * (1 - t)
        return (half - np.abs(x - cx)) * (y > top)

    d = tri(-.86, .80, .10) + f * .07
    m = ss(0, .022, d) * ss(-.86, -.80, y)
    light = 1.06 - .30 * ss(-.3, .8, x * side * 1.0 + y * .25) - .12 * np.exp(-np.clip(d, 0, 1) / .06)
    L.over(np.clip(col * light[..., None] * (1 + (fur(np.arctan2(y - 1.4, x), np.hypot(x, y - 1.4), 3) - .5) * .16)[..., None], 0, 255), m)
    di = tri(-.50, .50, .07) + f * .05
    mi = ss(0, .05, di) * ss(-.50, -.42, y)
    g = ss(-.5, 1.0, y)[..., None]
    L.over(bgr(c.ear_in) * (1 - g * .25) + 255 * g * .12, mi)
    L.shadow(bgr(c.ear_in) * .72, mi * np.exp(-np.clip(di, 0, 1) / .10) * .55)
    tuft = bgr(c.belly)                          # túm lông trong tai
    for k in range(13):
        s = -1 if k % 2 else 1
        x0 = s * (.46 - k * .016)
        yt = .98 - (k % 5) * .15
        u = np.clip((x * s - 0 - .02) / .40, 0, 1)
        line_y = yt - .40 + .55 * u ** 1.3 + .02 * k
        th = .045 * u + .004
        a = (1 - ss(th * .5, th, np.abs(y - line_y))) * (x * s > .04 + .02 * (k % 3)) * (np.abs(x) < .46) * (y < 1)
        L.over(tuft, a * .55 * ss(.0, .05, d))
    return L.out((260, 260))


# ---------------------------------------------------------------- hoa, quả, chuông, tay
@lru_cache(None)
def flower(petal, inner, petals=5, n=128):
    N = n * 3
    x, y = grid(N, 1.0)
    a, r = np.arctan2(y, x), np.hypot(x, y)
    L = Layer(N, N)
    cp, ci = bgr(petal), bgr(inner)
    for k in range(petals):
        th = -math.pi / 2 + k * 2 * math.pi / petals
        u = x * math.cos(th) + y * math.sin(th)
        v = -x * math.sin(th) + y * math.cos(th)
        w = .40 * np.sqrt(np.clip(1 - ((u - .50) / .46) ** 2, 0, 1))
        notch = .11 * (1 - ss(0, .10, np.abs(v))) * ss(.75, .96, u)
        d = w - np.abs(v) - notch * 2
        m = ss(0, .022, d)
        L.shadow(ci * .7, np.exp(-(np.clip(-d, 0, 1) / .07) ** 2) * .28 * (u > 0))
        t = ss(.12, .95, u)[..., None]
        col = ci * (1 - t) + (cp * .55 + 255 * .45) * t
        col = col * (1.0 - .10 * ss(-.1, .4, v) + .05 * np.sin(v * 48) * (1 - t[..., 0]))[..., None]
        L.over(np.clip(col, 0, 255), m)
    L.over(ci * .72, (1 - ss(.13, .20, r)) * .8)
    for k in range(10):
        th = k * 2 * math.pi / 10
        rr = .25 if k % 2 else .19
        cx, cy = rr * math.cos(th), rr * math.sin(th)
        L.over((120, 225, 255), 1 - ss(.028, .042, np.hypot(x - cx, y - cy)))
    L.over((96, 205, 255), 1 - ss(.10, .125, r))
    L.over((210, 250, 255), 1 - ss(.03, .06, np.hypot(x + .03, y + .035)))
    return L.out((n, n))


@lru_cache(None)
def leaf(n=96):
    N = n * 3
    x, y = grid(N, 1.0)
    w = .38 * np.sqrt(np.clip(1 - (x / .92) ** 2, 0, 1)) * (1 - .25 * x)
    L = Layer(N, N)
    t = ss(-.4, .4, y)[..., None]
    L.over(np.array((150, 214, 150), f32) * (1 - t) + np.array((104, 164, 98), f32) * t, ss(0, .03, w - np.abs(y)))
    L.over((190, 238, 196), (1 - ss(.012, .03, np.abs(y))) * (np.abs(x) < .8) * .8)
    return L.out((n, n))


@lru_cache(None)
def bead(col, n=72):
    """Viên ngọc tròn bóng."""
    N = n * 3
    x, y = grid(N, 1.0)
    r = np.hypot(x, y)
    z = np.sqrt(np.clip(.86 - r * r, 0, 1))
    lam = np.clip(-.45 * x - .6 * y + .65 * z, 0, 1)
    L = Layer(N, N)
    L.over(np.clip(bgr(col) * (.55 + .62 * lam)[..., None], 0, 255), 1 - ss(.90, .93, r))
    L.over((255, 255, 255), (1 - ss(.4, 1.1, np.hypot((x + .30) / .26, (y + .36) / .18))) * .95)
    L.add((90, 90, 90), ss(.6, .9, r) * ss(0, .6, y + x * .4))
    return L.out((n, n))


@lru_cache(None)
def bell(n=220):
    N = n * 2
    x, y = grid(N, 1.0)
    r = np.hypot(x, y)
    z = np.sqrt(np.clip(.81 - r * r, 0, 1))
    lam = np.clip(-.45 * x - .6 * y + .65 * z, 0, 1)
    t = ss(.05, .85, lam)[..., None]
    L = Layer(N, N)
    L.over((90, 150, 240), 1 - ss(.10, .16, np.abs(np.hypot(x, y + .90) - .10) + .06))
    L.over((44, 120, 206), 1 - ss(.885, .90, r))
    L.over(np.array((40, 138, 226), f32) * (1 - t) + np.array((130, 232, 255), f32) * t, 1 - ss(.85, .87, r))
    band = np.abs(y - .02 - .10 * (1 - x * x))
    L.over((56, 150, 226), (1 - ss(.10, .115, band)) * (r < .86) * .55)
    L.over((176, 244, 255), (1 - ss(.012, .03, np.abs(band - .10))) * (r < .86) * .8)
    L.over((20, 46, 96), 1 - ss(.10, .12, np.hypot(x, y - .36)))
    L.over((20, 46, 96), (1 - ss(.028, .045, np.abs(x))) * ((y > .36) & (r < .84)))
    L.over((255, 255, 255), (1 - ss(.5, 1.05, np.hypot((x + .36) / .20, (y + .42) / .13))) * .95)
    L.add((60, 110, 90), ss(.6, .85, r) * ss(0, .7, y + x * .5) * .8)
    return L.out((n, n))


@lru_cache(None)
def paw(i: int, fist: bool, n=420):
    """Măng cụt mèo nhìn phía đệm thịt, ngón hướng lên."""
    c = COATS[i]
    N = n + 180
    x, y = grid(N, .84)
    y = y + .12
    f = (noise(N, 95, 17) - .5) * .045 + (noise(N, 40, 18) - .5) * .03
    toes = ([(-.42, -.26, .25), (-.15, -.44, .26), (.15, -.44, .26), (.42, -.26, .25)] if not fist else
            [(-.36, -.13, .24), (-.13, -.24, .25), (.13, -.24, .25), (.36, -.13, .24)])
    L = Layer(N, N)
    base, belly = bgr(c.base), bgr(c.belly)

    def ball(cx, cy, rx, ry, col, sh=.30):
        X, Y = (x - cx) / rx, (y - cy) / ry
        r = np.hypot(X, Y) + f * 2
        z = np.sqrt(np.clip(1 - r * r, 0, 1))
        lam = np.clip(-.4 * X - .6 * Y + .65 * z, 0, 1)
        shd = 1 - sh * (1 - ss(.05, .85, lam))
        m3 = np.stack([shd + (1 - shd) * .4, shd + (1 - shd) * .05, shd + (1 - shd) * .4], -1)
        L.shadow(bgr(c.line), np.exp(-(np.clip(r - 1, 0, 9) / .10) ** 2) * .26)
        L.over(np.clip(col * m3 * (1 + f[..., None] * 1.4), 0, 255), 1 - ss(.965, 1.0, r))

    ball(0, .52, .50, .44, bgr(c.patch_a))
    ball(0, .20, .60, .56, base, .34)
    for cx, cy, r in (toes[0], toes[3], toes[1], toes[2]):
        ball(cx, cy, r, r * 1.08, base)
    if c.stars:
        rng = np.random.default_rng(3)
        for _ in range(40):
            px, py = rng.uniform(-.5, .5), rng.uniform(-.5, .8)
            L.over((255, 246, 226), (1 - ss(.005, .012, np.hypot(x - px, y - py))) * (L.a > .9))

    def pad(d):
        L.shadow(bgr(c.line), np.exp(-(np.clip(d - 1, 0, 9) / .16) ** 2) * .20)
        t = ss(-.8, .6, y * 1.2)[..., None]
        col = np.array((192, 166, 255), f32) * (1 - t) + np.array((154, 120, 248), f32) * t
        L.over(col, 1 - ss(.93, 1.0, d))

    for cx, cy, r in toes:
        dx, dy = cx * .97, cy - .03
        pad(np.hypot((x - dx) / (r * .46), (y - dy) / (r * .56)))
        L.over((255, 255, 255), (1 - ss(.4, 1.1, np.hypot((x - dx + r * .12) / (r * .16), (y - dy + r * .24) / (r * .12)))) * .8)
    q = [np.hypot((x - a) / .20, (y - b) / .19) for a, b in ((0, .13), (-.15, .27), (.15, .27))]
    k = 7.0
    pad(-np.log(sum(np.exp(-k * v) for v in q)) / k + .06)
    L.over((255, 255, 255), (1 - ss(.4, 1.1, np.hypot((x + .07) / .075, (y - .06) / .04))) * .8)
    return L.out((n, n))


@lru_cache(None)
def furball(i: int, patch: int, n=150):
    c = COATS[i]
    col = bgr((c.base, c.patch_a, c.patch_b, c.belly)[patch])
    x, y = grid(n * 2, 1.0)
    ang, r = np.arctan2(y, x), np.hypot(x, y)
    f = fur(ang, r * .5, 21, 120) - .5
    z = np.sqrt(np.clip(.9 - r * r, 0, 1))
    lam = np.clip(-.45 * x - .55 * y + .68 * z, 0, 1)
    sh = .72 + .32 * lam
    m3 = np.stack([sh + (1 - sh) * .4, sh, sh + (1 - sh) * .4], -1)
    L = Layer(n * 2, n * 2)
    L.over(np.clip(col * m3 * (1 + f[..., None] * .16), 0, 255), 1 - ss(.84, .97, r + f * .10))
    return L.out((n, n))


# ---------------------------------------------------------------- hạt
@lru_cache(None)
def heart(col, n=96):
    N = n * 3
    x, y = grid(N, 1.0)
    X, Y = np.abs(x) * 1.32, -y * 1.22 + .18
    v = (X * X + Y * Y - .62) ** 3 - X * X * Y ** 3 * 1.1
    d = np.cbrt(v)
    L = Layer(N, N)
    cc = bgr(col)
    t = ss(-.7, .8, y)[..., None]
    L.over(np.clip(cc * .55 + 115, 0, 255) * (1 - t) + cc * .92 * t, 1 - ss(-.03, .02, d))
    L.add((70, 70, 70), ss(-.35, -.05, d) * ss(.1, .7, x + y * .2) * .7)
    L.over((255, 255, 255), (1 - ss(.35, 1.1, np.hypot((x + .34) / .15, (y + .34) / .10))) * .92)
    return L.out((n, n))


@lru_cache(None)
def spark(col, n=96):
    """Ngôi sao lấp lánh 4 cánh (để cộng sáng)."""
    x, y = grid(n * 2, 1.0)
    r = np.hypot(x, y)
    s = np.exp(-np.abs(x) * 22) * np.clip(1 - np.abs(y), 0, 1) ** 2.5 + \
        np.exp(-np.abs(y) * 22) * np.clip(1 - np.abs(x), 0, 1) ** 2.5
    g = np.clip(s + np.exp(-r * r * 26) * .8, 0, 1) * ss(1, .6, r)
    img = bgr(col) * g[..., None] * .8 + 255 * (g ** 3)[..., None]
    return cv2.resize(np.clip(img, 0, 255), (n, n), interpolation=cv2.INTER_AREA).astype(np.uint8)


@lru_cache(None)
def petal(col, n=64):
    N = n * 3
    x, y = grid(N, 1.0)
    w = .52 * np.sqrt(np.clip(1 - (y / .92) ** 2, 0, 1)) * (1 - .25 * y)
    d = w - np.abs(x) - .3 * (1 - ss(0, .12, np.abs(x))) * ss(-.7, -.92, y)
    t = ss(-.9, .9, y)[..., None]
    L = Layer(N, N)
    L.over(np.clip(bgr(col) * .6 + 102, 0, 255) * (1 - t) + bgr(col) * .95 * t, ss(0, .05, d))
    return L.out((n, n))


@lru_cache(None)
def note(col, n=96):
    N = n * 3
    x, y = grid(N, 1.0)
    L = Layer(N, N)
    u, v = (x + .22) * .92 - (y - .5) * .38, (x + .22) * .38 + (y - .5) * .92
    m = 1 - ss(.94, 1.0, np.hypot(u / .34, v / .25))
    stem = (1 - ss(.045, .06, np.abs(x - .09))) * ((y > -.72) & (y < .5))
    s = np.clip((x - .09) / .42, 0, 1)
    flag = (1 - ss(.10 * (1 - s) + .02, .13 * (1 - s) + .04, np.abs(y + .62 - .42 * s ** 1.5))) * ((x > .09) & (x < .5))
    a = np.clip(m + stem + flag, 0, 1)
    L.over((255, 255, 255), cv2.dilate(a, np.ones((25, 25))))
    L.over(bgr(col), a)
    return L.out((n, n))


@lru_cache(None)
def soft(n=96):
    x, y = grid(n, 1.0)
    r = np.hypot(x, y)
    return (np.clip(.55 * (1 - ss(.82, .98, r)) + .45 * np.exp(-((r - .86) / .08) ** 2), 0, 1) * 255).astype(np.uint8)
