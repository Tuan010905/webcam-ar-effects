# -*- coding: utf-8 -*-
"""Phông nền mộng mơ, hạt, dải ruy băng phép thuật, vòng phép, đuôi, chữ."""
from __future__ import annotations

import math
import random
from functools import lru_cache

import cv2
import numpy as np

from . import art
from .blend import put
from .config import COATS

FONT = "/System/Library/Fonts/SFNSRounded.ttf"


# ---------------------------------------------------------------- nền
class Dream:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.hw, self.hh = W // 2, H // 2
        self.bg = [self._sky(i) for i in range(len(COATS))]
        self.cl = [self._clouds(i) for i in range(len(COATS))]
        rng = random.Random(4)
        self.bok = [(rng.random(), rng.random(), rng.uniform(.015, .075), rng.uniform(.006, .022), rng.random() * 6.3)
                    for _ in range(26)]
        self.st = [(rng.random(), rng.random() * .75, rng.uniform(.010, .030), rng.random() * 6.3) for _ in range(34)]

    def _sky(self, i):
        w, h = self.hw, self.hh
        x, y = art.grid(w, 1.0, h)
        y = y * w / h
        a, b, c = (art.bgr(v) for v in COATS[i].sky)
        t = (y + 1) / 2 + .06 * np.sin(x * 2.2)
        t1, t2 = art.ss(0, .55, t)[..., None], art.ss(.45, 1.0, t)[..., None]
        img = (a * (1 - t1) + b * t1) * (1 - t2) + c * t2
        ar = w / h                                           # cầu vồng
        r = np.hypot(x * ar, y - 1.05)
        for k, col in enumerate(((255, 120, 150), (255, 176, 120), (255, 232, 140), (160, 232, 170), (140, 196, 255),
                                 (196, 160, 255))):
            art.mix(img, art.bgr(col), np.exp(-((r - 1.62 + k * .065) / .048) ** 2) * (.36 if not COATS[i].stars else .20))
        img += 16 * np.exp(-((x * ar) ** 2 + (y + .1) ** 2) / .55)[..., None]    # hào sáng giữa
        return np.clip(img, 0, 255).astype(np.uint8)

    def _clouds(self, i):
        w, h = self.hw * 2, self.hh
        out = art.Layer(h, w)
        rng = random.Random(7)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hi, lo = art.bgr(COATS[i].sky[2]) * .6 + 98, art.bgr(COATS[i].sky[1]) * .92
        if COATS[i].stars:
            hi, lo = art.bgr((196, 130, 206)), art.bgr((84, 58, 138))
        for layer in range(2):
            for _ in range(9):
                cx, cy = rng.random() * w, h * (.80 + .13 * layer) + rng.uniform(-.05, .05) * h
                s = h * rng.uniform(.10, .17)
                for _ in range(7):
                    px, py = cx + rng.gauss(0, 1.0) * s, cy + rng.uniform(-.75, .3) * s
                    r = s * rng.uniform(.45, .9)
                    dx = (xx - px + w / 2) % w - w / 2        # lặp vòng
                    d = np.hypot(dx, yy - py) / r
                    t = art.ss(-1, .9, (yy - py) / r + dx / r * .3)[..., None]
                    out.over(hi * (1 - t) + lo * t, (1 - art.ss(.72, 1.0, d)) * .80)
        return out.out()

    def render(self, i, t, real):
        w, h = self.hw, self.hh
        img = self.bg[i].copy()
        cv2.addWeighted(img, .88, real, .12, 0, dst=img)     # giữ chút ánh sáng phòng thật
        glow = np.zeros_like(img)
        c = COATS[i].glow[::-1]
        for x, y, s, v, ph in self.bok:
            yy = (y - t * v) % 1.15 - .07
            a = .16 + .10 * math.sin(t * .9 + ph)
            put(glow, cv2.merge([art.soft()] * 4), ((x + .012 * math.sin(t * .5 + ph)) * w, yy * h), s * w, 0, a, True)
        glow = cv2.multiply(glow, tuple(v / 255 for v in c) + (1,))
        cv2.add(img, glow, dst=img)
        for x, y, s, ph in self.st:
            a = max(0, math.sin(t * 1.7 + ph)) ** 2
            put(img, art.spark((255, 240, 250)), (x * w, y * h), s * w * (1 + .4 * a) * 1.6, 0, a * .9, True)
        cl, cw = self.cl[i], w * 2
        o = int(t * 9) % cw
        view = np.hstack([cl[:, o:o + w], cl[:, :max(0, o + w - cw)]])
        inv = cv2.merge([255 - view[..., 3]] * 3)
        img = cv2.add(cv2.multiply(img, inv, scale=1 / 255), view[..., :3])
        return cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- trang phục
def dress(frame, mask, coat, below):
    """Nhuộm áo sang màu kẹo, giữ nếp vải và màu da. below: y tính từ cằm."""
    h, w = frame.shape[:2]
    s = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cr, Cb = cv2.split(ycc)
    skin = art.ss(136, 144, Cr) * (1 - art.ss(116, 126, Cb)) * art.ss(50, 80, Y)
    yy = np.arange(h // 2, dtype=np.float32)[:, None] * 2
    a = mask * (1 - cv2.GaussianBlur(skin, (9, 9), 0)) * art.ss(below - 30, below + 30, yy)
    sel = a > .5
    mean = float(Y[sel].mean()) if sel.sum() > 500 else 90.
    g = np.arange(256, dtype=np.float32)                     # độ sáng vải -> màu kẹo (bảng tra)
    det = np.clip((g - mean) / max(60., mean * .9), -.8, .9)
    base = art.bgr(coat.cloth)
    lit = np.clip(.88 + det * .70, .40, 1.28)[:, None]
    lut = np.clip(base * np.minimum(lit, 1) + (255 - base) * np.clip(lit - 1, 0, 1), 0, 255).astype(np.uint8)
    col = cv2.LUT(cv2.merge([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)] * 3), lut[:, None, :].reshape(1, 256, 3))
    A = cv2.merge([cv2.resize(cv2.convertScaleAbs(a.astype(np.float32), alpha=240), (w, h))] * 3)
    return cv2.add(cv2.multiply(frame, 255 - A, scale=1 / 255), cv2.multiply(col, A, scale=1 / 255))


# ---------------------------------------------------------------- đuôi
def tail(dst, coat_i, base, scale, t, side=1, grow=1.0):
    n = 46
    pos, ang = np.array(base, float), -.35 * side
    step, q = scale * 1.75 / n, 34 / n
    for k in range(int(n * grow)):
        u = k / n
        ang += q * side * (.075 * math.sin(u * 4.2 + .5) + .055 * math.sin(t * 2.0 - u * 3.2)) - q * side * .055 * (u > .62)
        pos = pos + np.array([math.sin(ang + side * .75), -math.cos(ang + side * .75)]) * step
        r = scale * (.15 + .09 * math.sin(math.pi * min(1, u * 1.04)) ** .8) * (1 - .35 * max(0, u - .85) / .15)
        p = 3 if u > .82 else (1 if (u * 5.2) % 1 < .42 else 0)
        put(dst, art.furball(coat_i, p), pos, r * 2.0, .35 * math.sin(k * 2.7))


# ---------------------------------------------------------------- hạt
class Particles:
    def __init__(self, limit=420):
        self.p, self.limit = [], limit

    def add(self, kind, pos, vel, size, life, col=(255, 255, 255), grav=0.0, spin=0.0, wob=0.0, grow=0.0):
        if len(self.p) < self.limit:
            self.p.append([kind, np.array(pos, float), np.array(vel, float), size, life, life, col, grav,
                           random.uniform(0, 6.3) if kind in ("petal", "flower") else random.uniform(-.35, .35),
                           spin, wob, grow])

    def burst(self, kind, pos, n, speed, size, cols, life=(1., 2.), grav=0.0, spin=2.0):
        for _ in range(n):
            a, v = random.uniform(0, 6.283), random.uniform(.25, 1) * speed
            self.add(kind, pos, (math.cos(a) * v, math.sin(a) * v), size * random.uniform(.5, 1.3),
                     random.uniform(*life), random.choice(cols), grav, random.uniform(-spin, spin), 20)

    def step(self, dst, dt, t):
        keep = []
        for q in self.p:
            kind, pos, vel, size, life, full, col, grav, rot, spin, wob, grow = q
            vel[1] += grav * dt
            vel *= 1 - min(.9, 1.1 * dt)
            pos += vel * dt
            pos[0] += math.sin(t * 2.4 + full * 9) * wob * dt
            q[4] = life = life - dt
            q[8] = rot = rot + spin * dt
            if life <= 0 or pos[1] > dst.shape[0] + 80:
                continue
            keep.append(q)
            age = full - life
            k = min(1, age / .18)
            k = k * (1 + .35 * math.sin(k * math.pi))
            sz = (size + grow * age) * k
            op = min(1, life / (full * .35))
            if kind == "spark":
                tw = .65 + .35 * math.sin(t * 11 + full * 30)
                put(dst, art.spark(col), pos, sz * tw, rot, op, True)
            elif kind == "petal":
                put(dst, art.petal(col), pos, sz, rot, op, sx=.35 + .65 * abs(math.cos(t * 2 + full * 7)))
            elif kind == "flower":
                put(dst, art.flower(col, tuple(int(c * .85) for c in col)), pos, sz, rot, op)
            else:
                put(dst, getattr(art, kind)(col), pos, sz, rot, op)
        self.p = keep


# ---------------------------------------------------------------- biến hình
def glow_add(dst, layer, amount=1.0):
    """layer ở nửa độ phân giải."""
    b = cv2.GaussianBlur(layer, (0, 0), 7)
    q = cv2.resize(layer, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    q = cv2.resize(cv2.GaussianBlur(q, (0, 0), 6), (layer.shape[1], layer.shape[0]))
    s = cv2.add(cv2.addWeighted(b, 1.1, q, 1.3, 0), layer)
    s = cv2.resize(s, (dst.shape[1], dst.shape[0]))
    cv2.add(dst, cv2.convertScaleAbs(s, alpha=amount), dst=dst)


def ribbons(shape, center, rx, top, bot, t, amt, cols, front):
    """Dải sáng xoắn ốc 3D quanh người; front chọn nửa trước/sau."""
    h, w = shape
    L = np.zeros((h, w, 3), np.uint8)
    n = 120
    for k, col in enumerate(cols):
        u = np.linspace(0, 1, n)
        a = u * 9.5 + t * 5.0 + k * 2 * math.pi / len(cols)
        rad = rx * (.75 + .30 * np.sin(u * math.pi)) * (1.25 - .25 * amt)
        x = center[0] + np.cos(a) * rad
        z = np.sin(a)
        y = bot + (top - bot) * u + z * rx * .16
        for j in range(int((n - 1) * min(1, amt * 1.25))):
            if (z[j] > 0) != front:
                continue
            fade = min(1, (1 - abs(2 * u[j] - 1)) * 3 + .1)
            th = max(1, int((2.2 + 3.0 * (z[j] + 1)) * fade))
            cc = tuple(float(v * fade * (.6 + .25 * (z[j] + 1) / 2)) for v in col[::-1])
            cv2.line(L, (int(x[j] * 8), int(y[j] * 8)), (int(x[j + 1] * 8), int(y[j + 1] * 8)), cc, th, cv2.LINE_AA, 3)
    return L


def magic_circle(shape, center, r, t, col, amt):
    """Vòng phép dưới chân theo phối cảnh, hoa văn cánh hoa và dấu chân mèo."""
    h, w = shape
    L = np.zeros((h, w, 3), np.uint8)
    cc = tuple(float(v) * amt for v in col[::-1])
    flat = .26

    def P(a, rr):
        return (int((center[0] + math.cos(a) * rr) * 8), int((center[1] + math.sin(a) * rr * flat) * 8))

    for q, th in ((1, 3), (.93, 1), (.60, 2), (.36, 1)):
        cv2.ellipse(L, (int(center[0]), int(center[1])), (int(r * q), int(r * q * flat)), 0, 0, 360, cc, th, cv2.LINE_AA)
    for k in range(8):
        a0 = k * math.pi / 4 + t * .7
        pts = [P(a0 + .36 * math.sin(s * math.pi * 2) * .9, r * (.60 + .33 * math.sin(s * math.pi))) for s in np.linspace(0, 1, 22)]
        cv2.polylines(L, [np.array(pts, np.int32)], True, cc, 1, cv2.LINE_AA, 3)
        a1 = k * math.pi / 4 - t * .9
        for da, dr, rr in ((0, .47, .030), (-.12, .52, .015), (-.04, .545, .015), (.04, .545, .015), (.12, .52, .015)):
            p = P(a1 + da, r * dr)
            cv2.circle(L, p, int(r * rr * 8), cc, -1, cv2.LINE_AA, 3)
    return L


# ---------------------------------------------------------------- chữ tiếng Việt
@lru_cache(64)
def text(s, size, col=(255, 255, 255), edge=(214, 92, 150), ew=.10):
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype(FONT, size)
        try:
            f.set_variation_by_axes([900] if len(f.get_variation_axes()) == 1 else
                                    [a["maximum"] if b"eight" in a["name"] else a["default"] for a in f.get_variation_axes()])
        except Exception:
            pass
    except OSError:
        f = ImageFont.load_default()
    st = max(1, int(size * ew))
    b = ImageDraw.Draw(Image.new("L", (4, 4))).textbbox((0, 0), s, font=f, stroke_width=st)
    W, H = b[2] - b[0] + st * 4, b[3] - b[1] + st * 4
    im = Image.new("RGBA", (W, H), edge + (0,))
    d = ImageDraw.Draw(im)
    o = (st * 2 - b[0], st * 2 - b[1])
    d.text((o[0], o[1] + st * .7), s, font=f, fill=tuple(int(v * .7) for v in edge) + (150,), stroke_width=st)
    d.text(o, s, font=f, fill=edge + (255,), stroke_width=st, stroke_fill=edge + (255,))
    d.text(o, s, font=f, fill=col + (255,))
    a = np.array(im)[..., [2, 1, 0, 3]].astype(np.float32)
    a[..., :3] *= a[..., 3:] / 255
    return a.astype(np.uint8)


def label(dst, s, pos, size, scale=1.0, opacity=1.0, rot=0.0, **kw):
    spr = text(s, size, **kw)
    put(dst, spr, pos, spr.shape[1] * scale, rot, opacity)
