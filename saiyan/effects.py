# -*- coding: utf-8 -*-
"""Các hiệu ứng cơ bản: hạt (có chiều sâu), đá 3D, sóng xung kích, chữ, hào quang,
tia sét, vạch tốc độ, tóc, bóng ảo, kính đo sức mạnh."""
from __future__ import annotations

import math
import os
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import WHITE, Config, F, pt


# =============================================================================
# HẠT NĂNG LƯỢNG CÓ CHIỀU SÂU
# =============================================================================
class ParticleSystem:
    """z < 1: ở xa (nhỏ, chậm) | z > 1.3: sát ống kính (to, nhòe kiểu bokeh)."""

    def __init__(self, max_n: int):
        self.max_n = max_n
        self.clear()

    def clear(self):
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max_life = np.zeros(0, np.float32)
        self.size = np.zeros(0, np.float32)
        self.z = np.zeros(0, np.float32)
        self._acc = 0.0

    def emit(self, n: int, x_range=(0, 1), y_range=(0, 1), speed=(100, 200), burst_center=None):
        n = min(n, self.max_n - len(self.life))
        if n <= 0:
            return
        if burst_center is None:
            pos = np.column_stack([np.random.uniform(*x_range, n), np.random.uniform(*y_range, n)])
            vel = np.column_stack([np.random.uniform(-30, 30, n), -np.random.uniform(*speed, n)])
        else:
            ang = np.random.uniform(0, 2 * np.pi, n)
            spd = np.random.uniform(*speed, n)
            pos = np.tile(np.asarray(burst_center, np.float32), (n, 1)) + np.random.randn(n, 2) * 20
            vel = np.column_stack([np.cos(ang) * spd, np.sin(ang) * spd - 120])
        z = np.where(np.random.rand(n) < 0.12, np.random.uniform(1.4, 2.4, n), np.random.uniform(0.4, 1.2, n))
        life = np.random.uniform(0.6, 1.6, n).astype(np.float32)
        self.pos = np.vstack([self.pos, pos.astype(np.float32)])
        self.vel = np.vstack([self.vel, vel.astype(np.float32)])
        self.life = np.concatenate([self.life, life])
        self.max_life = np.concatenate([self.max_life, life])
        self.size = np.concatenate([self.size, np.random.uniform(1.5, 4.5, n).astype(np.float32)])
        self.z = np.concatenate([self.z, z.astype(np.float32)])

    def emit_rate(self, rate: float, dt: float, **kw):
        self._acc += rate * dt
        n = int(self._acc)
        self._acc -= n
        if n:
            self.emit(n, **kw)

    def update(self, dt: float, t: float):
        if not len(self.life):
            return
        self.vel[:, 0] += np.sin(t * 6 + self.pos[:, 1] * 0.02) * 60 * dt
        self.vel[:, 1] -= 80 * dt
        self.pos += self.vel * dt * self.z[:, None]          # thị sai: gần thì bay nhanh
        self.life -= dt
        keep = self.life > 0
        if not keep.all():
            for name in ("pos", "vel", "life", "max_life", "size", "z"):
                setattr(self, name, getattr(self, name)[keep])

    def draw(self, glow: np.ndarray, frame: np.ndarray, fx: float, color):
        if not len(self.life):
            return
        k = (self.life / self.max_life).tolist()
        pf = self.pos.astype(np.int32).tolist()
        pg = (self.pos * fx).astype(np.int32).tolist()
        sz = (self.size * self.z).tolist()
        zs = self.z.tolist()
        core = tuple(min(255, int(c * 0.4 + 160)) for c in color)
        for (x, y), (gx, gy), s, z, a in zip(pf, pg, sz, zs, k):
            m = 0.55 + 0.45 * a
            if z > 1.3:                                      # bokeh tiền cảnh
                r = int(s * 3.2 * fx) + 2
                c = (int(color[0] * m * 0.45), int(color[1] * m * 0.45), int(color[2] * m * 0.45))
                cv2.circle(glow, (gx, gy), r, c, -1)
                continue
            c = (int(color[0] * m * z), int(color[1] * m * z), int(color[2] * m * z))
            cv2.circle(glow, (gx, gy), max(1, int(s * 1.6 * fx + 1)), c, -1)
            if s >= 2:
                cv2.circle(frame, (x, y), int(s * 0.5), core, -1, cv2.LINE_AA)


# =============================================================================
# ĐÁ 3D (mặt khối được chiếu sáng theo nguồn năng lượng)
# =============================================================================
class DebrisSystem:
    def __init__(self, max_n: int):
        self.max_n = max_n
        self.rocks: List[dict] = []
        self._acc = 0.0

    def clear(self):
        self.rocks.clear()

    @staticmethod
    def _shape() -> np.ndarray:
        n = random.randint(6, 9)
        ang = np.sort(np.random.uniform(0, 2 * np.pi, n))
        rad = np.random.uniform(0.6, 1.0, n)
        return np.column_stack([np.cos(ang) * rad, np.sin(ang) * rad]).astype(np.float32)

    def _add(self, pos, vel, size, zv=0.0):
        if len(self.rocks) >= self.max_n:
            return
        shade = random.randint(55, 100)
        self.rocks.append({"shape": self._shape(), "pos": np.array(pos, np.float32),
                           "vel": np.array(vel, np.float32), "rot": random.uniform(0, 6.3),
                           "rv": random.uniform(-2.5, 2.5), "size": size, "zv": zv,
                           "col": np.array([shade, shade + 6, shade + 14], np.float32),
                           "life": random.uniform(3.0, 5.0)})

    def emit_rate(self, rate: float, dt: float, x_range, H: int, scale: float):
        self._acc += rate * dt
        while self._acc >= 1:
            self._acc -= 1
            size = random.uniform(5, 20) * scale
            self._add((random.uniform(*x_range), H + size), (random.uniform(-15, 15), -random.uniform(40, 130)), size)

    def burst(self, center, n: int, H: int, scale: float, toward_cam: float = 0.3):
        for _ in range(n):
            ang = random.uniform(math.pi * 1.1, math.pi * 1.9)
            spd = random.uniform(250, 650)
            size = random.uniform(6, 24) * scale
            zv = random.uniform(0.8, 1.8) if random.random() < toward_cam else 0.0    # bay về ống kính
            self._add((center[0] + random.uniform(-80, 80), H - 10),
                      (math.cos(ang) * spd, math.sin(ang) * spd), size, zv)

    def update(self, dt: float, now: float, H: int):
        alive = []
        for r in self.rocks:
            r["vel"][1] -= 15 * dt
            r["vel"] *= 0.992
            r["pos"] += r["vel"] * dt
            r["pos"][0] += math.sin(now * 2 + r["rot"]) * 0.4
            r["rot"] += r["rv"] * dt
            r["life"] -= dt
            if r["zv"]:
                r["size"] *= 1 + r["zv"] * dt
            if r["life"] > 0 and r["pos"][1] > -60 and r["size"] < H * 0.45:
                alive.append(r)
        self.rocks = alive

    def draw(self, frame: np.ndarray, light_pos: np.ndarray, light_col):
        lc = np.array(light_col, np.float32)
        for r in sorted(self.rocks, key=lambda q: q["size"]):          # nhỏ (xa) vẽ trước
            c, s = math.cos(r["rot"]), math.sin(r["rot"])
            R = np.array([[c, -s], [s, c]], np.float32)
            pts = r["shape"] @ R.T * r["size"] + r["pos"]
            ctr = r["pos"]
            L = light_pos - ctr
            L = L / (np.linalg.norm(L) + 1e-6)
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]
                n = (a + b) / 2 - ctr
                n = n / (np.linalg.norm(n) + 1e-6)
                lam = max(0.0, float(n @ L))
                top = max(0.0, -float(n[1])) * 0.25
                col = r["col"] * (0.45 + 0.5 * lam + top) + lc * (lam ** 3) * 0.55
                tri = np.array([ctr, a, b], np.int32)
                cv2.fillConvexPoly(frame, tri, tuple(int(v) for v in np.clip(col, 0, 255)), cv2.LINE_AA)
            cv2.polylines(frame, [pts.astype(np.int32)], True, (25, 27, 32), 1, cv2.LINE_AA)


# =============================================================================
# SÓNG XUNG KÍCH (vòng tròn + vòng elip trên mặt đất theo phối cảnh)
# =============================================================================
class ShockwaveSystem:
    def __init__(self):
        self.waves: List[dict] = []

    def clear(self):
        self.waves.clear()

    def add(self, center, now: float, max_r: float, color, dur: float = 0.6, flat: float = 1.0):
        self.waves.append({"c": np.array(center, np.float32), "t0": now, "dur": dur,
                           "r": max_r, "col": color, "flat": flat})

    def draw(self, glow: np.ndarray, frame: np.ndarray, fx: float, now: float):
        alive = []
        for w in self.waves:
            p = (now - w["t0"]) / w["dur"]
            if p < 0:
                alive.append(w)
                continue
            if p >= 1:
                continue
            alive.append(w)
            r = w["r"] * (1 - (1 - p) ** 3)
            a = 1 - p
            col = tuple(int(c * a) for c in w["col"])
            axes = (max(1, int(r)), max(1, int(r * w["flat"])))
            th = max(1, int(16 * a * fx) + 1)
            cv2.ellipse(glow, pt(w["c"] * fx), (max(1, int(axes[0] * fx)), max(1, int(axes[1] * fx))),
                        0, 0, 360, col, th, cv2.LINE_AA)
            if p < 0.6:
                cv2.ellipse(frame, pt(w["c"]), axes, 0, 0, 360, WHITE, 2, cv2.LINE_AA)
        self.waves = alive


# =============================================================================
# CHỮ BẬT LÊN
# =============================================================================
class Popups:
    def __init__(self):
        self.items: Dict[str, dict] = {}

    def clear(self):
        self.items.clear()

    def show(self, key: str, text: str, now: float, dur: float = 1.4,
             color=(0, 240, 255), scale: float = 1.8, y_frac: float = 0.28, pop: bool = True):
        old = self.items.get(key)
        t0 = old["t0"] if (old and old["text"] == text) else now
        self.items[key] = {"text": text, "t0": t0, "end": now + dur, "col": color,
                           "scale": scale, "y": y_frac, "pop": pop}

    def draw(self, frame: np.ndarray, now: float):
        H, W = frame.shape[:2]
        su = W / 960.0
        for k in list(self.items):
            it = self.items[k]
            if now > it["end"]:
                del self.items[k]
                continue
            p = min(1.0, (now - it["t0"]) / 0.18)
            sc = it["scale"] * su * ((1.6 - 0.6 * p) if it["pop"] else 1.0)
            th = max(2, int(3 * sc))
            (tw, th_), _ = cv2.getTextSize(it["text"], cv2.FONT_HERSHEY_TRIPLEX, sc, th)
            org = ((W - tw) // 2, int(H * it["y"] + th_ / 2))
            cv2.putText(frame, it["text"], (org[0] + 4, org[1] + 5), cv2.FONT_HERSHEY_TRIPLEX, sc,
                        (0, 0, 0), th + 6, cv2.LINE_AA)                         # đổ bóng 3D
            cv2.putText(frame, it["text"], org, cv2.FONT_HERSHEY_TRIPLEX, sc, (20, 20, 20), th + 6, cv2.LINE_AA)
            cv2.putText(frame, it["text"], org, cv2.FONT_HERSHEY_TRIPLEX, sc, it["col"], th, cv2.LINE_AA)


# =============================================================================
# HÀO QUANG
# =============================================================================
class AuraRenderer:
    """Hào quang lửa: lớp SAU (lớn, mờ) + lưỡi lửa sọc dọc + viền sáng ôm người.
    Trả về ảnh màu để cộng sáng và 'field' (cường độ) dùng cho méo nhiệt / chiếu sáng."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        rng = np.random.default_rng(3)

        def smooth_noise(ny, nx):
            base = rng.random((ny, nx)).astype(np.float32)
            return cv2.resize(base, (w, h * 2), interpolation=cv2.INTER_CUBIC)

        noise = 0.45 * smooth_noise(h // 10 + 2, w // 14 + 2) + 0.35 * smooth_noise(h // 22 + 2, w // 5 + 2) \
            + 0.20 * smooth_noise(h // 4 + 2, w // 6 + 2)        # tầng giữa sọc dọc -> lưỡi lửa
        self.noise = np.clip(np.vstack([noise, noise[:h]]), 0, 1)
        self.noise_h = h * 2
        self.offset = 0.0

    def render(self, mask: np.ndarray, dt: float, strength: float, face: Optional[np.ndarray],
               fx: float, color, rim_color) -> Tuple[np.ndarray, np.ndarray]:
        body = np.clip((mask - 0.35) / 0.35, 0.0, 1.0)
        k = max(3, int(self.w * 0.035) | 1)
        near = cv2.GaussianBlur(body, (k, k), 0)
        far = cv2.GaussianBlur(body, (0, 0), self.w * 0.035)
        rise = max(1, int(self.h * 0.07))
        far_up = np.zeros_like(far)
        far_up[:-rise] = far[rise:]
        field = np.maximum(near, np.maximum(far * 1.3, far_up * 1.7))

        self.offset = (self.offset + dt * self.h * 1.1) % self.noise_h
        o = int(self.offset)
        n = self.noise[o:o + self.h][: self.h]
        tongues = np.clip((n - 0.35) * 2.2, 0, 1)                 # lưỡi lửa sắc nét
        flames = field * (0.25 + 0.6 * n + 0.8 * tongues) * strength
        outside = 1.0 - body
        if face is not None:
            fmask = np.zeros((self.h, self.w), np.uint8)
            cv2.fillConvexPoly(fmask, cv2.convexHull((face * fx).astype(np.int32)), 255)
            fmask = cv2.GaussianBlur(fmask, (5, 5), 0)
            outside *= 1.0 - fmask.astype(np.float32) / 255.0
        a = np.clip(flames * outside, 0.0, 1.0)

        col = np.array(color, np.float32)
        rim_c = np.array(rim_color, np.float32)
        out = a[..., None] * col + (a ** 3)[..., None] * rim_c * 0.8
        rim = np.clip(near - body, 0, 1) * 1.8 * strength
        out += rim[..., None] * rim_c * 0.6
        return np.clip(out, 0, 255).astype(np.uint8), a


# =============================================================================
# TIA SÉT
# =============================================================================
def jagged(p0, p1, displace: float, depth: int = 5) -> np.ndarray:
    pts = np.array([p0, p1], np.float32)
    for _ in range(depth):
        a, b = pts[:-1], pts[1:]
        d = b - a
        ln = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
        perp = np.column_stack([-d[:, 1], d[:, 0]]) / ln
        mid = (a + b) / 2 + perp * np.random.randn(len(a), 1).astype(np.float32) * displace
        out = np.empty((len(pts) + len(mid), 2), np.float32)
        out[0::2], out[1::2] = pts, mid
        pts = out
        displace *= 0.55
    return pts


class LightningRenderer:
    def __init__(self):
        self.bolts: List[dict] = []

    def clear(self):
        self.bolts.clear()

    def update(self, dt: float, anchors, center, scale: float, rate: float, colors):
        for b in self.bolts:
            b["life"] -= dt
        self.bolts = [b for b in self.bolts if b["life"] > 0]
        if not anchors or random.random() > rate:
            return
        for _ in range(random.randint(1, 3)):
            a = anchors[random.randrange(len(anchors))]
            out = a - center
            out = out / (np.linalg.norm(out) + 1e-6)
            start = a + out * scale * random.uniform(0.05, 0.3) + np.random.randn(2) * scale * 0.08
            ang = math.atan2(out[1], out[0]) + random.uniform(-1.2, 1.2)
            length = scale * random.uniform(0.5, 1.3)
            end = start + np.array([math.cos(ang), math.sin(ang)]) * length
            main = jagged(start, end, length * 0.25)
            paths = [main]
            if random.random() < 0.6:
                i = random.randrange(len(main) // 3, len(main) - 1)
                bang = ang + random.choice([-1, 1]) * random.uniform(0.4, 0.9)
                paths.append(jagged(main[i], main[i] + np.array([math.cos(bang), math.sin(bang)]) * length * 0.45,
                                    length * 0.12, 4))
            self.bolts.append({"paths": paths, "color": random.choice(colors), "life": random.uniform(0.05, 0.14)})

    def draw(self, glow: np.ndarray, frame: np.ndarray, fx: float):
        for b in self.bolts:
            for i, path in enumerate(b["paths"]):
                th = 2 if i == 0 else 1
                cv2.polylines(glow, [(path * fx).astype(np.int32)], False, b["color"], 1 + th, cv2.LINE_AA)
                cv2.polylines(frame, [path.astype(np.int32)], False, WHITE, th, cv2.LINE_AA)
                cv2.polylines(frame, [path.astype(np.int32)], False, b["color"], 1, cv2.LINE_AA)


def draw_speed_lines(glow: np.ndarray, center, fx: float, intensity: float):
    if intensity <= 0.02:
        return
    h, w = glow.shape[:2]
    c = np.asarray(center) * fx
    diag = math.hypot(w, h)
    v = int(110 * min(1.0, intensity))
    for _ in range(int(25 + 45 * intensity)):
        a = random.uniform(0, 2 * np.pi)
        d = np.array([math.cos(a), math.sin(a)])
        cv2.line(glow, pt(c + d * diag * random.uniform(0.45, 0.7)), pt(c + d * diag), (v, v, v),
                 random.choice((1, 1, 2)), cv2.LINE_AA)


# =============================================================================
# TÓC
# =============================================================================
class HairOverlay:
    def __init__(self, path: str):
        self.width_ratio = Config.HAIR_WIDTH_RATIO
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None
            if img is None:
                raise FileNotFoundError(os.path.basename(path))
            if img.ndim != 3 or img.shape[2] != 4:
                raise ValueError("anh toc can kenh alpha (PNG nen trong suot)")
            h, w = img.shape[:2]
            self.img = img
            self.anchor = np.array([Config.HAIR_ANCHOR[0] * w, Config.HAIR_ANCHOR[1] * h], np.float32)
            print(f"[HAIR] Da nap {os.path.basename(path)} ({w}x{h}).")
        except Exception as e:
            print(f"[HAIR] Khong dung anh toc ({e}) -> ve toc procedural.")
            self.img, self.anchor, self.width_ratio = self._procedural_hair()
        self.variants = [self._premul(self.img), self._premul(self._hue_shift(self.img, 75))]
        self._smooth: Optional[np.ndarray] = None

    @staticmethod
    def _premul(img):
        a = img[..., 3].astype(np.float32) / 255.0
        return np.dstack([img[..., :3].astype(np.float32) * a[..., None], a])

    @staticmethod
    def _hue_shift(img, shift):
        hsv = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int32) + shift) % 180).astype(np.uint8)
        return np.dstack([cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), img[..., 3]])

    @staticmethod
    def _procedural_hair():
        """Tóc dựng nhiều mũi nhọn, đổ bóng khối 3D cho từng mũi."""
        u = 200.0
        W, H = int(2 * 1.25 * u + 80), int((1.65 + 0.45) * u + 80)
        anchor = np.array([W / 2, 40 + 1.65 * u], np.float32)
        shape = [(-0.60, 0.40), (-0.98, 0.18), (-0.66, 0.02), (-1.20, -0.38), (-0.64, -0.30),
                 (-1.05, -0.90), (-0.46, -0.58), (-0.62, -1.38), (-0.20, -0.70), (0.0, -1.62),
                 (0.20, -0.70), (0.62, -1.38), (0.46, -0.58), (1.05, -0.90), (0.64, -0.30),
                 (1.20, -0.38), (0.66, 0.02), (0.98, 0.18), (0.60, 0.40), (0.50, 0.06),
                 (0.30, 0.16), (0.16, -0.02), (0.02, 0.24), (-0.12, -0.02), (-0.30, 0.16),
                 (-0.50, 0.06)]
        pts = (np.array(shape, np.float32) * u + anchor).astype(np.int32)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        rgb = np.zeros((H, W, 3), np.uint8)
        ys = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        rgb[..., 0] = (30 + 90 * (1 - ys)).astype(np.uint8)
        rgb[..., 1] = (190 + 60 * (1 - ys)).astype(np.uint8)
        rgb[..., 2] = 255
        # mỗi mũi tóc: nửa trái sáng, nửa phải tối -> khối 3D
        root = anchor + np.array([0, -0.15 * u], np.float32)
        for i in range(1, 19, 2):
            tip = pts[i].astype(np.float32)
            l, r = pts[i - 1].astype(np.float32), pts[i + 1].astype(np.float32)
            mid_base = (l + r) / 2 * 0.5 + root * 0.5
            cv2.fillConvexPoly(rgb, np.array([tip, l * 0.5 + mid_base * 0.5, mid_base], np.int32), (140, 250, 255),
                               cv2.LINE_AA)
            cv2.fillConvexPoly(rgb, np.array([tip, mid_base, r * 0.5 + mid_base * 0.5], np.int32), (0, 150, 235),
                               cv2.LINE_AA)
            cv2.line(rgb, pt(mid_base), pt(tip), (210, 255, 255), 2, cv2.LINE_AA)
        rgb = cv2.bitwise_and(rgb, rgb, mask=mask)
        cv2.polylines(rgb, [pts], True, (0, 100, 200), 4, cv2.LINE_AA)
        halo = cv2.GaussianBlur(mask, (0, 0), 12).astype(np.float32) / 255.0
        alpha = np.maximum(mask.astype(np.float32) / 255.0, halo * 0.45)
        halo_col = np.zeros_like(rgb)
        halo_col[:] = (80, 230, 255)
        rgb = np.where((mask > 0)[..., None], rgb, halo_col)
        return np.dstack([rgb, (alpha * 255).astype(np.uint8)]), anchor, W / u

    def draw(self, frame: np.ndarray, face: Optional[np.ndarray], variant: int = 0, pulse: float = 1.0):
        if face is None:
            return
        eye_vec = face[F.EYE_R] - face[F.EYE_L]
        if eye_vec[0] < 0:
            eye_vec = -eye_vec
        ang = math.atan2(eye_vec[1], eye_vec[0])
        face_w = np.linalg.norm(face[F.CHEEK_R] - face[F.CHEEK_L])
        target = np.array([face[F.FOREHEAD, 0], face[F.FOREHEAD, 1],
                           face_w * self.width_ratio / self.img.shape[1], ang], np.float32)
        k = Config.HAIR_SMOOTH
        self._smooth = target if self._smooth is None else k * self._smooth + (1 - k) * target
        cx, cy, s, ang = self._smooth
        s *= pulse
        ca, sa = math.cos(ang) * s, math.sin(ang) * s
        R = np.array([[ca, -sa], [sa, ca]], np.float32)
        t = np.array([cx, cy], np.float32) - R @ self.anchor
        h, w = self.img.shape[:2]
        corners = (R @ np.array([[0, w, w, 0], [0, 0, h, h]], np.float32)).T + t
        H, W = frame.shape[:2]
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        M = np.hstack([R, (t - np.array([x0, y0], np.float32))[:, None]])
        warped = cv2.warpAffine(self.variants[variant], M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = np.clip(warped[..., :3] + roi * (1.0 - warped[..., 3:4]), 0, 255).astype(np.uint8)

    def reset(self):
        self._smooth = None


# =============================================================================
# BÓNG ẢO (AFTERIMAGE) KHI DI CHUYỂN NHANH
# =============================================================================
class Afterimage:
    def __init__(self, n: int = 6, life: float = 0.5):
        self.ghosts: deque = deque(maxlen=n)
        self.life = life
        self._t_last = 0.0

    def clear(self):
        self.ghosts.clear()

    def update(self, frame_fx: np.ndarray, mask_fx: Optional[np.ndarray], now: float, moving: bool):
        if moving and mask_fx is not None and now - self._t_last > 0.05:
            self.ghosts.append((frame_fx.astype(np.float32), mask_fx.copy(), now))
            self._t_last = now
        while self.ghosts and now - self.ghosts[0][2] > self.life:
            self.ghosts.popleft()

    def compose(self, frame: np.ndarray, mask_fx: Optional[np.ndarray], color, now: float) -> np.ndarray:
        if not self.ghosts or mask_fx is None:
            return frame
        acc = np.zeros(self.ghosts[0][0].shape, np.float32)
        alpha = np.zeros(mask_fx.shape, np.float32)
        col = np.array(color, np.float32)
        for img, m, t in reversed(self.ghosts):           # mới nhất phủ trước
            a = (1 - (now - t) / self.life) * 0.6
            w = np.clip(m, 0, 1) * a * (1 - alpha)
            acc += (img * 0.35 + col * 0.65) * w[..., None]
            alpha += w
        keep = 1 - np.clip(mask_fx, 0, 1)                 # không đè lên người thật
        acc *= keep[..., None]
        alpha *= keep
        H, W = frame.shape[:2]
        acc_u = cv2.resize(acc, (W, H))
        al = cv2.resize(alpha, (W, H))[..., None]
        return np.clip(frame.astype(np.float32) * (1 - al) + acc_u, 0, 255).astype(np.uint8)


# =============================================================================
# KÍNH ĐO SỨC MẠNH (gắn lên mắt bằng Face Mesh)
# =============================================================================
class Scouter:
    def __init__(self):
        self.enabled = False
        self.value = 5.0
        self.broken_until = 0.0
        self._crack: Optional[np.ndarray] = None

    def update(self, now: float, dt: float, target: float):
        prev = self.value
        self.value += (target - self.value) * min(1.0, dt * 2.5)
        if self.enabled and prev <= 9000 < self.value and now > self.broken_until:
            self.broken_until = now + 2.5               # quá tải -> kính vỡ
            self._crack = np.random.rand(7, 2).astype(np.float32) * 2 - 1

    def draw(self, frame: np.ndarray, face: Optional[np.ndarray], now: float):
        if not self.enabled or face is None:
            return
        fw = float(np.linalg.norm(face[F.CHEEK_R] - face[F.CHEEK_L]))
        e1 = (face[F.EYE_L] + face[F.EYE_L_IN]) / 2
        e2 = (face[F.EYE_R] + face[F.EYE_R_IN]) / 2
        eye = e1 if e1[0] > e2[0] else e2                 # mắt bên phải màn hình
        ear = face[F.CHEEK_L] if face[F.CHEEK_L][0] > face[F.CHEEK_R][0] else face[F.CHEEK_R]
        v = e2 - e1 if e2[0] > e1[0] else e1 - e2
        ang = math.degrees(math.atan2(v[1], v[0]))
        c = eye + np.array([fw * 0.05, 0], np.float32)
        axes = (int(fw * 0.30), int(fw * 0.22))
        cv2.line(frame, pt(c + np.array([axes[0], 0])), pt(ear), (70, 70, 80), max(2, int(fw * 0.04)), cv2.LINE_AA)
        cv2.circle(frame, pt(ear), max(3, int(fw * 0.06)), (60, 60, 70), -1, cv2.LINE_AA)
        x0, y0 = int(c[0] - axes[0] - 4), int(c[1] - axes[0] - 4)
        x1, y1 = int(c[0] + axes[0] + 4), int(c[1] + axes[0] + 4)
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        roi = frame[y0:y1, x0:x1]
        lens = roi.copy()
        lc = (int(c[0]) - x0, int(c[1]) - y0)
        cv2.ellipse(lens, lc, axes, ang, 0, 360, (60, 230, 70), -1, cv2.LINE_AA)
        for k in (-0.5, 0.0, 0.5):                         # lưới
            cv2.line(lens, (lc[0] - axes[0], lc[1] + int(k * axes[1])), (lc[0] + axes[0], lc[1] + int(k * axes[1])),
                     (40, 160, 40), 1)
        cv2.addWeighted(lens, 0.45, roi, 0.55, 0, roi)
        cv2.ellipse(frame, pt(c), axes, ang, 0, 360, (30, 120, 30), 2, cv2.LINE_AA)

        broken = now < self.broken_until
        if broken and self._crack is not None:
            for p in self._crack:
                cv2.line(frame, pt(c), pt(c + p * np.array(axes)), WHITE, 1, cv2.LINE_AA)
            if random.random() < 0.6:
                sp = c + np.random.randn(2) * fw * 0.15
                cv2.circle(frame, pt(sp), 2, (120, 255, 255), -1)
            text = "ERROR!!"
        else:
            text = f"{int(self.value):,}"
        sc = max(0.4, fw / 260)
        org = (int(c[0] - axes[0]), int(c[1] - axes[1] - 8))
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, (0, 40, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, (90, 255, 90) if not broken else (80, 80, 255),
                    1, cv2.LINE_AA)
