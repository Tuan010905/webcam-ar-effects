# -*- coding: utf-8 -*-
"""Hình ảnh các chiêu: quả cầu plasma 3D, Kamehameha, Genki Dama, Ki blast."""
from __future__ import annotations

import math
import random
from typing import List

import cv2
import numpy as np

from .config import KI_BLUE, KI_LIGHT, PAL_GENKI, PAL_KAME, WHITE, Palette, pt
from .controllers import GenkiController, KameController, KiBlastController
from .effects import jagged
from .fx3d import Light


def _lerp(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


# =============================================================================
# QUẢ CẦU PLASMA 3D
# =============================================================================
def sphere_glow(glow: np.ndarray, fx: float, c, r: float, pal: Palette, k: float = 1.0):
    if r < 2:
        return
    cv2.circle(glow, pt(np.asarray(c) * fx), int(r * 2.3 * fx), _lerp((0, 0, 0), pal.outer, k), -1, cv2.LINE_AA)
    cv2.circle(glow, pt(np.asarray(c) * fx), int(r * 1.35 * fx), _lerp((0, 0, 0), pal.mid, k), -1, cv2.LINE_AA)


def sphere_core(frame: np.ndarray, c, r: float, now: float, pal: Palette, rings: int = 3,
                alpha: float = 1.0, crackle: bool = True) -> np.ndarray:
    """Hình cầu có gradient, vòng quỹ đạo nghiêng xoay 3D, điểm phản chiếu, tia điện."""
    if r < 2:
        return frame
    c = np.asarray(c, np.float32)
    tgt = frame if alpha >= 0.99 else frame.copy()
    steps = 7
    for i in range(steps):                                      # gradient tỏa từ tâm
        t = i / (steps - 1)
        cv2.circle(tgt, pt(c), max(1, int(r * (1 - 0.8 * t))), _lerp(pal.outer if i == 0 else pal.mid, pal.light, t),
                   -1, cv2.LINE_AA)
    cv2.circle(tgt, pt(c), max(1, int(r * 0.28)), WHITE, -1, cv2.LINE_AA)
    for i in range(rings):                                      # vòng năng lượng quay quanh cầu
        tilt = now * (1.7 + 0.6 * i) + i * 2.1
        minor = abs(math.sin(tilt)) * r * 1.0 + 2
        ang = (now * 90 * (1 + 0.3 * i) + i * 60) % 180
        cv2.ellipse(tgt, pt(c), (int(r * 1.12), int(minor)), ang, 0, 360, pal.light, 2, cv2.LINE_AA)
    cv2.ellipse(tgt, pt(c + [-r * 0.35, -r * 0.42]), (max(1, int(r * 0.24)), max(1, int(r * 0.13))), -30, 0, 360,
                WHITE, -1, cv2.LINE_AA)                         # phản chiếu (specular)
    if crackle:
        for _ in range(2):
            a = random.uniform(0, 2 * math.pi)
            d = np.array([math.cos(a), math.sin(a)], np.float32)
            path = jagged(c + d * r * 0.9, c + d * r * random.uniform(1.4, 1.9), r * 0.18, 3)
            cv2.polylines(tgt, [path.astype(np.int32)], False, pal.light, 1, cv2.LINE_AA)
    if alpha < 0.99:
        cv2.addWeighted(tgt, alpha, frame, 1 - alpha, 0, frame)
    return frame


# =============================================================================
# KAMEHAMEHA
# =============================================================================
class KameRenderer:
    def __init__(self):
        self.sparks = np.zeros((0, 2), np.float32)

    def clear(self):
        self.sparks = np.zeros((0, 2), np.float32)

    @staticmethod
    def ball_r(kc: KameController) -> float:
        return (0.12 + 0.38 * kc.ki) * kc.sw

    @staticmethod
    def beam_w(kc: KameController, now: float) -> float:
        p = kc.fire_progress(now)
        grow = min(1.0, p * kc.fire_dur / 0.15)
        fade = max(0.0, min(1.0, (1 - p) * kc.fire_dur / 0.35))
        return max(2.0, (0.45 + 0.6 * kc.ki) * kc.sw * grow * fade * (1 + 0.08 * math.sin(now * 45)))

    @staticmethod
    def blast_R(kc: KameController, now: float, W: int, H: int) -> float:
        p = kc.fire_progress(now)
        grow = 1 - (1 - min(1.0, p * kc.fire_dur / 0.5)) ** 3
        fade = max(0.0, min(1.0, (1 - p) * kc.fire_dur / 0.35))
        R = (0.3 * kc.sw + grow * (0.12 + 0.13 * kc.ki) * math.hypot(W, H)) * fade
        return max(2.0, R * (1 + 0.05 * math.sin(now * 40)))

    def update(self, dt: float, kc: KameController):
        if kc.hand is None or kc.phase != "charge":
            self.sparks = np.zeros((0, 2), np.float32)
            return
        n = int(3 + 8 * kc.ki)
        ang = np.random.uniform(0, 2 * np.pi, n)
        rad = np.random.uniform(1.0, 2.2, n) * kc.sw
        new = kc.hand + np.column_stack([np.cos(ang), np.sin(ang)]) * rad[:, None]
        self.sparks = np.vstack([self.sparks, new.astype(np.float32)])[-140:]
        self.sparks += (kc.hand - self.sparks) * min(1.0, dt * 7)
        self.sparks = self.sparks[np.linalg.norm(self.sparks - kc.hand, axis=1) > self.ball_r(kc) * 0.8]

    def lights(self, kc: KameController, now: float, W: int, H: int) -> List[Light]:
        if kc.hand is None or not kc.active:
            return []
        if kc.phase == "charge":
            r = self.ball_r(kc)
            return [(kc.hand, KI_BLUE, r * 3 + kc.sw * 0.5, 0.3 + 0.5 * kc.ki)]
        if kc.direction is not None:
            w = self.beam_w(kc, now)
            out = [(kc.hand, KI_LIGHT, w * 3, 0.9)]
            out += [(kc.hand + kc.direction * W * k, KI_BLUE, w * 2.5, 0.5) for k in (0.3, 0.7)]
            return out
        return [(kc.hand, KI_LIGHT, self.blast_R(kc, now, W, H) * 1.5, 1.0)]

    def draw_glow(self, glow: np.ndarray, fx: float, kc: KameController, now: float, W: int, H: int):
        if kc.hand is None or not kc.active:
            return
        hand = kc.hand
        if kc.phase == "charge":
            sphere_glow(glow, fx, hand, self.ball_r(kc) * (1 + 0.1 * math.sin(now * 30)), PAL_KAME)
            for s in self.sparks:
                cv2.line(glow, pt(s * fx), pt((s + (hand - s) * 0.25) * fx), KI_LIGHT, 1, cv2.LINE_AA)
            return
        diag = math.hypot(W, H)
        if kc.direction is not None:
            w = self.beam_w(kc, now)
            end = hand + kc.direction * (W + H) * 2
            cv2.line(glow, pt(hand * fx), pt(end * fx), KI_BLUE, max(1, int(w * 2.6 * fx)), cv2.LINE_AA)
            cv2.line(glow, pt(hand * fx), pt(end * fx), PAL_KAME.mid, max(1, int(w * 1.3 * fx)), cv2.LINE_AA)
            sphere_glow(glow, fx, hand, w * 0.95, PAL_KAME)
            return
        R = self.blast_R(kc, now, W, H)                    # đường hầm năng lượng lao vào camera
        sphere_glow(glow, fx, hand, R * 0.7, PAL_KAME)
        for i in range(7):
            ph = (now * 1.6 + i / 7) % 1.0
            rr = R * 0.5 + ph ** 2 * diag * 0.9
            col = _lerp((0, 0, 0), KI_BLUE, 1 - ph)
            cv2.circle(glow, pt(hand * fx), int(rr * fx), col, max(1, int((4 + 14 * (1 - ph)) * fx)), cv2.LINE_AA)
        for _ in range(26):
            a = random.uniform(0, 2 * math.pi)
            d = np.array([math.cos(a), math.sin(a)])
            cv2.line(glow, pt((hand + d * R * 0.6) * fx), pt((hand + d * diag) * fx), _lerp((0, 0, 0), KI_LIGHT, 0.6),
                     1, cv2.LINE_AA)

    def draw_core(self, frame: np.ndarray, kc: KameController, now: float) -> np.ndarray:
        if kc.hand is None or not kc.active:
            return frame
        H, W = frame.shape[:2]
        hand = kc.hand
        if kc.phase == "charge":
            for s in self.sparks:
                cv2.circle(frame, pt(s), 1, WHITE, -1)
            return sphere_core(frame, hand, self.ball_r(kc) * (1 + 0.1 * math.sin(now * 30)), now, PAL_KAME)

        if kc.direction is not None:                       # ống năng lượng bắn ngang
            w = self.beam_w(kc, now)
            d = kc.direction.astype(np.float32)
            perp = np.array([-d[1], d[0]], np.float32)
            L = (W + H) * 1.3
            s = np.linspace(0, L, 100, dtype=np.float32)
            taper = np.clip(s / (w * 1.5), 0.55, 1.0)
            wav = 1 + 0.1 * np.sin(s * 0.045 - now * 42) + 0.05 * np.sin(s * 0.13 + now * 25)
            for col, k in (((255, 195, 80), 0.5), (KI_LIGHT, 0.31), (WHITE, 0.15)):
                half = (w * k * taper * wav)[:, None]
                up = hand + d * s[:, None] + perp * half
                lo = hand + d * s[:, None] - perp * half
                cv2.fillPoly(frame, [np.vstack([up, lo[::-1]]).astype(np.int32)], col, cv2.LINE_AA)
            ang = math.degrees(math.atan2(d[1], d[0]))
            spacing = w * 1.1
            off = (now * w * 9) % spacing
            for si in np.arange(off, W + H, spacing):     # vòng chạy dọc ống -> khối trụ 3D
                ctr = hand + d * si
                cv2.ellipse(frame, pt(ctr), (max(1, int(w * 0.16)), max(1, int(w * 0.56))), ang, 0, 360,
                            (255, 240, 205), 2, cv2.LINE_AA)
            s2 = np.linspace(0, W + H, 90, dtype=np.float32)
            for phase in (0.0, math.pi):                   # dải xoắn ốc
                off2 = np.sin(s2 * 0.025 - now * 30 + phase) * w * 0.55
                pts = hand + d * s2[:, None] + perp * off2[:, None]
                cv2.polylines(frame, [pts.astype(np.int32)], False, (255, 235, 170), 2, cv2.LINE_AA)
            return sphere_core(frame, hand, w * 0.8, now, PAL_KAME, rings=2)

        R = self.blast_R(kc, now, W, H)                    # bắn thẳng vào camera
        overlay = frame.copy()
        cv2.circle(overlay, pt(hand), int(R), (255, 200, 110), -1, cv2.LINE_AA)
        cv2.circle(overlay, pt(hand), int(R * 0.65), KI_LIGHT, -1, cv2.LINE_AA)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        diag = math.hypot(W, H)
        for i in range(6):
            ph = (now * 1.6 + i / 6) % 1.0
            if ph < 0.75:
                cv2.circle(frame, pt(hand), int(R * 0.6 + ph ** 2 * diag * 0.8), KI_LIGHT,
                           max(1, int(4 * (1 - ph))), cv2.LINE_AA)
        return sphere_core(frame, hand, R * 0.45, now, PAL_KAME, rings=3)


# =============================================================================
# GENKI DAMA
# =============================================================================
class GenkiRenderer:
    def __init__(self):
        self.streams = np.zeros((0, 2), np.float32)

    def clear(self):
        self.streams = np.zeros((0, 2), np.float32)

    def update(self, dt: float, gc: GenkiController, now: float, W: int, H: int):
        if gc.phase != "charge":
            self.streams = np.zeros((0, 2), np.float32)
            return
        c, r = gc.center_radius(now)
        n = 10
        side = np.random.rand(n)
        pts = np.where(side[:, None] < 0.6,                               # năng lượng từ khắp nơi đổ về
                       np.column_stack([np.random.uniform(0, W, n), np.full(n, -5.0)]),
                       np.column_stack([np.where(np.random.rand(n) < 0.5, -5.0, W + 5.0),
                                        np.random.uniform(0, H * 0.7, n)]))
        self.streams = np.vstack([self.streams, pts.astype(np.float32)])[-220:]
        self.streams += (c - self.streams) * min(1.0, dt * 2.2)
        self.streams = self.streams[np.linalg.norm(self.streams - c, axis=1) > r * 0.9]

    def lights(self, gc: GenkiController, now: float, W: int, H: int) -> List[Light]:
        if not gc.active:
            return []
        c, r = gc.center_radius(now)
        if gc.phase == "explode":
            p = gc.explode_progress(now)
            return [(c, (255, 245, 235), math.hypot(W, H) * 0.6, 1.2 * (1 - p))]
        return [(c, PAL_GENKI.mid, r * 2.5, 0.4 + 0.5 * gc.energy)]

    def draw_glow(self, glow: np.ndarray, fx: float, gc: GenkiController, now: float, W: int, H: int):
        if not gc.active:
            return
        c, r = gc.center_radius(now)
        if gc.phase in ("charge", "throw"):
            sphere_glow(glow, fx, c, r * 0.62, PAL_GENKI, k=0.45)    # cầu lớn -> quầng gọn lại
            for s in self.streams:
                cv2.line(glow, pt(s * fx), pt((s + (c - s) * 0.07) * fx), PAL_GENKI.light, 1, cv2.LINE_AA)
        else:
            p = gc.explode_progress(now)
            diag = math.hypot(W, H)
            cv2.circle(glow, pt(c * fx), int(diag * (0.15 + 0.6 * p) * fx), _lerp((0, 0, 0), (255, 230, 200), (1 - p) ** 2.5),
                       -1, cv2.LINE_AA)
            cv2.circle(glow, pt(c * fx), int(diag * (0.1 + 0.7 * p) * fx), _lerp((0, 0, 0), WHITE, (1 - p) ** 2),
                       max(1, int(12 * fx)), cv2.LINE_AA)

    def draw_core(self, frame: np.ndarray, gc: GenkiController, now: float) -> np.ndarray:
        if not gc.active:
            return frame
        c, r = gc.center_radius(now)
        if gc.phase in ("charge", "throw"):
            for s in self.streams[::3]:
                cv2.circle(frame, pt(s), 1, WHITE, -1)
            return sphere_core(frame, c, r, now, PAL_GENKI, rings=4, alpha=0.85)
        p = gc.explode_progress(now)
        if p < 0.25:
            a = 0.9 * (1 - p / 0.25) ** 2
            frame = cv2.addWeighted(frame, 1 - a, np.full_like(frame, 255), a, 0)
        return frame


# =============================================================================
# KI BLAST
# =============================================================================
class KiBlastRenderer:
    @staticmethod
    def lights(kb: KiBlastController, pal: Palette, now: float) -> List[Light]:
        out: List[Light] = [(b.pos, pal.mid, b.radius * 5, 0.5) for b in kb.blasts]
        for e in kb.explosions:
            p = (now - e.t0) / (0.9 if e.big else 0.6)
            out.append((e.pos, (60, 170, 255), e.size * 2.5, 1.0 * max(0.0, 1 - p)))
        return out

    @staticmethod
    def draw_glow(glow: np.ndarray, fx: float, kb: KiBlastController, pal: Palette, now: float):
        for b in kb.blasts:
            if len(b.trail) > 1:
                tr = (np.array(b.trail + [b.pos]) * fx).astype(np.int32)
                cv2.polylines(glow, [tr], False, pal.outer, max(1, int(b.radius * 1.6 * fx)), cv2.LINE_AA)
            sphere_glow(glow, fx, b.pos, b.radius, pal)
        for e in kb.explosions:                            # cầu lửa nhiều lớp
            p = (now - e.t0) / (0.9 if e.big else 0.6)
            for sd in e.seeds:
                off = (sd[:2] - 0.5) * e.size * (0.3 + p)
                rr = e.size * (0.35 + 0.65 * p) * (0.5 + sd[2])
                if p < 0.3:
                    col = _lerp(WHITE, (90, 200, 255), p / 0.3)
                else:
                    col = _lerp((90, 200, 255), (10, 40, 120), (p - 0.3) / 0.7)
                col = _lerp((0, 0, 0), col, (1 - p) ** 0.7)
                cv2.circle(glow, pt((e.pos + off) * fx), max(1, int(rr * fx)), col, -1, cv2.LINE_AA)

    @staticmethod
    def draw_core(frame: np.ndarray, kb: KiBlastController, pal: Palette, now: float):
        for b in kb.blasts:
            sphere_core(frame, b.pos, b.radius, now, pal, rings=1, crackle=False)
        for e in kb.explosions:
            p = (now - e.t0) / (0.9 if e.big else 0.6)
            if p < 0.25:
                cv2.circle(frame, pt(e.pos), max(1, int(e.size * 0.35 * (1 - p * 4))), WHITE, -1, cv2.LINE_AA)
            elif p > 0.4:                                   # khói xám
                ov = frame.copy()
                for sd in e.seeds[:4]:
                    off = (sd[:2] - 0.5) * e.size * (0.4 + p) + np.array([0, -e.size * p * 0.5])
                    cv2.circle(ov, pt(e.pos + off), int(e.size * (0.3 + 0.4 * p) * (0.6 + sd[2] * 0.6)),
                               (70, 72, 78), -1, cv2.LINE_AA)
                cv2.addWeighted(ov, 0.35 * (1 - p), frame, 1 - 0.35 * (1 - p), 0, frame)
