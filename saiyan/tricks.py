# -*- coding: utf-8 -*-
"""Các trò bằng cử chỉ khi đã biến thành người trong ảnh.

  Bắn tim ngón tay | tim to bằng 2 tay | chữ V (đếm ngược tự chụp) | chỉ 1 ngón (viết trong không khí)
  xòe bàn tay (cầu phép) | like (pháo hoa) | tay rock (phân thân) | hôn gió | cười tươi (lấp lánh)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import WHITE, pt
from .effects import Popups
from .tracking import TrackResult

PINK, RED, GOLD = (200, 120, 255), (90, 60, 255), (90, 220, 255)


# =============================================================================
# NHẬN CỬ CHỈ
# =============================================================================
def fingers(lm: np.ndarray) -> List[bool]:
    """[trỏ, giữa, áp út, út] có duỗi thẳng không (không phụ thuộc hướng bàn tay)."""
    w = lm[0]
    out = []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        a, b = lm[pip] - lm[mcp], lm[tip] - lm[pip]
        straight = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6) > 0.6
        out.append(straight and np.linalg.norm(lm[tip] - w) > 1.12 * np.linalg.norm(lm[pip] - w))
    return out


def classify(lm: np.ndarray) -> str:
    size = float(np.linalg.norm(lm[0] - lm[9])) + 1e-6
    f = fingers(lm)
    pinch = np.linalg.norm(lm[4] - lm[8]) / size
    # tim ngón tay: đầu cái + đầu trỏ bắt chéo, ba ngón kia gập
    if pinch < 0.38 and not any(f[1:]) and np.linalg.norm(lm[8] - lm[0]) / size > 1.0:
        return "finger_heart"
    if f == [True, True, False, False]:
        return "peace"
    if f == [True, False, False, True]:
        return "rock"
    if f == [True, False, False, False]:
        return "point"
    if all(f):
        return "palm"
    if not any(f):
        thumb = lm[4] - lm[2]
        if -thumb[1] > 0.45 * size and lm[4][1] < lm[[5, 9, 13, 17], 1].min() - 0.15 * size:
            return "like"
        return "fist"
    return ""


def two_hand_heart(a: np.ndarray, b: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """Hai tay chụm đầu trỏ ở trên, đầu cái ở dưới -> trả về (tâm, cỡ)."""
    size = (np.linalg.norm(a[0] - a[9]) + np.linalg.norm(b[0] - b[9])) / 2 + 1e-6
    top, bot = (a[8] + b[8]) / 2, (a[4] + b[4]) / 2
    if (np.linalg.norm(a[8] - b[8]) < 0.6 * size and np.linalg.norm(a[4] - b[4]) < 0.6 * size
            and bot[1] - top[1] > 0.3 * size and np.linalg.norm(a[0] - b[0]) > 0.8 * size):
        return (top + bot) / 2, float(size)
    return None


# =============================================================================
# HÌNH VẼ
# =============================================================================
_t = np.linspace(0, 2 * np.pi, 40)
HEART = np.column_stack([16 * np.sin(_t) ** 3,
                         -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t))]) / 16


def draw_heart(img, c, r: float, col, rot: float = 0.0, squash: float = 1.0, shiny: bool = True):
    if r < 2:
        return
    ca, sa = math.cos(rot), math.sin(rot)
    p = HEART * (r * squash, r) @ np.array([[ca, sa], [-sa, ca]])
    c = np.asarray(c, np.float64)
    cv2.fillPoly(img, [(p + c).astype(np.int32)], tuple(int(v * 0.62) for v in col), cv2.LINE_AA)
    cv2.fillPoly(img, [(p * 0.9 + c - r * 0.04).astype(np.int32)], col, cv2.LINE_AA)
    if shiny and r > 6:
        hi = tuple(int(v + (255 - v) * 0.65) for v in col)
        cv2.ellipse(img, pt(c + (-0.42 * r * squash, -0.38 * r)), (max(1, int(r * .2 * squash)), max(1, int(r * .13))),
                    -35, 0, 360, hi, -1, cv2.LINE_AA)


@dataclass
class Bit:
    kind: str                # heart | spark | kiss
    pos: np.ndarray
    vel: np.ndarray
    size: float
    col: Tuple[int, int, int]
    life: float
    max_life: float
    grow: float = 0.0
    grav: float = 0.0
    rot: float = 0.0


class Tricks:
    MAX_BITS = 260

    def __init__(self, W: int, H: int, audio):
        self.W, self.H, self.su, self.audio = W, H, W / 960, audio
        self.popups: Optional[Popups] = None
        self.clear()

    def clear(self):
        self.bits: List[Bit] = []
        self.hold: Dict[str, float] = {}
        self.cool: Dict[str, float] = {}
        self.strokes: List[dict] = []          # nét viết trong không khí
        self.pen: Dict[str, dict] = {}
        self.orbs: Dict[str, float] = {}
        self.orb_pos: Dict[str, Tuple[np.ndarray, float]] = {}
        self.big_heart = 0.0
        self.big_at: Optional[Tuple[np.ndarray, float]] = None
        self.rockets: List[dict] = []
        self.shot_at: Optional[float] = None   # giờ tự chụp
        self.want_shot = False
        self.flash = 0.0
        self.clone = 0.0
        self.clone_on = False
        self.kiss_near = -1e9
        self.smile = 0.0
        self.busy = False                      # đang có cử chỉ trò -> chặn gồng / chiêu nhầm

    # ------------------------------------------------------------------
    def _bit(self, *a, **k):
        if len(self.bits) < self.MAX_BITS:
            self.bits.append(Bit(*a, **k))

    def burst(self, pos, n: int, kind: str, cols, speed, size, life=1.4, grav=0.0):
        for _ in range(n):
            a, v = random.uniform(0, 6.283), random.uniform(*speed) * self.su
            self._bit(kind, np.array(pos, np.float32), np.array([math.cos(a), math.sin(a)], np.float32) * v,
                      random.uniform(*size) * self.su, random.choice(cols), life, life, grav=grav,
                      rot=random.uniform(-.5, .5))

    def blow_kiss(self, pos):
        for i in range(7):
            self._bit("kiss", np.array(pos, np.float32) + np.random.randn(2).astype(np.float32) * 10,
                      np.array([random.choice((-1, 1)) * random.uniform(120, 330), random.uniform(-170, 120)], np.float32) * self.su,
                      random.uniform(9, 15) * self.su, random.choice((PINK, RED)), 1.7 + .1 * i, 1.7 + .1 * i, grow=1.5,
                      rot=random.uniform(-.4, .4))
        if self.popups:
            self.popups.show("trick", "CHU~", self._now, dur=1.0, color=(220, 170, 255), scale=1.6)
        self.audio.play_fx("kiblast", 0.4)

    def firework(self, x: float):
        self.rockets.append({"pos": np.array([x, self.H + 5.0]), "vy": -self.H * random.uniform(1.0, 1.25),
                             "top": self.H * random.uniform(.15, .4)})
        self.audio.play_fx("kiblast", 0.5)

    def start_shot(self, now: float):
        if self.shot_at is None:
            self.shot_at = now + 3.0

    def _held(self, key: str, on: bool, dt: float, need: float) -> bool:
        h = self.hold.get(key, 0.0)
        self.hold[key] = min(need * 2, h + dt) if on else max(0.0, h - 2 * dt)
        return on and self.hold[key] >= need

    def _ready(self, key: str, now: float, gap: float) -> bool:
        if now - self.cool.get(key, -1e9) < gap:
            return False
        self.cool[key] = now
        return True

    # ------------------------------------------------------------------
    def update(self, tr: TrackResult, now: float, dt: float, enabled: bool, color):
        self._now = now
        self.busy, self.want_shot = False, False
        hands = [(lm, lab) for lm, lab in tr.hands] if enabled else []
        # nhãn trái/phải có thể trùng -> đặt khóa riêng
        keyed, used = [], set()
        for lm, lab in hands:
            k = lab if lab not in used else lab + "2"
            used.add(k)
            keyed.append((k, lm, classify(lm), float(np.linalg.norm(lm[0] - lm[9]))))

        # ---- tim to bằng hai tay ----
        hh = two_hand_heart(keyed[0][1], keyed[1][1]) if len(keyed) == 2 else None
        if hh is not None:
            self.busy = True
            old = self.big_at
            self.big_at = hh if old is None else (old[0] * .5 + hh[0] * .5, old[1] * .7 + hh[1] * .3)
        was = self.big_heart
        self.big_heart = min(1.0, self.big_heart + dt * 1.6) if hh else max(0.0, self.big_heart - dt * 2)
        if hh and was < 1 <= self.big_heart:
            self.burst(self.big_at[0], 34, "heart", (PINK, RED, (215, 180, 255)), (120, 480), (7, 20), 1.8, 60)
            if self.popups:
                self.popups.show("trick", "LOVE!", now, dur=1.4, color=(200, 140, 255), scale=1.9)
        if self.big_heart <= 0:
            self.big_at = None

        shapes = [] if hh else keyed
        # ---- tim ngón tay ----
        for k, lm, g, s in shapes:
            on = g == "finger_heart"
            if on:
                self.busy = True
            if self._held("fh" + k, on, dt, .15) and self._ready("fh" + k, now, .13):
                p = (lm[4] + lm[8]) / 2
                self._bit("heart", p.astype(np.float32), np.array([random.uniform(-45, 45), -random.uniform(90, 190)], np.float32) * self.su,
                          random.uniform(.2, .42) * s, random.choice((PINK, RED)), 1.9, 1.9, rot=random.uniform(-.4, .4))
        # ---- chữ V: đếm ngược tự chụp ----
        v = any(g == "peace" for _, _, g, _ in shapes)
        self.busy |= v
        if self._held("peace", v, dt, .5) and self.shot_at is None and self._ready("peace", now, 6.0):
            self.start_shot(now)
        if not enabled:
            self.shot_at = None
        if self.shot_at is not None:
            left = self.shot_at - now
            if left <= 0:
                self.want_shot, self.shot_at, self.flash = True, None, 1.0
            elif self.popups:
                self.popups.show("count", str(int(math.ceil(left))), now, dur=.2, color=WHITE, scale=3.0, y_frac=.2)
        self.flash = max(0.0, self.flash - dt * 2.5)
        # ---- viết trong không khí ----
        for k, lm, g, s in shapes:
            on = self._held("pt" + k, g == "point", dt, .12)
            if g == "point":
                self.busy = True
            if on:
                tip = lm[8].astype(np.float32)
                st = self.pen.get(k)
                if st is None:
                    st = {"pts": [], "col": color}
                    self.pen[k] = st
                    self.strokes.append(st)
                if st["pts"]:
                    tip = st["pts"][-1][0] * .45 + tip * .55
                st["pts"].append((tip, now))
        for k in list(self.pen):
            if not any(kk == k and g == "point" for kk, _, g, _ in shapes):
                del self.pen[k]
        for st in self.strokes:
            st["pts"] = [q for q in st["pts"] if now - q[1] < 6.0][-300:]
        self.strokes = [st for st in self.strokes if st["pts"]]
        # ---- cầu phép trên lòng bàn tay ----
        live = set()
        for k, lm, g, s in shapes:
            if g == "palm":
                live.add(k)
                c = lm[[5, 9, 13, 17]].mean(0) + np.array([0, -1.5 * s], np.float32)
                o = self.orb_pos.get(k)
                self.orb_pos[k] = (c if o is None else o[0] * .5 + c * .5, s)
                self.orbs[k] = min(1.0, self.orbs.get(k, 0) + dt * 1.2)
        for k in list(self.orbs):
            if k not in live:
                self.orbs[k] -= dt * 2.5
                if self.orbs[k] <= 0:
                    del self.orbs[k]
                    self.orb_pos.pop(k, None)
        # ---- like: pháo hoa ----
        for k, lm, g, s in shapes:
            if g == "like":
                self.busy = True
            if self._held("lk" + k, g == "like", dt, .3) and self._ready("lk", now, .45):
                self.firework(random.uniform(.08, .92) * self.W)
        # ---- rock: bật/tắt phân thân ----
        rk = any(g == "rock" for _, _, g, _ in shapes)
        self.busy |= rk
        if self._held("rock", rk, dt, .4) and self._ready("rock", now, 2.0):
            self.clone_on = not self.clone_on
            if self.popups:
                self.popups.show("trick", "PHAN THAN!" if self.clone_on else "HOP NHAT!", now, dur=1.2, color=color, scale=1.5)
        self.clone = min(1.0, self.clone + dt * 2) if (self.clone_on and enabled) else max(0.0, self.clone - dt * 2.5)
        # ---- hôn gió: đưa tay lên miệng rồi đưa ra ----
        f = tr.face
        if f is not None and enabled:
            fw = float(np.linalg.norm(f[454] - f[234])) + 1e-6
            mouth = f[[13, 14]].mean(0)
            d = min([float(np.linalg.norm(lm[[8, 12, 16]] - mouth, axis=1).min()) for _, lm, _, _ in shapes] or [1e9]) / fw
            if d < .33:
                self.kiss_near = now
            elif .55 < d < 50 and now - self.kiss_near < .6 and self._ready("kiss", now, 1.5):
                self.kiss_near = -1e9
                self.blow_kiss(mouth)
            # ---- cười tươi: lấp lánh ----
            smile = float(np.linalg.norm(f[61] - f[291])) / fw > .455
            self.smile = min(1.0, self.smile + dt * 2) if smile else max(0.0, self.smile - dt * 2)
            if self.smile > .8 and self._ready("sm", now, .16):
                a = random.uniform(0, 6.283)
                self._bit("spark", (f.mean(0) + np.array([math.cos(a) * .8, math.sin(a) * .95]) * fw).astype(np.float32),
                          np.array([0, -18], np.float32), random.uniform(6, 14) * self.su, (200, 235, 255), .9, .9)
        else:
            self.smile = 0.0

        # ---- vật lý ----
        for b in self.bits:
            b.life -= dt
            b.pos = b.pos + b.vel * dt
            b.vel[1] += b.grav * self.su * dt
            if b.kind == "heart":
                b.pos[0] += math.sin(now * 3 + b.size) * 22 * dt
            b.size *= 1 + b.grow * dt
        self.bits = [b for b in self.bits if b.life > 0]
        alive = []
        for r in self.rockets:
            r["pos"][1] += r["vy"] * dt
            if r["pos"][1] <= r["top"]:
                c = random.choice((PINK, GOLD, (255, 200, 90), (140, 255, 140), RED))
                self.burst(r["pos"], 38, "spark", (c, WHITE), (90, 330), (3, 7), 1.3, 120)
                self.burst(r["pos"], 5, "heart", (PINK, RED), (60, 160), (8, 14), 1.4, 80)
                self.audio.play_fx("explosion", .35)
            else:
                alive.append(r)
        self.rockets = alive

    # ------------------------------------------------------------------
    def draw_clones(self, frame: np.ndarray, mask: Optional[np.ndarray], now: float) -> np.ndarray:
        """Hai phân thân nhỏ hơn đứng sau lưng (không đè lên người thật)."""
        if self.clone <= 0.02 or mask is None:
            return frame
        W, H = self.W, self.H
        m = cv2.resize(mask, (W, H))
        src, out = frame, frame
        p = 1 - (1 - self.clone) ** 3
        bg = np.clip((m - .2) / .6, 0, 1)
        acc = np.zeros((H, W), np.float32)
        for s in (-1, 1):
            z = .78
            dx = s * p * W * .30 + (1 - z) * W / 2
            M = np.array([[z, 0, dx], [0, z, (1 - z) * H * .95 + math.sin(now * 2 + s) * 5]], np.float32)
            im = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR)
            a = cv2.warpAffine(bg.astype(np.float32), M, (W, H))
            a = a * (1 - bg) * .92 * p
            a = np.clip(a, 0, 1).astype(np.float32)
            out = cv2.blendLinear(im, out, a, 1 - a)
            acc = np.maximum(acc, a)
        return out

    def draw_glow(self, glow: np.ndarray, fx: float, now: float, color):
        for st in self.strokes:
            if len(st["pts"]) > 1:
                q = (np.array([a for a, _ in st["pts"]]) * fx).astype(np.int32)
                cv2.polylines(glow, [q], False, st["col"], max(2, int(13 * self.su * fx)), cv2.LINE_AA)
        for k, v in self.orbs.items():
            c, s = self.orb_pos[k]
            cv2.circle(glow, pt(c * fx), max(1, int(s * .8 * v * fx)), tuple(int(x * .5) for x in color), -1, cv2.LINE_AA)
        if self.big_at is not None:
            c, s = self.big_at
            r = s * (1.1 + .12 * math.sin(now * 7)) * self.big_heart
            draw_heart(glow, c * fx, r * 1.25 * fx, (90, 45, 130), shiny=False)
        for r in self.rockets:
            p = r["pos"] * fx
            cv2.line(glow, pt(p), pt(p + (0, 22 * self.su)), GOLD, 2, cv2.LINE_AA)
        for b in self.bits:
            if b.kind == "spark":
                a = b.life / b.max_life
                cv2.circle(glow, pt(b.pos * fx), max(1, int(b.size * fx)), tuple(int(x * a * .6) for x in b.col), -1)

    def draw_core(self, frame: np.ndarray, now: float, color) -> np.ndarray:
        for st in self.strokes:
            if len(st["pts"]) > 1:
                q = np.array([a for a, _ in st["pts"]]).astype(np.int32)
                cv2.polylines(frame, [q], False, WHITE, max(2, int(4 * self.su)), cv2.LINE_AA)
        light = tuple(int(x + (255 - x) * .6) for x in color)
        for k, v in self.orbs.items():
            c, s = self.orb_pos[k]
            r = s * .42 * v * (1 + .06 * math.sin(now * 9))
            for i in range(6):
                t = i / 5
                cv2.circle(frame, pt(c), max(1, int(r * (1 - .75 * t))),
                           tuple(int(a + (255 - a) * t) for a in color), -1, cv2.LINE_AA)
            for i in range(3):                  # vòng quỹ đạo 3D
                cv2.ellipse(frame, pt(c), (max(1, int(r * 1.45)), max(1, int(abs(math.sin(now * 1.8 + i * 2)) * r * 1.2) + 1)),
                            (now * 80 + i * 60) % 180, 0, 360, light, 2, cv2.LINE_AA)
        if self.big_at is not None:
            c, s = self.big_at
            beat = 1 + .1 * max(0.0, math.sin(now * 7)) ** 3
            draw_heart(frame, c, s * 1.0 * beat * self.big_heart, (120, 70, 255), squash=.75 + .25 * abs(math.cos(now * 1.6)))
        for b in self.bits:
            a = b.life / b.max_life
            if b.kind == "spark":
                r = max(1, int(b.size * a))
                c = pt(b.pos)
                cv2.line(frame, (c[0] - r, c[1]), (c[0] + r, c[1]), WHITE, 1, cv2.LINE_AA)
                cv2.line(frame, (c[0], c[1] - r), (c[0], c[1] + r), WHITE, 1, cv2.LINE_AA)
            else:
                k = min(1.0, (b.max_life - b.life) / .15) * min(1.0, a * 4)
                draw_heart(frame, b.pos, b.size * k, b.col, b.rot + .25 * math.sin(now * 4 + b.size),
                           .6 + .4 * abs(math.cos(now * 2.2 + b.size)))
        return frame

    def draw_flash(self, frame: np.ndarray) -> np.ndarray:
        if self.flash > .02:
            return cv2.addWeighted(frame, 1 - .8 * self.flash, np.full_like(frame, 255), .8 * self.flash, 0)
        return frame
