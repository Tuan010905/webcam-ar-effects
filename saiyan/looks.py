# -*- coding: utf-8 -*-
"""Các kiểu biến hình: ảnh gốc + màu tóc/mắt + phụ kiện + hiệu ứng rơi + màu hào quang."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import TINT_GOLD, Form, Palette

BGR = Tuple[int, int, int]


@dataclass
class Look:
    photo: str
    form: Form
    hair: Optional[BGR] = None        # None = giữ màu tóc thật
    eye: Optional[BGR] = None
    accessory: Optional[str] = None   # crown | halo | cat | horns | flowers
    weather: Optional[str] = None     # petals | snow | embers | feathers | sparkles


def _form(name: str, aura: BGR, rim: BGR, bolts: float = 0.0, strength: float = 0.45) -> Form:
    light = tuple(int(c + (255 - c) * 0.6) for c in aura)
    return Form(name, aura, rim, light, (aura, light), bolts, strength, 0, (255, 255, 255),
                TINT_GOLD, 0.0, Palette(aura, light, rim))


A, B, C = "nguoi_yeu.jpg", "nguoi_yeu_2.jpg", "nguoi_yeu_3.jpg"
LOOKS: List[Look] = [
    Look(A, _form("NGUYEN BAN", (190, 110, 255), (235, 215, 255)), weather="sparkles"),
    Look(C, _form("SUPER SAIYAN", (20, 190, 255), (200, 250, 255), 0.25, 0.8), (70, 215, 255), (190, 220, 60)),
    Look(C, _form("NU HOANG BANG", (255, 190, 90), (255, 245, 225)), (250, 225, 195), (255, 190, 70), "crown", "snow"),
    Look(B, _form("TIEN LUA", (30, 80, 255), (150, 210, 255), 0.0, 0.8), (45, 50, 235), (40, 120, 255), None, "embers"),
    Look(C, _form("THIEN THAN", (150, 225, 255), (240, 252, 255)), (165, 225, 250), None, "halo", "feathers"),
    Look(B, _form("MEO HONG", (200, 130, 255), (240, 220, 255)), (205, 150, 255), (120, 200, 90), "cat", "sparkles"),
    Look(C, _form("AC QUY", (200, 30, 130), (255, 150, 220), 0.2, 0.7), (150, 40, 110), (40, 40, 255), "horns", "embers"),
    Look(B, _form("HOA ANH DAO", (190, 150, 255), (235, 225, 255)), None, None, "flowers", "petals"),
]


# =============================================================================
# PHỤ KIỆN: vẽ trong hệ tọa độ ảnh mẫu (mặt rộng 260 px) -> tự bám theo đầu
# =============================================================================
class _Layer:
    """Vẽ BGRA có khử răng cưa (siêu lấy mẫu 2x)."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.img = np.zeros((h * 2, w * 2, 3), np.uint8)
        self.a = np.zeros((h * 2, w * 2), np.uint8)

    @staticmethod
    def _p(pts):
        return (np.asarray(pts, np.float32) * 2).astype(np.int32)

    def poly(self, pts, col, line=None):
        p = self._p(pts)
        cv2.fillPoly(self.img, [p], col)
        cv2.fillPoly(self.a, [p], 255)
        if line:
            cv2.polylines(self.img, [p], True, line, 4, cv2.LINE_AA)

    def circle(self, c, r, col):
        c = tuple(int(v) for v in self._p(c))
        cv2.circle(self.img, c, int(r * 2), col, -1, cv2.LINE_AA)
        cv2.circle(self.a, c, int(r * 2), 255, -1)

    def ellipse(self, c, axes, ang, col, th=-1, a0=0, a1=360):
        c = tuple(int(v) for v in self._p(c))
        ax = (int(axes[0] * 2), int(axes[1] * 2))
        cv2.ellipse(self.img, c, ax, ang, a0, a1, col, th * 2 if th > 0 else -1, cv2.LINE_AA)
        cv2.ellipse(self.a, c, ax, ang, a0, a1, 255, th * 2 if th > 0 else -1)

    def line(self, a, b, col, th):
        a, b = (tuple(int(v) for v in self._p(q)) for q in (a, b))
        cv2.line(self.img, a, b, col, int(th * 2), cv2.LINE_AA)
        cv2.line(self.a, a, b, 255, int(th * 2))

    def result(self, glow: Optional[BGR] = None, glow_k: float = 0.6) -> np.ndarray:
        size = (self.w, self.h)
        a = cv2.resize(self.a, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        rgb = cv2.resize((self.img * (self.a[..., None] > 0)).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        if glow is not None:
            g = np.clip(cv2.GaussianBlur(a, (0, 0), 14) * 1.6, 0, 1) * glow_k * (1 - a)
            rgb += g[..., None] * np.array(glow, np.float32)
            a = a + g
        return np.dstack([rgb, a])          # đã nhân sẵn alpha


def _hair_top(head: np.ndarray, x: float) -> float:
    col = head[:, int(np.clip(x, 0, head.shape[1] - 1))]
    ys = np.flatnonzero(col > 0.5)
    return float(ys[0]) if len(ys) else 130.0


def draw_accessory(kind: str, head: np.ndarray, P: np.ndarray) -> np.ndarray:
    h, w = head.shape
    L = _Layer(h, w)
    cx = float(P[[234, 454], 0].mean())
    top = _hair_top(head, cx)
    glow = None
    if kind == "crown":
        y = top + 34
        xs = np.linspace(cx - 118, cx + 118, 11)
        arc = lambda x: y + 34 * ((x - cx) / 118) ** 2
        pts = [(xs[0], arc(xs[0]) + 12)]
        for i, x in enumerate(xs):
            peak = (62 + 48 * (1 - abs(x - cx) / 118)) if i % 2 == 1 else 8
            pts.append((x, arc(x) - peak))
        pts += [(x, arc(x) + 14) for x in xs[::-1]]
        L.poly(pts, (250, 225, 185), (255, 255, 255))
        for i, x in enumerate(xs):
            if i % 2 == 1:
                tip = arc(x) - (62 + 48 * (1 - abs(x - cx) / 118))
                L.poly([(x, tip), (x, arc(x)), (x + 11, arc(x) - 4)], (215, 165, 90))
                L.circle((x, tip), 6, (255, 255, 255))
            L.circle((x, arc(x) + 3), 5, (255, 150, 60) if i % 2 else (255, 250, 240))
        glow = (255, 220, 160)
    elif kind == "halo":
        c = (cx, top - 34)
        L.ellipse(c, (128, 32), 0, (90, 205, 255), 13)
        L.ellipse(c, (128, 32), 0, (225, 250, 255), 5)
        glow = (130, 225, 255)
    elif kind == "cat":
        for s in (-1, 1):
            bx = cx + s * 98
            by = _hair_top(head, bx) + 34
            tip = (bx + s * 34, by - 132)
            L.poly([(bx - s * 62, by - 14), (bx - s * 30, by - 74), tip, (bx + s * 46, by - 46), (bx + s * 56, by + 34)],
                   (190, 130, 245), (150, 90, 215))
            L.poly([(bx - s * 34, by - 18), (bx - s * 10, by - 64), (tip[0] - s * 4, tip[1] + 26),
                    (bx + s * 30, by - 34), (bx + s * 34, by + 12)], (225, 205, 255))
    elif kind == "horns":
        for s in (-1, 1):
            bx = cx + s * 82
            by = _hair_top(head, bx) + 34
            n = 14
            t = np.linspace(0, 1, n)
            mx = bx + s * (70 * np.sin(t * 1.9))
            my = by - 150 * t + 18 * t * t
            r = 25 * (1 - t) ** 0.75 + 0.5
            dx, dy = np.gradient(mx), np.gradient(my)
            ln = np.hypot(dx, dy)
            left = np.column_stack([mx - dy / ln * r, my + dx / ln * r])
            right = np.column_stack([mx + dy / ln * r, my - dx / ln * r])
            L.poly(np.vstack([left, right[::-1]]), (45, 22, 48), (110, 50, 120))
            mid = np.column_stack([mx, my])
            L.poly(np.vstack([left, mid[::-1]]), (85, 42, 92))
            for i in range(2, n - 3, 2):
                L.line(left[i], right[i], (35, 15, 38), 2)
        glow = (170, 20, 110)
    elif kind == "flowers":
        rng = np.random.default_rng(5)
        for i, u in enumerate(np.linspace(-1, 1, 9)):
            x = cx + u * 128
            y = max(_hair_top(head, x), top) + 26 + 10 * abs(u)
            for k in (-1, 1):
                L.ellipse((x + k * 20, y + 8), (18, 7), 35 * k + float(rng.uniform(-20, 20)), (90, 170, 100))
        for i, u in enumerate(np.linspace(-1, 1, 9)):
            x = cx + u * 128
            y = max(_hair_top(head, x), top) + 26 + 10 * abs(u)
            r = 13 + 4 * (i % 2)
            base = [(215, 180, 255), (235, 220, 255), (185, 140, 250)][i % 3]
            rot = float(rng.uniform(0, 1.2))
            for k in range(5):
                a = rot + k * 2 * math.pi / 5
                L.circle((x + math.cos(a) * r, y + math.sin(a) * r), r * 0.78, base)
            L.circle((x, y), r * 0.42, (110, 220, 255))
    return L.result(glow)


def paint_face(kind: Optional[str], tex: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Chi tiết vẽ lên da (cử động theo mặt): ria mèo, má hồng, dấu trên trán."""
    out = tex.copy()
    if kind == "cat":
        ov = out.copy()
        for c in (P[50], P[280]):
            cv2.circle(ov, tuple(int(v) for v in c), 26, (150, 120, 255), -1, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 1)
        bl = np.zeros(out.shape[:2], np.float32)
        for c in (P[50], P[280]):
            cv2.circle(bl, tuple(int(v) for v in c), 22, 1.0, -1)
        bl = cv2.GaussianBlur(bl, (0, 0), 11)[..., None] * 0.45
        out = (out * (1 - bl) + ov * bl).astype(np.uint8)
        nose = P[4]
        cv2.ellipse(out, (int(nose[0]), int(nose[1] + 2)), (11, 8), 0, 0, 360, (120, 90, 235), -1, cv2.LINE_AA)
        for s, root in ((-1, P[205]), (1, P[425])):
            for k in (-1, 0, 1):
                a = root + (-s * 4, k * 10)
                b = a + (s * 46, k * 13 - 4)
                cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), (70, 50, 70), 2, cv2.LINE_AA)
    elif kind == "crown":
        c = P[151]
        pts = np.array([(0, -17), (8, 0), (0, 17), (-8, 0)], np.float32) + c
        cv2.fillPoly(out, [pts.astype(np.int32)], (255, 190, 90), cv2.LINE_AA)
        cv2.circle(out, (int(c[0] - 2), int(c[1] - 4)), 2, (255, 255, 255), -1, cv2.LINE_AA)
    elif kind == "horns":
        for s, i in ((-1, 145), (1, 374)):
            p = P[i] + (0, 14)
            pts = np.array([(-4, 0), (4, 0), (0, 36)], np.float32) + p
            cv2.fillPoly(out, [pts.astype(np.int32)], (110, 20, 90), cv2.LINE_AA)
    return out


# =============================================================================
# THỜI TIẾT: cánh hoa, tuyết, tàn lửa, lông vũ, lấp lánh
# =============================================================================
class Weather:
    def __init__(self, W: int, H: int, n: int = 46):
        self.W, self.H, self.n = W, H, n
        self.kind: Optional[str] = None
        self.items: List[dict] = []

    def clear(self):
        self.kind, self.items = None, []

    def _new(self, anywhere: bool) -> dict:
        r = np.random.rand
        z = 0.5 + 1.1 * r()
        up = self.kind == "embers"
        y = r() * self.H if anywhere else (self.H + 20 if up else -20)
        return {"x": r() * self.W, "y": y, "z": z, "a": r() * 6.3, "w": (r() - 0.5) * 3, "ph": r() * 6.3}

    def update(self, kind: Optional[str], dt: float, now: float):
        if kind != self.kind:
            self.kind = kind
            self.items = [self._new(True) for _ in range(self.n)] if kind else []
        speed = {"petals": 75, "snow": 95, "embers": -130, "feathers": 45, "sparkles": -12}.get(kind, 0)
        sway = {"petals": 55, "snow": 25, "embers": 30, "feathers": 70, "sparkles": 8}.get(kind, 0)
        for i, p in enumerate(self.items):
            p["y"] += speed * p["z"] * dt
            p["x"] += math.sin(now * 1.4 + p["ph"]) * sway * dt
            p["a"] += p["w"] * dt
            if not -40 < p["y"] < self.H + 40:
                self.items[i] = self._new(False)

    def draw(self, frame: np.ndarray, now: float, front: bool):
        """front=False: lớp xa (sau lưng người), front=True: vài hạt gần ống kính."""
        su = self.W / 960
        for p in self.items:
            if (p["z"] > 1.4) != front:
                continue
            s, c = p["z"] * su, (int(p["x"]), int(p["y"]))
            deg = math.degrees(p["a"])
            k = abs(math.cos(p["a"] * 1.7)) * 0.8 + 0.2
            if self.kind == "petals":
                cv2.ellipse(frame, c, (int(10 * s), max(1, int(6 * s * k))), deg, 0, 360, (215, 180, 255), -1, cv2.LINE_AA)
                cv2.ellipse(frame, c, (int(5 * s), max(1, int(2 * s * k))), deg, 0, 360, (240, 225, 255), -1, cv2.LINE_AA)
            elif self.kind == "snow":
                cv2.circle(frame, c, max(1, int(3.2 * s)), (255, 250, 245), -1, cv2.LINE_AA)
            elif self.kind == "embers":
                f = 0.6 + 0.4 * math.sin(now * 9 + p["ph"])
                cv2.circle(frame, c, max(1, int(3 * s)), (int(40 * f), int(130 * f), 255), -1, cv2.LINE_AA)
            elif self.kind == "feathers":
                cv2.ellipse(frame, c, (int(17 * s), max(1, int(5 * s * k))), deg, 0, 360, (250, 252, 255), -1, cv2.LINE_AA)
                d = np.array([math.cos(p["a"]), math.sin(p["a"])]) * 19 * s
                cv2.line(frame, (int(c[0] - d[0]), int(c[1] - d[1])), (int(c[0] + d[0]), int(c[1] + d[1])),
                         (205, 215, 225), 1, cv2.LINE_AA)
            elif self.kind == "sparkles":
                f = max(0.0, math.sin(now * 2.5 + p["ph"]))
                r = int(7 * s * f)
                if r > 1:
                    cv2.line(frame, (c[0] - r, c[1]), (c[0] + r, c[1]), (245, 235, 255), 1, cv2.LINE_AA)
                    cv2.line(frame, (c[0], c[1] - r), (c[0], c[1] + r), (245, 235, 255), 1, cv2.LINE_AA)
