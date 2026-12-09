# -*- coding: utf-8 -*-
"""Hiệu ứng tạo chiều sâu / cảm giác 3D kiểu điện ảnh:
- xóa phông + tối nền (chân dung)        - chiếu sáng người bằng nguồn năng lượng
- tia sáng thể tích (god rays)           - méo không khí vì nhiệt
- lệch màu (chromatic aberration)        - vignette, lens flare
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import pt

Light = Tuple[np.ndarray, Sequence[int], float, float]   # (vị trí px, màu BGR, bán kính px, cường độ)


class Fx3D:
    def __init__(self, W: int, H: int, fx: float):
        self.W, self.H, self.fx = W, H, fx
        self.fw, self.fh = int(W * fx), int(H * fx)
        # lưới tọa độ cho chiếu sáng (1/4 độ phân giải - ánh sáng mềm nên đủ)
        self.lw, self.lh = W // 4, H // 4
        yy, xx = np.mgrid[0:self.lh, 0:self.lw].astype(np.float32)
        self.lx, self.ly = xx * 4 + 2, yy * 4 + 2
        # vignette
        yv, xv = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xv - W / 2) / (W / 2)) ** 2 + ((yv - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
        vig = np.clip(1.0 - 0.75 * d ** 2.2, 0.35, 1.0)
        self.vig = cv2.merge([(vig * 255).astype(np.uint8)] * 3)
        # méo nhiệt: lưới gốc + noise 2 kênh cuộn dọc
        self.map_x, self.map_y = xv, yv
        rng = np.random.default_rng(11)
        hw, hh = W // 4, H // 4
        n = [cv2.resize(rng.random((hh // 6 + 2, hw // 10 + 2)).astype(np.float32) * 2 - 1, (hw, hh * 2),
                        interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        self.heat_noise = [np.vstack([a, a[:hh]]) for a in n]
        self.heat_off = 0.0

    # -------------------------------------------------------------------
    def background(self, frame: np.ndarray, mask_fx: Optional[np.ndarray], darken: float, blur: bool) -> np.ndarray:
        """Làm tối + nhòe hậu cảnh (giữ người sắc nét) -> tách lớp như chụp chân dung."""
        if mask_fx is None or (darken >= 0.99 and not blur):
            return frame
        m = cv2.resize(mask_fx, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        m = np.clip((m - 0.2) / 0.6, 0, 1).astype(np.float32)
        bg = frame
        if blur:
            s = cv2.resize(frame, (self.W // 6, self.H // 6), interpolation=cv2.INTER_AREA)
            s = cv2.GaussianBlur(s, (0, 0), 1.5)
            bg = cv2.resize(s, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        if darken < 0.99:
            bg = cv2.convertScaleAbs(bg, alpha=darken)
        return cv2.blendLinear(frame, bg, m, 1.0 - m)

    def relight(self, frame: np.ndarray, lights: List[Light], mask_fx: Optional[np.ndarray],
                gain: float = 1.0) -> np.ndarray:
        """Ánh sáng năng lượng chiếu lên người/mặt: lit = frame * light (nhân màu, như ánh sáng thật)."""
        if not lights:
            return frame
        L = np.zeros((self.lh, self.lw, 3), np.float32)
        for pos, col, radius, inten in lights:
            if inten <= 0.01:
                continue
            d2 = (self.lx - pos[0]) ** 2 + (self.ly - pos[1]) ** 2
            f = inten / (1.0 + d2 / max(radius * radius, 1.0))
            L += f[..., None] * np.array(col, np.float32)
        if mask_fx is not None:
            m = cv2.resize(mask_fx, (self.lw, self.lh), interpolation=cv2.INTER_AREA)
            L *= (0.35 + 0.65 * np.clip(m, 0, 1))[..., None]
        Lu = cv2.resize(np.clip(L, 0, 170).astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        lit = cv2.multiply(frame, Lu, scale=gain / 255.0)
        return cv2.add(frame, lit)

    def god_rays(self, glow: np.ndarray, center: np.ndarray, strength: float, steps: int = 7) -> np.ndarray:
        """Zoom-blur xuyên tâm lớp glow -> các tia sáng tỏa ra như có khói/bụi trong không khí."""
        if strength <= 0.01:
            return glow
        h, w = glow.shape[:2]
        sw_, sh_ = w // 2, h // 2
        small = cv2.resize(glow, (sw_, sh_), interpolation=cv2.INTER_AREA)
        cx, cy = center[0] * self.fx / 2, center[1] * self.fx / 2
        acc = np.zeros((sh_, sw_, 3), np.float32)
        for i in range(1, steps + 1):
            s = 1.0 + 0.075 * i
            M = np.array([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]], np.float32)
            acc += cv2.warpAffine(small, M, (sw_, sh_)).astype(np.float32) * (1.0 - i / (steps + 1))
        rays = np.clip(acc * (strength / steps * 1.6), 0, 255).astype(np.uint8)
        return cv2.add(glow, cv2.resize(rays, (w, h), interpolation=cv2.INTER_LINEAR))

    def heat(self, frame: np.ndarray, field: Optional[np.ndarray], dt: float, strength_px: float) -> np.ndarray:
        """Không khí méo lăn tăn quanh hào quang (như hơi nóng bốc lên)."""
        if field is None or strength_px < 0.3:
            return frame
        hw, hh = self.W // 4, self.H // 4
        self.heat_off = (self.heat_off + dt * hh * 1.5) % (hh * 2)
        o = int(self.heat_off)
        f = cv2.resize(field, (hw, hh), interpolation=cv2.INTER_LINEAR)
        dx = self.heat_noise[0][o:o + hh] * f * strength_px
        dy = self.heat_noise[1][o:o + hh] * f * strength_px
        dx = cv2.resize(dx, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        dy = cv2.resize(dy, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return cv2.remap(frame, self.map_x + dx, self.map_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def chroma(self, frame: np.ndarray, amount_px: float) -> np.ndarray:
        """Lệch kênh màu R/B xuyên tâm - cảm giác ống kính bị va đập mạnh."""
        if amount_px < 0.8:
            return frame
        b, g, r = cv2.split(frame)
        s = amount_px / (self.W / 2)
        out = []
        for ch, k in ((b, -1), (r, 1)):
            z = 1 + k * s
            M = np.array([[z, 0, (1 - z) * self.W / 2], [0, z, (1 - z) * self.H / 2]], np.float32)
            out.append(cv2.warpAffine(ch, M, (self.W, self.H), borderMode=cv2.BORDER_REFLECT))
        return cv2.merge([out[0], g, out[1]])

    def vignette(self, frame: np.ndarray) -> np.ndarray:
        return cv2.multiply(frame, self.vig, scale=1 / 255.0)

    def lens_flare(self, glow: np.ndarray, pos: np.ndarray, color, strength: float):
        """Vệt sáng ngang kiểu anamorphic + các 'bóng ma' tròn dọc trục qua tâm khung hình."""
        if strength <= 0.02:
            return
        h, w = glow.shape[:2]
        p = np.asarray(pos, np.float32) * self.fx
        c = np.array([w / 2, h / 2], np.float32)
        col = tuple(int(v * min(1.0, strength)) for v in color)
        cv2.line(glow, pt(p - [w * 0.6 * strength, 0]), pt(p + [w * 0.6 * strength, 0]), col,
                 max(1, int(3 * strength)), cv2.LINE_AA)
        cv2.line(glow, pt(p - [w * 0.25 * strength, 0]), pt(p + [w * 0.25 * strength, 0]),
                 (255, 255, 255), 1, cv2.LINE_AA)
        for k, r, a in ((0.5, 0.025, 0.35), (1.3, 0.05, 0.25), (1.7, 0.018, 0.4), (2.1, 0.07, 0.15)):
            q = p + (c - p) * k
            cc = tuple(int(v * a * min(1.0, strength)) for v in color)
            cv2.circle(glow, pt(q), max(2, int(w * r)), cc, -1, cv2.LINE_AA)
