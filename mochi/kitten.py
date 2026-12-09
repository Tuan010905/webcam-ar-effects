# -*- coding: utf-8 -*-
"""Ráp đầu Mochi: quay 3D thật (ánh xạ cầu), mắt/miệng sống động, vòng hoa, râu, tai."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import art
from .blend import affine, paste, put
from .config import COATS

CAN, EXT = 1080, 1.85                 # canvas vuông, đơn vị thiết kế [-1.85, 1.85]
PPU = CAN / (2 * EXT)


def U(x, y):
    return np.array([(x + EXT) * PPU, (y + EXT) * PPU])


def rot3(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])      # pitch>0: cúi xuống
    return Rx @ Ry


class Kitten:
    def __init__(self):
        self.coat = 0
        self.tex = [art.head_texture(i) for i in range(len(COATS))]
        self.alpha, self.mul, self.spec, X, Y, r = art.head_geom()
        g = 12                                                  # lưới thưa cho phép quay
        self.gn = art.HEAD_N // g
        gx, gy = art.grid(self.gn, art.HEAD_EXT)
        X, Y, r = art.head_xy(gx, gy)
        rr = np.hypot(X, Y)
        k = np.minimum(1, .9999 / (rr + 1e-6))
        X, Y = X * k, Y * k
        self.P = np.stack([X, Y, np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))], -1).astype(np.float32)
        self.r = r
        a8 = (self.alpha * 255).astype(np.uint8)
        self.a8, self.a3 = a8, cv2.merge([a8] * 3)
        self.mul16 = (self.mul * 256).astype(np.float32) / 256
        self.add8 = cv2.merge([(self.spec * 255).astype(np.uint8)] * 3)
        for i in range(len(COATS)):
            for s in (-1, 1):
                art.ear(i, s)
                for lv in range(art.N_EYE):
                    art.eye(i, lv, 0, 0, s)
            for lv in range(art.N_MOUTH):
                art.mouth(i, lv)

    def _tex_paste(self, tex, spr, x, y, ext, sx=1.0, sy=1.0):
        ppu = art.TEX_N / (2 * art.TEX_EXT)
        p = ((x + art.TEX_EXT) * ppu, (y + art.TEX_EXT) * ppu)
        paste(tex, spr, affine(spr, p, ext * 2 * ppu, sx=sx, sy=sy))

    def head(self, R, yaw, pitch, eL, eR, mo, gaze):
        i = self.coat
        tex = self.tex[i].copy()
        gx, gy = (int(np.clip(round(v * 2), -2, 2)) for v in gaze)
        ne = art.N_EYE - 1
        for s, e in ((-1, eL), (1, eR)):
            spr = art.eye(i, int(round(np.clip(e, 0, 1) * ne)), gx, gy, s)
            self._tex_paste(tex, spr, s * .40, .08, art.EYE_EXT)
        m = art.mouth(i, int(round(np.clip(mo, 0, 1) * (art.N_MOUTH - 1))))
        self._tex_paste(tex, m, yaw * .07, .50 + pitch * .05, art.MO_EXT)   # mõm nhô -> thị sai
        Q = self.P @ R.astype(np.float32)                        # = R^T · p
        phi = np.arccos(np.clip(Q[..., 2], -1, 1))
        lim = math.pi / 3
        s = np.where(phi < lim, np.sin(phi), math.sin(lim) + .5 * (phi - lim))
        q = s / (np.hypot(Q[..., 0], Q[..., 1]) + 1e-6)
        # đĩa -> toạ độ thiết kế (nghịch đảo gần đúng của head_xy)
        dx, dy = Q[..., 0] * q, Q[..., 1] * q
        rr = np.hypot(dx, dy)
        p = (np.abs(dx) ** 2.35 + np.abs(dy) ** 2.35) ** (1 / 2.35)
        k = rr / (p + 1e-6)
        y = dy * k * art.HEAD_B
        x = dx * k * (0.965 + 0.06 * np.tanh((y - .05) * 2.6))
        ppu = art.TEX_N / (2 * art.TEX_EXT)
        n = art.HEAD_N
        mx = cv2.resize(((x + art.TEX_EXT) * ppu).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        my = cv2.resize(((y + art.TEX_EXT) * ppu).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        face = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        face = cv2.multiply(face, self.mul16, dtype=cv2.CV_8U)
        face = cv2.add(face, self.add8)
        face = cv2.multiply(face, self.a3, scale=1 / 255)
        return cv2.merge([*cv2.split(face), self.a8])

    @staticmethod
    def surf(az, el, rad=1.0):
        """Điểm trên khối đầu: az = kinh độ, el = vĩ độ (âm = phía trên)."""
        return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)]) * rad

    def render(self, yaw, pitch, eL, eR, mo, gaze, t, twitch=(0, 0), bell_swing=0.0):
        c = COATS[self.coat]
        yaw, pitch = float(np.clip(yaw, -.75, .75)), float(np.clip(pitch, -.5, .5))
        R = rot3(yaw, pitch)
        can = np.zeros((CAN, CAN, 4), np.uint8)
        # tai (sau đầu)
        for k, s in enumerate((-1, 1)):
            p = R @ np.array([s * .56, -.50, -.05])
            spr = art.ear(self.coat, s)
            rot = s * .30 + twitch[k] * s + yaw * .18
            sx = .80 + .20 * math.cos(yaw * 1.4) - .22 * s * yaw
            put(can, spr, U(p[0], p[1] * .86 - .02), 1.02 * PPU, rot, anchor=(.5, .88), sx=sx, sy=1 - .3 * pitch)
        # hoa phía sau
        items = []
        rngs = (0.0, .9, .4, .75, .2, .6)
        for k in range(13):
            az = (k - 6) * .30
            el = -.90 + .035 * abs(k - 6) ** 1.25
            p = R @ self.surf(az, el, 1.03)
            big = [.40, .25, .31][k % 3] if k != 6 else .44
            items.append((p[2], k, p, big, rngs[k % 6]))
        items.sort(key=lambda q: q[0])

        def crown(front):
            for z, k, p, big, rr in items:
                if (z > -.12) != front:
                    continue
                pos = U(p[0], p[1] * .90 - .03)
                fl = max(.45, min(1.0, .55 + .5 * z))
                tilt = math.atan2(p[0], 1.6)
                if k % 2 == 0:
                    for d in (-1, 1):
                        if abs(k - 6 + d) > 6:
                            continue
                        put(can, art.leaf(), pos + np.array([d * big * .52, .05]) * PPU, big * .75 * PPU,
                            tilt + (.35 if d > 0 else math.pi - .35))
                if k % 3 == 1 and k != 6:
                    for d in range(3):
                        o = np.array([math.cos(d * 2.1 + rr), math.sin(d * 2.1 + rr)]) * .065
                        put(can, art.bead(c.petal_in if d else (255, 232, 170)), pos + o * PPU, .13 * PPU)
                else:
                    put(can, art.flower(c.petal, c.petal_in), pos, big * PPU,
                        tilt + rr + .05 * math.sin(t * 1.6 + k), sx=fl)

        crown(False)
        head = self.head(R, yaw, pitch, eL, eR, mo, gaze)
        put(can, head, U(0, 0), art.HEAD_EXT * 2 * PPU)
        # vòng hoa đổ bóng xuống trán
        self._whiskers(can, R, t, c)
        crown(True)
        return can

    def _whiskers(self, can, R, t, c):
        col = (255, 255, 255) if c.stars else tuple(int(v) for v in (np.array(c.line[::-1]) * .55 + 110))
        box = [int(v) for v in (*U(-1.75, .05), *U(1.75, .95))]
        roi = can[box[1]:box[3], box[0]:box[2]]
        a = np.zeros(roi.shape[:2], np.uint8)
        for s in (-1, 1):
            for k in range(3):
                b = R @ self.surf(s * (.60 + .03 * k), .42 + (k - 1) * .10)
                if b[2] < .15:
                    continue
                sway = math.sin(t * 2.2 + k * .8) * .015
                u = np.linspace(0, 1, 16)
                x = b[0] + s * u * .74 * (.62 + .38 * b[2])
                y = b[1] * .86 + (k - 1) * .13 * u + .10 * u * u - .07 * u + sway * u
                q = np.stack([(x + EXT) * PPU - box[0], (y + EXT) * PPU - box[1]], -1)
                for j in range(15):
                    th = max(1, int(round(4.6 * (1 - j / 15))))
                    cv2.line(a, tuple((q[j] * 8).astype(int)), tuple((q[j + 1] * 8).astype(int)),
                             255 if j < 11 else 190, th, cv2.LINE_AA, 3)
        inv = cv2.merge([255 - a] * 4)
        layer = cv2.merge([cv2.convertScaleAbs(a, alpha=v / 255) for v in col] + [a])
        cv2.add(cv2.multiply(roi, inv, scale=1 / 255), layer, dst=roi)
