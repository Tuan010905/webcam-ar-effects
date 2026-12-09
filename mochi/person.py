# -*- coding: utf-8 -*-
"""NGƯỜI MÈO: giữ nguyên mặt thật, đắp lông theo lưới mặt, khớp ánh sáng phòng."""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

from . import furry as fu
from .art import ss
from .blend import paste, put

f32 = np.float32
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
CTRL = sorted(set(OVAL[::2] + [1, 4, 2, 98, 327, 168, 6, 9, 151, 33, 133, 159, 145, 263, 362, 386, 374, 105, 107, 334, 336,
                               61, 291, 0, 17, 164, 205, 425, 50, 280, 187, 411, 18, 200]))
EYES = (((33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7), 468),
        ((263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249), 473))
REF_SKIN = np.array((140., 165., 208.))      # BGR da dưới ánh sáng trung tính


def tps_fit(src, dst, lam=1e-3):
    """Biến dạng mỏng: src (px đã chuẩn hoá) -> dst (vải mặt)."""
    n = len(src)
    d2 = ((src[:, None] - src[None]) ** 2).sum(-1)
    K = .5 * d2 * np.log(d2 + 1e-9)
    P = np.hstack([np.ones((n, 1)), src])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = K + lam * np.eye(n)
    A[:n, n:], A[n:, :n] = P, P.T
    return cv2.solve(A, np.vstack([dst, np.zeros((3, 2))]), flags=cv2.DECOMP_LU)[1]


def tps_eval(W, src, p):
    d2 = ((p[:, None] - src[None]) ** 2).sum(-1)
    return (.5 * d2 * np.log(d2 + 1e-9)) @ W[:-3] + W[-3] + p @ W[-2:]


def premul_gain(spr, gain):
    s = cv2.multiply(spr, tuple(float(g) for g in gain) + (1.0,))
    a = spr[..., 3]
    return cv2.merge([*(cv2.min(c, a) for c in cv2.split(s)[:3]), a])


class Person:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.tail = fu.Tail()
        self.ear_a = [0.0, 0.0]          # góc tai hiện tại
        self.ear_v = [0.0, 0.0]
        self.top = [None, None]
        self.light = None
        self.next_tw = 0.0
        self.wag = .5
        self.pup = .4
        self.fur_lvl = 0
        rng = np.random.default_rng(2)
        self.noise = np.clip(rng.normal(0, 4, (H + 64, W + 64, 1)), -12, 12).astype(np.int8)
        self.wh = [(rng.uniform(-.02, .02), rng.uniform(.75, 1.1), rng.uniform(-.06, .06)) for _ in range(14)]

    # ------------------------------------------------ ánh sáng
    def measure(self, frame, lm):
        x0, y0 = np.maximum(lm[OVAL, :2].min(0).astype(int), 0)
        x1, y1 = lm[OVAL, :2].max(0).astype(int)
        roi = frame[y0:min(y1, self.H), x0:min(x1, self.W)]
        if roi.size < 300:
            return
        sm = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_AREA).astype(f32)
        mid = sm[7:18, 4:20].reshape(-1, 3)
        skin = np.median(mid, 0)
        g = sm.mean(2)
        l, r = float(np.median(g[8:18, 3:9])), float(np.median(g[8:18, 15:21]))
        m = np.array([*skin, l, r])
        self.light = m if self.light is None else self.light * .93 + m * .07

    def gains(self):
        """Hệ số sáng/màu cho lông (chung, trái, phải)."""
        if self.light is None:
            return np.ones(3), 1., 1.
        skin, l, r = self.light[:3], self.light[3], self.light[4]
        g = skin / REF_SKIN
        lum = float(g.mean())
        tint = np.clip(g / (lum + 1e-6), .80, 1.22) ** .6
        base = np.clip(lum, .42, 1.12) ** .9
        av = (l + r) / 2 + 1e-6
        return tint * base, float(np.clip(l / av, .72, 1.25)), float(np.clip(r / av, .72, 1.25))

    # ------------------------------------------------ hậu cảnh + tóc + đuôi
    def behind(self, bg, f, i, now, g, gain, dt):
        wag = .35 + .9 * f.mouth + .4 * (1 - min(f.eL, f.eR))
        self.wag += (wag - self.wag) * min(1, 3 * dt)
        grow = float(ss(.45, .95, np.float32(g)))
        if grow > .02:
            side = 1 if f.center[0] < self.W * .60 else -1
            base = (float(np.clip(f.center[0] + side * f.w * 1.25, f.w * .5, self.W - f.w * .5)), min(self.H + f.w * .10, f.center[1] + f.w * 2.2))
            self.tail.draw(bg, i, base, f.w * .86, now, side, grow, gain, self.wag)

    def dye(self, out, f, i, mask, g, hands):
        """Nhuộm tóc giữ nguyên sợi, bóng và độ sáng thật."""
        b = fu.BREEDS[i]
        amt = b.dye * float(ss(.15, .75, np.float32(g)))
        if amt < .02 or mask is None:
            return
        fw = f.w
        x0, x1 = int(max(0, f.center[0] - fw * 1.0)), int(min(self.W, f.center[0] + fw * 1.0))
        y0, y1 = int(max(0, f.center[1] - fw * 1.55)), int(min(self.H, f.center[1] + fw * .55))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        x0, y0, x1, y1 = (v // 2 * 2 for v in (x0, y0, x1, y1))
        roi = out[y0:y1, x0:x1]
        h, w = (y1 - y0) // 2, (x1 - x0) // 2
        s = cv2.resize(roi, (w, h), interpolation=cv2.INTER_AREA)
        ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb).astype(f32)
        Y, Cr, Cb = cv2.split(ycc)
        skin = float(self.light[:3] @ (.114, .587, .299)) if self.light is not None else 150.
        a = mask[y0 // 2:y0 // 2 + h, x0 // 2:x0 // 2 + w].copy()
        a *= ss(skin * .62, skin * .40, cv2.GaussianBlur(Y, (0, 0), 1.2))        # tóc tối hơn da
        a *= ss(16, 9, np.abs(Cr - 128) + .6 * np.abs(Cb - 128) - 4)             # tóc đen: gần như không màu
        fm = np.zeros((h, w), np.uint8)                                          # chừa mặt (lông mày, kính)
        ov = (f.lm[OVAL, :2] - f.center) * (.93, .93) + f.center
        cv2.fillPoly(fm, [((ov - (x0, y0)) / 2).astype(np.int32)], 255)
        for hp in hands:
            cv2.fillConvexPoly(fm, cv2.convexHull(((hp - (x0, y0)) / 2).astype(np.int32)), 255)
        a *= 1 - cv2.GaussianBlur(fm, (0, 0), 3).astype(f32) / 255
        yy = np.arange(h, dtype=f32)[:, None] * 2 + y0
        a *= ss(f.center[1] + fw * .50, f.center[1] + fw * .10, yy)
        top = f.center[1] - fw * 1.1
        a *= ss(1.25, 1.0, (yy - top) / (fw * 1.7) / (max(.01, g) * 1.4))        # màu lan từ đỉnh xuống
        a = cv2.GaussianBlur(a, (0, 0), 1.5)
        gl = np.clip(np.arange(256, dtype=f32) / (skin * .30), 0, 3.2)
        gain = self.gains()[0]
        c = np.array(b.hair[::-1], f32) * gain
        lut = np.clip(c[None] * (.40 + .50 * gl[:, None]) + 26 * np.clip(gl[:, None] - 1.2, 0, 2) ** 1.4, 0, 255).astype(np.uint8)
        col = cv2.LUT(cv2.merge([cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)] * 3), lut.reshape(1, 256, 3))
        A = cv2.merge([cv2.resize(cv2.convertScaleAbs(a, alpha=255 * amt), (x1 - x0, y1 - y0))] * 3)
        roi[:] = cv2.add(cv2.multiply(roi, 255 - A, scale=1 / 255), cv2.multiply(col, A, scale=1 / 255))

    # ------------------------------------------------ tai
    def ears(self, out, f, i, mask, g, now, dt, gain, gl, gr):
        grow = float(ss(.28, .62, np.float32(g)))
        if grow < .02:
            return
        pop = grow if grow >= 1 else grow * (1 + .18 * math.sin(grow * math.pi))
        up = np.array([math.sin(f.roll), -math.cos(f.roll)])
        rt = np.array([math.cos(f.roll), math.sin(f.roll)])
        if now > self.next_tw:
            self.ear_v[random.randrange(2)] += random.choice((-1, 1)) * 5.5
            self.next_tw = now + random.uniform(1.0, 3.6)
        for k, s in enumerate((-1, 1)):
            goal = .10 * f.brow - .55 * max(0, f.mouth - .45) + .12 * s * f.yaw    # nhướng mày: vểnh; gầm: cụp
            self.ear_v[k] += ((goal - self.ear_a[k]) * 130 - self.ear_v[k] * 13) * min(dt, .04)
            self.ear_a[k] += self.ear_v[k] * min(dt, .04)
            vis = math.cos(f.yaw * 1.1)
            x = (s * .35 * vis - math.sin(f.yaw) * .18) * f.w
            fore = f.lm[10, :2]
            p0 = fore + rt * x
            h = .34
            if mask is not None:                                                  # dò mép tóc trên mặt nạ người
                ds = np.linspace(.0, .95, 39)
                q = ((p0 + up * (ds[:, None] * f.w)) / 2).astype(int)
                ok = (q[:, 0] >= 0) & (q[:, 0] < mask.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < mask.shape[0])
                v = np.zeros(39)
                v[ok] = mask[q[ok, 1], q[ok, 0]]
                out_i = np.nonzero(v < .5)[0]
                h = float(np.clip(ds[out_i[0]] if len(out_i) else .34, .16, .55))
            self.top[k] = h if self.top[k] is None else self.top[k] * .9 + h * .1
            pos = p0 + up * (self.top[k] - .17) * f.w
            a = f.roll + s * (.22 - self.ear_a[k] * .9) + f.yaw * .10
            sx = max(.35, math.cos(f.yaw - s * .30) / math.cos(.30)) * 1.16
            sy = (1 - .35 * max(-.4, min(.4, f.pitch))) * pop * (1 - .25 * max(0, -self.ear_a[k] - .1))
            size = f.w * .62
            # bóng tiếp xúc trên tóc
            R = int(size * .62)
            cx, cy = int(pos[0]), int(pos[1] + size * .02)
            bx0, by0, bx1, by1 = max(0, cx - R), max(0, cy - R // 2), min(self.W, cx + R), min(self.H, cy + R // 2)
            if bx1 - bx0 > 4 and by1 - by0 > 4:
                yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(f32)
                d = ((xx - cx) / (R * .72)) ** 2 + ((yy - cy) / (R * .30)) ** 2
                sh = 1 - .42 * np.exp(-d * 2.2) * grow
                out[by0:by1, bx0:bx1] = (out[by0:by1, bx0:bx1] * sh[..., None]).astype(np.uint8)
            spr = premul_gain(fu.cat_ear(i, s), gain * (gl if s < 0 else gr))
            put(out, spr, pos, size, a, anchor=(.5, .90), sx=sx, sy=sy)

    # ------------------------------------------------ mặt
    def face(self, out, f, i, g, now, gain, hands):
        lm = f.lm[:, :2]
        fw, c0 = f.w, f.center
        src = (lm[CTRL] - c0) / fw
        try:
            W = tps_fit(src, fu.MESH[CTRL].astype(float))
        except cv2.error:
            return
        r = 1.02 * fw
        x0, y0 = max(0, int(c0[0] - r)), max(0, int(c0[1] - r))
        x1, y1 = min(self.W, int(c0[0] + r)), min(self.H, int(c0[1] + r))
        w, h = x1 - x0, y1 - y0
        if w < 16 or h < 16:
            return
        N = 34
        gx, gy = np.meshgrid(x0 + (np.arange(N) + .5) * w / N, y0 + (np.arange(N) + .5) * h / N)
        uv = tps_eval(W, src, np.stack([(gx.ravel() - c0[0]) / fw, (gy.ravel() - c0[1]) / fw], 1))
        mx = cv2.resize(((uv[:, 0] + fu.FX) * fu.FN).reshape(N, N).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
        my = cv2.resize(((uv[:, 1] + fu.FY) * fu.FN).reshape(N, N).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
        roi = out[y0:y1, x0:x1]
        fur, delay = fu.face_fur(i, self.fur_lvl)
        interp = cv2.INTER_LINEAR
        F = cv2.remap(fur, mx, my, interp)
        P = cv2.remap(fu.face_paint(i), mx, my, interp)
        # ánh sáng thật trên mặt, làm mờ -> chiếu lại lên lông
        k = 8
        sm = cv2.resize(roi, (max(4, w // k), max(4, h // k)), interpolation=cv2.INTER_AREA)
        fm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fm, [(lm[OVAL] - (x0, y0)).astype(np.int32)], 255)
        ms = cv2.resize(fm, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA).astype(f32) / 255
        gs = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(f32)
        num, den = cv2.GaussianBlur(gs * ms, (0, 0), 3.4), cv2.GaussianBlur(ms, (0, 0), 3.4)
        med = float(np.median(gs[ms > .6])) if (ms > .6).sum() > 20 else 130.
        shade = np.clip((num + .02 * med) / (den + .02) / (med + 1e-6), .55, 1.32)
        shade = cv2.resize(shade, (w, h), interpolation=cv2.INTER_LINEAR)
        # tay che mặt thì lông nằm dưới tay
        occ = np.zeros((h, w), np.uint8)
        for hp in hands:
            cv2.fillConvexPoly(occ, cv2.convexHull((hp - (x0, y0)).astype(np.int32)), 255)
        if hands:
            occ = cv2.GaussianBlur(cv2.dilate(occ, np.ones((int(fw * .06) | 1,) * 2, np.uint8)), (0, 0), 3)
        vis = 1 - occ.astype(f32) / 255
        # sơn: mũi giữ chi tiết sáng tối của mũi thật
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(f32)
        blur = cv2.resize(cv2.GaussianBlur(cv2.resize(gray, (w // 4, h // 4)), (0, 0), 3), (w, h))
        detail = np.clip(gray / (blur + 1), .72, 1.45) * np.clip(shade, .7, 1.2)
        pa = vis * float(ss(.05, .45, np.float32(g)))
        self._comp(roi, P, detail * 1.0, pa, gain)
        # bóng lông đổ lên da
        D = cv2.remap(delay, mx, my, interp, borderMode=cv2.BORDER_REPLICATE).astype(f32) / 255
        rev = ss(0, .22, g * 1.28 - D) * vis
        al = cv2.resize(F[..., 3], (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(f32) / 255
        al = cv2.resize(cv2.GaussianBlur(al, (0, 0), 2.0), (w, h)) * rev
        roi[:] = (roi * (1 - .30 * al * ss(0, 255, fm.astype(f32)))[..., None]).astype(np.uint8)
        self._comp(roi, F, shade, rev, gain)

    @staticmethod
    def _comp(roi, spr, mul, alpha, gain):
        a = spr[..., 3].astype(f32) / 255 * alpha
        ys, xs = np.nonzero(cv2.reduce(a, 1, cv2.REDUCE_MAX)[:, 0] > .01)[0], np.nonzero(cv2.reduce(a, 0, cv2.REDUCE_MAX)[0] > .01)[0]
        if not len(ys) or not len(xs):
            return
        s = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        a = a[s]
        k = (mul[s] * alpha[s])[..., None] if not np.isscalar(alpha) else mul[s][..., None]
        col = spr[s][..., :3].astype(f32) * k * np.asarray(gain, f32)
        r = roi[s].astype(f32) * (1 - a[..., None]) + col
        roi[s] = np.clip(r, 0, 255).astype(np.uint8)

    def eyes(self, out, f, i, g, now, gain, hands):
        amt = float(ss(.0, .22, np.float32(g)))
        if amt < .02:
            return
        lum = float(np.mean(gain))
        self.pup += (float(np.clip(1.15 - lum, .0, .7)) + .25 * max(0, f.brow) - self.pup) * .08
        fl = math.exp(-((g - .18) / .12) ** 2) if g < 1 else 0               # mắt loé sáng lúc biến hình
        order = sorted(EYES, key=lambda e: f.lm[e[0][0], 0])
        for side, (poly, ir) in enumerate(order):
            c = f.lm[ir, :2]
            rad = float(np.mean(np.linalg.norm(f.lm[ir + 1:ir + 5, :2] - c, axis=1))) * 1.14
            P = f.lm[list(poly), :2]
            op = np.ptp(P[:, 1]) / (np.ptp(P[:, 0]) + 1e-6)
            if rad < 2 or op < .10 or any(cv2.pointPolygonTest(cv2.convexHull(h.astype(f32)), (float(c[0]), float(c[1])), False) > 0 for h in hands):
                continue
            m = int(rad * 2 + 4)
            x0, y0 = int(c[0]) - m, int(c[1]) - m
            if x0 < 0 or y0 < 0 or x0 + 2 * m >= self.W or y0 + 2 * m >= self.H:
                continue
            roi = out[y0:y0 + 2 * m, x0:x0 + 2 * m]
            K = 4
            lay = np.zeros((2 * m * K, 2 * m * K, 4), np.uint8)
            spr = fu.cat_iris(i, side, int(round(np.clip(self.pup, 0, 1) * (fu.N_PUP - 1))))
            put(lay, spr, (c - (x0, y0)) * K, rad * 2 * K, f.roll)
            pm = np.zeros(lay.shape[:2], np.uint8)
            cv2.fillPoly(pm, [((P - (x0, y0)) * K).astype(np.int32)], 255, cv2.LINE_AA)
            lay = cv2.resize(lay, (2 * m, 2 * m), interpolation=cv2.INTER_AREA).astype(f32)
            pm = cv2.GaussianBlur(cv2.resize(pm, (2 * m, 2 * m), interpolation=cv2.INTER_AREA), (0, 0), max(.6, rad * .06)).astype(f32) / 255
            yy = np.arange(2 * m, dtype=f32)[:, None]
            lid = float(P[:, 1].min() - y0)
            shadow = .58 + .42 * ss(0, rad * .75, yy - lid)                   # bóng mi trên
            a = lay[..., 3] / 255 * pm * amt * .94
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(f32)
            spec = ss(.55, 1.0, (gray - np.median(gray)) / (255 - np.median(gray) + 1))   # giữ đốm sáng/kính thật
            col = lay[..., :3] * (shadow * max(.60, lum) * 1.05 + fl * .9)[..., None] * (pm * amt * .94)[..., None]
            r = roi * (1 - a[..., None]) + col
            r = r + (roi - r) * (spec * .85)[..., None]
            hx, hy = c[0] - x0 - rad * .30, c[1] - y0 - rad * .34                 # đốm phản chiếu nhỏ
            xx = np.arange(2 * m, dtype=f32)[None]
            hl = np.exp(-(((xx - hx) / (rad * .17)) ** 2 + ((yy - hy) / (rad * .15)) ** 2)) * pm * amt
            r += hl[..., None] * 190 * max(.5, lum)
            roi[:] = np.clip(r, 0, 255).astype(np.uint8)

    def fangs(self, out, f, g, gain):
        o = float(ss(.18, .5, np.float32(f.mouth))) * float(ss(.6, .9, np.float32(g)))
        if o < .05:
            return
        lm, up = f.lm[:, :2], np.array([math.sin(f.roll), -math.cos(f.roll)])
        gap = np.linalg.norm(lm[13] - lm[14])
        K = 4
        for a, b in ((81, 82), (311, 312)):
            p = lm[a] * .65 + lm[b] * .35
            wd = f.w * .030
            ln = min(f.w * .085, gap * .75) * o
            m = int(f.w * .14) + 3
            x0, y0 = int(p[0]) - m, int(p[1]) - m
            if x0 < 0 or y0 < 0 or x0 + 2 * m > self.W or y0 + 2 * m > self.H:
                continue
            t = np.linspace(0, 1, 9)
            rt = np.array([-up[1], up[0]])
            s = wd * np.sqrt(1 - t ** 1.6)
            L = p + up * 2 - np.outer(t * ln, up) - np.outer(s, rt)
            R = p + up * 2 - np.outer(t * ln, up) + np.outer(s, rt)
            mk = np.zeros((2 * m * K, 2 * m * K), np.uint8)
            cv2.fillPoly(mk, [((np.vstack([L, R[::-1]]) - (x0, y0)) * K).astype(np.int32)], 255)
            mk = cv2.resize(mk, (2 * m, 2 * m), interpolation=cv2.INTER_AREA).astype(f32) / 255
            xx = (np.arange(2 * m, dtype=f32)[None] - (p[0] - x0)) / wd
            yy = (np.arange(2 * m, dtype=f32)[:, None] - (p[1] - y0)) / max(ln, 1)
            sh = (.95 - .30 * np.clip(xx * .5 + .5, 0, 1) - .22 * ss(.35, 0, yy))
            col = np.array((212, 232, 240), f32) * sh[..., None] * np.asarray(gain, f32)
            roi = out[y0:y0 + 2 * m, x0:x0 + 2 * m]
            roi[:] = np.clip(roi * (1 - mk[..., None]) + col * mk[..., None], 0, 255).astype(np.uint8)

    def whiskers(self, out, f, i, g, now, gain):
        gr = float(ss(.55, .9, np.float32(g)))
        if gr < .03:
            return
        lm = f.lm[:, :2]
        rt, up = np.array([math.cos(f.roll), math.sin(f.roll)]), np.array([math.sin(f.roll), -math.cos(f.roll)])
        x0, x1 = int(max(0, f.center[0] - f.w * 1.2)), int(min(self.W, f.center[0] + f.w * 1.2))
        y0, y1 = int(max(0, f.center[1] - f.w * .5)), int(min(self.H, f.center[1] + f.w * .9))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        a, sh = np.zeros((y1 - y0, x1 - x0), np.uint8), None
        dots = [(.13, .105), (.175, .098), (.22, .10), (.145, .14), (.19, .138), (.16, .172), (.205, .17)]
        base = lm[164] * .5 + lm[2] * .5
        ex = (lm[327] - lm[98]) / .26
        if np.dot(ex, rt) < 0:
            ex = -ex
        ey = -up * f.w
        for s in (-1, 1):
            fore = np.clip(1 + s * f.yaw * -.9, .25, 1.25)
            for k, (dx, dy) in enumerate(dots):
                j, ln, aj = self.wh[k + (7 if s > 0 else 0)]
                p = base + ex * (s * dx * fore) + ey * (dy - .087)
                th = (dy - .135) * 3.6 + aj - .10 + .03 * math.sin(now * 2.3 + k + s)
                u = np.linspace(0, 1, 14)
                L = f.w * .62 * ln * gr * (.45 + .55 * fore)
                q = p + np.outer(u * L, rt) * s * math.cos(th) + np.outer(u * L * math.sin(th) + .26 * L * u ** 2 + j * L * u, -up)
                q = ((q - (x0, y0)) * 16).astype(int)
                for m in range(13):
                    v = int(215 * (1 - (m / 13) ** 2.0) + 10)
                    cv2.line(a, tuple(q[m].tolist()), tuple(q[m + 1].tolist()), v, 2 if m < 2 and f.w > 260 else 1, cv2.LINE_AA, 4)
        roi = out[y0:y1, x0:x1]
        sh = np.roll(cv2.GaussianBlur(a, (0, 0), 1.5), 3, 0)
        roi[:] = cv2.multiply(roi, cv2.merge([255 - cv2.convertScaleAbs(sh, alpha=.28)] * 3), scale=1 / 255)
        c = np.clip(np.array((236, 240, 244)) * gain, 0, 255)
        if fu.BREEDS[i].kind == "plain" and sum(fu.BREEDS[i].base) < 200:
            c = c * .95
        A = cv2.merge([cv2.convertScaleAbs(a, alpha=.88)] * 3)
        roi[:] = cv2.add(cv2.multiply(roi, 255 - A, scale=1 / 255), cv2.multiply(A, tuple(float(v) / 255 for v in c) + (1.,)))

    def grain(self, out, f):
        """Nhiễu hạt nhẹ để phần vẽ hoà với ảnh webcam."""
        r = f.w * 1.5
        x0, y0 = max(0, int(f.center[0] - r)), max(0, int(f.center[1] - r))
        x1, y1 = min(self.W, int(f.center[0] + r)), min(self.H, int(f.center[1] + r))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        ox, oy = random.randrange(64), random.randrange(64)
        n = self.noise[oy:oy + y1 - y0, ox:ox + x1 - x0]
        out[y0:y1, x0:x1] = cv2.add(out[y0:y1, x0:x1], cv2.merge([n, n, n]), dtype=cv2.CV_8U)
