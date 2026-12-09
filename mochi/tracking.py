# -*- coding: utf-8 -*-
"""MediaPipe: Face Mesh 3D, Hands, tách nền. Làm mượt và suy ra tư thế + cử chỉ."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from concurrent.futures import ThreadPoolExecutor

import cv2
import mediapipe as mp
import numpy as np

from .config import C


@dataclass
class Face:
    center: np.ndarray
    w: float
    roll: float
    yaw: float
    pitch: float
    eL: float            # độ mở mắt bên TRÁI màn hình
    eR: float
    mouth: float
    gaze: np.ndarray
    lm: Optional[np.ndarray] = None   # 478 điểm (px)
    brow: float = 0.0                 # >0 nhướng mày


@dataclass
class Hand:
    pts: np.ndarray
    center: np.ndarray
    size: float
    angle: float         # hướng cổ tay -> ngón giữa, 0 = thẳng lên
    fist: bool
    pinch: bool          # trái tim ngón tay


@dataclass
class Scene:
    face: Optional[Face] = None
    hands: List[Hand] = field(default_factory=list)
    mask: Optional[np.ndarray] = None      # float32 nửa độ phân giải
    heart: Optional[np.ndarray] = None     # tâm trái tim hai tay
    cheeks: bool = False                   # hai tay áp má / nắm tay kiểu mèo
    peek: bool = False                     # tay che mặt (ú oà)


def make_hand(p) -> Hand:
    size = float(np.linalg.norm(p[0] - p[9])) + 1e-6
    palm = p[[0, 5, 9, 13, 17]].mean(0)
    op = float(np.mean(np.linalg.norm(p[[8, 12, 16, 20]] - palm, axis=1)) / size)
    d = p[9] - p[0]
    fist = op < 1.02
    tip = np.linalg.norm(p[4] - p[8]) / size
    fold = np.mean([np.linalg.norm(p[a] - p[0]) < np.linalg.norm(p[b] - p[0]) * 1.12
                    for a, b in ((12, 10), (16, 14), (20, 18))])
    pinch = bool(tip < .32 and fold > .9 and np.linalg.norm(p[8] - p[0]) > 1.05 * size)
    return Hand(p, palm + d * (.15 if fist else .42), size, math.atan2(d[0], -d[1]), fist, pinch)


class Tracker:
    def __init__(self, W, H):
        s = mp.solutions
        self.W, self.H = W, H
        self.fm = s.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=.5,
                                       min_tracking_confidence=.5)
        self.hm = s.hands.Hands(max_num_hands=2, model_complexity=0, min_detection_confidence=.6,
                                min_tracking_confidence=.5)
        self.sm = s.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.pool = ThreadPoolExecutor(3)
        self.f: Optional[Face] = None
        self.lost = 0
        self.mask = None
        self.neutral = None      # pitch tự nhiên
        self.brow_ref = None
        self.eye_ref = [.28, .28]

    def process(self, frame, dt) -> Scene:
        W, H = self.W, self.H
        small = cv2.resize(frame, (C.INFER_W, int(H * C.INFER_W / W)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        out = Scene()
        jf, jh, js = (self.pool.submit(m.process, rgb) for m in (self.fm, self.hm, self.sm))
        fr = jf.result()
        if fr.multi_face_landmarks:
            lm = np.array([[p.x * W, p.y * H, p.z * W] for p in fr.multi_face_landmarks[0].landmark], np.float32)
            self.f = self._smooth(self._face(lm), dt)
            self.lost = 0
        else:
            self.lost += 1
            if self.lost > 20:
                self.f = None
        out.face = self.f
        hr = jh.result()
        for hl in (hr.multi_hand_landmarks or []):
            out.hands.append(make_hand(np.array([[p.x * W, p.y * H] for p in hl.landmark], np.float32)))
        m = js.result().segmentation_mask
        m = cv2.resize(m, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)
        self.mask = m if self.mask is None else .65 * m + .35 * self.mask
        out.mask = self.mask
        interpret(out, self.lost)
        return out

    def _face(self, lm) -> Face:
        L, R = lm[234], lm[454]
        if L[0] > R[0]:
            L, R = R, L
        ax = R - L
        w = float(np.linalg.norm(ax))
        roll = math.atan2(ax[1], ax[0])
        nose = lm[1, :2] - (L[:2] + R[:2]) / 2
        nx = float(nose @ (ax[:2] / (np.linalg.norm(ax[:2]) + 1e-6))) / (np.linalg.norm(ax[:2]) + 1e-6)
        yaw = float(np.clip(nx * 1.75, -.8, .8))                    # vị trí mũi: ổn định hơn trục z
        v = lm[152] - lm[10]
        pitch = math.atan2(float(v[2]), math.hypot(v[0], v[1]))
        if self.neutral is None:
            self.neutral = pitch
        self.neutral += (pitch - self.neutral) * .003
        dist = lambda a, b: float(np.linalg.norm(lm[a, :2] - lm[b, :2]))
        eyes = []
        for k, (o, i, u1, d1, u2, d2) in enumerate(((33, 133, 160, 144, 158, 153), (263, 362, 387, 373, 385, 380))):
            ear = (dist(u1, d1) + dist(u2, d2)) / (2 * dist(o, i) + 1e-6)
            self.eye_ref[k] = max(.18, self.eye_ref[k] * .9985, min(ear, .42))
            e = float(np.clip((ear / self.eye_ref[k] - .42) / .40, 0, 1))
            eyes.append((lm[o, 0] + lm[i, 0], e))
        eyes.sort()
        mouth = dist(13, 14) / (dist(10, 152) + 1e-6)
        mouth = float(np.clip((mouth - .02) / .13, 0, 1))
        g = []
        for iris, o, i in ((468, 33, 133), (473, 263, 362)):
            c = (lm[o, :2] + lm[i, :2]) / 2
            g.append((lm[iris, :2] - c) / (dist(o, i) + 1e-6))
        gaze = np.mean(g, 0) * (7, 5)
        c = (L[:2] + R[:2]) / 2 * .5 + (lm[10, :2] + lm[152, :2]) / 2 * .5
        br = (dist(105, 159) + dist(334, 386)) / (2 * dist(10, 152) + 1e-6)
        self.brow_ref = br if self.brow_ref is None else self.brow_ref + (br - self.brow_ref) * .01
        return Face(c, w, roll, yaw, pitch - self.neutral, eyes[0][1], eyes[1][1], mouth, np.clip(gaze, -1, 1), lm,
                    float(np.clip((br / self.brow_ref - 1) * 5, -1, 1)))

    def _smooth(self, n: Face, dt) -> Face:
        o = self.f
        if o is None:
            return n
        mv = float(np.linalg.norm(n.center - o.center)) / (o.w + 1e-6)
        k = 1 - C.SMOOTH * max(.15, 1 - mv * 8)       # đi nhanh thì bám sát, đứng yên thì mượt
        ks = 1 - C.SMOOTH
        lp = lambda a, b, q: a + (b - a) * q
        return Face(lp(o.center, n.center, k), lp(o.w, n.w, ks * .7), lp(o.roll, n.roll, ks), lp(o.yaw, n.yaw, ks * .9),
                    lp(o.pitch, n.pitch, ks * .7), lp(o.eL, n.eL, .7), lp(o.eR, n.eR, .7),
                    lp(o.mouth, n.mouth, .6), lp(o.gaze, n.gaze, .35),
                    lp(o.lm, n.lm, float(np.clip(.55 + mv * 12, 0, 1))), lp(o.brow, n.brow, .3))

    def close(self):
        self.pool.shutdown()
        for m in (self.fm, self.hm, self.sm):
            m.close()


def interpret(s: Scene, lost=0):
    if len(s.hands) < 2:
        return
    a, b = s.hands[:2]
    sz = (a.size + b.size) / 2
    d = lambda i: float(np.linalg.norm(a.pts[i] - b.pts[i])) / sz
    if d(8) < .75 and d(4) < .85 and not (a.fist and b.fist):
        s.heart = (a.pts[8] + b.pts[8] + a.pts[4] + b.pts[4]) / 4
        return
    if s.face is not None:
        f = s.face
        rel = [(h.center - f.center) / f.w for h in (a, b)]
        if abs(rel[0][0]) < .55 and abs(rel[1][0]) < .55 and all(abs(r[1]) < .75 for r in rel):
            s.peek = True
        elif rel[0][0] * rel[1][0] < 0 and all(.4 < abs(r[0]) < 1.7 and -.9 < r[1] < 1.1 for r in rel):
            s.cheeks = True
