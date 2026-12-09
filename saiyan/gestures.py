# -*- coding: utf-8 -*-
"""Phân tích cử chỉ: gồng, Kamehameha, Genki Dama, bàn tay (vận tốc / độ phình).

Thiết kế để chơi được ở MỌI khung hình:
  - Toàn thân: dùng Pose (khuỷu tay, cổ tay).
  - Cận cảnh (chỉ thấy đầu + tay): dùng Face Mesh (há miệng = hét) và Hands (nắm đấm, lòng bàn tay).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config, F, HL, P
from .tracking import TrackResult


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a - b, c - b
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


ARM_IDS = [P.L_SH, P.R_SH, P.L_EL, P.R_EL, P.L_WR, P.R_WR]


@dataclass
class Hand:
    key: str
    center: np.ndarray          # tâm lòng bàn tay (px)
    size: float                 # cỡ bàn tay (px) ~ cổ tay -> gốc ngón giữa
    openness: float             # <1 nắm đấm, >1.3 xòe
    vel: np.ndarray             # px/giây
    growth: float               # tốc độ phình (lần/giây, >0 = đang lại gần camera)
    from_pose: bool = False

    @property
    def is_fist(self) -> bool:
        return not self.from_pose and self.openness < Config.FIST_OPEN_MAX

    @property
    def is_open(self) -> bool:
        return self.from_pose or self.openness > Config.PALM_OPEN_MIN


@dataclass
class KameInfo:
    mode: str                          # "charge" | "fire"
    hand: np.ndarray                   # điểm giữa hai bàn tay
    direction: Optional[np.ndarray]    # hướng bắn ngang; None = về camera
    sw: float                          # thang đo hiệu ứng (px)
    hand_size: float                   # cỡ bàn tay trung bình (để phát hiện "đẩy" về camera)


@dataclass
class Gestures:
    mouth: float = 0.0
    shouting: bool = False
    face_w: float = 0.0
    head_top: Optional[np.ndarray] = None
    scale: float = 150.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    anchors: List[np.ndarray] = field(default_factory=list)
    x_range: Tuple[float, float] = (0.0, 1.0)
    ground_y: float = 0.0
    hands: List[Hand] = field(default_factory=list)
    charge_ok: bool = False
    charge_hint: str = ""
    kame: Optional[KameInfo] = None
    genki: Optional[np.ndarray] = None
    body_speed: float = 0.0


def mouth_openness(face: Optional[np.ndarray]) -> float:
    if face is None:
        return 0.0
    face_h = np.linalg.norm(face[F.FOREHEAD] - face[F.CHIN]) + 1e-6
    gap = np.linalg.norm(face[F.LIP_UP] - face[F.LIP_LO]) / face_h
    return float(np.clip((gap - 0.03) / 0.13, 0.0, 1.0))


def body_charge_pose(pose: Optional[np.ndarray]) -> Tuple[bool, str]:
    """Toàn thân: hai nắm tay tách nhau, sát ngực/hông, khuỷu gập."""
    if pose is None or np.any(pose[ARM_IDS, 2] < 0.5):
        return False, ""
    xy = pose[:, :2]
    sw = np.linalg.norm(xy[P.L_SH] - xy[P.R_SH]) + 1e-6
    sh_y = (xy[P.L_SH, 1] + xy[P.R_SH, 1]) / 2
    cx = (xy[P.L_SH, 0] + xy[P.R_SH, 0]) / 2
    hip_y = ((xy[P.L_HIP, 1] + xy[P.R_HIP, 1]) / 2 if pose[P.L_HIP, 2] > 0.4 and pose[P.R_HIP, 2] > 0.4
             else sh_y + 1.5 * sw)
    if np.linalg.norm(xy[P.L_WR] - xy[P.R_WR]) < Config.FISTS_MIN_GAP * sw:
        return False, ""
    for sh, el, wr in ((P.L_SH, P.L_EL, P.L_WR), (P.R_SH, P.R_EL, P.R_WR)):
        if angle(xy[sh], xy[el], xy[wr]) > Config.ELBOW_MAX_ANGLE:
            return False, "bend elbows"
        if not (sh_y + 0.15 * sw < xy[wr, 1] < hip_y + 0.45 * sw):
            return False, "fists to chest/hips"
        if abs(xy[wr, 0] - cx) > 1.15 * sw:
            return False, "fists closer to body"
    return True, "POWER UP!"


def pose_kamehameha(pose, pose_z) -> Optional[KameInfo]:
    """Toàn thân: chụm cổ tay = tụ; duỗi tay ngang / đẩy về camera = bắn."""
    if pose is None or np.any(pose[ARM_IDS, 2] < 0.5):
        return None
    xy = pose[:, :2]
    sw = float(np.linalg.norm(xy[P.L_SH] - xy[P.R_SH]) + 1e-6)
    if np.linalg.norm(xy[P.L_WR] - xy[P.R_WR]) > 0.65 * sw:
        return None
    pts = [xy[P.L_WR], xy[P.R_WR]] + [xy[i] for i in (P.L_IDX, P.R_IDX) if pose[i, 2] > 0.5]
    hand = np.mean(pts, axis=0)
    shc = (xy[P.L_SH] + xy[P.R_SH]) / 2
    ang = min(angle(xy[P.L_SH], xy[P.L_EL], xy[P.L_WR]), angle(xy[P.R_SH], xy[P.R_EL], xy[P.R_WR]))
    vec = hand - shc
    ln = float(np.linalg.norm(vec))
    hs = 0.3 * sw
    if ang > Config.KAME_EXTEND_ANGLE and ln > 0.9 * sw:
        return KameInfo("fire", hand, vec / ln, sw, hs)
    if pose_z is not None:
        depth = (pose_z[P.L_SH] + pose_z[P.R_SH]) / 2 - (pose_z[P.L_WR] + pose_z[P.R_WR]) / 2
        if depth > 0.9 * sw:
            return KameInfo("fire", hand, None, sw, hs)
    return KameInfo("charge", hand, None, sw, hs)


class GestureAnalyzer:
    def __init__(self, W: int, H: int, fx: float):
        self.W, self.H, self.fx = W, H, fx
        self._prev_hands: Dict[str, Tuple[np.ndarray, float]] = {}
        self._hand_state: Dict[str, Tuple[np.ndarray, float]] = {}   # vel, growth đã làm mượt
        self._prev_center: Optional[np.ndarray] = None
        self._speed = 0.0

    # ---------------- bàn tay ----------------
    def _hands(self, tr: TrackResult, dt: float, scale: float) -> List[Hand]:
        raw: List[Tuple[str, np.ndarray, float, float, bool]] = []
        for lm, label in tr.hands:
            palm = np.mean(lm[[HL.WRIST, *HL.MCP]], axis=0)
            size = float(np.linalg.norm(lm[HL.WRIST] - lm[HL.MIDDLE_MCP])) + 1e-6
            openness = float(np.mean(np.linalg.norm(lm[list(HL.TIPS)] - palm, axis=1)) / size)
            raw.append((label, palm, size, openness, False))
        if not raw and tr.pose is not None:        # không thấy bàn tay rõ -> lấy cổ tay từ Pose
            for key, wr, idx in (("PL", P.L_WR, P.L_IDX), ("PR", P.R_WR, P.R_IDX)):
                if tr.pose[wr, 2] > 0.6:
                    c = tr.pose[wr, :2] if tr.pose[idx, 2] < 0.5 else (tr.pose[wr, :2] + tr.pose[idx, :2]) / 2
                    raw.append((key, c.copy(), 0.3 * scale, 1.0, True))

        seen = {}
        hands = []
        for key, c, size, op, fp in raw:
            k = key if key not in seen else key + "2"
            seen[k] = True
            vel, growth = np.zeros(2, np.float32), 0.0
            if k in self._prev_hands and dt > 0:
                pc, ps = self._prev_hands[k]
                v_new = (c - pc) / dt
                g_new = (size / ps - 1.0) / dt
                pv, pg = self._hand_state.get(k, (v_new, g_new))
                vel, growth = 0.5 * pv + 0.5 * v_new, 0.5 * pg + 0.5 * g_new
            self._hand_state[k] = (vel, growth)
            self._prev_hands[k] = (c.copy(), size)
            hands.append(Hand(k, c, size, op, vel, growth, fp))
        for k in list(self._prev_hands):
            if k not in seen:
                del self._prev_hands[k]
                self._hand_state.pop(k, None)
        return hands

    # ---------------- tổng hợp ----------------
    def analyze(self, tr: TrackResult, dt: float) -> Gestures:
        g = Gestures()
        W, H = self.W, self.H
        face, pose = tr.face, tr.pose
        g.mouth = mouth_openness(face)
        g.shouting = g.mouth >= Config.SHOUT_MOUTH

        # thang đo, tâm cơ thể, điểm neo
        pose_ok = pose is not None and pose[P.L_SH, 2] > 0.5 and pose[P.R_SH, 2] > 0.5
        if face is not None:
            g.face_w = float(np.linalg.norm(face[F.CHEEK_R] - face[F.CHEEK_L]))
            g.head_top = face[F.FOREHEAD].copy()
        if pose_ok:
            g.scale = float(max(60.0, np.linalg.norm(pose[P.L_SH, :2] - pose[P.R_SH, :2])))
        elif face is not None:
            g.scale = max(60.0, g.face_w * 2.2)
        else:
            g.scale = 150.0 * W / 960.0
        g.scale = min(g.scale, 0.3 * W)               # cận cảnh: không để hiệu ứng phình quá khung

        anchors: List[np.ndarray] = []
        if tr.mask is not None:                       # viền người từ segmentation
            m8 = (tr.mask > 0.5).astype(np.uint8)
            cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32) / self.fx
                if len(c) > 16:
                    idx = np.linspace(0, len(c) - 1, 18).astype(int)
                    anchors = [c[i] for i in idx if c[i][1] < H - 5]
        if not anchors and pose is not None:
            ids = [P.NOSE, P.L_SH, P.R_SH, P.L_EL, P.R_EL, P.L_WR, P.R_WR, P.L_HIP, P.R_HIP]
            anchors = [pose[i, :2].copy() for i in ids if pose[i, 2] > 0.4]
        if not anchors and face is not None:
            fw = g.face_w
            anchors = [face[i].copy() for i in (F.FOREHEAD, F.CHEEK_L, F.CHEEK_R, F.CHIN)]
            anchors += [face[F.CHIN] + np.array([s * fw, 0.6 * fw], np.float32) for s in (-1.1, 1.1)]
        g.anchors = anchors

        if pose_ok:
            ids = [i for i in (P.L_SH, P.R_SH, P.L_HIP, P.R_HIP) if pose[i, 2] > 0.4]
            g.center = pose[ids, :2].mean(0)
        elif face is not None:
            g.center = face[F.CHIN] + np.array([0, 0.6 * g.face_w], np.float32)
        elif anchors:
            g.center = np.mean(anchors, axis=0)
        else:
            g.center = np.array([W / 2, H / 2], np.float32)
        if anchors:
            xs = np.array([a[0] for a in anchors])
            g.x_range = (float(xs.min() - 0.5 * g.scale), float(xs.max() + 0.5 * g.scale))
        else:
            g.x_range = (0.0, float(W))
        g.ground_y = H * 0.97
        if pose is not None and pose[P.L_HIP, 2] > 0.5:
            g.ground_y = float(min(H * 0.97, pose[P.L_HIP, 1] + 2.0 * g.scale))

        # tốc độ di chuyển cơ thể (cho bóng ảo)
        if self._prev_center is not None and dt > 0:
            sp = float(np.linalg.norm(g.center - self._prev_center) / dt / g.scale)
            self._speed = 0.6 * self._speed + 0.4 * sp
        self._prev_center = g.center.copy()
        g.body_speed = self._speed

        g.hands = self._hands(tr, dt, g.scale)
        real = [h for h in g.hands if not h.from_pose]

        # ---- gồng: toàn thân | hai nắm đấm | hét ----
        ok_body, hint_body = body_charge_pose(pose)
        fists = sum(1 for h in real if h.is_fist)
        if ok_body:
            g.charge_ok, g.charge_hint = True, "POWER UP!"
        elif fists >= 2:
            g.charge_ok, g.charge_hint = True, "FISTS! POWER UP!"
        elif g.shouting:
            g.charge_ok, g.charge_hint = True, "AAAAAA! POWER UP!"
        else:
            g.charge_hint = hint_body or ("clench 2 fists or SHOUT" if face is not None else "show your face")

        # ---- Kamehameha: 2 lòng bàn tay chụm lại ----
        if len(real) >= 2:
            a, b = real[0], real[1]
            hs = (a.size + b.size) / 2
            if np.linalg.norm(a.center - b.center) < Config.KAME_PALMS_MAX * hs and not (a.is_fist and b.is_fist):
                g.kame = KameInfo("charge", (a.center + b.center) / 2, None, hs * 2.4, hs)   # cỡ theo bàn tay
        if g.kame is None:
            g.kame = pose_kamehameha(pose, tr.pose_z)

        # ---- Genki Dama: hai tay giơ cao quá đầu ----
        if len(g.hands) >= 2 and g.kame is None:
            top = g.head_top[1] if g.head_top is not None else H * 0.3
            hs = sorted(g.hands, key=lambda h: h.center[1])[:2]
            if all(h.center[1] < top and h.is_open for h in hs):
                g.genki = (hs[0].center + hs[1].center) / 2
        return g
