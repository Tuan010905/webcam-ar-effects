# -*- coding: utf-8 -*-
"""HUD: thanh power, trạng thái, bảng hướng dẫn chiêu, debug."""
from __future__ import annotations

import cv2
import numpy as np

from .config import WHITE, Config, F, State, pt
from .controllers import GenkiController, KameController, SaiyanStateMachine
from .gestures import Gestures
from .tracking import TrackResult

HELP_LINES = [
    ("BIEN HINH", "HET TO (ha mieng) | gio 2 nam dam | hoac tu the gong toan than"),
    ("DOI KIEU", "da bien hinh -> gong tiep (het / nam dam), hoac bam phim so 1-8"),
    ("KAMEHAMEHA", "chum 2 long ban tay -> DAY tay ve camera / HET / duoi tay ngang"),
    ("GENKI DAMA", "gio 2 tay xoe len cao qua dau -> ha tay xuong de nem"),
    ("KI BLAST", "day nhanh 1 ban tay xoe ve camera, hoac vung tay that nhanh"),
    ("TRO VUI", "tim ngon tay | tim 2 tay | chu V: tu chup | chi 1 ngon: ve | xoe tay: cau phep"),
    ("", "like: phao hoa | tay rock: phan than | hon gio | cuoi tuoi: lap lanh"),
]
KEYS = "t bien hinh | p doi kieu | k kame | g genki | b ki blast | c scouter | f chat luong | v quay | s chup | h an/hien | r reset | q thoat"
QUALITY_NAMES = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}


def _text(frame, s, org, scale=0.5, color=(230, 230, 230), th=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(frame, s, org, font, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(frame, s, org, font, scale, color, th, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, sm: SaiyanStateMachine, kc: KameController, gc: GenkiController,
             g: Gestures, fps: float, recording: bool, show_help: bool, snap_flash: float, now: float):
    H, W = frame.shape[:2]
    x, y, bw, bh = 20, 20, int(W * 0.32), 26
    ov = frame.copy()
    cv2.rectangle(ov, (x - 10, y - 10), (x + bw + 10, y + bh + 78), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)

    form = sm.form
    p = sm.power / 100.0
    fill = int(bw * p)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    if fill > 0:
        grad = np.linspace(0, 1, fill, dtype=np.float32)
        bar = np.zeros((bh, fill, 3), np.uint8)
        if form and form.hair == 1:
            bar[..., 0], bar[..., 1], bar[..., 2] = 255, (150 + 90 * grad).astype(np.uint8), (30 + 120 * grad).astype(np.uint8)
        else:
            bar[..., 0], bar[..., 1], bar[..., 2] = (grad * 120 * p).astype(np.uint8), (170 + 85 * grad).astype(np.uint8), 255
        frame[y:y + bh, x:x + fill] = bar
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), WHITE, 2)
    label = f"POWER LEVEL {int(sm.power):3d}%" if not form else (f"KIEU {sm.look_index + 1}/{len(sm.looks)}" if sm.persona else f"POWER LEVEL  LV.{sm.level}")
    _text(frame, label, (x + 6, y + 19), 0.6, WHITE, 1, cv2.FONT_HERSHEY_DUPLEX)

    sub = 0.0
    if sm.state == State.IDLE:
        sub = min(1.0, sm.hold / Config.TRIGGER_HOLD_SEC)
    elif form and sm.level < sm.max_level:
        sub = sm.level_power / 100.0
    if sub > 0:
        cv2.rectangle(frame, (x, y + bh + 8), (x + int(bw * sub), y + bh + 14), (0, 220, 255), -1)

    if form:
        name, col = form.name, (form.rim if form.hair else (0, 255, 255))
    elif sm.state == State.CHARGING:
        name, col = "CHARGING", (0, 220, 255)
    else:
        name, col = "IDLE", (220, 220, 220)
    _text(frame, name, (x, y + bh + 40), 0.8, col, 2, cv2.FONT_HERSHEY_DUPLEX)

    if kc.phase == "charge":
        info = f"KAMEHAMEHA ki {int(kc.ki * 100)}% -> DAY tay ve camera hoac HET!"
    elif kc.phase == "fire":
        info = "KAMEHAMEHA!!!"
    elif gc.phase == "charge":
        info = f"GENKI DAMA {int(gc.energy * 100)}% -> ha tay xuong de nem!"
    elif gc.active:
        info = "GENKI DAMA!!!"
    elif form and sm.level < sm.max_level:
        info = f"{g.charge_hint} | gong tiep de {'doi kieu' if sm.persona else 'len cap'}"
    else:
        info = f"{g.charge_hint}   (mieng {int(g.mouth * 100)}%)"
    _text(frame, info, (x, y + bh + 64), 0.5)

    _text(frame, f"FPS {fps:4.1f}  [{QUALITY_NAMES[Config.QUALITY]}]", (W - 205, 30), 0.55, (0, 255, 0), 1)
    if recording and int(now * 2) % 2 == 0:
        cv2.circle(frame, (W - 120, 55), 8, (0, 0, 255), -1, cv2.LINE_AA)
        _text(frame, "REC", (W - 105, 61), 0.6, (0, 0, 255), 2)
    if snap_flash > 0:
        _text(frame, "SNAP!", (W - 120, 90), 0.7, WHITE, 2)

    if show_help:
        lh = 22
        top = H - 30 - lh * (len(HELP_LINES) + 1)
        ov = frame.copy()
        cv2.rectangle(ov, (10, top - 24), (W - 10, H - 8), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
        for i, (k, v) in enumerate(HELP_LINES):
            yy = top + i * lh
            _text(frame, k, (22, yy), 0.5, (0, 230, 255), 1)
            _text(frame, v, (150, yy), 0.5)
        _text(frame, KEYS, (22, top + len(HELP_LINES) * lh + 6), 0.42, (180, 180, 180))
    else:
        _text(frame, "h: huong dan chieu", (20, H - 15), 0.45, (200, 200, 200))


def draw_debug(frame: np.ndarray, tr: TrackResult, g: Gestures):
    if tr.pose is not None:
        for a, b in [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]:
            if tr.pose[a, 2] > 0.4 and tr.pose[b, 2] > 0.4:
                cv2.line(frame, pt(tr.pose[a]), pt(tr.pose[b]), (0, 255, 0), 2)
    if tr.face is not None:
        for i in (F.FOREHEAD, F.CHIN, F.CHEEK_L, F.CHEEK_R, F.EYE_L, F.EYE_R, F.LIP_UP, F.LIP_LO):
            cv2.circle(frame, pt(tr.face[i]), 3, (255, 0, 255), -1)
    for lm, _ in tr.hands:
        for p in lm:
            cv2.circle(frame, pt(p), 2, (0, 200, 255), -1)
    for h in g.hands:
        tag = "FIST" if h.is_fist else ("OPEN" if h.is_open else "")
        _text(frame, f"{tag} {h.openness:.2f} g{h.growth:+.1f}", pt(h.center + [10, -10]), 0.45, (0, 255, 255))
    for a in g.anchors:
        cv2.circle(frame, pt(a), 3, (255, 255, 0), -1)
