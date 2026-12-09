# -*- coding: utf-8 -*-
"""Cấu hình, hằng số, bảng màu, chỉ số landmark."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DIR = os.path.join(BASE_DIR, "assets")
RECORD_DIR = os.path.join(BASE_DIR, "recordings")


class Config:
    # --- Camera / xử lý ---
    CAM_INDEX = 0
    CAP_W, CAP_H = 1280, 720
    WORK_W = 960                  # khung render - giảm nếu máy yếu
    INFER_W = 512                 # ảnh đưa vào MediaPipe
    FX_SCALE = 0.5                # độ phân giải lớp glow so với WORK_W
    MIRROR = True
    POSE_EVERY = 2                # chạy Pose mỗi N frame (Hands/Face chạy mọi frame)
    QUALITY = 2                   # 0 thấp | 1 vừa | 2 cao  (phím f để đổi)

    # --- Gồng / biến hình ---
    TRIGGER_HOLD_SEC = 1.0        # giữ tư thế gồng bao lâu thì bắt đầu
    CHARGE_RATE = 20.0            # %/giây
    LEVEL_UP_RATE_MULT = 0.8
    MOUTH_BOOST_MAX = 3.0
    DECAY_RATE = 20.0
    RELEASE_GRACE_SEC = 0.6
    MAX_LEVEL = 3
    SHOUT_MOUTH = 0.45            # há miệng > ngưỡng = đang HÉT (gồng được khi chỉ thấy mặt)
    ELBOW_MAX_ANGLE = 120.0       # tư thế toàn thân: khuỷu gập < góc này
    FISTS_MIN_GAP = 0.75          # tư thế toàn thân: 2 nắm tay cách nhau > x bề rộng vai
    FIST_OPEN_MAX = 1.05          # Hands: độ mở bàn tay < ngưỡng = nắm đấm
    PALM_OPEN_MIN = 1.25          # Hands: độ mở > ngưỡng = xòe bàn tay

    # --- Kamehameha ---
    KAME_PALMS_MAX = 1.9          # 2 lòng bàn tay cách nhau < x cỡ bàn tay = chụm tay
    KAME_START_SEC = 0.3
    KAME_CHARGE_SEC = 1.8
    KAME_MIN_KI = 0.3
    KAME_PUSH_SCALE = 1.25        # bàn tay to lên x lần so với lúc tụ = đẩy về camera -> BẮN
    KAME_SHOUT_MIN_KI = 0.5       # hét để bắn cần tụ tối thiểu
    KAME_EXTEND_ANGLE = 140.0     # toàn thân: duỗi tay ngang -> bắn ngang
    KAME_BASE_SEC = 1.3
    KAME_EXTRA_SEC = 2.0

    # --- Genki Dama ---
    GENKI_HOLD_SEC = 0.5
    GENKI_CHARGE_SEC = 4.0
    GENKI_MIN = 0.35
    GENKI_THROW_SEC = 0.9
    GENKI_EXPLODE_SEC = 1.6

    # --- Ki blast ---
    KIBLAST_PUSH_RATE = 2.2       # tốc độ phình bàn tay (lần/giây) để bắn về camera
    KIBLAST_SWIPE_SPEED = 9.0     # tốc độ vung tay (cỡ bàn tay/giây) để bắn ngang
    KIBLAST_COOLDOWN = 0.35
    KIBLAST_SPEED = 1100.0        # px/giây (ở WORK_W=960)

    # --- Hiệu ứng ---
    SEG_POWER_THRESHOLD = 35.0
    MAX_PARTICLES = 500
    MAX_ROCKS = 30
    TRANSFORM_SHAKE_SEC = 1.0
    TRANSFORM_SHAKE_PX = 26.0
    FLASH_SEC = 0.7
    AURA_STRENGTH = 1.0
    AFTERIMAGE = True
    AFTERIMAGE_SPEED = 2.2        # tốc độ di chuyển (bề rộng vai/giây) để sinh bóng ảo

    # --- Biến hình thành người trong ảnh (phím p để bật/tắt) ---
    PERSONA = True                # False = Super Saiyan như cũ
    PERSONA_SHAPE = 0.6           # 0 = giữ khuôn mặt mình, 1 = giống khuôn mặt trong ảnh
    PERSONA_COLOR = 0.6           # 0 = màu da như ảnh, 1 = theo ánh sáng phòng

    # --- Tóc ---
    HAIR_FILE = "saiyan_hair.png"
    HAIR_WIDTH_RATIO = 2.7
    HAIR_ANCHOR = (0.50, 0.82)
    HAIR_SMOOTH = 0.55

    # --- Âm thanh ---
    SOUND_FILES = {
        "charge": "charge.mp3",
        "transform": "transform.mp3",
        "aura": "aura_loop.mp3",
        "kame_charge": "kame_charge.mp3",
        "kame_fire": "kame_fire.mp3",
        "genki_charge": "genki_charge.mp3",
        "genki_throw": "genki_throw.mp3",
        "kiblast": "kiblast.mp3",
        "explosion": "explosion.mp3",
    }

    RECORD_FPS = 30
    WINDOW = "SUPER SAIYAN AR  |  h = help  q = quit"


def quality(at_least: int) -> bool:
    return Config.QUALITY >= at_least


class State:
    IDLE = "IDLE"
    CHARGING = "CHARGING"
    TRANSFORMED = "TRANSFORMED"


# ---------------- Bảng màu BGR ----------------
GOLD = (20, 190, 255)
GOLD_LIGHT = (200, 255, 255)
ELECTRIC_BLUE = (255, 210, 90)
KI_BLUE = (255, 160, 40)
KI_LIGHT = (255, 235, 190)
WHITE = (255, 255, 255)
FIRE_ORANGE = (40, 140, 255)

TINT_GOLD = np.array([[0.65, 0.05, 0.0], [0.10, 1.00, 0.08], [0.05, 0.15, 1.10]], np.float32)
TINT_BLUE = np.array([[1.15, 0.10, 0.05], [0.05, 1.00, 0.05], [0.00, 0.05, 0.75]], np.float32)


@dataclass
class Palette:
    """Bảng màu cho quả cầu năng lượng."""
    outer: Tuple[int, int, int]
    mid: Tuple[int, int, int]
    light: Tuple[int, int, int]


PAL_KAME = Palette(KI_BLUE, (255, 205, 120), KI_LIGHT)
PAL_GENKI = Palette((255, 190, 120), (255, 225, 190), (255, 248, 235))
PAL_GOLD = Palette((20, 170, 255), (90, 220, 255), (210, 250, 255))


@dataclass
class Form:
    name: str
    aura: Tuple[int, int, int]
    rim: Tuple[int, int, int]
    particle: Tuple[int, int, int]
    bolt_colors: Tuple[Tuple[int, int, int], ...]
    bolt_rate: float
    strength: float
    hair: int            # 0 = vàng, 1 = xanh
    eye: Tuple[int, int, int]
    tint: np.ndarray
    tint_amt: float
    ki: Palette          # màu ki blast


FORMS: Dict[int, Form] = {
    1: Form("SUPER SAIYAN", GOLD, GOLD_LIGHT, (40, 220, 255),
            ((60, 230, 255), (60, 230, 255), ELECTRIC_BLUE), 0.45, 1.0, 0, (170, 255, 140),
            TINT_GOLD, 0.35, PAL_GOLD),
    2: Form("SUPER SAIYAN 2", (30, 210, 255), (220, 255, 255), (60, 235, 255),
            (ELECTRIC_BLUE, ELECTRIC_BLUE, (255, 255, 170), (60, 230, 255)), 1.0, 1.3, 0,
            (170, 255, 140), TINT_GOLD, 0.42, PAL_GOLD),
    3: Form("SUPER SAIYAN BLUE", (255, 170, 30), (255, 245, 210), (255, 210, 90),
            ((255, 230, 120), (255, 255, 220), (255, 190, 60)), 0.7, 1.35, 1, (255, 235, 120),
            TINT_BLUE, 0.38, PAL_KAME),
}


# ---------------- MediaPipe landmark ----------------
class P:  # Pose
    NOSE = 0
    L_SH, R_SH = 11, 12
    L_EL, R_EL = 13, 14
    L_WR, R_WR = 15, 16
    L_IDX, R_IDX = 19, 20
    L_HIP, R_HIP = 23, 24


class F:  # Face Mesh
    FOREHEAD = 10
    CHIN = 152
    CHEEK_L, CHEEK_R = 234, 454
    EYE_L, EYE_R = 33, 263
    EYE_L_IN, EYE_R_IN = 133, 362
    LIP_UP, LIP_LO = 13, 14


class HL:  # Hands
    WRIST = 0
    MCP = (5, 9, 13, 17)
    TIPS = (8, 12, 16, 20)
    MIDDLE_MCP = 9


def pt(p) -> Tuple[int, int]:
    return int(p[0]), int(p[1])
