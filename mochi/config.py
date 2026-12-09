# -*- coding: utf-8 -*-
"""Cấu hình và các bộ lông của Mochi. Màu ghi theo RGB 0..255."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_DIR = os.path.join(BASE_DIR, "recordings")
WINDOW = "MOCHI  |  h = huong dan  q = thoat"


class C:
    CAM_INDEX = 0
    CAP_W, CAP_H = 1280, 720
    WORK_W = 1280            # máy yếu: 960
    INFER_W = 512
    HEAD_SCALE = 1.14        # nửa bề rộng đầu mèo / bề rộng mặt
    HEAD_UP = 0.20           # dịch đầu mèo lên trên (theo bề rộng mặt)
    SMOOTH = 0.50            # 0 = bám tức thì, gần 1 = rất mượt nhưng trễ
    CHARGE_SEC = 1.6         # giữ cử chỉ bao lâu thì biến hình
    MEOW_MOUTH = 0.50
    WINK_CLOSED, WINK_OPEN = 0.35, 0.60
    BACKGROUND = True
    OUTFIT = True
    FPS_REC = 30


RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class Coat:
    name: str
    base: RGB
    belly: RGB            # mõm, vệt trán
    patch_a: RGB
    patch_b: RGB
    ear_in: RGB
    iris_top: RGB
    iris_low: RGB
    line: RGB
    petal: RGB
    petal_in: RGB
    glow: RGB
    cloth: RGB
    sky: Tuple[RGB, RGB, RGB]
    stars: bool = False


COATS = (
    Coat("MOCHI ANH ĐÀO", (255, 238, 220), (255, 250, 244), (240, 172, 112), (178, 160, 186), (255, 176, 186),
         (88, 56, 150), (255, 138, 196), (92, 58, 66), (255, 186, 208), (246, 110, 158), (255, 150, 200),
         (255, 190, 212), ((176, 198, 255), (246, 200, 240), (255, 226, 206))),
    Coat("MOCHI OẢI HƯƠNG", (222, 206, 246), (250, 246, 255), (168, 146, 218), (196, 214, 250), (255, 190, 222),
         (30, 92, 150), (118, 236, 226), (72, 56, 110), (200, 216, 255), (126, 150, 244), (176, 168, 255),
         (204, 194, 255), ((140, 168, 246), (200, 184, 255), (238, 222, 255))),
    Coat("MOCHI NGÂN HÀ", (66, 58, 118), (122, 104, 178), (40, 38, 88), (118, 66, 148), (244, 146, 204),
         (176, 84, 20), (255, 228, 116), (24, 18, 52), (255, 224, 150), (240, 164, 60), (150, 150, 255),
         (112, 98, 190), ((22, 22, 66), (74, 46, 124), (190, 98, 168)), True),
)
