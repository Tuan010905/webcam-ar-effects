# -*- coding: utf-8 -*-
"""Dán sprite premultiplied BGRA lên khung hình."""
from __future__ import annotations

import math

import cv2
import numpy as np


def paste(dst, spr, M, opacity=1.0, additive=False):
    """M (2x3): toạ độ sprite -> toạ độ dst. dst có thể là BGR hoặc BGRA premultiplied."""
    h, w = spr.shape[:2]
    c = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32) @ M[:, :2].T + M[:, 2]
    x0, y0 = np.floor(c.min(0)).astype(int) - 1
    x1, y1 = np.ceil(c.max(0)).astype(int) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(dst.shape[1], x1), min(dst.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    M2 = M.copy()
    M2[:, 2] -= (x0, y0)
    sc = math.sqrt(abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
    if sc < .5 and min(h, w) > 40:               # chống răng cưa khi thu nhỏ nhiều
        k = max(.5 if sc > .25 else sc * 2, 16 / min(h, w))
        sh = cv2.resize(spr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        M2[:, 0] *= w / sh.shape[1]
        M2[:, 1] *= h / sh.shape[0]
        spr = sh
    s = cv2.warpAffine(spr, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    if opacity < .995:
        s = cv2.convertScaleAbs(s, alpha=max(0.0, opacity))
    roi = dst[y0:y1, x0:x1]
    nc = dst.shape[2]
    if additive:
        cv2.add(roi, s[..., :nc], dst=roi)
        return
    a = cv2.merge([255 - s[..., 3]] * nc)
    cv2.add(cv2.multiply(roi, a, scale=1 / 255), s[..., :nc], dst=roi)


def affine(spr, pos, size, rot=0.0, anchor=(.5, .5), sx=1.0, sy=1.0, shear=0.0):
    """size = bề rộng mong muốn; rot theo radian."""
    h, w = spr.shape[:2]
    k = size / w
    c, s = math.cos(rot), math.sin(rot)
    A = np.array([[c, -s], [s, c]]) @ np.array([[k * sx, shear * k], [0, k * sy]])
    t = np.asarray(pos, float) - A @ np.array([anchor[0] * w, anchor[1] * h])
    return np.column_stack([A, t])


def put(dst, spr, pos, size, rot=0.0, opacity=1.0, additive=False, **kw):
    if size >= 2:
        paste(dst, spr, affine(spr, pos, size, rot, **kw), opacity, additive)
