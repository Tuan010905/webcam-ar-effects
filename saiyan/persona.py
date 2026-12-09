# -*- coding: utf-8 -*-
"""Biến hình thành người trong ảnh: lưới mặt 468 điểm bám theo biểu cảm + lớp tóc bám theo đầu.

Chạy hoàn toàn trên máy, chỉ cần 1 ảnh chính diện (assets/nguoi_yeu.jpg).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .looks import LOOKS, Look, draw_accessory, paint_face

# các điểm ít bị biểu cảm làm lệch -> dùng để tính vị trí/góc đầu
RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 4, 10, 109, 338, 234, 454, 127, 356, 152]
LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
BROW_L = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_R = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE = [48, 64, 98, 97, 2, 326, 327, 294, 278, 4, 1]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
FACE_W = 260.0      # bề rộng mặt của ảnh mẫu sau khi chuẩn hóa (px)


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Source:
    """Một ảnh mẫu đã tách: kết cấu mặt, tóc, lưới tam giác."""

    def __init__(self, path: str):
        self._load(path)

    # ------------------------------------------------------------------ nạp ảnh
    def _load(self, path: str):
        import mediapipe as mp
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(os.path.basename(path))
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                             min_detection_confidence=0.3) as fm:
            r = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks:
            raise ValueError("khong thay mat trong anh")
        h, w = img.shape[:2]
        L = np.array([[p.x * w, p.y * h] for p in r.multi_face_landmarks[0].landmark], np.float32)

        # xoay thẳng + chuẩn hóa cỡ, cắt vùng đầu
        e = L[263] - L[33]
        ang = np.degrees(np.arctan2(e[1], e[0]))
        s = FACE_W / np.linalg.norm(L[454] - L[234])
        c = L.mean(0)
        W, H = 860, 1060
        M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(ang), float(s))
        M[:, 2] += np.array([W / 2, 430]) - c
        tex = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        P = (L @ M[:, :2].T + M[:, 2]).astype(np.float32)

        with mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as sg:
            person = sg.process(cv2.cvtColor(tex, cv2.COLOR_BGR2RGB)).segmentation_mask
        person = _smoothstep(cv2.GaussianBlur(person, (0, 0), 2), 0.35, 0.75)

        # tóc = phần tối màu của người, bỏ mắt/lông mày/môi nằm trong mặt
        gray = cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dark = 1 - _smoothstep(cv2.GaussianBlur(gray, (0, 0), 1), 60, 105)
        hull = cv2.convexHull(P.astype(np.int32))
        fc = P.mean(0)
        inner = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(inner, ((hull - fc) * 0.9 + fc).astype(np.int32), 255)
        hair = person * dark * (inner == 0)
        n, lab, st, _ = cv2.connectedComponentsWithStats((hair > 0.4).astype(np.uint8))
        if n > 1:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            hair *= cv2.dilate((lab == big).astype(np.uint8), np.ones((9, 9), np.uint8))
        # da trán / tai nằm giữa chân tóc và lưới mặt (chỉ nửa trên, không lấy cổ và áo)
        skin = np.zeros((H, W), np.float32)
        cv2.fillConvexPoly(skin, ((hull - fc) * np.array([1.12, 1.28]) + fc).astype(np.int32), 1.0)
        yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
        cheek_y = float(P[[234, 454], 1].mean())
        skin *= 1 - _smoothstep(yy, cheek_y - 10, cheek_y + 70)
        head = np.maximum(hair, skin * person)
        # lấp đường rẽ ngôi và lỗ nhỏ trong tóc
        closed = cv2.morphologyEx((head > 0.4).astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        closed[int(cheek_y):] = 0
        small = cv2.morphologyEx((head > 0.4).astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        closed = np.maximum(closed, small) * (person > 0.5)
        head = np.maximum(head, cv2.GaussianBlur(closed.astype(np.float32), (0, 0), 1.5) * person)
        chin_y = float(P[152, 1])
        head *= 1 - _smoothstep(yy, chin_y + 220, chin_y + 400)       # đuôi tóc mờ dần
        thick = cv2.morphologyEx((head > 0.4).astype(np.uint8), cv2.MORPH_OPEN,    # bỏ vệt nền mảnh dính vào tóc
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        nt, lt, stt, _ = cv2.connectedComponentsWithStats(thick)
        for q in range(1, nt):
            if stt[q, cv2.CC_STAT_AREA] < 9000:
                thick[lt == q] = 0
        thick = cv2.GaussianBlur(cv2.dilate(thick, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)
        lowz = _smoothstep(yy, cheek_y, cheek_y + 60)
        head = head * (1 - lowz + lowz * np.clip(thick, 0, 1))
        head = cv2.GaussianBlur(head.astype(np.float32), (0, 0), 1.2)
        xx = np.arange(W, dtype=np.float32)[None, :]
        head *= _smoothstep(xx, 0, 30) * (1 - _smoothstep(xx, W - 30, W - 1))

        # lấp lỗ kín trong lọn tóc, khử viền sáng (da/áo/nền lẫn vào mép tóc)
        cs, hi = cv2.findContours((head > 0.4).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        hole = np.zeros((H, W), np.uint8)
        for i, cc in enumerate(cs):
            if hi[0][i][3] >= 0 and cv2.contourArea(cc) < 4000:
                cv2.drawContours(hole, cs, i, 255, -1)
        hole = cv2.GaussianBlur(cv2.dilate(hole, np.ones((7, 7), np.uint8)), (0, 0), 2).astype(np.float32) / 255
        head = np.maximum(head, hole * person)
        core = cv2.erode((head > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
        edge = np.maximum(1 - cv2.GaussianBlur(core, (0, 0), 4), hole) * _smoothstep(yy, cheek_y + 40, cheek_y + 110)
        fringe = cv2.GaussianBlur(cv2.erode(tex, np.ones((31, 31), np.uint8)), (0, 0), 5).astype(np.float32)
        htex = tex * (1 - edge[..., None]) + fringe * edge[..., None]

        # vùng tóc để nhuộm màu (kể cả lọn tóc phủ lên mặt), chừa mắt / lông mày / mũi / môi
        feat = np.zeros((H, W), np.uint8)
        for ids, pad in ((LEFT_EYE, 1.75), (RIGHT_EYE, 1.75), (BROW_L, 1.5), (BROW_R, 1.5), (OUTER_LIPS, 1.3), (NOSE, 1.2)):
            q = cv2.convexHull(P[ids])[:, 0]
            qc = q.mean(0)
            cv2.fillConvexPoly(feat, ((q - qc) * pad + qc).astype(np.int32), 1)
        mass = cv2.morphologyEx((dark > 0.5).astype(np.uint8), cv2.MORPH_OPEN,      # mảng tóc dày, khác lông mày mảnh
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
        feat[cv2.dilate(mass, np.ones((15, 15), np.uint8)) > 0] = 0
        hw = person * dark * (feat == 0)
        _, lb = cv2.connectedComponents((hw > 0.35).astype(np.uint8))
        near = lb[(hair > 0.5) & (lb > 0)]
        main = int(np.bincount(near).argmax()) if len(near) else 0
        hw = hw * cv2.dilate((lb == main).astype(np.uint8), np.ones((5, 5), np.uint8))
        low = _smoothstep(yy, cheek_y + 40, cheek_y + 110)
        outside = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), hull, 1) == 0
        hgray = cv2.cvtColor(np.clip(htex, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hw = np.maximum(hw, low * head * outside * (1 - _smoothstep(hgray, 95, 150)))
        part = head * (1 - _smoothstep(yy, float(P[10, 1]) - 75, float(P[10, 1]) - 40))                 # đường rẽ ngôi: nhuộm bớt
        self.hairw = np.maximum(hw, part * 0.75)[..., None].astype(np.float32)

        self.tex, self.P = tex, P[:468]
        self.htex, self.alpha = htex.astype(np.float32), head.astype(np.float32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, ((hull - fc) * 0.8 + fc).astype(np.int32), 255)
        self.tex_mean = np.array(cv2.mean(tex, m)[:3], np.float32)

        # lưới tam giác
        sub = cv2.Subdiv2D((0, 0, W, H))
        for p in self.P:
            sub.insert((float(p[0]), float(p[1])))
        tris = []
        for t in sub.getTriangleList().reshape(-1, 3, 2):
            if (t < 0).any() or (t[:, 0] >= W).any() or (t[:, 1] >= H).any():
                continue
            ids = [int(np.argmin(((self.P - v) ** 2).sum(1))) for v in t]
            if len(set(ids)) == 3:
                tris.append(ids)
        self.tris = np.array(tris, np.int32)

        # mức giữ khuôn mặt theo ảnh mẫu: 0 = theo mặt mình, 1 = theo ảnh; miệng và mắt theo mình
        mouth = self.P[INNER_LIPS].mean(0)
        d = np.linalg.norm(self.P - mouth, axis=1) / FACE_W
        k = Config.PERSONA_SHAPE * _smoothstep(d, 0.15, 0.6)
        for eye in (LEFT_EYE, RIGHT_EYE):
            de = np.linalg.norm(self.P - self.P[eye].mean(0), axis=1) / FACE_W
            k *= 0.4 + 0.6 * _smoothstep(de, 0.1, 0.3)
        self.k = k[:, None].astype(np.float32)


class Dressed:
    """Ảnh mẫu + một kiểu (màu tóc, mắt, phụ kiện) dựng sẵn để vẽ nhanh."""

    def __init__(self, src: Source, look: Look):
        self.P, self.k, self.tris, self.tex_mean = src.P, src.k, src.tris, src.tex_mean
        tex, htex, a = src.tex.astype(np.float32), src.htex, src.alpha
        if look.hair is not None:
            tex, htex = (self._dye(t, src.hairw, look.hair) for t in (tex, htex))
        if look.eye is not None:
            tex = self._eyes(tex, src.P, look.eye)
        tex = np.clip(tex, 0, 255).astype(np.uint8)
        self.tex = paint_face(look.accessory, tex, src.P)
        head = np.dstack([htex * a[..., None], a])
        if look.accessory:
            acc = draw_accessory(look.accessory, a, src.P)
            head = acc + head * (1 - acc[..., 3:4])
        self.head = head.astype(np.float32)

    @staticmethod
    def _dye(t, w, color):
        lum = cv2.cvtColor(np.clip(t, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = cv2.GaussianBlur(lum, (0, 0), 25)
        detail = (lum - base)[..., None]
        shade = np.clip(0.74 + base / 130.0, 0.74, 1.08)[..., None]       # giữ sáng tối và sợi tóc
        dyed = np.array(color, np.float32) * shade + detail * 2.2
        return t * (1 - w) + np.clip(dyed, 0, 255) * w

    @staticmethod
    def _eyes(t, P, color):
        lum = t.mean(2)
        for eye in (LEFT_EYE, RIGHT_EYE):
            m = np.zeros(lum.shape, np.uint8)
            cv2.fillPoly(m, [P[eye].astype(np.int32)], 255)
            m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), 1).astype(np.float32) / 255
            w = (m * (1 - _smoothstep(lum, 70, 130)))[..., None] * 0.8
            t = t * (1 - w) + np.array(color, np.float32) * np.clip(0.35 + lum / 90, 0.35, 1)[..., None] * w
        return t


class Persona:
    def __init__(self, asset_dir: str):
        self._pts: Optional[np.ndarray] = None
        self._gain = np.ones(3, np.float32)
        self._ready = False
        self.looks: List[Look] = []
        self._dressed: List[Dressed] = []
        src: Dict[str, Optional[Source]] = {}
        for lk in LOOKS:
            if lk.photo not in src:
                try:
                    src[lk.photo] = Source(os.path.join(asset_dir, lk.photo))
                except Exception as e:
                    print(f"[PERSONA] Bo qua {lk.photo}: {e}")
                    src[lk.photo] = None
            if src[lk.photo] is not None:
                self.looks.append(lk)
                self._dressed.append(Dressed(src[lk.photo], lk))
        self.ok = bool(self.looks)
        self.index = -1
        if self.ok:
            self.select(0)
        print(f"[PERSONA] {len(self.looks)} kieu bien hinh." if self.ok else "[PERSONA] Khong co anh mau -> Super Saiyan.")

    def select(self, i: int):
        i %= len(self._dressed)
        if i != self.index:
            self.index, self._ready = i, False
            d = self._dressed[i]
            self.tex, self.head, self.P, self.k = d.tex, d.head, d.P, d.k
            self.tris, self.tex_mean = d.tris, d.tex_mean

    @property
    def look(self) -> Look:
        return self.looks[self.index]

    def reset(self):
        self._pts = None

    # ------------------------------------------------------------------ vẽ
    def apply(self, frame: np.ndarray, face: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Trả về (frame mới, alpha vùng đầu ở full-res để gộp vào mask người)."""
        if not self.ok or face is None:
            self._pts = None
            return frame, None
        H, W = frame.shape[:2]
        face = face[:468].astype(np.float32)
        # làm mượt: đứng yên thì mượt nhiều, di chuyển nhanh thì bám sát
        if self._pts is None:
            self._pts = face.copy()
        fw = float(np.linalg.norm(face[454] - face[234])) + 1e-6
        move = float(np.abs(face - self._pts).mean()) / fw
        a = float(np.clip(0.35 + move * 25, 0.35, 1.0))
        self._pts = (1 - a) * self._pts + a * face
        user = self._pts

        M, _ = cv2.estimateAffinePartial2D(self.P[RIGID], user[RIGID], method=cv2.LMEDS)
        if M is None:
            return frame, None
        M = M.astype(np.float32)
        dst = user + (self.P @ M[:, :2].T + M[:, 2] - user) * self.k

        # cân màu da theo ánh sáng phòng
        fc = user.mean(0)
        hull_u = cv2.convexHull(user)
        m = np.zeros((H // 4, W // 4), np.uint8)
        cv2.fillConvexPoly(m, (((hull_u - fc) * 0.7 + fc) / 4).astype(np.int32), 255)
        if m.any():
            mean = np.array(cv2.mean(cv2.resize(frame, (W // 4, H // 4)), m)[:3], np.float32)
            g = np.clip(mean / (self.tex_mean + 1e-3), 0.35, 1.6) ** Config.PERSONA_COLOR
            self._gain = 0.9 * self._gain + 0.1 * g if self._ready else g
            self._ready = True
        gain = self._gain
        out = frame.copy()
        alpha_full = np.zeros((H, W), np.float32)

        # 1) tóc + trán + tai
        h, w = self.tex.shape[:2]
        cor = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32) @ M[:, :2].T + M[:, 2]
        x0, y0 = np.maximum(np.floor(cor.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(cor.max(0)).astype(int), (W, H))
        if x1 - x0 > 2 and y1 - y0 > 2:
            Mr = M.copy()
            Mr[:, 2] -= (x0, y0)
            hd = cv2.warpAffine(self.head, Mr, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
            al = hd[..., 3:4]
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(hd[..., :3] * gain + roi * (1 - al), 0, 255).astype(np.uint8)
            alpha_full[y0:y1, x0:x1] = al[..., 0]

        # 2) mặt: vẽ chỉ số tam giác -> tính bản đồ remap một lần bằng numpy
        x0, y0 = np.maximum(np.floor(dst.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(dst.max(0)).astype(int) + 2, (W, H))
        rw, rh = int(x1 - x0), int(y1 - y0)
        if rw < 8 or rh < 8:
            return out, alpha_full
        lw, lh = (rw + 1) // 2, (rh + 1) // 2
        scale = np.array([lw / rw, lh / rh], np.float32)
        d2 = (dst - (x0, y0)) * scale
        A = np.concatenate([d2[self.tris], np.ones((len(self.tris), 3, 1), np.float32)], 2).astype(np.float64)
        good = np.abs(np.linalg.det(A)) > 0.05
        A[~good] = np.eye(3)
        T = (np.linalg.inv(A) @ self.P[self.tris].astype(np.float64)).astype(np.float32)     # (n,3,2)
        idm = np.full((lh, lw), -1, np.float32)
        fixed = np.round(d2 * 16).astype(np.int32)
        for i in np.flatnonzero(good):
            cv2.fillConvexPoly(idm, fixed[self.tris[i]], float(i), cv2.LINE_8, 4)
        ids = idm.astype(np.int32)
        valid = ids >= 0
        yy, xx = np.nonzero(valid)
        t = T[ids[yy, xx]]
        xy = t[:, 0] * xx[:, None] + t[:, 1] * yy[:, None] + t[:, 2]
        mp_ = np.zeros((lh, lw, 2), np.float32)
        mp_[yy, xx] = xy
        mp_ = cv2.resize(mp_, (rw, rh), interpolation=cv2.INTER_LINEAR)
        warped = cv2.remap(self.tex, mp_[..., 0], mp_[..., 1], cv2.INTER_LINEAR).astype(np.float32) * gain

        al = np.zeros((rh, rw), np.uint8)
        hull = cv2.convexHull((dst - (x0, y0)).astype(np.float32))
        c = hull.mean(0)
        cv2.fillConvexPoly(al, ((hull - c) * 0.95 + c).astype(np.int32), 255, cv2.LINE_AA)
        f = max(1.0, fw * 0.022)
        al = cv2.GaussianBlur(cv2.erode(al, np.ones((int(f * 2) | 1,) * 2, np.uint8)), (0, 0), f)
        lips = (dst[INNER_LIPS] - (x0, y0))
        gap = np.linalg.norm(dst[13] - dst[14]) / fw
        if gap > 0.03:                                   # há miệng: giữ khoang miệng thật
            hole = np.zeros((rh, rw), np.uint8)
            cv2.fillPoly(hole, [lips.astype(np.int32)], 255, cv2.LINE_AA)
            hole = cv2.GaussianBlur(hole, (0, 0), max(0.8, fw * 0.006))
            al = cv2.subtract(al, hole)
        alf = (al.astype(np.float32) / 255.0)[..., None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(warped * alf + roi * (1 - alf), 0, 255).astype(np.uint8)
        alpha_full[y0:y1, x0:x1] = np.maximum(alpha_full[y0:y1, x0:x1], alf[..., 0])
        return out, alpha_full
