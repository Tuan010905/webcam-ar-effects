# -*- coding: utf-8 -*-
"""Webcam (thread riêng) + MediaPipe: Pose, Face Mesh, Hands, Selfie Segmentation."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    sys.exit("[LOI] Chua cai mediapipe:  pip install mediapipe==0.10.21")
if not hasattr(mp, "solutions"):
    sys.exit("[LOI] Ban mediapipe nay khong con API 'mp.solutions'.\n"
             "      Hay dung Python 3.9-3.12 va cai:  pip install mediapipe==0.10.21")


class CameraStream:
    def __init__(self, index: int, width: int, height: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Khong mo duoc webcam #{index}. Tren macOS hay cap quyen Camera cho "
                "Terminal/IDE trong System Settings > Privacy & Security > Camera.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1

    def read(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[np.ndarray]]:
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            with self._lock:
                if self._seq != last_seq and self._frame is not None:
                    return self._seq, self._frame
            time.sleep(0.001)
        with self._lock:
            return self._seq, self._frame

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


@dataclass
class TrackResult:
    pose: Optional[np.ndarray] = None        # (33, 3): x_px, y_px, visibility
    pose_z: Optional[np.ndarray] = None      # (33,): độ sâu px (âm = gần camera)
    face: Optional[np.ndarray] = None        # (468, 2)
    hands: List[Tuple[np.ndarray, str]] = field(default_factory=list)   # [(21x2 px, nhãn)]
    mask: Optional[np.ndarray] = None        # (fh, fw) float32 0..1


class BodyTracker:
    def __init__(self):
        sol = mp.solutions
        self.pose = sol.pose.Pose(model_complexity=0, smooth_landmarks=True, enable_segmentation=False,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.face = sol.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False,
                                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = sol.hands.Hands(max_num_hands=2, model_complexity=0,
                                     min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.seg = sol.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self._prev_mask: Optional[np.ndarray] = None
        self._frame_i = 0
        self._last_pose: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)

    def process(self, frame_bgr: np.ndarray, need_mask: bool, fx_size: Tuple[int, int]) -> TrackResult:
        H, W = frame_bgr.shape[:2]
        iw = Config.INFER_W
        ih = int(H * iw / W)
        small = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = TrackResult()

        self._frame_i += 1
        if self._frame_i % max(1, Config.POSE_EVERY) == 0 or self._last_pose[0] is None:
            pr = self.pose.process(rgb)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks.landmark
                self._last_pose = (np.array([[p.x * W, p.y * H, p.visibility] for p in lm], np.float32),
                                   np.array([p.z * W for p in lm], np.float32))
            else:
                self._last_pose = (None, None)
        res.pose, res.pose_z = self._last_pose

        fr = self.face.process(rgb)
        if fr.multi_face_landmarks:
            lm = fr.multi_face_landmarks[0].landmark
            res.face = np.array([[p.x * W, p.y * H] for p in lm], np.float32)

        hr = self.hands.process(rgb)
        if hr.multi_hand_landmarks:
            for i, hl in enumerate(hr.multi_hand_landmarks):
                label = hr.multi_handedness[i].classification[0].label if hr.multi_handedness else str(i)
                res.hands.append((np.array([[p.x * W, p.y * H] for p in hl.landmark], np.float32), label))

        if need_mask:
            sr = self.seg.process(rgb)
            if sr.segmentation_mask is not None:
                m = cv2.resize(sr.segmentation_mask, fx_size, interpolation=cv2.INTER_LINEAR)
                if self._prev_mask is not None and self._prev_mask.shape == m.shape:
                    m = 0.6 * m + 0.4 * self._prev_mask
                self._prev_mask = m
                res.mask = m
        else:
            self._prev_mask = None
        return res

    def close(self):
        for m in (self.pose, self.face, self.hands, self.seg):
            try:
                m.close()
            except Exception:
                pass
