# -*- coding: utf-8 -*-
"""Vòng lặp webcam, phím tắt, chụp ảnh / quay video."""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from saiyan.app import Recorder as BaseRecorder
from saiyan.tracking import CameraStream

from . import fx
from .config import RECORD_DIR, WINDOW, C
from .show import Show
from .sound import Sound
from .tracking import Tracker

HELP = ("Áp 2 tay lên má (hoặc che mặt ú oà): BIẾN HÌNH",
        "Áp 2 tay lên má lần nữa: đổi giống mèo",
        "Ghép 2 tay thành trái tim: mưa tim",
        "Há miệng: nanh + Meo~   Nháy mắt: bắn tim   Nhắm mắt: gừ gừ",
        "t biến hình   1-6 giống mèo   l độ dày lông   b nền   m Mochi",
        "s chụp   v quay   r làm lại   h ẩn bảng   q thoát")


class Recorder(BaseRecorder):
    def _name(self, ext):
        return super()._name(ext).replace("saiyan_", "mochi_")


def draw_help(img, s):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(18 * s), int(18 * s), int(680 * s), int(232 * s)
    roi = img[y0:y1, x0:x1]
    roi[:] = cv2.addWeighted(roi, .45, np.full_like(roi, (225, 205, 255)), .55, 0)
    for k, tx in enumerate(HELP):
        spr = fx.text(tx, int(23 * s), (110, 50, 96), (255, 246, 252), .07)
        fx.label(img, tx, (x0 + 18 * s + spr.shape[1] / 2, y0 + (26 + 33 * k) * s), int(23 * s),
                 col=(110, 50, 96), edge=(255, 246, 252), ew=.07)


def bar(img, p, s):
    h, w = img.shape[:2]
    a, b, y = int(w * .34), int(w * .66), int(h * .93)
    th = int(22 * s)
    cv2.line(img, (a, y), (b, y), (255, 255, 255), th, cv2.LINE_AA)
    cv2.line(img, (a, y), (a + int((b - a) * p), y), (190, 120, 255), int(th * .62), cv2.LINE_AA)


def run(args):
    cam = CameraStream(args.cam, C.CAP_W, C.CAP_H)
    tracker, show = None, None
    try:
        seq, raw = cam.read(-1, 5.0)
        if raw is None:
            raise RuntimeError("Webcam khong tra ve hinh anh.")
        W = args.width
        H = int(raw.shape[0] * W / raw.shape[1]) // 2 * 2
        print("Dang ve Mochi (khoang 10 giay)...")
        snd = Sound(not args.mute)
        tracker, show = Tracker(W, H), Show(W, H, snd)
        rec = Recorder(RECORD_DIR, C.FPS_REC)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, W, H)
        help_until, helping = time.perf_counter() + 14, True
        pool, job, jframe = ThreadPoolExecutor(1), None, None
        prev, fps, snap, dbg = time.perf_counter(), 0., False, False
        while True:
            seq, raw = cam.read(seq)
            if raw is None:
                continue
            frame = cv2.flip(cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA), 1)
            now = time.perf_counter()
            dt, prev = min(.1, now - prev), now
            fps = .9 * fps + .1 / max(dt, 1e-3)
            # nhận diện khung mới song song với lúc vẽ khung trước (trễ đúng 1 khung, FPS cao hơn)
            nxt, nframe = pool.submit(tracker.process, frame, dt), frame
            if job is None:
                job, jframe, _ = nxt, nframe, nxt.result()
                continue
            sc, frame = job.result(), jframe
            job, jframe = nxt, nframe
            show.update(sc, now, dt)
            out = show.render(frame, sc, now, dt)
            rec.write(out, now)
            if snap:
                rec.snapshot(out)
                snap = False
            if helping and now > help_until > 0:
                helping = False
            if helping:
                draw_help(out, W / 1280)
            if show.charge > .02:
                bar(out, show.charge, W / 1280)
            if rec.recording:
                cv2.circle(out, (W - 30, 30), 10, (60, 60, 240), -1, cv2.LINE_AA)
            if dbg:
                cv2.putText(out, f"{fps:.0f} fps", (W - 120, H - 20), 0, .7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, out)
            key = cv2.waitKey(1) & 0xFF
            ch = chr(key) if key < 128 else ""
            if ch == "q" or key == 27:
                break
            elif ch == "t":
                show.untransform(now, sc.face) if show.on else show.transform(now, sc.face)
            elif ch and ch in "123456":
                if show.mode == "cat":
                    show.set_breed(int(ch) - 1, now, sc.face)
                elif ch in "123":
                    show.set_coat(int(ch) - 1, now, sc.face)
            elif ch == "m":
                show.set_mode(now, sc.face)
            elif ch == "l":
                show.set_fur(now)
            elif ch == "b":
                if show.mode == "cat":
                    show.scene = (show.scene + 1) % 3
                else:
                    C.BACKGROUND = not C.BACKGROUND
            elif ch == "o":
                C.OUTFIT = not C.OUTFIT
            elif ch == "r":
                show.reset()
            elif ch == "h":
                helping, help_until = not helping, 0
            elif ch == "s":
                snap = True
            elif ch == "v":
                rec.toggle((W, H), now)
            elif ch == "d":
                dbg = not dbg
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        pool.shutdown()
        rec.stop()
        snd.stop_all()
    finally:
        if tracker:
            tracker.close()
        cam.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Bien hinh thanh meo Mochi qua webcam")
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    ap.add_argument("--width", type=int, default=C.WORK_W, help="960 neu may yeu")
    ap.add_argument("--mute", action="store_true")
    try:
        run(ap.parse_args())
    except RuntimeError as e:
        sys.exit(f"[LOI] {e}")
