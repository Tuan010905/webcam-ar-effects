# -*- coding: utf-8 -*-
"""Vòng lặp chính, phím tắt, quay video / chụp ảnh."""
from __future__ import annotations

import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .audio import AudioManager
from .config import ASSET_DIR, RECORD_DIR, Config, State
from .controllers import GenkiController, KameController, KiBlastController, SaiyanStateMachine
from .gestures import GestureAnalyzer
from .hud import draw_debug, draw_hud
from .renderer import EffectsRenderer
from .tracking import BodyTracker, CameraStream


class Recorder:
    def __init__(self, out_dir: str, fps: int):
        self.out_dir, self.fps = out_dir, fps
        self.writer: Optional[cv2.VideoWriter] = None
        self.path, self.t0, self.n = "", 0.0, 0

    @property
    def recording(self) -> bool:
        return self.writer is not None

    def _name(self, ext: str) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        base = time.strftime("saiyan_%Y%m%d_%H%M%S")
        path, i = os.path.join(self.out_dir, f"{base}.{ext}"), 1
        while os.path.exists(path):
            path, i = os.path.join(self.out_dir, f"{base}_{i}.{ext}"), i + 1
        return path

    def toggle(self, size: Tuple[int, int], now: float):
        if self.writer is not None:
            self.stop()
            return
        self.path = self._name("mp4")
        w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
        if not w.isOpened():
            print("[REC] Khong tao duoc file video.")
            return
        self.writer, self.t0, self.n = w, now, 0
        print(f"[REC] Bat dau quay: {self.path}")

    def write(self, frame: np.ndarray, now: float):
        if self.writer is None:
            return
        target = int((now - self.t0) * self.fps) + 1      # giữ đúng tốc độ thực
        for _ in range(min(5, target - self.n)):
            self.writer.write(frame)
            self.n += 1
        self.n = max(self.n, target - 5)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print(f"[REC] Da luu video: {self.path}")

    def snapshot(self, frame: np.ndarray):
        path = self._name("png")
        cv2.imwrite(path, frame)
        print(f"[SNAP] Da luu anh: {path}")


class SuperSaiyanApp:
    def __init__(self):
        self.cam = CameraStream(Config.CAM_INDEX, Config.CAP_W, Config.CAP_H)
        self.seq, first = self.cam.read(-1, timeout=5.0)
        if first is None:
            self.cam.release()
            raise RuntimeError("Webcam khong tra ve hinh anh.")
        h, w = first.shape[:2]
        self.W = Config.WORK_W
        self.H = int(h * self.W / w)
        self.audio = AudioManager(ASSET_DIR)
        self.tracker = BodyTracker()
        self.sm = SaiyanStateMachine(self.audio)
        self.kame = KameController(self.audio)
        self.genki = GenkiController(self.audio)
        self.kiblast = KiBlastController(self.audio)
        self.fx = EffectsRenderer(self.W, self.H, self.audio)
        self.sm.looks = self.fx.persona.looks
        self.gest = GestureAnalyzer(self.W, self.H, self.fx.fx)
        self.rec = Recorder(RECORD_DIR, Config.RECORD_FPS)
        self.debug = False
        self.show_help = True
        self.help_auto_hide = time.perf_counter() + 15.0
        self.snap_pending = False
        self.snap_flash_until = 0.0

    def reset(self):
        self.audio.stop_all()
        for c in (self.sm, self.kame, self.genki, self.kiblast):
            c.reset()
        self.fx.reset()

    def run(self):
        cv2.namedWindow(Config.WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(Config.WINDOW, self.W, self.H)
        t_prev = time.perf_counter()
        fps = 0.0
        g = None
        hidden_since = None
        try:
            while True:
                self.seq, raw = self.cam.read(self.seq)
                if raw is None:
                    continue
                frame = cv2.resize(raw, (self.W, self.H), interpolation=cv2.INTER_AREA)
                if Config.MIRROR:
                    frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                dt = min(0.1, now - t_prev)
                t_prev = now
                fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3))

                need_mask = self.sm.state != State.IDLE or self.kame.active or self.genki.active
                tr = self.tracker.process(frame, need_mask, (self.fx.fw, self.fx.fh))
                g = self.gest.analyze(tr, dt)

                on = self.sm.form is not None and self.sm.persona
                tk = self.fx.tricks
                tk.update(tr, now, dt, on and not (self.kame.active or self.genki.active),
                          self.sm.form.aura if on else (255, 255, 255))
                if tk.busy:                               # đang làm trò -> không gồng / tung chiêu nhầm
                    g.kame = g.genki = None
                    g.hands = []
                    g.charge_ok = False
                if tk.want_shot:
                    self.snap_pending = True
                busy = self.kame.active or self.genki.active
                self.kame.update(now, dt, None if self.genki.active else g.kame, g.shouting)
                self.genki.update(now, dt, g.genki, g.scale, self.kame.active, (self.W, self.H))
                self.kiblast.update(now, dt, g.hands,
                                    not busy and g.kame is None and g.genki is None, self.W, self.H)
                self.sm.update(now, dt, g.charge_ok and not busy, g.mouth)

                out = self.fx.render(frame, tr, g, self.sm, self.kame, self.genki, self.kiblast, now, dt)
                self.rec.write(out, now)                      # video không có HUD
                if self.snap_pending:
                    self.snap_pending = False
                    self.rec.snapshot(out)
                    self.snap_flash_until = now + 0.6
                if self.debug:
                    draw_debug(out, tr, g)
                if self.show_help and now > self.help_auto_hide > 0:
                    self.show_help, self.help_auto_hide = False, 0
                draw_hud(out, self.sm, self.kame, self.genki, g, fps, self.rec.recording, self.show_help,
                         self.snap_flash_until - now, now)
                if hidden_since is None:
                    cv2.imshow(Config.WINDOW, out)
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key, now, g):
                    print(f"[THOAT] Ban bam phim thoat (ma {key}).")
                    break
                # macOS bao "khong hien thi" ca khi cua so bi thu nho / an -> cho 8 giay roi moi thoat
                if cv2.getWindowProperty(Config.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    hidden_since = now if hidden_since is None else hidden_since
                    if now - hidden_since > 8:
                        print("[THOAT] Cua so da dong hoac bi an qua 8 giay.")
                        break
                else:
                    hidden_since = None
        finally:
            self.close()

    def _handle_key(self, key: int, now: float, g) -> bool:
        if key == 255:
            return True
        ch = chr(key) if key < 128 else ""
        if key == 27 or ch == "q":
            return False
        if ch == "r":
            self.reset()
        elif ch == "t":
            self.sm.force_transform(now)
        elif ch == "k":
            d = np.array([1.0 if g.center[0] < self.W / 2 else -1.0, 0.0], np.float32)
            self.kame.force_fire(now, g.center + d * g.scale * 0.6, d, g.scale)
        elif ch == "g":
            self.genki.force(now, np.array([self.W / 2, self.H * 0.35], np.float32), g.scale)
        elif ch == "b":
            self.kiblast.fire(now, g.center + np.random.randn(2) * g.scale * 0.3, np.zeros(2), g.scale * 0.12, True)
        elif ch == "c":
            self.fx.scouter.enabled = not self.fx.scouter.enabled
        elif ch == "f":
            Config.QUALITY = (Config.QUALITY - 1) % 3
            print(f"[FX] Chat luong: {['LOW', 'MEDIUM', 'HIGH'][Config.QUALITY]}")
        elif ch.isdigit() and self.sm.persona and 1 <= int(ch) <= len(self.sm.looks):
            self.sm.choose(now, int(ch) - 1)
        elif ch == "p":
            if self.fx.persona.ok:
                Config.PERSONA = not Config.PERSONA
                self.reset()
        elif ch == "a":
            Config.AFTERIMAGE = not Config.AFTERIMAGE
        elif ch == "h":
            self.show_help, self.help_auto_hide = not self.show_help, 0
        elif ch == "v":
            self.rec.toggle((self.W, self.H), now)
        elif ch == "s":
            self.snap_pending = True
        elif ch == "d":
            self.debug = not self.debug
        return True

    def close(self):
        self.rec.stop()
        self.audio.stop_all()
        self.audio.shutdown()
        self.tracker.close()
        self.cam.release()
        cv2.destroyAllWindows()


def main():
    try:
        SuperSaiyanApp().run()
    except RuntimeError as e:
        print(f"[LOI] {e}")
        sys.exit(1)
