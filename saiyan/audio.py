# -*- coding: utf-8 -*-
"""Âm thanh qua pygame.mixer (thread riêng của SDL -> không làm lag webcam).
Thiếu file mp3 thì tự tổng hợp âm thanh bằng numpy."""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .config import Config

try:
    import pygame
    HAS_PYGAME = True
except ImportError:  # pragma: no cover
    HAS_PYGAME = False


class AudioManager:
    # kênh cố định cho âm lặp / âm dài; âm ngắn (kiblast, explosion) dùng kênh tự do
    CHANNEL_IDS = {"charge": 0, "transform": 1, "aura": 2, "kame_charge": 3,
                   "kame_fire": 4, "genki_charge": 5, "genki_throw": 6}

    def __init__(self, asset_dir: str):
        self.enabled = False
        self.sounds: Dict[str, object] = {}
        self.channels: Dict[str, object] = {}
        if not HAS_PYGAME:
            print("[AUDIO] Khong co pygame -> chay khong am thanh.")
            return
        try:
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(20)
            pygame.mixer.set_reserved(len(self.CHANNEL_IDS))
            self.enabled = True
        except Exception as e:
            print(f"[AUDIO] Khong khoi tao duoc mixer ({e}) -> chay khong am thanh.")
            return

        for name, idx in self.CHANNEL_IDS.items():
            self.channels[name] = pygame.mixer.Channel(idx)
        missing = []
        for name, fname in Config.SOUND_FILES.items():
            snd = self._load(os.path.join(asset_dir, fname))
            if snd is None:
                snd = self._synthesize(name)
                missing.append(fname)
            self.sounds[name] = snd
        if missing:
            print(f"[AUDIO] Thieu {len(missing)} file am thanh -> dung am tong hop: {', '.join(missing)}")

    @staticmethod
    def _load(path: str):
        if not os.path.isfile(path):
            return None
        try:
            return pygame.mixer.Sound(path)
        except Exception as e:
            print(f"[AUDIO] Loi doc {os.path.basename(path)}: {e}")
            return None

    # ------------------------------------------------------------------
    def _synthesize(self, name: str):
        try:
            sr, _, ch = pygame.mixer.get_init()
            rng = np.random.default_rng(abs(hash(name)) % 1000)

            def lowpass(x, k):
                return np.convolve(x, np.ones(k) / k, mode="same")

            def T(dur):
                return np.arange(int(sr * dur)) / sr

            def boom(dur, k=12, f0=220, decay=2.2):
                t = T(dur)
                env = np.exp(-t * decay)
                sweep = np.sin(2 * np.pi * np.cumsum(f0 * np.exp(-t * 1.5) + 35) / sr)
                s = env * (0.7 * sweep + 0.9 * lowpass(rng.standard_normal(t.size), k))
                n = int(sr * 0.01)
                s[:n] *= np.linspace(0, 1, n)
                return s

            if name == "charge":
                t = T(2.0)
                wob = 0.6 + 0.4 * np.sin(2 * np.pi * 6 * t)
                sig = (0.5 * np.sin(2 * np.pi * 70 * t) + 0.3 * np.sin(2 * np.pi * 140 * t)
                       + 0.15 * np.sin(2 * np.pi * 280 * t)) * wob
                sig += 0.25 * lowpass(rng.standard_normal(t.size), 30)
            elif name == "transform":
                sig = boom(2.5)
            elif name == "explosion":
                sig = boom(1.6, k=8, f0=160, decay=3.0)
            elif name == "aura":
                t = T(3.0)
                sig = 0.6 * lowpass(rng.standard_normal(t.size), 40)
                sig += 0.25 * np.sin(2 * np.pi * 55 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * t))
                for _ in range(25):
                    p = rng.integers(0, t.size - 600)
                    sig[p:p + 600] += rng.standard_normal(600) * np.exp(-np.arange(600) / 80) * 0.8
            elif name == "kame_charge":
                t = T(3.0)
                freq = 250 * (1100 / 250) ** np.clip(t / 2.6, 0, 1)
                ph = 2 * np.pi * np.cumsum(freq) / sr
                noise = rng.standard_normal(t.size)
                sig = (0.45 * np.sin(ph) + 0.15 * np.sin(2 * ph)) * (0.7 + 0.3 * np.sin(2 * np.pi * 12 * t))
                sig += 0.15 * (noise - lowpass(noise, 8))
                sig *= np.clip(t / 0.2, 0, 1)
            elif name == "kame_fire":
                t = T(3.4)
                env = np.clip(t / 0.03, 0, 1) * np.where(t < 2.6, 1.0, np.exp(-(t - 2.6) * 5))
                sig = 0.8 * lowpass(rng.standard_normal(t.size), 6)
                sig += 0.5 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 120 * t)
                sig *= env * (0.8 + 0.2 * np.sin(2 * np.pi * 9 * t))
            elif name == "genki_charge":        # hợp âm "hội tụ" lấp lánh, loop 4s
                t = T(4.0)
                sig = np.zeros_like(t)
                for f in (220, 277.2, 329.6, 440, 554.4):
                    sig += np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 0.5 * t))
                sig = sig / 5 * (0.75 + 0.25 * np.sin(2 * np.pi * 0.5 * t))
                noise = rng.standard_normal(t.size)
                sig += 0.12 * (noise - lowpass(noise, 4))
            elif name == "genki_throw":         # vù... rồi nổ lớn
                t1 = T(0.9)
                whoosh = lowpass(rng.standard_normal(t1.size), 20) * (t1 / 0.9) ** 2
                sig = np.concatenate([whoosh * 1.5, boom(2.5, k=6, f0=120, decay=1.6)])
            elif name == "kiblast":             # "piu!"
                t = T(0.35)
                ph = 2 * np.pi * np.cumsum(1400 * np.exp(-t * 9) + 250) / sr
                sig = (np.sin(ph) * 0.8 + 0.3 * lowpass(rng.standard_normal(t.size), 4)) * np.exp(-t * 9)
            else:
                return None
            sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.6
            pcm = (sig * 32767).astype(np.int16)
            if ch > 1:
                pcm = np.repeat(pcm[:, None], ch, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))
        except Exception as e:
            print(f"[AUDIO] Khong tong hop duoc am '{name}': {e}")
            return None

    # ------------------------------------------------------------------
    def play_loop(self, name: str, fade_ms: int = 300, volume: float = 1.0):
        if not self.enabled or self.sounds.get(name) is None:
            return
        ch = self.channels[name]
        ch.set_volume(volume)
        if not ch.get_busy():
            ch.play(self.sounds[name], loops=-1, fade_ms=fade_ms)

    def play_once(self, name: str, volume: float = 1.0):
        if not self.enabled or self.sounds.get(name) is None:
            return
        ch = self.channels[name]
        ch.set_volume(volume)
        ch.play(self.sounds[name])

    def play_fx(self, name: str, volume: float = 1.0):
        """Âm ngắn có thể chồng lên nhau (dùng kênh tự do)."""
        if not self.enabled or self.sounds.get(name) is None:
            return
        ch = pygame.mixer.find_channel(True)
        if ch is not None:
            ch.set_volume(volume)
            ch.play(self.sounds[name])

    def set_volume(self, name: str, volume: float):
        if self.enabled and name in self.channels:
            self.channels[name].set_volume(max(0.0, min(1.0, volume)))

    def stop(self, name: str, fade_ms: int = 300):
        if self.enabled and name in self.channels:
            self.channels[name].fadeout(fade_ms)

    def stop_all(self):
        if self.enabled:
            pygame.mixer.stop()

    def shutdown(self):
        if self.enabled:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
