# -*- coding: utf-8 -*-
"""Âm thanh tự tổng hợp: hộp nhạc, chuông lấp lánh, tiếng meo."""
from __future__ import annotations

import numpy as np

SR = 44100


def T(d):
    return np.arange(int(SR * d)) / SR


def ting(f, d=1.2, k=5.0):
    t = T(d)
    return (np.sin(2 * np.pi * f * t) + .35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6)
            + .2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 14)) * np.exp(-t * k) * np.clip(t / .003, 0, 1)


def seq(notes, total):
    out = np.zeros(int(SR * total) + SR * 3)
    for at, f, v in notes:
        s = ting(f) * v
        i = int(at * SR)
        out[i:i + len(s)] += s
    return out[:int(SR * total)]


def meow(f0=620):
    t = T(.62)
    u = t / .62
    f = f0 * (.82 + .50 * np.sin(np.pi * np.clip(u * 1.1, 0, 1)) ** 1.2 - .30 * u) * (1 + .012 * np.sin(2 * np.pi * 7 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    fm = 900 + 1500 * np.sin(np.pi * np.clip(u * 1.25, 0, 1)) ** 2
    s = sum(np.sin(k * ph) / k ** .6 * np.exp(-((k * f - fm) / 900) ** 2) for k in range(1, 9)) + .5 * np.sin(ph)
    return s * np.clip(u / .10, 0, 1) * np.clip((1 - u) / .35, 0, 1)


def build():
    n = lambda m: 440 * 2 ** ((m - 69) / 12)
    r = {}
    r["charge"] = seq([(i * .11, n(72 + [0, 4, 7, 11, 12, 16, 19, 23][i % 8] + 2 * (i // 8)), .5) for i in range(16)], 2.2)
    up = [60, 64, 67, 72, 76, 79, 84, 88, 91, 96]
    t = T(2.6)
    sh = np.diff(np.random.default_rng(1).standard_normal(t.size + 1)) * np.exp(-t * 2.4) * .12
    r["transform"] = seq([(i * .055, n(m), .8) for i, m in enumerate(up)] + [(.6, n(m), .55) for m in (72, 76, 79, 83, 88)], 2.6) + sh
    r["heart"] = seq([(0, n(84), .7), (.09, n(88), .7), (.18, n(91), .8)], 1.1)
    r["pop"] = seq([(0, n(96), .7), (.06, n(103), .5)], .7)
    r["meow"] = meow()
    t = T(2.4)                                   # tiếng gừ gừ, lặp liền mạch
    breath = .55 + .45 * np.sin(2 * np.pi * t / 1.2)
    pulse = np.maximum(0, np.sin(2 * np.pi * 25 * t)) ** 3
    rum = np.convolve(np.random.default_rng(3).standard_normal(t.size), np.ones(60) / 60, mode="same")
    r["purr"] = (pulse * (np.sin(2 * np.pi * 75 * t) + .5 * np.sin(2 * np.pi * 150 * t)) + pulse * rum * 5) * breath
    r["meow2"] = meow(760)
    mel = [76, 79, 84, 83, 79, 76, 77, 81, 86, 84, 81, 77, 74, 79, 83, 86, 83, 79, 76, 79, 84, 88, 84, 79]
    bass = [48, 53, 55, 48]
    ev = [(i * .32, n(m), .30) for i, m in enumerate(mel)]
    for k, b in enumerate(bass):
        ev += [(k * 6 * .32 + j * .64, n(b + [0, 7, 12][j]), .24) for j in range(3)]
    total = len(mel) * .32
    m = seq(ev, total + 1.2)
    k = int(SR * total)
    m[:len(m) - k] += m[k:]                  # đuôi vang nối vòng
    r["music"] = m[:k]
    return r


class Sound:
    def __init__(self, on=True):
        self.s = {}
        if not on:
            return
        try:
            import pygame
            pygame.mixer.init(SR, -16, 2, 512)
            pygame.mixer.set_num_channels(16)
            for k, v in build().items():
                v = (v / (np.abs(v).max() + 1e-6) * .55 * 32767).astype(np.int16)
                self.s[k] = pygame.sndarray.make_sound(np.ascontiguousarray(np.repeat(v[:, None], 2, 1)))
        except Exception as e:
            print(f"[AUDIO] Tat am thanh: {e}")
            self.s = {}

    def play(self, k, vol=1.0, loops=0):
        if k in self.s:
            self.s[k].set_volume(vol)
            self.s[k].play(loops=loops, fade_ms=600 if loops else 0)

    def stop(self, k, ms=300):
        if k in self.s:
            self.s[k].fadeout(ms)

    def stop_all(self):
        for k in self.s:
            self.stop(k, 100)
