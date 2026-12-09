# -*- coding: utf-8 -*-
"""Máy trạng thái: biến hình, Kamehameha, Genki Dama, Ki blast."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio import AudioManager
from .config import FORMS, Config, Form, State
from .looks import Look
from .gestures import Gestures, Hand, KameInfo


# =============================================================================
# BIẾN HÌNH
# =============================================================================
class SaiyanStateMachine:
    def __init__(self, audio: AudioManager):
        self.audio = audio
        self.looks: List[Look] = []      # các kiểu mặt; rỗng = chỉ có Super Saiyan
        self.next_look = 0
        self.reset()

    def reset(self):
        self.state = State.IDLE
        self.power = 0.0
        self.level = 0
        self.level_power = 0.0
        self.hold = 0.0
        self.last_pose_t = 0.0
        self.transform_t = -1e9
        self.just_transformed = False

    @property
    def form(self) -> Optional[Form]:
        if self.state != State.TRANSFORMED:
            return None
        return self.looks[self.look_index].form if self.persona else FORMS.get(self.level)

    @property
    def max_level(self) -> int:
        return 10 ** 9 if self.persona else Config.MAX_LEVEL      # kiểu mặt: đổi vòng tròn mãi

    @property
    def persona(self) -> bool:
        return Config.PERSONA and bool(self.looks)

    @property
    def look_index(self) -> int:
        return (self.level - 1) % len(self.looks)

    def choose(self, now: float, i: int):
        """Chọn thẳng kiểu thứ i (phím số)."""
        self.next_look = i
        self._transform(now)

    def force_transform(self, now: float):
        if self.state != State.TRANSFORMED:
            self._transform(now)
        elif self.level < self.max_level:
            self._level_up(now)

    def _transform(self, now: float):
        self.state = State.TRANSFORMED
        self.power, self.level, self.level_power = 100.0, 1, 0.0
        if self.persona:                      # lần biến hình sau bắt đầu ở kiểu kế tiếp
            self.level = self.next_look % len(self.looks) + 1
            self.next_look = self.level % len(self.looks)
        self.transform_t = self.last_pose_t = now
        self.just_transformed = True
        self.audio.stop("charge", 150)
        self.audio.play_once("transform")
        self.audio.play_loop("aura", fade_ms=1500, volume=0.8)

    def _level_up(self, now: float):
        self.level += 1
        if self.persona:
            self.next_look = self.level % len(self.looks)
        self.level_power = 0.0
        self.transform_t = now
        self.just_transformed = True
        self.audio.stop("charge", 150)
        self.audio.play_once("transform")
        self.audio.set_volume("aura", 0.8 + 0.1 * self.level)

    def update(self, now: float, dt: float, charge_ok: bool, mouth: float):
        self.just_transformed = False
        boost = 1.0 + mouth * (Config.MOUTH_BOOST_MAX - 1.0)
        if self.state == State.IDLE:
            self.hold = self.hold + dt if charge_ok else max(0.0, self.hold - 2 * dt)
            if self.hold >= Config.TRIGGER_HOLD_SEC:
                self.state = State.CHARGING
                self.last_pose_t = now
                self.audio.play_loop("charge", fade_ms=400, volume=0.4)
        elif self.state == State.CHARGING:
            if charge_ok:
                self.last_pose_t = now
                self.power += Config.CHARGE_RATE * boost * dt
            elif now - self.last_pose_t > Config.RELEASE_GRACE_SEC:
                self.power -= Config.DECAY_RATE * dt
            self.audio.set_volume("charge", 0.35 + 0.65 * self.power / 100.0)
            if self.power >= 100.0:
                self._transform(now)
            elif self.power <= 0.0:
                self.power, self.hold = 0.0, 0.0
                self.state = State.IDLE
                self.audio.stop("charge", 400)
        elif self.state == State.TRANSFORMED and self.level < self.max_level:
            if charge_ok:
                self.last_pose_t = now
                self.level_power += Config.CHARGE_RATE * Config.LEVEL_UP_RATE_MULT * boost * dt
                self.audio.play_loop("charge", fade_ms=300, volume=0.5)
            elif now - self.last_pose_t > Config.RELEASE_GRACE_SEC:
                self.level_power = max(0.0, self.level_power - Config.DECAY_RATE * dt)
                self.audio.stop("charge", 400)
            if self.level_power >= 100.0:
                self._level_up(now)

    def time_since_transform(self, now: float) -> float:
        return now - self.transform_t


# =============================================================================
# KAMEHAMEHA
# =============================================================================
class KameController:
    def __init__(self, audio: AudioManager):
        self.audio = audio
        self.reset()

    def reset(self):
        self.phase = "idle"            # idle | charge | fire
        self.ki = 0.0
        self.hold = 0.0
        self.hand: Optional[np.ndarray] = None
        self.direction: Optional[np.ndarray] = None
        self.sw = 150.0
        self.base_size = 0.0           # cỡ tay lúc bắt đầu tụ (để biết "đẩy" về camera)
        self.size_ratio = 1.0
        self.last_seen = 0.0
        self.fire_t = -1e9
        self.fire_dur = 0.0
        self.just_fired = False
        self.audio.stop("kame_charge", 100)
        self.audio.stop("kame_fire", 100)

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def fire_progress(self, now: float) -> float:
        return (now - self.fire_t) / max(self.fire_dur, 1e-3)

    def force_fire(self, now: float, hand: np.ndarray, direction: Optional[np.ndarray], sw: float):
        self.hand, self.sw, self.ki = np.asarray(hand, np.float32), sw, 1.0
        self._fire(now, direction)

    def _fire(self, now: float, direction: Optional[np.ndarray]):
        self.phase = "fire"
        self.fire_t = now
        self.fire_dur = Config.KAME_BASE_SEC + Config.KAME_EXTRA_SEC * self.ki
        self.direction = direction
        self.just_fired = True
        self.audio.stop("kame_charge", 100)
        self.audio.play_once("kame_fire")

    def update(self, now: float, dt: float, info: Optional[KameInfo], shouting: bool):
        self.just_fired = False
        mode = info.mode if info else None
        if info is not None:
            self.hand = info.hand.astype(np.float32) if self.hand is None else 0.5 * self.hand + 0.5 * info.hand
            self.sw = 0.8 * self.sw + 0.2 * info.sw

        if self.phase == "idle":
            self.hold = self.hold + dt if mode == "charge" else 0.0
            if self.hold >= Config.KAME_START_SEC:
                self.phase, self.ki, self.last_seen = "charge", 0.0, now
                self.base_size = info.hand_size
                self.size_ratio = 1.0
                self.audio.play_once("kame_charge", volume=0.8)

        elif self.phase == "charge":
            if info is not None:
                self.last_seen = now
                self.base_size = min(self.base_size, info.hand_size)   # cỡ nhỏ nhất khi tụ
                self.size_ratio = info.hand_size / max(self.base_size, 1e-3)
            ready = self.ki >= Config.KAME_MIN_KI
            if mode == "charge":
                self.ki = min(1.0, self.ki + dt / Config.KAME_CHARGE_SEC)
            if mode == "fire" and ready:
                self._fire(now, info.direction)
            elif ready and self.size_ratio > Config.KAME_PUSH_SCALE:          # đẩy tay về camera
                self._fire(now, None)
            elif shouting and self.ki >= Config.KAME_SHOUT_MIN_KI:           # hét "HAAA!"
                self._fire(now, None)
            elif now - self.last_seen > 0.5:
                if ready and self.size_ratio > 1.1:      # tay lao ra khỏi khung khi đang đẩy
                    self._fire(now, None)
                else:
                    self.phase, self.ki, self.hold = "idle", 0.0, 0.0
                    self.audio.stop("kame_charge", 300)

        elif self.phase == "fire":
            if info is not None and info.direction is not None and self.direction is not None:
                d = 0.75 * self.direction + 0.25 * info.direction
                self.direction = d / (np.linalg.norm(d) + 1e-6)
            if now - self.fire_t > self.fire_dur:
                self.phase, self.ki, self.hold = "idle", 0.0, 0.0
                self.audio.stop("kame_fire", 500)


# =============================================================================
# GENKI DAMA
# =============================================================================
class GenkiController:
    def __init__(self, audio: AudioManager):
        self.audio = audio
        self.reset()

    def reset(self):
        self.phase = "idle"            # idle | charge | throw | explode
        self.energy = 0.0
        self.hold = 0.0
        self.anchor: Optional[np.ndarray] = None
        self.sw = 150.0
        self.last_seen = 0.0
        self.t_phase = -1e9
        self.start_center = np.zeros(2, np.float32)
        self.start_radius = 0.0
        self.just_thrown = False
        self.just_exploded = False
        self.screen = (960, 540)
        self.audio.stop("genki_charge", 100)

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def charge_radius(self) -> float:
        return min((0.3 + 1.2 * self.energy) * self.sw, 0.26 * self.screen[1])

    def center_radius(self, now: float) -> Tuple[np.ndarray, float]:
        if self.anchor is None:
            return np.array(self.screen, np.float32) / 2, 0.0
        if self.phase == "charge":
            r = self.charge_radius()
            c = self.anchor - np.array([0, r * 0.85], np.float32)
            c[1] = max(c[1], r * 0.7)               # tay sát mép trên -> giữ quả cầu trong khung
            return c, r
        if self.phase == "throw":
            p = min(1.0, (now - self.t_phase) / Config.GENKI_THROW_SEC)
            target = np.array([self.screen[0] / 2, self.screen[1] * 0.55], np.float32)
            c = self.start_center + (target - self.start_center) * (p ** 1.5)
            return c, self.start_radius * (1 + 2.2 * p ** 2)
        return np.array([self.screen[0] / 2, self.screen[1] * 0.55], np.float32), 0.0

    def throw_progress(self, now: float) -> float:
        return min(1.0, (now - self.t_phase) / Config.GENKI_THROW_SEC)

    def explode_progress(self, now: float) -> float:
        return min(1.0, (now - self.t_phase) / Config.GENKI_EXPLODE_SEC)

    def force(self, now: float, anchor: np.ndarray, sw: float):
        self.anchor, self.sw, self.energy = np.asarray(anchor, np.float32), sw, 0.8
        self._throw(now)

    def _throw(self, now: float):
        self.start_center, self.start_radius = self.center_radius(now)
        self.phase, self.t_phase = "throw", now
        self.just_thrown = True
        self.audio.stop("genki_charge", 200)
        self.audio.play_once("genki_throw")

    def update(self, now: float, dt: float, genki: Optional[np.ndarray], scale: float,
               blocked: bool, screen: Tuple[int, int]):
        self.just_thrown = self.just_exploded = False
        self.screen = screen
        if self.phase == "idle":
            self.hold = self.hold + dt if (genki is not None and not blocked) else 0.0
            if self.hold >= Config.GENKI_HOLD_SEC:
                self.phase, self.energy, self.last_seen = "charge", 0.0, now
                self.anchor, self.sw = genki.astype(np.float32), scale
                self.audio.play_loop("genki_charge", fade_ms=600, volume=0.7)
        elif self.phase == "charge":
            if genki is not None:
                self.last_seen = now
                self.anchor = 0.7 * self.anchor + 0.3 * genki
                self.sw = 0.9 * self.sw + 0.1 * scale
                self.energy = min(1.0, self.energy + dt / Config.GENKI_CHARGE_SEC)
                self.audio.set_volume("genki_charge", 0.5 + 0.5 * self.energy)
            elif now - self.last_seen > 0.3:      # hạ tay xuống -> ném
                if self.energy >= Config.GENKI_MIN:
                    self._throw(now)
                else:
                    self.phase, self.hold = "idle", 0.0
                    self.audio.stop("genki_charge", 400)
        elif self.phase == "throw":
            if now - self.t_phase >= Config.GENKI_THROW_SEC:
                self.phase, self.t_phase = "explode", now
                self.just_exploded = True
                self.audio.play_fx("explosion", 1.0)
        elif self.phase == "explode":
            if now - self.t_phase >= Config.GENKI_EXPLODE_SEC:
                self.phase, self.hold, self.energy = "idle", 0.0, 0.0


# =============================================================================
# KI BLAST
# =============================================================================
@dataclass
class Blast:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    toward_cam: bool
    t0: float
    life: float
    trail: List[np.ndarray] = field(default_factory=list)


@dataclass
class Explosion:
    pos: np.ndarray
    t0: float
    size: float
    big: bool
    seeds: np.ndarray


class KiBlastController:
    def __init__(self, audio: AudioManager):
        self.audio = audio
        self.reset()

    def reset(self):
        self.blasts: List[Blast] = []
        self.explosions: List[Explosion] = []
        self.last_fire: Dict[str, float] = {}
        self.events: List[Explosion] = []        # nổ mới trong frame này (renderer thêm sóng/đá)
        self.fired: List[Blast] = []

    def _explode(self, pos, now, size, big):
        e = Explosion(np.asarray(pos, np.float32), now, size, big, np.random.rand(8, 3).astype(np.float32))
        self.explosions.append(e)
        self.events.append(e)
        self.audio.play_fx("explosion", 0.9 if big else 0.5)

    def fire(self, now: float, pos: np.ndarray, vel: np.ndarray, radius: float, toward_cam: bool):
        b = Blast(np.asarray(pos, np.float32).copy(), np.asarray(vel, np.float32), radius, toward_cam,
                  now, 0.9 if toward_cam else random.uniform(0.45, 0.7))
        self.blasts.append(b)
        self.fired.append(b)
        self.audio.play_fx("kiblast", 0.8)

    def update(self, now: float, dt: float, hands: List[Hand], enabled: bool, W: int, H: int):
        self.events, self.fired = [], []
        su = W / 960.0
        if enabled:
            for h in hands:
                if now - self.last_fire.get(h.key, -1e9) < Config.KIBLAST_COOLDOWN or not h.is_open:
                    continue
                speed = float(np.linalg.norm(h.vel)) / max(h.size, 1e-3)
                if not h.from_pose and h.growth > Config.KIBLAST_PUSH_RATE:          # đẩy về camera
                    self.fire(now, h.center, np.zeros(2), h.size * 0.5, True)
                    self.last_fire[h.key] = now
                elif speed > Config.KIBLAST_SWIPE_SPEED:                               # vung tay
                    d = h.vel / (np.linalg.norm(h.vel) + 1e-6)
                    self.fire(now, h.center, d * Config.KIBLAST_SPEED * su, max(10.0, h.size * 0.35), False)
                    self.last_fire[h.key] = now

        alive = []
        for b in self.blasts:
            age = now - b.t0
            if b.toward_cam:
                b.radius *= 1 + 3.2 * dt
                if age >= b.life:
                    self._explode(b.pos, now, b.radius * 2.2, True)
                    continue
            else:
                b.trail.append(b.pos.copy())
                b.trail = b.trail[-8:]
                b.pos = b.pos + b.vel * dt
                off = not (-50 < b.pos[0] < W + 50 and -50 < b.pos[1] < H + 50)
                if age >= b.life or off:
                    if not off:
                        self._explode(b.pos, now, b.radius * 4, False)
                    continue
            alive.append(b)
        self.blasts = alive
        self.explosions = [e for e in self.explosions if now - e.t0 < (0.9 if e.big else 0.6)]
