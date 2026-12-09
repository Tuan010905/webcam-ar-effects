# -*- coding: utf-8 -*-
"""Ghép toàn bộ hiệu ứng thành một khung hình."""
from __future__ import annotations

import math
import os
import random
from typing import Optional

import cv2
import numpy as np

from .config import (ASSET_DIR, ELECTRIC_BLUE, GOLD, GOLD_LIGHT, KI_BLUE, PAL_KAME, TINT_BLUE, TINT_GOLD,
                     WHITE, Config, F, State, pt, quality)
from .controllers import GenkiController, KameController, KiBlastController, SaiyanStateMachine
from .effects import (Afterimage, AuraRenderer, DebrisSystem, HairOverlay, LightningRenderer, ParticleSystem,
                      Popups, Scouter, ShockwaveSystem, draw_speed_lines)
from .fx3d import Fx3D
from .gestures import Gestures
from .moves_fx import GenkiRenderer, KameRenderer, KiBlastRenderer
from .looks import Weather
from .persona import Persona
from .tracking import TrackResult
from .tricks import Tricks


class EffectsRenderer:
    def __init__(self, W: int, H: int, audio):
        self.W, self.H = W, H
        self.fx = Config.FX_SCALE
        self.fw, self.fh = int(W * self.fx), int(H * self.fx)
        self.aw, self.ah = self.fw // 2, self.fh // 2
        self.su = W / 960.0
        self.diag = math.hypot(W, H)
        self.particles = ParticleSystem(Config.MAX_PARTICLES)
        self.debris = DebrisSystem(Config.MAX_ROCKS)
        self.shock = ShockwaveSystem()
        self.popups = Popups()
        self.lightning = LightningRenderer()
        self.aura = AuraRenderer(self.aw, self.ah)
        self.hair = HairOverlay(os.path.join(ASSET_DIR, Config.HAIR_FILE))
        self.persona = Persona(ASSET_DIR)
        if not self.persona.ok:
            Config.PERSONA = False
        self.weather = Weather(W, H)
        self.tricks = Tricks(W, H, audio)
        self.tricks.popups = self.popups
        self.afterimage = Afterimage()
        self.scouter = Scouter()
        self.fx3d = Fx3D(W, H, self.fx)
        self.kame_r = KameRenderer()
        self.genki_r = GenkiRenderer()
        self.white = np.full((H, W, 3), 255, np.uint8)
        self.blue_white = np.full((H, W, 3), (255, 235, 200), np.uint8)

    def reset(self):
        for x in (self.particles, self.debris, self.shock, self.popups, self.lightning, self.afterimage, self.tricks, self.weather,
                  self.kame_r, self.genki_r):
            x.clear()
        self.hair.reset()
        self.persona.reset()

    # ------------------------------------------------------------------
    @staticmethod
    def _tint(frame, matrix, t):
        if t <= 0.01:
            return frame
        return cv2.transform(frame, np.eye(3, dtype=np.float32) * (1 - t) + matrix * t)

    def _camera(self, frame, shake: float, zoom: float):
        if shake < 0.5 and zoom < 0.002:
            return frame
        dx, dy = np.random.uniform(-shake, shake, 2) if shake >= 0.5 else (0.0, 0.0)
        z = 1.0 + zoom + 2.2 * shake / self.W
        M = np.array([[z, 0, dx - (z - 1) * self.W / 2], [0, z, dy - (z - 1) * self.H / 2]], np.float32)
        return cv2.warpAffine(frame, M, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def power_reading(sm: SaiyanStateMachine, kc: KameController, gc: GenkiController) -> float:
        if sm.state == State.TRANSFORMED:
            v = 150_000 * (40 ** (min(sm.level, 3) - 1)) * (1 + sm.level_power / 100)
        elif sm.state == State.CHARGING:
            v = 5 + (sm.power / 100) ** 2 * 8800
        else:
            v = 5
        if kc.active:
            v *= 1 + kc.ki * 1.5
        if gc.active:
            v *= 1 + gc.energy * 3
        return v

    def _eyes(self, glow, frame, face, color):
        if face is None:
            return
        fw = np.linalg.norm(face[F.CHEEK_R] - face[F.CHEEK_L])
        for a, b in ((F.EYE_L, F.EYE_L_IN), (F.EYE_R, F.EYE_R_IN)):
            c = (face[a] + face[b]) / 2
            cv2.circle(glow, pt(c * self.fx), max(2, int(fw * 0.07 * self.fx)), color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt(c), max(1, int(fw * 0.018)), color, -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def render(self, frame: np.ndarray, tr: TrackResult, g: Gestures, sm: SaiyanStateMachine,
               kc: KameController, gc: GenkiController, kb: KiBlastController,
               now: float, dt: float) -> np.ndarray:
        W, H, fx, su = self.W, self.H, self.fx, self.su
        state, power, form = sm.state, sm.power, sm.form
        p01 = power / 100.0
        mask = tr.mask
        persona = bool(form) and sm.persona
        if persona:
            self.persona.select(sm.look_index)
            frame, head_a = self.persona.apply(frame, tr.face)
            if head_a is not None and mask is not None:      # tóc mới cũng là "người" -> không bị xóa phông
                mask = np.maximum(mask, cv2.resize(head_a, (mask.shape[1], mask.shape[0]),
                                                   interpolation=cv2.INTER_AREA))
        glow = np.zeros((self.fh, self.fw, 3), np.uint8)
        shake, zoom, chroma = 0.0, 0.0, 0.0
        ki_pal = form.ki if form else PAL_KAME
        particle_color = form.particle if form else (40, 220, 255)
        center, scale = g.center, g.scale

        # ================= SỰ KIỆN =================
        if sm.just_transformed and form:
            self.particles.emit(90 if persona else 280, burst_center=tuple(center), speed=(250, 850))
            self.debris.burst(center, 14, H, su, toward_cam=0.35)
            self.shock.add(center, now, self.diag * 0.8, form.aura, 0.8)
            self.shock.add(center, now + 0.12, self.diag * 0.6, WHITE, 0.7)
            self.shock.add((center[0], g.ground_y), now, self.diag * 0.9, form.aura, 1.0, flat=0.18)
            self.popups.show("form", form.name + "!", now, dur=2.0,
                             color=form.rim if form.hair else (0, 240, 255), scale=1.6, y_frac=0.82)
        if kc.just_fired and kc.hand is not None:
            self.shock.add(kc.hand, now, self.diag * 0.7, KI_BLUE, 0.6)
            self.popups.show("kame", "HAAAAAA!", now, dur=1.6, color=(255, 230, 120), scale=2.2)
        if gc.just_thrown:
            self.popups.show("genki", "GENKI DAMA!", now, dur=1.4, color=(255, 240, 200), scale=2.0)
        if gc.just_exploded:
            c0 = np.array([W / 2, H * 0.55], np.float32)
            self.shock.add(c0, now, self.diag, WHITE, 0.9)
            self.shock.add(c0, now + 0.1, self.diag * 0.8, (255, 200, 150), 1.0)
            self.debris.burst(c0, 20, H, su, toward_cam=0.6)
            self.particles.emit(250, burst_center=tuple(c0), speed=(300, 1000))
        for e in kb.events:
            self.shock.add(e.pos, now, e.size * 3, (90, 200, 255), 0.45)
            self.particles.emit(25 if e.big else 12, burst_center=tuple(e.pos), speed=(100, 400))
            if e.big:
                self.debris.burst(e.pos, 5, H, su, toward_cam=0.8)

        # ================= HẬU CẢNH (tối + nhòe = tách lớp chân dung) =================
        darken, blur = 1.0, False
        if form:
            darken, blur = (0.8 if persona else 0.62 - 0.05 * sm.level), quality(1)
        elif state == State.CHARGING:
            darken, blur = 1.0 - 0.3 * p01, quality(1) and p01 > 0.5
        if kc.phase == "fire" or gc.phase in ("charge", "throw"):
            darken, blur = min(darken, 0.5), quality(1)
        elif kc.phase == "charge":
            darken = min(darken, 0.75)
        frame = self.fx3d.background(frame, mask, darken, blur)
        self.weather.update(self.persona.look.weather if persona else None, dt, now)
        if persona and mask is not None:                 # lớp rơi phía sau lưng
            far = frame.copy()
            self.weather.draw(far, now, front=False)
            m = np.clip((cv2.resize(mask, (W, H)) - 0.2) / 0.6, 0, 1).astype(np.float32)
            frame = cv2.blendLinear(frame, far, m, 1 - m)

        if persona:
            frame = self.tricks.draw_clones(frame, mask, now)

        # ================= TÔNG MÀU =================
        if kc.phase == "fire":
            frame = self._tint(frame, TINT_BLUE, 0.45)
        elif gc.phase in ("charge", "throw"):
            frame = self._tint(frame, TINT_BLUE, 0.25)
        elif state == State.CHARGING:
            frame = self._tint(frame, TINT_GOLD, 0.15 + 0.35 * p01)
        elif form:
            frame = self._tint(frame, form.tint, form.tint_amt)

        # ================= BÓNG ẢO =================
        if form and Config.AFTERIMAGE and mask is not None and quality(1):
            small = cv2.resize(frame, (self.fw, self.fh), interpolation=cv2.INTER_AREA)
            self.afterimage.update(small, mask, now, g.body_speed > Config.AFTERIMAGE_SPEED)
            frame = self.afterimage.compose(frame, mask, form.aura, now)
        else:
            self.afterimage.clear()

        # ================= HẠT, ĐÁ, RUNG =================
        xr = g.x_range
        if state == State.CHARGING:
            self.particles.emit_rate(40 + 260 * p01, dt, x_range=xr, y_range=(H * 0.85, H + 10), speed=(120, 320))
            if power > 25:
                self.debris.emit_rate(1.5 + 5 * p01, dt, xr, H, su)
            shake = (1.0 + 6.0 * p01) * su
        elif form:
            self.particles.emit_rate(8 if persona else 120 + 40 * sm.level, dt, x_range=xr, y_range=(H * 0.8, H + 10), speed=(200, 420))
            if not persona:
                self.debris.emit_rate(1.5 + 1.0 * sm.level, dt, xr, H, su)
            ts = sm.time_since_transform(now)
            if ts < Config.TRANSFORM_SHAKE_SEC:
                shake = Config.TRANSFORM_SHAKE_PX * (1 - ts / Config.TRANSFORM_SHAKE_SEC) ** 1.5
                chroma = 10 * (1 - ts / Config.TRANSFORM_SHAKE_SEC)
            else:
                shake = 0.0 if persona else 0.8 + 0.6 * sm.level + 4.0 * sm.level_power / 100.0
            if ts < 0.35:
                zoom = 0.09 * (1 - ts / 0.35)                      # cú "giật" ống kính
            shake *= su

        if kc.phase == "charge":
            syl = min(3, int(kc.ki * 4))
            self.popups.show("kame", ["KA...", "ME...", "HA...", "ME..."][syl], now, dur=0.6,
                             color=(255, 230, 120), scale=1.8)
            shake = max(shake, (1.5 + 4 * kc.ki) * su)
            self.debris.emit_rate(3 * kc.ki, dt, xr, H, su)
        elif kc.phase == "fire":
            fp = kc.fire_progress(now)
            shake = max(shake, (8 + 10 * kc.ki) * (1 - 0.6 * fp) * su)
            chroma = max(chroma, 6 * (1 - fp))
            if now - kc.fire_t < 0.25:
                zoom = max(zoom, 0.06 * (1 - (now - kc.fire_t) / 0.25))
            particle_color = (255, 200, 90)
            if kc.direction is not None and kc.hand is not None:
                for _ in range(4):
                    p = kc.hand + kc.direction * random.uniform(0, W)
                    self.particles.emit(3, burst_center=tuple(p), speed=(80, 260))
        if gc.phase == "charge":
            shake = max(shake, (1 + 3 * gc.energy) * su)
            self.popups.show("genki", f"GENKI DAMA  {int(gc.energy * 100)}%", now, dur=0.3,
                             color=(255, 240, 200), scale=1.2, y_frac=0.9, pop=False)
        elif gc.phase == "throw":
            shake = max(shake, 6 * gc.throw_progress(now) * su)
        elif gc.phase == "explode":
            p = gc.explode_progress(now)
            shake = max(shake, 34 * (1 - p) ** 1.5 * su)
            chroma = max(chroma, 14 * (1 - p))
            zoom = max(zoom, 0.12 * max(0.0, 1 - p / 0.3))
        for e in kb.explosions:
            if e.big and now - e.t0 < 0.3:
                shake = max(shake, 10 * su)
                chroma = max(chroma, 5)

        self.particles.update(dt, now)
        self.debris.update(dt, now, H)
        self.kame_r.update(dt, kc)
        self.genki_r.update(dt, gc, now, W, H)

        # ================= NGUỒN SÁNG =================
        lights = []
        if form:
            lights.append((center, form.aura, scale * 2.0, (0.28 + 0.08 * math.sin(now * 18) + 0.04 * sm.level) * (0.3 if persona else 1)))
        elif state == State.CHARGING and power > 20:
            lights.append((center, GOLD, scale * 2.0, 0.3 * p01))
        lights += self.kame_r.lights(kc, now, W, H)
        lights += self.genki_r.lights(gc, now, W, H)
        lights += KiBlastRenderer.lights(kb, ki_pal, now)
        if self.lightning.bolts and random.random() < 0.5:
            lights.append((center, self.lightning.bolts[0]["color"], scale * 3, 0.2))
        key = max(lights, key=lambda l: l[3]) if lights else (center, GOLD, 1, 0)
        self.debris.draw(frame, np.asarray(key[0], np.float32), key[1])

        # ================= HÀO QUANG =================
        field = None
        aura_strength, aura_col, rim_col = 0.0, GOLD, GOLD_LIGHT
        if form:
            aura_strength = Config.AURA_STRENGTH * form.strength * (0.9 + 0.15 * math.sin(now * 18))
            aura_strength *= 1.0 + 0.5 * sm.level_power / 100.0
            aura_col, rim_col = form.aura, form.rim
        elif state == State.CHARGING and power > Config.SEG_POWER_THRESHOLD:
            aura_strength = 0.6 * (power - Config.SEG_POWER_THRESHOLD) / (100 - Config.SEG_POWER_THRESHOLD)
        if aura_strength > 0 and mask is not None:
            m = cv2.resize(mask, (self.aw, self.ah), interpolation=cv2.INTER_AREA)
            aura_img, field = self.aura.render(m, dt, aura_strength, tr.face, fx * 0.5, aura_col, rim_col)
            glow = cv2.add(glow, cv2.resize(aura_img, (self.fw, self.fh), interpolation=cv2.INTER_LINEAR))

        if form and not persona and field is not None and quality(2):
            frame = self.fx3d.heat(frame, field, dt, 3.5 * su * form.strength)
        if quality(1):
            frame = self.fx3d.relight(frame, lights, mask)

        # ================= TIA SÉT, VẠCH TỐC ĐỘ =================
        if form:
            self.lightning.update(dt, g.anchors, center, scale, form.bolt_rate, form.bolt_colors)
        elif state == State.CHARGING and power > 70:
            self.lightning.update(dt, g.anchors, center, scale, 0.45 * (power - 70) / 30, ((60, 230, 255), ELECTRIC_BLUE))
        else:
            self.lightning.update(dt, [], center, scale, 0.0, (WHITE,))
        speed = 0.0
        if state == State.CHARGING and power > 50:
            speed = (power - 50) / 50
        if form and sm.level_power > 30:
            speed = max(speed, (sm.level_power - 30) / 70)
        if kc.phase == "charge":
            speed = max(speed, kc.ki)
        if gc.phase == "charge":
            speed = max(speed, gc.energy * 0.7)
        sl_center = kc.hand if (kc.phase == "charge" and kc.hand is not None) else center
        draw_speed_lines(glow, sl_center, fx, speed)

        # ================= LỚP GLOW =================
        self.particles.draw(glow, frame, fx, particle_color)
        if form and not persona:
            self._eyes(glow, frame, tr.face, form.eye)
        layer = np.zeros_like(glow)
        self.lightning.draw(layer, frame, fx)
        glow = cv2.add(glow, layer)
        self.shock.draw(glow, frame, fx, now)
        self.kame_r.draw_glow(glow, fx, kc, now, W, H)
        self.genki_r.draw_glow(glow, fx, gc, now, W, H)
        KiBlastRenderer.draw_glow(glow, fx, kb, ki_pal, now)

        if persona:
            self.tricks.draw_glow(glow, fx, now, form.aura)

        # lens flare + god rays
        ray_c, ray_s = center, 0.0
        if form:
            ray_s = 0.12 if persona else 0.55 + 0.1 * sm.level
        if kc.active and kc.hand is not None:
            ray_c, ray_s = kc.hand, 0.6 + 0.6 * kc.ki
            self.fx3d.lens_flare(glow, kc.hand, KI_LIGHT_FLARE, 0.4 + 0.6 * kc.ki)
        elif gc.phase in ("charge", "throw"):
            c, _ = gc.center_radius(now)
            ray_c, ray_s = c, 0.3 + 0.3 * gc.energy
            self.fx3d.lens_flare(glow, c, (255, 230, 200), 0.3 + 0.4 * gc.energy)
        if quality(2):
            glow = self.fx3d.god_rays(glow, ray_c, ray_s * 0.6)

        bloom = cv2.resize(glow, (self.fw // 4, self.fh // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(bloom, (0, 0), 1.6)
        glow = cv2.addWeighted(glow, 1.0, cv2.resize(bloom, (self.fw, self.fh), interpolation=cv2.INTER_LINEAR), 0.6, 0)
        frame = cv2.add(frame, cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR))

        # ================= LỚP TRÊN CÙNG =================
        if form and not persona:
            self.hair.draw(frame, tr.face, variant=form.hair, pulse=1.0 + 0.02 * math.sin(now * 25))
        KiBlastRenderer.draw_core(frame, kb, ki_pal, now)
        frame = self.genki_r.draw_core(frame, gc, now)
        frame = self.kame_r.draw_core(frame, kc, now)

        if form:
            ts = sm.time_since_transform(now)
            if ts < Config.FLASH_SEC:
                a = 0.95 * (1 - ts / Config.FLASH_SEC) ** 2
                frame = cv2.addWeighted(frame, 1 - a, self.white, a, 0)
        if kc.phase == "fire" and now - kc.fire_t < 0.3:
            a = 0.7 * (1 - (now - kc.fire_t) / 0.3) ** 2
            frame = cv2.addWeighted(frame, 1 - a, self.blue_white, a, 0)

        if persona:
            self.weather.draw(frame, now, front=True)
            frame = self.tricks.draw_core(frame, now, form.aura)
        self.scouter.update(now, dt, self.power_reading(sm, kc, gc))
        self.scouter.draw(frame, tr.face, now)

        frame = self._camera(frame, shake, zoom)
        if quality(1):
            frame = self.fx3d.chroma(frame, chroma * su)
            if state != State.IDLE or kc.active or gc.active:
                frame = self.fx3d.vignette(frame)
        if persona:
            frame = self.tricks.draw_flash(frame)
        self.popups.draw(frame, now)
        if persona:                                          # đánh dấu video/ảnh là hiệu ứng AI
            cv2.putText(frame, "AI filter", (W - 92, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, "AI filter", (W - 92, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return frame


KI_LIGHT_FLARE = (255, 220, 160)
