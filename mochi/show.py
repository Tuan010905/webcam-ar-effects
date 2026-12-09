# -*- coding: utf-8 -*-
"""Đạo diễn: trạng thái biến hình, cử chỉ -> hiệu ứng, ghép khung hình."""
from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import art, fx
from . import furry as fu
from .blend import affine, paste, put
from .config import COATS, C
from .kitten import CAN, PPU, Kitten
from .person import Person

PASTEL = ((255, 120, 178), (255, 170, 205), (196, 150, 255), (255, 214, 130))


def elastic(p):
    return 1.0 if p >= 1 else 1 - math.exp(-5.2 * p) * math.cos(p * 13)


class Show:
    def __init__(self, W, H, sound):
        self.W, self.H, self.snd = W, H, sound
        self.su = W / 1280
        self.cat = Kitten()
        self.dream = fx.Dream(W, H)
        self.parts = fx.Particles()
        self.person = Person(W, H)
        self.mode, self.breed, self.scene, self.g, self.purr, self.furs = 'cat', 0, 0, 0.0, 0.0, None
        self.pool = ThreadPoolExecutor(3)
        for i, c in enumerate(COATS):
            for k in (False, True):
                art.paw(i, k)
            for k in range(4):
                art.furball(i, k)
            for col in (c.petal, c.petal_in):
                art.petal(col), art.note(col), art.bead(col)
            art.flower(c.petal, c.petal_in)
            art.flower(c.petal, tuple(int(v * .85) for v in c.petal))
            art.spark(c.glow)
            art.bead(tuple(int(v) for v in np.array(c.cloth) * .25 + 190))
        for col in ((255, 92, 152), (255, 150, 196), (255, 80, 146), (255, 140, 190), (255, 112, 112), (255, 150, 200),
                    (255, 96, 156)):
            art.heart(col)
        self.warm = ThreadPoolExecutor(1)
        self.want(0)
        self.reset()

    def want(self, i):
        """Vẽ trước bộ lông ở luồng nền (kèm giống kế tiếp)."""
        for k in (i, (i + 1) % len(fu.BREEDS)):
            self.warm.submit(self._load, k, self.person.fur_lvl)

    @staticmethod
    def _load(i, lvl):
        fu.face_fur(i, lvl), fu.face_paint(i), fu.cat_ear(i, -1), fu.cat_ear(i, 1)
        for s in (0, 1):
            for p in range(fu.N_PUP):
                fu.cat_iris(i, s, p)

    def load_now(self):
        self.warm.submit(self._load, self.breed, self.person.fur_lvl).result()

    def set_breed(self, i, now, f):
        self.breed = i % len(fu.BREEDS)
        self.load_now()
        self.want(self.breed)
        if self.on:
            self.g, self.t_on = .0, now                      # lông cũ rụng, lông mới mọc
            self.snd.play('transform', .5)
        self.say(fu.BREEDS[self.breed].name, now, 2.0)

    def set_fur(self, now):
        self.person.fur_lvl = (self.person.fur_lvl + 1) % 3
        self.load_now()
        self.say(('LÔNG THƯA', 'LÔNG VỪA', 'LÔNG DÀY')[self.person.fur_lvl], now, 1.2)

    def next_look(self, now, f):
        if self.mode == 'cat':
            self.set_breed(self.breed + 1, now, f)
        else:
            self.set_coat(self.cat.coat + 1, now, f)

    def set_mode(self, now, f):
        self.mode = 'mochi' if self.mode == 'cat' else 'cat'
        self.load_now()
        if self.on:
            self.t_on, self.g = now, 0.0
            self._celebrate(f, .5)
        self.say('CHẾ ĐỘ MOCHI' if self.mode == 'mochi' else 'CHẾ ĐỘ NGƯỜI MÈO', now, 1.5)

    def reset(self):
        self.snd.stop_all()
        self.parts.p.clear()
        self.on, self.charge, self.t_on, self.t_flash = False, 0.0, -9., -9.
        self.t_coat, self.t_meow, self.t_wink, self.t_heart = -9., -9., -9., -9.
        self.wink_n, self.cheek_hold, self.acc, self.heart_n = 0, 0.0, 0.0, 0.0
        self.chiming, self.mouth_up, self.bell_v, self.bell_a, self.prev_x = False, True, 0., 0., None
        self.purring, self.g, self.purr = False, 0.0, 0.0
        self.banner = None
        self.twitch = [0.0, 0.0]
        self.tw_next = 2.0
        self.was_peek = False
        self.rearm = True

    # ------------------------------------------------ biến hình
    def transform(self, now, f):
        self.on, self.charge, self.t_on = True, 0.0, now
        self.t_flash = now if self.mode == 'mochi' else -9.
        self.g = 0.0
        self.load_now()
        self.cheek_hold, self.rearm, self.chiming = 0.0, False, False
        self.snd.stop("charge")
        self.snd.play("transform")
        self.snd.play("meow2", .8)
        if self.mode == 'mochi':
            self.snd.play("music", .35, -1)
        if self.mode == 'mochi':
            self._celebrate(f)
        self.say(COATS[self.cat.coat].name if self.mode == 'mochi' else fu.BREEDS[self.breed].name, now, 2.6)

    def untransform(self, now, f):
        self.on = False
        self.snd.stop('purr')
        if self.mode == 'mochi':
            self.t_flash = now
        self.snd.stop("music")
        self.snd.play("pop")
        self.parts.burst("spark", f.center if f else (self.W / 2, self.H / 2), 40, 700, 70, PASTEL)

    def set_coat(self, i, now, f):
        i %= len(COATS)
        if i == self.cat.coat:
            return
        self.cat.coat = i
        if self.on:
            self.t_coat, self.t_flash = now, now - .12
            self.snd.play("transform", .6)
            self._celebrate(f, .6)
            self.say(COATS[i].name, now, 2.0)

    def _celebrate(self, f, k=1.0):
        c = f.center if f is not None else np.array([self.W / 2, self.H / 2])
        s = self.su
        co = COATS[self.cat.coat]
        self.parts.burst("spark", c, int(70 * k), 1500 * s, 95 * s, PASTEL + (co.glow,), (.7, 1.8))
        self.parts.burst("flower", c, int(26 * k), 1300 * s, 62 * s, (co.petal,), (1.4, 2.8), 150)
        self.parts.burst("petal", c, int(50 * k), 1400 * s, 40 * s, (co.petal, co.petal_in), (1.6, 3.4), 120, 4)
        self.parts.burst("heart", c, int(18 * k), 1100 * s, 64 * s, ((255, 92, 152), (255, 150, 196)), (1.2, 2.2), -60)

    def say(self, s, now, dur=1.6):
        self.banner = (s, now, dur)

    # ------------------------------------------------ cử chỉ
    def update(self, sc, now, dt):
        f, s = sc.face, self.su
        co = COATS[self.cat.coat]
        goal = 1.0 if self.on else 0.0
        self.g += float(np.clip(goal - self.g, -dt / 1.6, dt / 3.0))       # lông mọc 3 giây, rụng 1.6 giây
        if self.on and self.mode == 'cat' and f is not None:
            b = fu.BREEDS[self.breed]
            if self.g < .95:                                             # bụi sáng quanh đường viền
                for _ in range(2):
                    a = random.uniform(0, 6.283)
                    p = f.center + np.array([math.cos(a) * .62, math.sin(a) * .80]) * f.w
                    self.parts.add('spark', p, (random.uniform(-60, 60), random.uniform(-150, -30)), random.uniform(12, 40) * s, 1.1, b.glow, -40)
            closed = max(f.eL, f.eR) < .25
            self.purr = min(1.5, self.purr + dt) if closed else max(0, self.purr - dt * 3)
            if closed and self.purr > .8 and not self.purring:
                self.purring = True
                self.snd.play('purr', .9, -1)
            elif self.purr <= 0 and self.purring:
                self.purring = False
                self.snd.stop('purr', 500)
        pose = sc.cheeks or sc.peek or sc.heart is not None
        if not pose:
            self.rearm = True
        if not self.on:
            if pose and self.rearm and (f is not None or sc.peek):
                self.charge = min(1, self.charge + dt / C.CHARGE_SEC)
                if not self.chiming:
                    self.snd.play("charge", .8)
                    self.chiming = True
                c = f.center if f else np.array([self.W / 2, self.H / 2])
                for _ in range(3):
                    a, r = random.uniform(0, 6.3), random.uniform(.25, .6) * self.W
                    p = c + np.array([math.cos(a), math.sin(a)]) * r
                    self.parts.add("spark", p, (c - p) * 2.0, random.uniform(20, 62) * s, .8, random.choice(PASTEL))
                if self.charge >= 1:
                    self.transform(now, f)
            else:
                self.charge = max(0, self.charge - dt * .8)
                if self.chiming and self.charge < .02:
                    self.snd.stop("charge")
                    self.chiming = False
            return
        # --- đã biến hình ---
        if sc.cheeks and self.rearm and now - self.t_on > 2:
            self.cheek_hold += dt
            if self.cheek_hold > 1.0:
                self.cheek_hold, self.rearm = 0.0, False
                self.next_look(now, f)
        else:
            self.cheek_hold = max(0, self.cheek_hold - dt * 2)
        if sc.heart is not None:
            if now - self.t_heart > 1.3:
                self.t_heart = now
                self.snd.play("heart")
                self.parts.burst("heart", sc.heart, 22, 900 * s, 72 * s, ((255, 80, 146), (255, 140, 190), (255, 112, 112)),
                                 (1.1, 2.2), -220)
                self.parts.burst("spark", sc.heart, 16, 700 * s, 60 * s, PASTEL)
            self.heart_n += dt * 16
            while self.heart_n > 1:
                self.heart_n -= 1
                self.parts.add("heart", sc.heart, (random.uniform(-200, 200) * s, random.uniform(-460, -200) * s),
                               random.uniform(28, 80) * s, 1.9, random.choice(((255, 80, 146), (255, 150, 200))), -120, 0, 60)
        for h in sc.hands:
            if h.pinch and random.random() < dt * 9:
                self.parts.add("heart", (h.pts[4] + h.pts[8]) / 2 + (0, -h.size * .5), (random.uniform(-70, 70), -240 * s),
                               random.uniform(34, 70) * s, 1.7, (255, 92, 152), -60, 0, 50)
            elif not h.fist and random.random() < dt * 22:
                self.parts.add("spark", h.pts[12] + np.random.randn(2) * h.size * .25, np.random.randn(2) * 40,
                               random.uniform(24, 66) * s, 1.0, random.choice(PASTEL), 130)
        if f is not None:
            if f.mouth > C.MEOW_MOUTH and self.mouth_up and now - self.t_meow > .7:
                self.t_meow, self.mouth_up = now, False
                self.snd.play(random.choice(("meow", "meow2")))
                for k in range(5):
                    self.parts.add("note", f.center + (random.uniform(-.9, .9) * f.w, .2 * f.w),
                                   (random.uniform(-420, 420) * s, random.uniform(-420, -160) * s), random.uniform(44, 78) * s,
                                   1.6, random.choice((co.petal_in, (255, 190, 80), (140, 150, 255))), -60, 0, 60)
            if f.mouth < .25:
                self.mouth_up = True
            lo, hi = min(f.eL, f.eR), max(f.eL, f.eR)
            wink = lo < C.WINK_CLOSED and hi > C.WINK_OPEN and abs(f.yaw) < .35
            self.wink_n = self.wink_n + 1 if wink else 0
            if self.wink_n == 4 and now - self.t_wink > 1:
                self.t_wink = now
                sd = -1 if f.eL < f.eR else 1
                p = f.center + np.array([sd * .46, 0]) * f.w
                self.snd.play("pop")
                self.parts.burst("spark", p, 12, 520 * s, 70 * s, PASTEL, (.5, 1.1))
                for k in range(3):
                    self.parts.add("heart", p, (sd * (300 + 130 * k) * s, (-160 - 80 * k) * s), (84 - 14 * k) * s, 1.3 + .2 * k,
                                   (255, 96, 156), -60, sd, 0, 30)
        self.acc += dt * 5
        if self.mode == 'cat':
            self.acc = 0
        while self.acc > 1:                            # cánh hoa rơi
            self.acc -= 1
            self.parts.add("petal", (random.uniform(-.05, 1) * self.W, -20), (random.uniform(20, 120), random.uniform(90, 190)),
                           random.uniform(18, 42) * s, 7, random.choice((co.petal, co.petal_in)), 34, random.uniform(-2, 2), 60)

    # ------------------------------------------------ vẽ
    def render(self, frame, sc, now, dt):
        if self.mode == 'cat':
            return self._render_cat(frame, sc, now, dt)
        return self._render_mochi(frame, sc, now, dt)

    def _render_cat(self, frame, sc, now, dt):
        W, H, f, s, g, i = self.W, self.H, sc.face, self.su, self.g, self.breed
        b, P = fu.BREEDS[i], self.person
        hw = (H // 2, W // 2)
        hands = [h.pts for h in sc.hands]
        out = frame.copy()
        m = None if sc.mask is None else art.ss(.30, .80, sc.mask).astype(np.float32)
        act = max(self.charge if not self.on else 0, math.sin(math.pi * min(1, g)) * .8 if 0 < g < 1 else 0)
        if f is not None:
            P.measure(frame, f.lm)
        gain, gl, gr = P.gains()
        live = g > .01 and f is not None
        if m is not None and (live or act > .01 or (self.scene and self.on)):
            bg = frame
            if self.scene == 1 and self.on:                  # xoá phông điện ảnh
                q = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
                q = cv2.GaussianBlur(q, (0, 0), 4.5)
                bg = cv2.convertScaleAbs(cv2.resize(q, (W, H)), alpha=.78)
            elif self.scene == 2 and self.on:
                q = cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
                bg = self.dream.render((0, 1, 2)[i % 3], now, cv2.resize(cv2.GaussianBlur(q, (0, 0), 3), hw[::-1]))
            if bg is frame:
                bg = frame.copy() if act < .01 else cv2.convertScaleAbs(frame, alpha=1 - .38 * act)
            if act > .01 and f is not None:
                lay = fx.ribbons(hw, f.center / 2, f.w * .85, max(8, (f.center[1] - f.w * 1.1) / 2), H / 2, now, act,
                                 (b.glow, (255, 226, 180)), False)
                fx.glow_add(bg, lay, act * .75)
            jb = self.pool.submit(P.behind, bg, f, i, now, g, gain, dt) if live else None
            M8 = cv2.merge([cv2.resize(cv2.convertScaleAbs(m, alpha=255), (W, H))] * 3)
            person = frame
            if live:
                person = frame.copy()
                P.dye(person, f, i, m, g, hands)
                P.eyes(person, f, i, g, now, gain, hands)
                jb.result()
            out = cv2.add(cv2.multiply(person, M8, scale=1 / 255), cv2.multiply(bg, 255 - M8, scale=1 / 255))
        if live and m is None:
            P.eyes(out, f, i, g, now, gain, hands)
        if live:
            P.ears(out, f, i, m, g, now, dt, gain, gl, gr)
            P.face(out, f, i, g, now, gain, hands)
            P.fangs(out, f, g, gain)
            P.whiskers(out, f, i, g, now, gain)
            P.grain(out, f)
        if act > .01 and f is not None:
            lay = fx.ribbons(hw, f.center / 2, f.w * .85, max(8, (f.center[1] - f.w * 1.1) / 2), H / 2, now, act,
                             (b.glow, (255, 226, 180)), True)
            fx.glow_add(out, lay, act * .55)
        dm = now - self.t_meow
        self.parts.step(out, dt, now)
        if dm < .9 and f is not None and self.on:
            fx.label(out, "Meo~!", (f.center[0] + 1.2 * f.w, f.center[1] - .7 * f.w), int(54 * s),
                     .4 + .6 * elastic(min(1, dm / .45)), min(1, (.9 - dm) * 4), -.16, edge=tuple(int(v * .6) for v in b.glow))
        if self.banner:
            tx, t0, dur = self.banner
            p = now - t0
            if p > dur:
                self.banner = None
            else:
                fx.label(out, tx, (W / 2, H * .92), int(44 * s), .6 + .4 * elastic(min(1, p / .6)), min(1, (dur - p) * 3),
                         edge=(70, 52, 48))
        return out

    def _render_mochi(self, frame, sc, now, dt):
        W, H = self.W, self.H
        f, s = sc.face, self.su
        i, co = self.cat.coat, COATS[self.cat.coat]
        t = now
        out = frame
        m = sc.mask
        if m is not None:
            m = art.ss(.30, .80, m).astype(np.float32)
        since = now - self.t_on
        k_on = min(1, since / .7) if self.on else 0.0
        hw = (H // 2, W // 2)
        chin = f.center[1] + .55 * f.w if f is not None else H * .6
        cx = f.center if f is not None else np.array([W / 2, H * .45])
        fw = f.w if f is not None else .18 * W

        if self.on and m is not None and f is not None and since > .12:   # giấu tóc thật sau đầu mèo
            hide = np.zeros(hw, np.uint8)
            hc = f.center + np.array([math.sin(f.roll), -math.cos(f.roll)]) * fw * .42
            cv2.ellipse(hide, (int(hc[0] / 2), int(hc[1] / 2)), (int(fw * .50), int(fw * .62)), math.degrees(f.roll),
                        0, 360, 1, -1)
            m = np.where(hide > 0, 0, m).astype(np.float32)
        jcat = None
        if self.on and f is not None:
            eL, eR = (f.eL, f.eR) if since >= .55 else (0., 0.)      # mở mắt sau khi hiện ra
            jcat = self.pool.submit(self.cat.render, f.yaw, f.pitch, eL, eR, f.mouth, f.gaze, now, self._ears(now, dt))
        person, jdress = frame, None
        if self.on and m is not None:
            if C.OUTFIT:
                jdress = self.pool.submit(fx.dress, frame, m, co, chin - .35 * fw)
        bg = out
        if self.on and C.BACKGROUND and m is not None:
            real = cv2.resize(cv2.GaussianBlur(cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 3), (W // 2, H // 2))
            bg = self.dream.render(i, t, real)
        elif self.charge > 0:
            bg = cv2.convertScaleAbs(frame, alpha=1 - .40 * self.charge)
        act = self.charge if not self.on else max(0, 1 - since / 1.1)
        if act > 0 and m is not None:
            bg = bg.copy()
            lay = fx.magic_circle(hw, (cx[0] / 2, H / 2 * .93), fw * (1.0 + .5 * act), t, co.glow, act)
            lay = cv2.add(lay, fx.ribbons(hw, cx / 2, fw * .95, max(8, (cx[1] - fw * 1.1) / 2), H / 2, t, act,
                                          (co.glow, (255, 220, 150), (190, 160, 255)), False))
            fx.glow_add(bg, lay, act ** .6)
        if self.on and f is not None and m is not None:
            if bg is frame:
                bg = bg.copy()
            side = 1 if cx[0] < W * .62 else -1
            base = (cx[0] + side * fw * 1.25, min(H + fw * .15, cx[1] + fw * 2.3))
            fx.tail(bg, i, base, fw * 1.15, t, side, min(1, since / .8))
        if jdress is not None:
            person = jdress.result()
        if bg is not frame or person is not frame:
            if m is not None:
                M = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
                M8 = cv2.merge([cv2.convertScaleAbs(M, alpha=255)] * 3)
                out = cv2.add(cv2.multiply(person, M8, scale=1 / 255), cv2.multiply(bg, 255 - M8, scale=1 / 255))
                if self.on and C.BACKGROUND:              # ánh sáng nền viền quanh người
                    mh = m
                    q = cv2.resize(1 - mh, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
                    rim = cv2.resize(cv2.GaussianBlur(q, (0, 0), 2), (W // 2, H // 2)) * mh
                    rim = cv2.resize(rim, (W, H))
                    rimc = cv2.merge([cv2.convertScaleAbs(rim, alpha=float(v) * .8) for v in co.glow[::-1]])
                    out = cv2.add(out, rimc)
            else:
                out = bg
        if out is frame:
            out = frame.copy()
        if self.on and f is not None:
            self._cat(out, f, now, dt, since, jcat.result())
            for h in sc.hands:
                grow = min(1, max(0, since - .25) / .35)
                put(out, art.paw(i, h.fist), h.center, h.size * (3.1 if not h.fist else 2.6) * (.3 + .7 * elastic(grow)), h.angle)
        if act > 0 and m is not None:
            lay = fx.ribbons(hw, cx / 2, fw * .95, max(8, (cx[1] - fw * 1.1) / 2), H / 2, t, act,
                             (co.glow, (255, 220, 150), (190, 160, 255)), True)
            fx.glow_add(out, lay, act ** .6)
        # sóng "meo"
        dm = now - self.t_meow
        if dm < .7 and f is not None and self.on:
            lay = np.zeros((*hw, 3), np.uint8)
            for k in range(3):
                p = dm / .7 - k * .14
                if 0 < p < 1:
                    cv2.circle(lay, (int(cx[0] / 2), int((cx[1] + .42 * fw) / 2)), int(fw * (.15 + 1.1 * p) / 2 * 1.6),
                               tuple(float(v) * (1 - p) * .55 for v in co.glow[::-1]), max(1, int(5 * (1 - p))), cv2.LINE_AA)
            fx.glow_add(out, lay, .8)
        self.parts.step(out, dt, t)
        if dm < .9 and f is not None and self.on:
            fx.label(out, "Meo~!", (cx[0] + 1.35 * fw, cx[1] - .85 * fw), int(64 * s), .4 + .6 * elastic(min(1, dm / .45)),
                     min(1, (.9 - dm) * 4), -.16)
        # chớp sáng
        df = now - self.t_flash
        if 0 <= df < .75:
            a = (1 - df / .75) ** 1.7
            wash = np.array(co.glow[::-1]) * .25 + 255 * .75
            out = cv2.addWeighted(out, 1 - a * .95, np.full_like(out, wash.astype(np.uint8)), a * .95, 0)
        if self.on:                                     # bloom mơ màng
            q = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            q = cv2.GaussianBlur(cv2.subtract(q, (205, 205, 205, 0)), (0, 0), 7)
            out = cv2.addWeighted(out, 1, cv2.resize(q, (W, H)), .50 + .4 * max(0, 1 - since / 1.5), 0)
        if self.banner:
            tx, t0, dur = self.banner
            p = now - t0
            if p > dur:
                self.banner = None
            else:
                fx.label(out, tx, (W / 2, H * .90), int(62 * s), .3 + .7 * elastic(min(1, p / .7)), min(1, (dur - p) * 3),
                         edge=tuple(int(v * .78) for v in co.petal_in))
        return out

    def _ears(self, now, dt):
        if now > self.tw_next:
            self.twitch[random.randrange(2)] = .28
            self.tw_next = now + random.uniform(1.2, 3.8)
        for k in (0, 1):
            self.twitch[k] *= math.exp(-9 * dt)
        return [v * math.sin(now * 34) for v in self.twitch]

    def _cat(self, out, f, now, dt, since, can):
        p = min(1, since / .95)
        sc = .25 + .75 * elastic(p) if p < 1 else 1.0
        q = now - self.t_coat
        if q < .6:
            sc *= 1 + .16 * math.exp(-q * 6) * math.sin(q * 24)
        br = .010 * math.sin(now * 2.1)
        sq = (elastic(p) - 1) * .35
        size = f.w * C.HEAD_SCALE * sc
        up = np.array([math.sin(f.roll), -math.cos(f.roll)])
        pos = f.center + up * f.w * C.HEAD_UP
        self._collar(out, f, pos, size, now, dt)
        put(out, can, pos, CAN / PPU * size, f.roll, sx=1 - sq + br * .6, sy=1 + sq - br)

    def _collar(self, out, f, pos, size, now, dt):
        """Cổ áo ren + chuông vàng đung đưa theo chuyển động."""
        co = COATS[self.cat.coat]
        vx = 0 if self.prev_x is None or dt <= 0 else (pos[0] - self.prev_x) / dt / f.w
        self.prev_x = pos[0]
        self.bell_v += (-60 * self.bell_a - 5 * self.bell_v - np.clip(vx, -4, 4) * 5) * min(dt, .05)
        self.bell_a += self.bell_v * min(dt, .05)
        c = pos + np.array([0, .66 * size])
        rx, ry = .60 * size, .20 * size
        lace = tuple(int(v) for v in np.array(co.cloth) * .25 + 190)
        for r_, colr, n in ((1.12, lace, 15), (.98, co.petal, 13)):
            for k in range(n):
                a = math.pi * (k + .5) / n
                p = c + np.array([math.cos(a) * rx * r_, math.sin(a) * ry * r_])
                put(out, art.bead(colr), p, size * .24)
        a = np.linspace(.04, math.pi - .04, 40)
        q = np.stack([c[0] + np.cos(a) * rx * .90, c[1] + np.sin(a) * ry * .88], -1)
        edge = tuple(int(v * .62) for v in co.petal_in[::-1])
        for col, th in ((edge, .115), (tuple(int(v) for v in co.petal_in[::-1]), .085)):
            cv2.polylines(out, [(q * 8).astype(np.int32)], False, col, max(1, int(size * th)), cv2.LINE_AA, 3)
        top = c + np.array([0, ry * .86])
        an = float(np.clip(self.bell_a, -.7, .7))
        put(out, art.bell(), top, size * .36, an, anchor=(.5, .06))
