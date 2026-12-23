"""Render demonstration videos from recorded benchmark trajectories (no staged footage).

    python scripts/make_videos.py

Reads website/public/data/replays.json (recorded from trained policies in the Python
Gymnasium simulator) and writes:
  assets/videos/lunarpilot_hero.mp4   1920x1080, 30 fps, H.264 yuv420p, +faststart
  assets/videos/lunarpilot_hero.gif   lightweight preview for the README
Outcome captions are taken from the recorded episode outcome.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path

import cairo
import imageio_ffmpeg
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = json.loads((REPO / "website" / "public" / "data" / "replays.json").read_text())
OUT = REPO / "assets" / "videos"
WW, WH = 20.0, 400 / 30
FPS, SIM_HZ = 30, 50
BODY = [(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]
CYAN, AMBER, OK, BAD = (0.263, 0.851, 0.961), (1.0, 0.678, 0.333), (0.259, 0.827, 0.573), (1.0, 0.392, 0.486)


class Scene:
    """Draws one trajectory into a rectangle of a cairo context (same style as the website)."""

    def __init__(self, traj, seed=0):
        self.t = traj
        r = random.Random(traj["seed"] + seed)
        self.stars = [(r.random() * WW, 4 + r.random() * (WH - 4), r.random() * 1.6 + 0.4, r.random()) for _ in range(160)]
        self.ridges = []
        for layer in range(3):
            base = 6.2 - layer * 1.1
            self.ridges.append([(i / 40 * WW, base + math.sin(i * 0.6 + layer * 2 + r.random()) * (0.5 + layer * 0.15) + r.random() * 0.6)
                                for i in range(41)])
        self.parts = []
        self.touched = False
        self.last = -1
        self.rng = random.Random(1)

    def draw(self, cr, x0, y0, w, h, step, label=None, caption=None):
        t = self.t
        s = min(w / WW, h / WH)
        ox, oy = x0 + (w - WW * s) / 2, y0 + h - (h - WH * s) / 2
        X = lambda x: ox + x * s  # noqa: E731
        Y = lambda y: oy - y * s  # noqa: E731
        cr.save()
        cr.rectangle(x0, y0, w, h)
        cr.clip()
        g = cairo.LinearGradient(0, y0, 0, y0 + h)
        g.add_color_stop_rgb(0, 0.016, 0.027, 0.051)
        g.add_color_stop_rgb(1, 0.051, 0.086, 0.149)
        cr.set_source(g)
        cr.paint()
        for x, y, rad, tw in self.stars:
            cr.set_source_rgba(0.87, 0.91, 0.96, 0.3 + 0.5 * tw)
            cr.rectangle(X(x), Y(y), rad, rad)
            cr.fill()
        cr.set_source_rgb(0.059, 0.165, 0.267)
        cr.arc(X(16.4), Y(11.4), s * 0.55, 0, 2 * math.pi)
        cr.fill()
        cr.set_source_rgb(0.114, 0.31, 0.478)
        cr.arc(X(16.25), Y(11.5), s * 0.42, 0, 2 * math.pi)
        cr.fill()
        for col, pts in zip([(0.043, 0.078, 0.133), (0.055, 0.102, 0.169), (0.071, 0.129, 0.212)], self.ridges):
            cr.set_source_rgb(*col)
            cr.move_to(X(0), Y(0))
            for x, y in pts:
                cr.line_to(X(x), Y(y))
            cr.line_to(X(WW), Y(0))
            cr.close_path()
            cr.fill()
        tr = t["terrain"]
        cr.move_to(X(tr["x"][0]), Y(0))
        for x, y in zip(tr["x"], tr["y"]):
            cr.line_to(X(x), Y(y))
        cr.line_to(X(tr["x"][-1]), Y(0))
        cr.close_path()
        tg = cairo.LinearGradient(0, Y(tr["pad_y"] + 1), 0, Y(0))
        tg.add_color_stop_rgb(0, 0.227, 0.271, 0.337)
        tg.add_color_stop_rgb(1, 0.078, 0.106, 0.149)
        cr.set_source(tg)
        cr.fill()
        cr.set_source_rgb(0.435, 0.498, 0.58)
        cr.set_line_width(1.6)
        for i, (x, y) in enumerate(zip(tr["x"], tr["y"])):
            (cr.line_to if i else cr.move_to)(X(x), Y(y))
        cr.stroke()
        cr.set_source_rgb(*CYAN)
        cr.set_line_width(3)
        cr.move_to(X(tr["pad_x1"]), Y(tr["pad_y"]))
        cr.line_to(X(tr["pad_x2"]), Y(tr["pad_y"]))
        cr.stroke()
        for px in (tr["pad_x1"], tr["pad_x2"]):
            cr.set_source_rgb(0.58, 0.647, 0.722)
            cr.set_line_width(2)
            cr.move_to(X(px), Y(tr["pad_y"]))
            cr.line_to(X(px), Y(tr["pad_y"] + 1.1))
            cr.stroke()
            cr.set_source_rgb(*(AMBER if (step >> 4) % 2 == 0 else (0.42, 0.29, 0.145)))
            cr.arc(X(px), Y(tr["pad_y"] + 1.15), 4, 0, 2 * math.pi)
            cr.fill()
        st = t["state"]
        i = max(0, min(step, len(st) - 1))
        cr.set_line_width(2)
        for k in range(2, i + 1, 2):
            cr.set_source_rgba(*CYAN, 0.08 + 0.5 * k / max(1, i))
            cr.move_to(X(st[k - 2][0]), Y(st[k - 2][1]))
            cr.line_to(X(st[k][0]), Y(st[k][1]))
            cr.stroke()
        lx, ly, ang = st[i][0], st[i][1], st[i][2]
        act = t["act"][i] if i < len(t["act"]) else 0
        eng = t["engine"][i] if i < len(t["engine"]) else [0, 0]
        steps = max(0, min(6, step - self.last))
        self.last = step
        ca, sa = math.cos(ang), math.sin(ang)

        def to_w(bx, by):
            return lx + bx * ca - by * sa, ly + bx * sa + by * ca

        R = self.rng.random
        for _ in range(steps):
            if eng[0] > 0:
                for _q in range(5):
                    nx, ny = to_w((R() - 0.5) * 0.2, -0.42)
                    sp = 2.5 + R() * 2
                    self.parts.append([nx, ny, sa * sp + (R() - 0.5), -ca * sp + (R() - 0.5), 0, 18 + R() * 10, "f"])
            if eng[1] > 0:
                side = -1 if act == 1 else 1
                nx, ny = to_w(side * 0.6, 0.15)
                self.parts.append([nx, ny, side * ca * 2.2, side * sa * 2.2, 0, 10, "f"])
        if (st[i][5] or st[i][6]) and not self.touched:
            self.touched = True
            for _ in range(50):
                self.parts.append([lx + (R() - 0.5) * 0.8, ly - 0.6, (R() - 0.5) * 3, R() * 1.2, 0, 40 + R() * 30, "d"])
        crashed = t["outcome"] == "crash" and i >= len(st) - 1
        if crashed and not any(p[6] == "s" for p in self.parts):
            for _ in range(90):
                self.parts.append([lx, ly, (R() - 0.5) * 6, R() * 4, 0, 30 + R() * 30, "s"])
        adv = steps if steps else 0.6
        alive = []
        for p in self.parts:
            p[4] += adv
            if p[4] >= p[5]:
                continue
            p[0] += p[2] / SIM_HZ * adv
            p[1] += p[3] / SIM_HZ * adv
            if p[6] != "f":
                p[3] -= 0.08
            f = 1 - p[4] / p[5]
            if p[6] == "f":
                cr.set_source_rgba(1, (120 + 100 * f) / 255, 60 * f / 255, 0.75 * f)
            elif p[6] == "d":
                cr.set_source_rgba(0.59, 0.63, 0.69, 0.45 * f)
            else:
                cr.set_source_rgba(1, (100 + 120 * f) / 255, 0.31, f)
            cr.arc(X(p[0]), Y(p[1]), (3.0 if p[6] == "d" else 2.2 + 2 * f) * s / 70, 0, 2 * math.pi)
            cr.fill()
            alive.append(p)
        self.parts = alive
        if not crashed:
            cr.save()
            cr.translate(X(lx), Y(ly))
            cr.rotate(-ang)
            cr.scale(s, -s)
            for side in (-1, 1):
                on = st[i][5] if side < 0 else st[i][6]
                cr.set_source_rgb(*(OK if on else (0.67, 0.71, 0.78)))
                cr.set_line_width(0.05)
                cr.move_to(side * 0.38, -0.2)
                cr.line_to(side * 0.72, -0.72)
                cr.stroke()
                cr.set_source_rgb(0.85, 0.88, 0.93)
                cr.rectangle(side * 0.72 - 0.1, -0.78, 0.2, 0.06)
                cr.fill()
            cr.set_source_rgb(0.35, 0.4, 0.46)
            cr.move_to(-0.12, -0.33)
            cr.line_to(0.12, -0.33)
            cr.line_to(0.18, -0.46)
            cr.line_to(-0.18, -0.46)
            cr.close_path()
            cr.fill()
            bg = cairo.LinearGradient(-0.6, 0, 0.6, 0)
            bg.add_color_stop_rgb(0, 0.6, 0.66, 0.73)
            bg.add_color_stop_rgb(0.5, 0.91, 0.93, 0.96)
            bg.add_color_stop_rgb(1, 0.49, 0.54, 0.63)
            for k, (bx, by) in enumerate(BODY):
                (cr.line_to if k else cr.move_to)(bx / 30, by / 30)
            cr.close_path()
            cr.set_source(bg)
            cr.fill_preserve()
            cr.set_source_rgb(0.17, 0.21, 0.27)
            cr.set_line_width(0.025)
            cr.stroke()
            cr.set_source_rgb(0.043, 0.145, 0.2)
            cr.save()
            cr.translate(0, 0.24)
            cr.scale(0.16, 0.11)
            cr.arc(0, 0, 1, 0, 2 * math.pi)
            cr.restore()
            cr.fill()
            cr.set_source_rgb(*AMBER)
            cr.rectangle(-0.6, 0.08, 0.06, 0.1)
            cr.rectangle(0.54, 0.08, 0.06, 0.1)
            cr.fill()
            cr.restore()
        cr.select_font_face("Consolas", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        if label:
            cr.set_font_size(max(14, h * 0.032))
            cr.set_source_rgba(0.024, 0.04, 0.07, 0.75)
            ext = cr.text_extents(label)
            cr.rectangle(x0 + 14, y0 + 14, ext.width + 24, ext.height + 18)
            cr.fill()
            cr.set_source_rgb(0.94, 0.96, 0.98)
            cr.move_to(x0 + 26, y0 + 23 + ext.height)
            cr.show_text(label)
        done = i >= len(st) - 1
        if done:
            ok = t["success"]
            msg = "LANDED" if ok else t["outcome"].replace("_", " ").upper()
            if ok and t.get("td_speed"):
                msg += f"  ·  touchdown {t['td_speed']:.2f} m/s"
            cr.set_font_size(max(16, h * 0.04))
            ext = cr.text_extents(msg)
            cr.set_source_rgba(*(OK if ok else BAD), 0.95)
            cr.move_to(x0 + (w - ext.width) / 2, y0 + h * 0.18)
            cr.show_text(msg)
        if caption:
            cr.set_font_size(max(13, h * 0.026))
            cr.set_source_rgba(0.58, 0.65, 0.72, 0.95)
            cr.move_to(x0 + 18, y0 + h - 18)
            cr.show_text(caption)
        cr.restore()


def scen_text(sc):
    bits = []
    if sc["wind"] > 0:
        bits.append(f"wind {sc['wind']:.1f}")
    if sc["obs_noise"] > 0:
        bits.append(f"sensor noise {sc['obs_noise']:.2f}")
    if sc["action_delay"] > 0:
        bits.append(f"delay {int(sc['action_delay'])}")
    if sc["engine"] < 1:
        bits.append(f"engine {100 * sc['engine']:.0f}%")
    if abs(sc["gravity"] + 10) > 0.05:
        bits.append(f"gravity {sc['gravity']:.1f}")
    return " · ".join(bits) or "nominal conditions"


def title(cr, W, H, big, small, alpha=1.0):
    cr.set_source_rgba(0.024, 0.04, 0.07, 0.72 * alpha)
    cr.rectangle(0, H * 0.04, W, H * 0.11)
    cr.fill()
    cr.select_font_face("Segoe UI", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    cr.set_font_size(H * 0.045)
    cr.set_source_rgba(0.94, 0.96, 0.98, alpha)
    cr.move_to(W * 0.04, H * 0.105)
    cr.show_text(big)
    cr.select_font_face("Consolas", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(H * 0.022)
    cr.set_source_rgba(*CYAN, alpha)
    cr.move_to(W * 0.04, H * 0.137)
    cr.show_text(small)


def segment_frames(trajs, hold=1.4):
    n = max(len(t["state"]) for t in trajs)
    total = int((n / SIM_HZ + hold) * FPS)
    return [min(n - 1, int(f * SIM_HZ / FPS)) for f in range(total)]


def render(path: Path, W=1920, H=1080):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    cr = cairo.Context(surf)
    nframes = 0

    def emit():
        nonlocal nframes
        surf.flush()
        proc.stdin.write(bytes(surf.get_data()))
        nframes += 1

    # 1. autonomous landing (nominal)
    hero = DATA["replays"]["hero"][0]
    sc = Scene(hero)
    for f, step in enumerate(segment_frames([hero])):
        sc.draw(cr, 0, 0, W, H, step, caption=f"Recorded episode · PPO · {scen_text(hero['scenario'])} · seed {hero['seed']}")
        title(cr, W, H, "LunarPilot", "Autonomous landing · trained PPO policy · verified benchmark replay", min(1, f / 15))
        emit()
    # 2. same scenario, two agents (genuine contrast)
    pair = next(p for p in DATA["pairs"] if p["curated"] == "genuine contrast")
    sa, sb = Scene(pair["a"]), Scene(pair["b"], 3)
    for step in segment_frames([pair["a"], pair["b"]]):
        cr.set_source_rgb(0.024, 0.04, 0.07)
        cr.paint()
        sa.draw(cr, 20, 150, W / 2 - 30, H - 170, step, label=pair["a"]["label"])
        sb.draw(cr, W / 2 + 10, 150, W / 2 - 30, H - 170, step, label=pair["b"]["label"])
        title(cr, W, H, "Same seed, same disturbances, different policies", f"Agent Arena · {scen_text(pair['a']['scenario'])} · seed {pair['a']['seed']}")
        emit()
    # 3. robustness under increasing wind: standard vs domain randomisation
    rob = DATA["robustness"][-1]
    runs = [r for r in rob["runs"] if r["agent"] in ("ppo_std", "ppo_dr")]
    scs = [Scene(r, k) for k, r in enumerate(runs)]
    for step in segment_frames(runs):
        cr.set_source_rgb(0.024, 0.04, 0.07)
        cr.paint()
        for k, (s_, r) in enumerate(zip(scs, runs)):
            s_.draw(cr, 20 + k * (W / 2 - 10), 150, W / 2 - 30, H - 170, step, label=r["label"])
        title(cr, W, H, "Strong wind and turbulence", f"Robustness · wind {rob['wind']:.0f} (outside the training range) · recorded outcomes")
        emit()
    # 4. a discovered failure
    if DATA.get("failures"):
        fl = DATA["failures"][0]
        runs = fl["runs"]
        scs = [Scene(r, k) for k, r in enumerate(runs)]
        cw = W / len(runs)
        for step in segment_frames(runs):
            cr.set_source_rgb(0.024, 0.04, 0.07)
            cr.paint()
            for k, (s_, r) in enumerate(zip(scs, runs)):
                s_.draw(cr, k * cw + 12, 150, cw - 24, H - 170, step, label=r["label"])
            title(cr, W, H, "A failure found automatically", f"Confirmed on 20 fresh seeds · p(fail) {fl['p_fail']:.0%} for PPO-standard · found by {fl['method'].upper()}")
            emit()
    proc.stdin.close()
    proc.wait()
    return nframes


def gif(src: Path, dst: Path):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-vf",
                    "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(dst)], check=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / "lunarpilot_hero.mp4"
    n = render(mp4)
    gif(mp4, OUT / "lunarpilot_hero.gif")
    print(f"{mp4}: {n} frames ({n / FPS:.1f} s), {mp4.stat().st_size // 1024} KiB; gif {(OUT / 'lunarpilot_hero.gif').stat().st_size // 1024} KiB")
    _ = np
