"""Manim design reference for the website: layout, motion and timing of the simulator.

The site (website/site/js) replicates this scene in the browser. The opening is the talk's
TitleScene; this scene starts from its last frame. All physics is computed, as in the talk.

    uv run --group slides manim -qm --disable_caching --media_dir "$PWD/website/manim/media" website/manim/simulator.py SimulatorScene
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "slides" / "scenes"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403
from scipy.interpolate import CubicSpline  # noqa: E402

from art import coil_field_lines, turns  # noqa: E402
from coilgun.compare import COIL, CURRENT_A, MU_R, SLUG, Z_START  # noqa: E402
from coilgun.models import Model2, CoilFieldGrid
from data import curves, measured, trajectory  # noqa: E402
from style import (  # noqa: E402
    ACCENT, ACCENT_DK, FAINT, FORCE, INK, MODEL1, MODEL2, MUTED, STEEL, STEEL_DK, STEEL_LT, View, slug_body,
)

TITLE = View(origin=(0.0, 1.55), scale=46.0)          # as in TitleScene
STAGE = View(origin=(-1.75, 1.2), scale=30.0)         # the simulator's stage
PULSE, SLOW = 0.045, 28.0                              # s; slow motion
SLIDERS = [("T", "45 ms", 0.42), ("I", "4.0 A", 0.37), ("N", "300", 0.45), (r"\ell", "55 mm", 0.5),
           ("r_1", "15 mm", 0.52), ("r_2", "30 mm", 0.55), ("L", "18.5 mm", 0.25), ("a", "1.55 mm", 0.2), (r"\mu_r", "500", 0.63)]


def thumb():
    b = RoundedRectangle(corner_radius=0.045, width=0.34, height=0.13, stroke_color=STEEL_DK, stroke_width=1.2, fill_opacity=1)
    return b.set_fill([STEEL_LT, STEEL]).set_sheen_direction(DOWN)


def slider(symbol, value, x, y):
    """A slider is the talk's header rule with the slug on it."""
    a, b = 4.15, 5.85
    return VGroup(MathTex(symbol).scale(0.6).move_to([3.75, y, 0]),
                  Line([a, y, 0], [b, y, 0], color=FAINT, stroke_width=3), Line([a, y, 0], [a + (b - a) * x, y, 0], color=ACCENT, stroke_width=3),
                  thumb().move_to([a + (b - a) * x, y, 0]), Tex(value).scale(0.5).move_to([6.6, y, 0], aligned_edge=RIGHT))


def plot(x, title, xr, yr, xname, xticks, yticks):
    ax = Axes(x_range=[*xr, xr[1] - xr[0]], y_range=[*yr, yr[1] - yr[0]], x_length=3.45, y_length=1.75, tips=False,
              axis_config=dict(color=MUTED, stroke_width=1.6, include_ticks=False), x_axis_config=dict(stroke_opacity=1)).move_to([x + 0.2, -2.5, 0])
    words = VGroup(Tex(title).scale(0.55).next_to(ax.c2p(xr[0], yr[1]), UP, buff=0.14, aligned_edge=LEFT),
                   Tex(xname, color=MUTED).scale(0.45).next_to(ax.c2p(sum(xr) / 2, yr[0]), DOWN, buff=0.3),
                   *[MathTex(str(v)).scale(0.42).next_to(ax.c2p(float(v), yr[0]), DOWN, buff=0.08) for v in xticks],
                   *[MathTex(str(v)).scale(0.42).next_to(ax.c2p(xr[0], float(v)), LEFT, buff=0.08) for v in yticks])
    return ax, VGroup(ax, words)


def curve(ax, x, y, colour, width=4):
    return VMobject(stroke_color=colour, stroke_width=width).set_points_smoothly([ax.c2p(a, b) for a, b in zip(x, y)])


class SimulatorScene(Scene):
    def construct(self):
        c = curves()
        # ---- 1. the title's last frame, then it becomes the simulator -----------------------
        top, bottom = turns(TITLE, 1), turns(TITLE, -1)
        slug = slug_body(TITLE, Z_START)
        axis = Line([-7.1, 1.55, 0], [7.1, 1.55, 0], color=FAINT, stroke_width=1.5)
        title = Tex("Coil Gun").scale(1.9).move_to([0, -1.5, 0])
        rule = Line(LEFT * 3.1, RIGHT * 3.1, color=ACCENT, stroke_width=5).next_to(title, DOWN, buff=0.2)
        self.add(axis, top, bottom, slug, rule, title)
        self.wait(0.6)
        k = STAGE.scale / TITLE.scale
        coil = VGroup(top, bottom)
        self.play(title.animate.scale(0.5).move_to([-6.6, 3.37, 0], aligned_edge=LEFT),
                  Transform(rule, Line([-6.6, 2.95, 0], [6.6, 2.95, 0], color=ACCENT, stroke_width=3.5)),
                  coil.animate.scale(k, about_point=TITLE.p(0)).shift(STAGE.p(0) - TITLE.p(0)),
                  Transform(axis, Line([-6.6, 1.2, 0], [3.1, 1.2, 0], color=FAINT, stroke_width=1.5)),
                  Transform(slug, slug_body(STAGE, Z_START)), run_time=1.4)
        sliders = VGroup(*[slider(s, v, x, 2.55 - 0.38 * i) for i, (s, v, x) in enumerate(SLIDERS)])
        self.play(LaggedStart(*[FadeIn(s, shift=0.2 * UP) for s in sliders], lag_ratio=0.12), run_time=1.3)

        # ---- 2. the graphs draw themselves -----------------------------------------------------
        z = c["z"] * 1e3
        F = {m: CubicSpline(c["z"], c[f"W{m}"]).derivative()(c["z"]) * 1e3 for m in "12"}
        ax1, g1 = plot(-4.7, "Force on the slug (mN)", (-45, 45), (-25, 25), "slug position $z_s$ (mm)", (-40, 0, 40), (-20, 0, 20))
        ax2, g2 = plot(0, "Magnetization inside the slug (kA/m)", (-9.25, 9.25), (0, 320), "position along the slug (mm)", (-9, 0, 9), (0, 150, 300))
        ax3, g3 = plot(4.7, "Exit speed (m/s)", (10, 90), (0, 1.25), "pulse length $T$ (ms)", (20, 45, 70), (0, "0.5", 1))
        self.play(*[Create(a) for a in (ax1, ax2, ax3)], *[FadeIn(g[1]) for g in (g1, g2, g3)], run_time=1.0)
        keep = np.abs(z) <= 45
        T = c["T"] * 1e3
        f1, f2 = curve(ax1, z[keep], F["1"][keep], MODEL1, 2.5), curve(ax1, z[keep], F["2"][keep], MODEL2)
        ok = c["u2_curve"] >= 0
        u1, u2 = curve(ax3, T, np.maximum(c["u1_curve"], 0), MODEL1, 2.5), curve(ax3, T[ok], c["u2_curve"][ok], MODEL2)
        p, um, err = measured()
        dots = VGroup(*[VGroup(Line(ax3.c2p(a * 1e3, b - e), ax3.c2p(a * 1e3, b + e), color=INK, stroke_width=1.5),
                               Dot(ax3.c2p(a * 1e3, b), radius=0.04, color=INK)) for a, b, e in zip(p, um, err)])
        self.play(Create(f1), Create(u1), run_time=1.2)
        self.play(Create(f2), Create(u2), run_time=1.2)
        self.play(FadeIn(dots), run_time=0.5)
        mark = DashedLine(ax3.c2p(45, 0), ax3.c2p(45, 1.25), color=ACCENT_DK, stroke_width=2, dash_length=0.07)
        self.play(Create(mark), run_time=0.5)

        # ---- 3. fire: the field switches on, everything follows the slug --------------------------
        lines = coil_field_lines(STAGE, x_max=4.7, r_max=0.055)
        still = VGroup(*[ln.copy().set_stroke(ACCENT, width=1.6, opacity=0.55) for ln in lines.stream_lines])
        lines.set_stroke(ACCENT_DK, width=2.2)
        t = ValueTracker(0)
        path = trajectory(PULSE)
        m2 = Model2(SLUG, nz=48, n_modes_z=3, n_modes_r=2)
        zs = np.linspace(-0.03, 0.03, 61)
        grid = CoilFieldGrid(COIL, ROOT / ".cache" / "coil_field_per_amp.npz", r_max=1.1 * SLUG.radius, dr=5e-5)
        x = m2.solve(MU_R - 1, m2.projections(zs, grid, CURRENT_A))[: 48 * 3].reshape(48, 3, -1)[:, 0]
        cells = (np.arange(48) + 0.5) / 48 * 18.5 - 9.25
        inside = lambda: [np.interp(path(t.get_value()), zs, row) / 1e3 if t.get_value() < PULSE else 0 for row in x]
        ts = np.linspace(0, 0.09, 721)
        us = np.gradient([path(x) for x in ts], ts)
        speed = lambda x: float(np.interp(x, ts, us))
        us_curve = c["u2_curve"]
        force = CubicSpline(c["z"], c["W2"]).derivative()
        push = lambda: float(force(path(t.get_value()))) if t.get_value() < PULSE else 0.0
        say = lambda w, col=INK: Tex(w, color=col).scale(0.65).move_to([-1.75, -0.65, 0])
        text = say("The current is on. The coil pulls the slug in.", ACCENT_DK)
        lines.start_animation(warm_up=True, flow_speed=1, time_width=0.35)
        self.play(FadeIn(still), FadeIn(lines), FadeIn(text), run_time=0.4)
        self.bring_to_front(axis, top, bottom, slug)
        slug.add_updater(lambda m: m.move_to(STAGE.p(path(t.get_value()))))
        arrow = always_redraw(lambda: Arrow(slug.get_right(), slug.get_right() + RIGHT * (0.001 + 45 * push()), buff=0, color=FORCE, stroke_width=4,
                                            tip_length=0.12, max_stroke_width_to_length_ratio=99) if abs(push()) > 1e-3 else VGroup())
        on1 = always_redraw(lambda: Dot(ax1.c2p(np.clip(path(t.get_value()) * 1e3, -45, 45), push() * 1e3), radius=0.06, color=FORCE))
        trace = always_redraw(lambda: curve(ax2, cells, inside(), MODEL2))
        tip = always_redraw(lambda: Dot(ax3.c2p(np.clip(t.get_value(), 0.01, PULSE) * 1e3, np.interp(np.clip(t.get_value(), 0.01, PULSE), c["T"], us_curve)), radius=0.07, color=MODEL2))
        self.add(arrow, on1, trace, tip)
        self.play(t.animate.set_value(PULSE), run_time=PULSE * SLOW, rate_func=linear)
        off = say(rf"Current off. The slug leaves at {speed(PULSE + 0.002):.2f} m/s.")
        self.play(t.animate(rate_func=linear).set_value(0.09), FadeOut(still, run_time=0.3), FadeOut(lines, run_time=0.3),
                  FadeOut(text, run_time=0.3), FadeIn(off, run_time=0.3), run_time=0.045 * SLOW)
        self.wait(0.8)
