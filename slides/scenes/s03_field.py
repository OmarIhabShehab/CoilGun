"""Scene 3: why the coil pulls.

Storyboard (one click each):
  0. The field on the axis builds up turn by turn (sum of 300 ring fields).
  1. The closed form of the sum, report eq. (2).
  2. The slug as a magnet: its two ends feel different fields. F_z = m_z dB_z/dz.
  3. It rides through: pulled in, no force at the centre, pulled back.
  4. Current left on: it swings about the centre (Model II motion, looping).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403

from art import RIGHT_X, column, header, turn_positions, turns  # noqa: E402
from coilgun.compare import COIL, CURRENT_A, SLUG, Z_START  # noqa: E402
from coilgun.models import MU0  # noqa: E402
from data import trajectory  # noqa: E402
from style import (  # noqa: E402
    ACCENT, ACCENT_DK, BG, COPPER, COPPER_DK, FAINT, FORCE, INK, MUTED, Slide, View, slug_body,
)

V = View(origin=(-2.95, -2.05), scale=50.0)
Z = np.linspace(-0.075, 0.075, 241)
ARROW = 0.075                        # arrow length per mT


def b_axis(z):
    """Closed-form B_z on the axis [mT]."""
    return COIL.bz_axis(np.asarray(z, float), CURRENT_A) * 1e3


def ring_sums():
    """Cumulative on-axis field [mT] of the first n turns, n = 0..300."""
    pos, _ = turn_positions()
    zp, rp = pos[:, :1], pos[:, 1:]
    rings = MU0 * CURRENT_A * rp ** 2 / (2 * (rp ** 2 + (Z - zp) ** 2) ** 1.5)
    return np.vstack([np.zeros(Z.size), np.cumsum(rings, axis=0)]) * 1e3


class FieldScene(Slide):
    def construct(self):
        self.next_slide(notes="Start with one turn. On the axis its field comes straight from Biot-Savart. "
                              "Then add the other 299.")
        header(self, 2, "Why the coil pulls")
        v = V

        # ---- 0. the field builds up turn by turn ------------------------------------
        axis = Line(v.p(-0.078), v.p(0.078), color=FAINT, stroke_width=1.5)
        top, bottom = turns(v, +1), turns(v, -1)
        for w in (*top, *bottom):
            w.set_fill(BG, 1).set_stroke(FAINT, 0.9)
        ax = Axes(x_range=[-0.075, 0.075, 0.025], y_range=[0, 25, 10], x_length=0.15 * v.scale, y_length=2.35,
                  tips=False, axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05),
                  y_axis_config=dict(include_ticks=False))
        ax.shift(np.array([v.origin[0], 0.0, 0]) - ax.c2p(0, 0))
        z_unit = MathTex("z", color=INK).scale(0.65).next_to(ax.c2p(0.075, 0), RIGHT, buff=0.12)
        y_lab = MathTex(r"B_z(z)", color=ACCENT_DK).scale(0.7).move_to(ax.c2p(-0.073, 23), aligned_edge=LEFT)
        self.play(Create(ax), FadeIn(z_unit), FadeIn(y_lab), Create(axis), FadeIn(top), FadeIn(bottom), run_time=1.0)

        sums = ring_sums()
        n = ValueTracker(0)

        def curve(b):
            return VMobject(stroke_color=ACCENT, stroke_width=4.5).set_points_smoothly(
                [ax.c2p(z, y) for z, y in zip(Z[::4], b[::4])])

        lit = [0]

        def light(_):
            k = int(round(n.get_value()))
            for i in range(lit[0], k):
                for w in (top[i], bottom[i]):
                    w.set_fill(COPPER, 1).set_stroke(COPPER_DK, 0.6)
            lit[0] = k

        top.add_updater(light)
        graph = always_redraw(lambda: curve(sums[int(round(n.get_value()))]))
        one = column(
            Tex("one turn (Biot--Savart)", color=MUTED).scale(0.65),
            MathTex(r"B_z = \frac{\mu_0 I\, r'^{\,2}}{2\left[r'^{\,2} + (z-z')^2\right]^{3/2}}").scale(0.8),
            top=2.35)

        def readout():
            k = int(round(n.get_value()))
            return VGroup(
                Tex(f"{k} turn" + ("" if k == 1 else "s"), color=COPPER_DK).scale(0.85),
                MathTex(rf"B_z(0) = {sums[k][Z.size // 2]:.2f}\ \mathrm{{mT}}", color=ACCENT_DK).scale(0.85),
            ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([RIGHT_X, 0.35, 0], aligned_edge=UL)

        count = always_redraw(readout)
        self.add(graph)
        n.set_value(1)
        self.play(FadeIn(one, shift=0.15 * UP), FadeIn(count), run_time=0.8)
        self.wait(0.6)
        self.play(n.animate.set_value(COIL.n_turns), run_time=4.0, rate_func=rate_functions.ease_in_quad)
        self.wait(0.2)
        for m in (top, graph, count):
            m.clear_updaters()

        # ---- 1. the closed form --------------------------------------------------------
        self.next_slide(notes="Treat the winding as a uniform sheet of current and the sum becomes an integral "
                              "with a closed form: equation 2 of our report. 21 millitesla at the centre.")
        closed = column(
            Tex("all turns, summed as an integral", color=MUTED).scale(0.65),
            MathTex(r"B_z(z) = K\left[g\!\left(z+\tfrac{\ell}{2}\right) - g\!\left(z-\tfrac{\ell}{2}\right)\right]")
            .scale(0.7),
            MathTex(r"K = \frac{\mu_0 N I}{2\ell\,(r_2-r_1)}").scale(0.7),
            MathTex(r"g(u) = u\,\ln\frac{r_2+\sqrt{r_2^2+u^2}}{r_1+\sqrt{r_1^2+u^2}}").scale(0.7),
            top=2.35, buff=0.26)
        peak = MathTex(rf"{b_axis(0):.1f}\ \mathrm{{mT}}", color=ACCENT_DK).scale(0.65)
        peak.next_to(ax.c2p(0, b_axis(0)), UR, buff=0.1)
        exact = curve(b_axis(Z))
        self.play(FadeOut(one), FadeOut(count), run_time=0.5)
        self.play(FadeIn(closed[0]), Write(closed[1]), ReplacementTransform(graph, exact), run_time=1.4)
        self.play(FadeIn(closed[2:], lag_ratio=0.3, shift=0.15 * UP), FadeIn(peak), run_time=0.9)

        # ---- 2. the slug is a magnet --------------------------------------------------
        self.next_slide(notes="The coil turns the slug into a magnet. Its two ends "
                              "are pulled, in opposite directions, but the front end sits in a stronger field. It wins.")
        zs = ValueTracker(Z_START * 1e3)                              # mm
        slug = slug_body(v, Z_START)
        half = SLUG.length / 2

        def arrow(start, length, color, width):
            if abs(length) < 0.04:
                return VMobject()
            return Arrow(start, start + RIGHT * length, buff=0, color=color, stroke_width=width,
                         tip_length=min(0.16, 0.6 * abs(length)), max_stroke_width_to_length_ratio=100,
                         max_tip_length_to_length_ratio=1)

        def poles():
            z = zs.get_value() * 1e-3
            g = VGroup()
            for s in (+1, -1):
                end = v.p(z + s * half)
                g.add(arrow(end, s * ARROW * float(b_axis(z + s * half)), ACCENT_DK, 4))
                foot = ax.c2p(z + s * half, float(b_axis(z + s * half)))
                g.add(DashedLine(end, foot, color=MUTED, stroke_width=1.3, dash_length=0.06),
                      Dot(foot, radius=0.06, color=ACCENT_DK))
            return g

        def net():
            z = zs.get_value() * 1e-3
            d = ARROW * 1.6 * float(b_axis(z + half) - b_axis(z - half))
            return arrow(v.p(z, 0.0065), d, FORCE, 8)

        pole_art, net_art = always_redraw(poles), always_redraw(net)
        slug.add_updater(lambda m: m.move_to(v.p(zs.get_value() * 1e-3)))
        force = column(
            Tex("both ends are pulled, but the front\\\\end sits in a stronger field", color=MUTED,
                tex_environment="flushleft").scale(0.65),
            MathTex(r"\vb{F} = (\vb{m}\cdot\nabla)\,\vb{B}").scale(0.85),
            MathTex(r"F_z = m_z\,\frac{\partial B_z}{\partial z}", color=FORCE).scale(0.95),
            Tex("(magnet strength) $\\times$ (slope of the field)", color=MUTED).scale(0.6),
            top=2.35, buff=0.3)
        self.play(FadeOut(closed), FadeOut(peak), FadeIn(slug), run_time=0.7)
        self.play(FadeIn(pole_art), FadeIn(force[0]), run_time=0.8)
        self.wait(0.4)
        self.play(FadeIn(net_art), Write(force[1]), run_time=1.0)
        self.play(Write(force[2]), run_time=1.0)
        self.play(FadeIn(force[3]), run_time=0.5)

        # ---- 3. riding through -------------------------------------------------------
        self.next_slide(notes="At the centre both ends feel the same field, so the force is zero. "
                              "Past the centre the back end wins and the coil pulls the slug back. That is suck-back.")

        def verdict(text, color):
            return Tex(text, color=color).scale(0.85).move_to([RIGHT_X, -1.55, 0], aligned_edge=LEFT)

        said = verdict("pulled in", FORCE)
        self.play(FadeIn(said), zs.animate.set_value(-10), run_time=1.6, rate_func=linear)
        self.play(zs.animate.set_value(0), run_time=1.0, rate_func=linear)
        zero = verdict("at the centre: no force", INK)
        self.play(FadeOut(said), FadeIn(zero), run_time=0.5)
        self.wait(0.5)
        back = verdict("past it: pulled back", FORCE)
        self.play(zs.animate.set_value(27.5), FadeOut(zero, run_time=0.4),
                  Succession(Wait(0.4), FadeIn(back, run_time=0.4)), run_time=2.4, rate_func=linear)

        # ---- 4. never switched off ------------------------------------------------------
        self.next_slide(auto_next=True)
        lesson = column(
            Tex("Leave the current on, and\\\\it just swings back and forth.", tex_environment="flushleft")
            .scale(0.8),
            Tex("So switch it off as the slug\\\\crosses the centre.", color=ACCENT_DK,
                tex_environment="flushleft").scale(0.8),
            top=-0.95, buff=0.35)
        self.play(FadeOut(back), FadeOut(force[3]), FadeIn(lesson[0]), run_time=0.6)

        # frictionless and symmetric about z = 0, so one quarter swing gives the whole motion
        z_of_t = trajectory(0.2)
        ts = np.linspace(0, 0.08, 1601)
        path = np.array([z_of_t(x) for x in ts])
        quarter = float(np.interp(0, path, ts))
        phase = ValueTracker(2.0)                                       # in quarter swings; 2 = far side

        def swing(q):
            q = q % 4
            q = min(q, 4 - q)                                          # out and back retrace the same path
            return float(np.interp(min(q, 2 - q) * quarter, ts, path)) * (1 if q <= 1 else -1)

        zs.add_updater(lambda m: m.set_value(swing(phase.get_value()) * 1e3))
        self.add(zs)
        self.next_slide(loop=True, notes="Nothing switches it off, so nothing lets it go. To launch the slug, "
                                         "cut the current as it crosses the centre. That is why pulse length matters.")
        self.play(phase.animate.set_value(6.0), run_time=6.0, rate_func=linear)

        self.next_slide(notes="Too short wastes the pull; too long gives the speed back.")
        self.play(phase.animate.set_value(7.0), run_time=1.5, rate_func=linear)
        zs.clear_updaters()
        self.play(FadeIn(lesson[1], shift=0.15 * UP), run_time=0.8)

        self.next_slide(auto_next=True)
        for m in (slug, pole_art, net_art):
            m.clear_updaters()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
