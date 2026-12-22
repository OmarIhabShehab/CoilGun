"""Scene 2: the hardware.

Storyboard (one click each):
  0. The coil, to scale, with its dimensions.
  1. The slug at its starting position, with its dimensions, mass and mu_r.
  2. One launch (Model II trajectory, T = 45 ms) in step with its current pulse.
  3. The six pulse lengths we fired.
  4. The question the talk answers.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403

from art import coil_field_lines, dimension, header, turns  # noqa: E402
from coilgun.compare import COIL, CURRENT_A, MU_R, SLUG, Z_START  # noqa: E402
from data import measured, trajectory  # noqa: E402
from style import ACCENT, ACCENT_DK, BG, FAINT, INK, MUTED, Slide, View, slug_body  # noqa: E402

BIG = View(origin=(-2.2, -0.75), scale=72.0)
WIDE = View(origin=(0.0, 1.05), scale=36.0)
PULSE_MS = 45
SLOW = 20.0                          # ms of launch per second of video


def mm(x):
    return rf"{x * 1e3:g}\ \mathrm{{mm}}"


def fact(symbol, value, words):
    """One row of the fact list: symbol = value, then what it is."""
    return VGroup(MathTex(rf"{symbol} = {value}").scale(0.8), Tex(words, color=MUTED, tex_environment="flushleft").scale(0.55))


def facts(rows, top):
    g = VGroup(*[fact(*r).arrange(DOWN, buff=0.1, aligned_edge=LEFT) for r in rows])
    return g.arrange(DOWN, buff=0.38, aligned_edge=LEFT).move_to(top, aligned_edge=UL)


class SetupScene(Slide):
    def construct(self):
        random.seed(3)
        self.next_slide(notes="Our coil, drawn to scale: 300 turns, 55 mm long, 4 A.")          # next_slide() describes the slide it starts
        header(self, 1, "The setup")

        # ---- 0. the coil -----------------------------------------------------------
        v, half = BIG, COIL.length / 2
        axis = DashedLine(v.p(-0.05), v.p(0.05), color=FAINT, stroke_width=1.8, dash_length=0.09)
        top, bottom = turns(v, +1), turns(v, -1)
        self.play(Create(axis), LaggedStart(*[AnimationGroup(GrowFromCenter(a), GrowFromCenter(b))
                                              for a, b in zip(top, bottom)], lag_ratio=0.02), run_time=1.6)
        x1, x2 = half + 0.0045, half + 0.0155
        dims = VGroup(
            dimension(v.p(-half, COIL.r2 + 0.004), v.p(half, COIL.r2 + 0.004), rf"\ell = {mm(COIL.length)}", UP),
            dimension(v.p(x1, 0), v.p(x1, COIL.r1), r"r_1", RIGHT),
            dimension(v.p(x2, 0), v.p(x2, COIL.r2), r"r_2", RIGHT),
        )
        coil_facts = facts([
            ("N", COIL.n_turns, "turns of copper wire"),
            ("I", rf"{CURRENT_A:g}\ \mathrm{{A}}", "through every turn"),
            ("r_1", mm(COIL.r1), "inner radius"),
            ("r_2", mm(COIL.r2), "outer radius"),
        ], [3.0, 2.1, 0])
        self.play(LaggedStart(*[FadeIn(d) for d in dims], lag_ratio=0.3), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(f, shift=0.15 * UP) for f in coil_facts], lag_ratio=0.25), run_time=1.2)
        self.next_slide(notes="The slug is a piece of a nail. It starts with its centre right at the entry face, "
                              "barely held. mu_r = 500 is an average over steels, not a measurement.")

        # ---- 1. the slug -----------------------------------------------------------
        slug = slug_body(v, Z_START - 0.05)
        self.play(FadeOut(dims), FadeOut(coil_facts), run_time=0.6)
        self.play(FadeIn(slug, run_time=0.3),
                  slug.animate(run_time=1.1, rate_func=rate_functions.ease_out_cubic).move_to(v.p(Z_START)))
        z0, z1 = Z_START - SLUG.length / 2, Z_START + SLUG.length / 2
        face = DashedLine(v.p(Z_START, COIL.r1 - 0.001), v.p(Z_START, SLUG.radius), color=ACCENT_DK,
                          stroke_width=2, dash_length=0.08)
        slug_dims = VGroup(
            dimension(v.p(z0, -0.0055), v.p(z1, -0.0055), rf"L = {mm(SLUG.length)}", DOWN),
            MathTex(rf"2a = {mm(2 * SLUG.radius)}").scale(0.6).next_to(slug, LEFT, buff=0.15)
            .add_background_rectangle(color=BG, opacity=1, buff=0.05),
            MathTex(r"z_s = -\ell/2", color=ACCENT_DK).scale(0.6).move_to(v.p(Z_START + 0.002, 0.009),
                                                                          aligned_edge=LEFT),
        )
        slug_facts = facts([
            ("m", rf"{SLUG.mass * 1e3:g}\ \mathrm{{g}}", "cut from a nail"),
            (r"\mu_r", f"{MU_R:g}", r"an average over common steels,\\not measured"),
            ("z_s(0)", r"-\ell/2", r"starts at rest, centred on\\the entry face"),
        ], [3.0, 1.8, 0])
        self.play(Create(face), LaggedStart(*[FadeIn(d) for d in slug_dims], lag_ratio=0.3), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(f, shift=0.15 * UP) for f in slug_facts], lag_ratio=0.25), run_time=1.2)
        self.next_slide(notes="A MOSFET switches 4 A on for a time T, then off. We treat it as an ideal pulse. "
                              "While the current is on the coil pulls the slug; afterwards it coasts out.")

        # ---- 2. one launch, in step with its pulse -----------------------------------
        w = WIDE
        axis2 = Line([-7.2, w.origin[1], 0], [7.2, w.origin[1], 0], color=FAINT, stroke_width=1.5)
        top2, bottom2, slug2 = turns(w, +1), turns(w, -1), slug_body(w, Z_START)
        self.play(FadeOut(slug_dims), FadeOut(face), FadeOut(slug_facts), run_time=0.6)
        self.play(ReplacementTransform(VGroup(top, bottom), VGroup(top2, bottom2)),
                  ReplacementTransform(axis, axis2), ReplacementTransform(slug, slug2), run_time=1.0)

        ax = Axes(x_range=[0, 80, 10], y_range=[0, 5, 4], x_length=9.6, y_length=1.75, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05)).move_to([0, -2.2, 0])
        ax_labels = VGroup(
            MathTex(r"I", color=INK).scale(0.7).next_to(ax.c2p(0, 5), UP, buff=0.08),
            MathTex(rf"{CURRENT_A:g}\ \mathrm{{A}}", color=INK).scale(0.6).next_to(ax.c2p(0, 4), LEFT, buff=0.15),
            MathTex(r"t", color=INK).scale(0.7).next_to(ax.c2p(80, 0), RIGHT, buff=0.12),
        )
        self.play(Create(ax), FadeIn(ax_labels), run_time=0.8)

        t = ValueTracker(0.0)                                       # ms
        z_of_t = trajectory(PULSE_MS * 1e-3)
        slug2.add_updater(lambda m: m.move_to(w.p(z_of_t(t.get_value() * 1e-3))))

        def trace(now, T):
            pts = [ax.c2p(0, 0), ax.c2p(0, 4), ax.c2p(min(now, T), 4)]
            if now > T:
                pts += [ax.c2p(T, 0), ax.c2p(min(now, 80), 0)]
            return VMobject(color=ACCENT_DK, stroke_width=4).set_points_as_corners(pts)

        pulse = always_redraw(lambda: trace(t.get_value(), PULSE_MS))
        lines = coil_field_lines(w, n=5, r_max=0.047, x_max=7.3)
        still = VGroup(*[ln.copy().set_stroke(ACCENT, width=1.8, opacity=0.5) for ln in lines.stream_lines])
        lines.set_stroke(ACCENT_DK, width=2.4).set_z_index(1)
        still.set_z_index(1)
        for m in (axis2, top2, bottom2):
            m.set_z_index(3)
        slug2.set_z_index(4)
        lines.start_animation(warm_up=False, flow_speed=1.6, time_width=0.35)
        self.add(lines, pulse)
        self.play(FadeIn(still, run_time=0.25),
                  t.animate(run_time=PULSE_MS / SLOW, rate_func=linear).set_value(PULSE_MS))
        lines.clear_updaters()
        self.play(FadeOut(still), FadeOut(lines),
                  t.animate.set_value(PULSE_MS + 0.3 * SLOW), run_time=0.3, rate_func=linear)
        t_out = 118                                                # ms; the slug is well clear of the coil
        self.play(t.animate.set_value(t_out), run_time=(t_out - t.get_value()) / SLOW, rate_func=linear)
        slug2.clear_updaters()
        dT = dimension(ax.c2p(0.6, 1.7), ax.c2p(PULSE_MS - 0.6, 1.7), rf"T = {PULSE_MS}\ \mathrm{{ms}}", UP, scale=0.7)
        self.play(FadeIn(dT), FadeOut(slug2, shift=0.8 * RIGHT), run_time=0.6)
        self.next_slide(notes="Six launches: 35 to 60 ms in steps of 5.")

        # ---- 3. the six pulses ------------------------------------------------------
        T_ms = measured()[0] * 1e3
        pulse.clear_updaters()
        slug3 = slug_body(w, Z_START).set_z_index(4)
        T = ValueTracker(PULSE_MS)
        edge = always_redraw(lambda: trace(80, T.get_value()))
        self.remove(pulse)
        self.add(edge)
        self.play(FadeOut(dT), FadeIn(slug3), T.animate.set_value(T_ms[0]), run_time=0.8)
        marks = VGroup()
        for i, Ti in enumerate(T_ms):
            if i:
                self.play(T.animate.set_value(Ti), run_time=0.35)
            mark = VGroup(Line(ax.c2p(Ti, 0), ax.c2p(Ti, 4), color=ACCENT, stroke_width=3),
                          MathTex(f"{Ti:.0f}").scale(0.55).next_to(ax.c2p(Ti, 0), DOWN, buff=0.12))
            marks.add(mark)
            self.play(FadeIn(mark), run_time=0.15)
        unit = Tex(r"$T$ [ms]", color=INK).scale(0.6).next_to(marks[-1][1], RIGHT, buff=0.3)
        self.play(FadeIn(unit), run_time=0.4)

        edge.clear_updaters()
        # ---- 4. the question ------------------------------------------------------
        self.next_slide(notes="Measure it, model it, compare. That is the whole project.")
        self.play(FadeOut(VGroup(ax, ax_labels, edge, marks, unit)), run_time=0.7)
        q = Tex(r"Can we predict how fast the slug leaves?").scale(1.15).move_to([0, -1.7, 0])
        rule = Line(q.get_corner(DL) + 0.22 * DOWN, q.get_corner(DR) + 0.22 * DOWN, color=ACCENT, stroke_width=4)
        self.play(Write(q), Create(rule), run_time=1.5)

        self.next_slide(auto_next=True)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
