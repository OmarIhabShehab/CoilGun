"""Scene 1: title (design A: the field line).

Everything is to scale and computed:
  * the coil has its 300 turns in the real l x (r2 - r1) cross-section;
  * the field is the coil's exact B(r, z) (fieldlines.b_grid, checked against
    report eq. 2), and Manim's StreamLines integrates and draws it;
  * the title rule is one of those field lines, traced in the same field.

Storyboard:
  0. Axis; the coil winds itself turn by turn; the slug slides to the entry face;
     the current switches on and the field grows; one field line peels off and
     becomes the title rule. (Moves on by itself.)
  1. The field flows behind the title, looping until the click.
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403

from coilgun.compare import Z_START  # noqa: E402
from art import FLOW_PERIOD, coil_field_lines, turns  # noqa: E402
from style import (  # noqa: E402
    ACCENT, ACCENT_DK, BG, FAINT, INK, MUTED, Slide, View, slug_body,
)

TEAM = ("Youssef Mohamed", "Mohamed Tamer", "Omar Ihab", "Mazen Adel", "Mohammed Soliman")
VIEW = View(origin=(0.0, 1.55), scale=46.0)
Y_FADE = (-0.35, -0.95)              # the field fades out here, above the title


class TitleScene(Slide):
    def construct(self):
        random.seed(3)                                     # StreamLines picks random flow phases
        v = VIEW
        self.next_slide(auto_next=True)

        # ---- the axis, then the coil winds itself while the slug slides in -----------
        axis = Line(v.p(-0.156), v.p(0.156), color=FAINT, stroke_width=1.5)
        self.play(Create(axis), run_time=0.7)
        top, bottom = turns(v, +1), turns(v, -1)
        slug = slug_body(v, -0.165)
        self.play(LaggedStart(*[AnimationGroup(GrowFromCenter(a), GrowFromCenter(b)) for a, b in zip(top, bottom)],
                              lag_ratio=0.02, run_time=2.6),
                  Succession(Wait(1.6), slug.animate(run_time=1.3, rate_func=rate_functions.ease_out_cubic)
                             .move_to(v.p(Z_START))))

        # ---- the current switches on: the field grows out of the bore ---------------------
        lines = coil_field_lines(v)
        still = VGroup(*[ln.copy().set_stroke(ACCENT, width=1.8, opacity=0.45) for ln in lines.stream_lines])
        fade = Rectangle(width=14.6, height=Y_FADE[0] - Y_FADE[1], stroke_width=0)
        fade.set_fill([BG, BG], opacity=[1, 0]).set_sheen_direction(UP)
        fade.move_to([0, sum(Y_FADE) / 2, 0])
        below = Rectangle(width=14.6, height=4.0, stroke_width=0, fill_color=BG, fill_opacity=1)
        below.next_to(fade, DOWN, buff=-0.01)
        halves = VGroup()
        for ln in still:                                   # each line grows both ways from the coil centre
            pts = np.array(ln.get_anchors())[::2]
            mid = int(np.argmin(np.abs(pts[:, 0])))
            for part in (pts[mid:], pts[mid::-1]):
                halves.add(VMobject().set_points_smoothly(part).match_style(ln))
        front = [fade, below, axis, top, bottom, slug]
        for m in (fade, below):
            m.set_z_index(2)
        for m in (axis, top, bottom):
            m.set_z_index(3)
        slug.set_z_index(4)
        self.add(halves, *front)
        self.play(*[Create(h) for h in halves], run_time=1.5,
                  rate_func=rate_functions.ease_out_cubic)
        self.remove(*halves, halves)
        lines.set_stroke(ACCENT_DK, width=2.4)
        lines.set_z_index(1)
        lines.start_animation(warm_up=True, flow_speed=1, time_width=0.35)
        self.add(still, lines, *front)

        # ---- one field line peels off and becomes the title rule -------------------------
        title = Tex(r"Coil Gun", color=INK).scale(1.9).move_to([0, -1.5, 0])
        rule = Line(LEFT * 3.1, RIGHT * 3.1, color=ACCENT, stroke_width=5).next_to(title, DOWN, buff=0.2).set_z_index(5)
        sub = Tex(r"How fast does the slug leave? Hardware against two models, CST and a PINN", color=MUTED).scale(0.62)
        sub.next_to(rule, DOWN, buff=0.25)
        team = VGroup(*[Tex(n, color=INK).scale(0.5) for n in TEAM]).arrange(RIGHT, buff=0.45)
        team.next_to(sub, DOWN, buff=0.3)
        inst = Tex(r"Instructor: Dr Tamer Ashour Ali", color=MUTED).scale(0.55).next_to(team, DOWN, buff=0.2)
        course = Tex(r"CIE 328 \quad$\cdot$\quad Topic C3, Team C3-3 \quad$\cdot$\quad Fall 2026",
                     color=MUTED).scale(0.5).next_to(inst, DOWN, buff=0.16)

        peel = still[4].copy().set_stroke(ACCENT, width=5, opacity=1)       # a line just below the axis
        peel.set_z_index(5)
        self.play(Create(peel), run_time=1.2)
        self.play(Transform(peel, rule), run_time=1.3, rate_func=rate_functions.ease_in_out_cubic)
        VGroup(title, sub, team, inst, course).set_z_index(5)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(sub, shift=0.2 * UP), run_time=0.8)
        self.play(LaggedStart(FadeIn(team, shift=0.15 * UP), FadeIn(inst), FadeIn(course), lag_ratio=0.3),
                  run_time=1.2)
        self.wait(0.5)

        # ---- the field keeps flowing; one full period, so the loop has no jump ---------------
        self.next_slide(loop=True, notes="Welcome. This is the real field of our coil at 4 A, drawn to scale.")
        self.wait(FLOW_PERIOD)

        self.next_slide(auto_next=True)
        lines.clear_updaters()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
