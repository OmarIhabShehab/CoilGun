"""Scene 8: limits, lab credits, thank you.

Storyboard (one click each):
  What was assumed against what is real / the lab credits / the fine print /
  thank you, with the coil's field flowing until the talk is closed.
"""
import random
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403

from art import FLOW_PERIOD, caption, coil_field_lines, header, turns  # noqa: E402
from coilgun.compare import COIL, CURRENT_A, MU_R, Z_START  # noqa: E402
from coilgun.measure import CAPTURE_FPS  # noqa: E402
from data import measured  # noqa: E402
from style import ACCENT, ACCENT_DK, BG, COPPER, FAINT, INK, MUTED, Slide, View, slug_body  # noqa: E402

WORDS = {6: "six"}


def on_line(text, x, y, scale, color=INK, edge=LEFT):
    """Text with its baseline at height y, so that words of a row line up whatever their letters."""
    t = Tex("x", text, color=color).scale(scale)
    words = t[1]
    words.shift([x - words.get_edge_center(edge)[0], y - t[0].get_bottom()[1], 0])
    return words


class CloseScene(Slide):
    def construct(self):
        shots = len(measured()[0])

        # ---- what we simplified --------------------------------------------------------------
        self.next_slide(notes="Before the credits, what we simplified. The coil is really a square with large rounded corners. The "
                              "current cannot switch instantly. There is some friction. And 500 is an average for steel; we did not "
                              "measure this nail.")
        head = header(self, 7, "What we simplified")
        rows = [("a round coil", "a square with large rounded corners"),
                ("instant switching", "the current needs time to rise and fall"),
                ("no friction", "the video shows the slug slowing down"),
                (rf"$\mu_r = {MU_R:.0f}$", "an average for steel, not measured")]
        top = VGroup(on_line("we assumed", -5.6, 1.8, 0.7, MUTED),
                     on_line("in reality", -1.2, 1.8, 0.7, MUTED))
        rule = Line([-5.6, 1.55, 0], [6.2, 1.55, 0], color=FAINT, stroke_width=2)
        table = VGroup()
        for i, (left, right) in enumerate(rows):
            y = 0.95 - 0.85 * i
            table.add(VGroup(on_line(left, -5.6, y - 0.1, 0.8),
                             on_line(right, -1.2, y - 0.1, 0.8, ACCENT_DK)))
        # the two coil outlines, on the first row
        circle = Circle(radius=0.27, color=COPPER, stroke_width=5).move_to([-2.4, 0.95, 0])
        square = RoundedRectangle(corner_radius=0.17, width=0.54, height=0.54, color=COPPER, stroke_width=5).move_to([5.9, 0.95, 0])
        table[0].add(circle, square)
        self.play(FadeIn(top), Create(rule), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP) for r in table], lag_ratio=0.6), run_time=3.2)

        # ---- credits ------------------------------------------------------------------------------
        self.next_slide(notes="Let them read. No need to say anything.")
        title = Tex("Lab credits", color=INK).scale(0.95).move_to(head[1], aligned_edge=LEFT)
        self.play(FadeOut(VGroup(top, rule, table)), FadeOut(head[1]), FadeIn(title), run_time=0.8)
        cast = [("Starring", "The slug"),
                ("Stunts", f"The slug ({WORDS.get(shots, shots)} launches, no stunt double)"),
                ("Coil", f"{COIL.n_turns} turns, {CURRENT_A:g} amps, no complaints"),
                ("Camera", f"One phone, {CAPTURE_FPS:.0f} frames per second"),
                ("Runway", "A protein bar (owner unknown)"),
                ("Second opinion", "CST"),
                ("Apprentice", "A neural network (passed the exam)"),
                ("As themselves", "Hankel and Galerkin"),
                ("Special effects", "Maxwell's equations")]
        credits = VGroup()
        for i, (role, who) in enumerate(cast):
            y = 2.25 - 0.56 * i
            credits.add(VGroup(on_line(role, -1.9, y - 0.1, 0.7, MUTED, RIGHT),
                               on_line(who, -1.4, y - 0.1, 0.8)))
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP) for r in credits], lag_ratio=0.6), run_time=4.5)

        self.next_slide(notes="Wait for the laugh, then click.")
        fine = caption("No slugs were harmed. The protein bar is still waiting for its owner.", ACCENT_DK)
        self.play(FadeIn(fine, shift=0.2 * UP), run_time=0.9)

        # ---- thank you --------------------------------------------------------------------------------
        self.next_slide(auto_next=True, notes="Thank you. Questions?")
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
        random.seed(3)                                     # StreamLines picks random flow phases
        v = View(origin=(0.0, 1.55), scale=46.0)              # as on the title slide
        lines = coil_field_lines(v)
        still = VGroup(*[ln.copy().set_stroke(ACCENT, width=1.8, opacity=0.45) for ln in lines.stream_lines])
        fade = Rectangle(width=14.6, height=0.6, stroke_width=0).set_fill([BG, BG], opacity=[1, 0]).set_sheen_direction(UP)
        fade.move_to([0, -0.65, 0]).set_z_index(2)
        below = Rectangle(width=14.6, height=4.0, stroke_width=0, fill_color=BG, fill_opacity=1).next_to(fade, DOWN, buff=-0.01)
        below.set_z_index(2)
        coil = VGroup(Line(v.p(-0.156), v.p(0.156), color=FAINT, stroke_width=1.5), turns(v, +1), turns(v, -1)).set_z_index(3)
        slug = slug_body(v, Z_START).set_z_index(4)
        thanks = Tex("Thank you", color=INK).scale(1.9).move_to([0, -1.5, 0]).set_z_index(5)
        bar = Line(LEFT * 3.1, RIGHT * 3.1, color=ACCENT, stroke_width=5).next_to(thanks, DOWN, buff=0.2).set_z_index(5)
        ask = Tex("Questions?", color=MUTED).scale(1.0).next_to(bar, DOWN, buff=0.3).set_z_index(5)
        self.add(fade, below)
        self.play(FadeIn(coil), FadeIn(slug), FadeIn(still), run_time=0.9)
        self.play(Write(thanks), Create(bar), run_time=1.6)
        self.play(FadeIn(ask, shift=0.2 * UP), run_time=0.8)
        lines.set_stroke(ACCENT_DK, width=2.4)
        lines.set_z_index(1)
        lines.start_animation(warm_up=True, flow_speed=1, time_width=0.35)
        self.add(lines, fade, below, coil, slug, thanks, bar, ask)
        self.wait(FLOW_PERIOD)

        self.next_slide(loop=True, notes="Thank you. Questions?")        # one full period, so the loop has no jump
        self.wait(FLOW_PERIOD)
