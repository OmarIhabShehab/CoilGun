"""Scene 7: the models against the six measured speeds.

Storyboard (one click each):
  The measured points / one click per model, with its mean error;
  before the PINN: what the network does / its force law / its training coils from CST / from Model II /
  why there is a best pulse / the error of every shot / the answer to the opening question.

To add a prediction, append a line to `predictions()`.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403

from art import caption, header, speed_plot  # noqa: E402
from coilgun.compare import COIL  # noqa: E402
from data import cst_speeds, curves, measured, pinn_designs, pinn_speeds  # noqa: E402
from style import ACCENT, ACCENT_DK, BG, CST, FAINT, FORCE, INK, MODEL1, MODEL2, MUTED, PINN, Slide  # noqa: E402


def predictions():
    """name, colour, curve (T [ms], u), u at the six pulses, caption (gets the mean error in %), speaker note."""
    c = curves()
    T = c["T"] * 1e3
    cst_curve, cst_at = cst_speeds()
    pinn_curve, pinn_at = pinn_speeds()
    gap = np.ceil(100 * np.max(np.abs(cst_at / c["u2"] - 1)))        # rounded up: the CST force is read off a plot
    return [
        ("Model I", MODEL1, (T, c["u1_curve"]), c["u1"], "Model I is too slow every time: {:.0f}\\% off on average.",
         "Model I first. Every point is above the curve. One average for the whole slug makes the magnet too weak."),
        ("Model II", MODEL2, (T, c["u2_curve"]), c["u2"], "Model II is only {:.1f}\\% off on average, and nothing was fitted.",
         "Now Model II. It goes through the points. We did not tune anything: only the dimensions, the current, "
         "the mass and a textbook average for mu_r."),
        ("CST", CST, (T, cst_curve), cst_at, rf"CST, a field simulator, agrees with Model II to within {gap:.0f}\%.",
         "And a second opinion. CST is commercial software that solves the magnetic field on a mesh of tiny tetrahedra: a completely "
         "different method. Same coil, same slug. Its force gives the dashed curve, right on top of Model II."),
        ("PINN", PINN, (T, pinn_curve), pinn_at, "The network has never seen our coil, and is {:.1f}\\% off on average.",
         "Now the exam: our coil, which was in neither data set. The dots are the network. It lands on the same curve. "
         "To be fair, it learned this region from Model II, so this shows that it learned well, not that Model II is right."),
    ]


def network():
    """The network, 9 inputs -> 40 -> 40 -> 1, drawn with fewer neurons: (edges, neurons, inputs, sizes, output)."""
    xs, counts = (-3.0, -1.0, 1.0, 3.0), (4, 7, 7, 1)
    layers = [VGroup(*[Circle(0.15, stroke_color=ACCENT_DK, stroke_width=2, fill_color=BG, fill_opacity=1)
                       .move_to([x, 0.35 + 0.58 * (i - (n - 1) / 2), 0]) for i in range(n)]) for x, n in zip(xs, counts)]
    layers[0].arrange(DOWN, buff=0.62).move_to([xs[0], 0.35, 0])
    edges = VGroup(*[VGroup(*[Line(a.get_center(), b.get_center(), color=ACCENT, stroke_width=1.1, stroke_opacity=0.45) for a in p for b in q])
                     for p, q in zip(layers, layers[1:])])
    words = ["slug position $z_s$", "slug size $a,\\ L$", r"coil size $r_1,\ r_2,\ \ell$", r"permeability $\mu_r$"]
    inputs = VGroup(*[Tex(w).scale(0.7).next_to(c, LEFT, buff=0.25) for w, c in zip(words, layers[0])])
    sizes = VGroup(*[Tex("40 neurons", color=MUTED).scale(0.55).next_to(l, DOWN, buff=0.2) for l in layers[1:3]])
    out = VGroup(Tex("energy"), MathTex("W(z_s)")).arrange(DOWN, buff=0.12).scale(0.8).next_to(layers[3], RIGHT, buff=0.3)
    return edges, VGroup(*layers), inputs, sizes, out


def design_map():
    """Coil length against inner radius of the training designs: (axes, frame, CST dots, Model II dots, our coil)."""
    ax = Axes(x_range=[0, 80, 20], y_range=[0, 22, 5], x_length=8.6, y_length=4.2, tips=False,
              axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05)).move_to([0.3, 0.1, 0])
    nums = VGroup(*[MathTex(str(v)).scale(0.6).next_to(ax.c2p(v, 0), DOWN, buff=0.14) for v in range(0, 81, 20)],
                  *[MathTex(str(v)).scale(0.6).next_to(ax.c2p(0, v), LEFT, buff=0.14) for v in range(5, 21, 5)])
    names = VGroup(Tex(r"coil length $\ell$ (mm)", color=MUTED).scale(0.65).next_to(ax.c2p(40, 0), DOWN, buff=0.5),
                   Tex(r"inner radius $r_1$ (mm)", color=MUTED).scale(0.65).rotate(PI / 2).next_to(ax.c2p(0, 11), LEFT, buff=0.65))
    dots = [VGroup(*[Dot(ax.c2p(*p), radius=0.05, color=c, fill_opacity=0.8) for p in d]) for d, c in zip(pinn_designs(), (CST, MODEL2))]
    here = ax.c2p(COIL.length * 1e3, COIL.r1 * 1e3)
    name = Tex("our coil", color=PINN).scale(0.75).next_to(here, UP, buff=0.27)
    ours = VGroup(Circle(0.17, color=PINN, stroke_width=4, fill_color=BG, fill_opacity=1).move_to(here), Dot(here, radius=0.06, color=PINN),
                  BackgroundRectangle(name, color=BG, fill_opacity=0.9, buff=0.05), name).set_z_index(2)
    return ax, VGroup(ax, nums, names), *dots, ours


class ResultsScene(Slide):
    def construct(self):
        pulses, u, err = measured()
        models = predictions()

        self.next_slide(notes="Back to our six measured speeds.")
        header(self, 6, "Which model is right?")
        ax, frame, shots = speed_plot(pulses, u, err, values=False)
        text = caption("Six launches, six measured speeds.")
        self.play(FadeIn(frame), FadeIn(shots), FadeIn(text), run_time=0.9)

        # ---- one click per model -------------------------------------------------------
        drawn = VGroup()
        for name, colour, (T, uT), at, words, note in models:
            if name == "PINN":
                plot = VGroup(frame, drawn, shots)
                self.introduce_network(VGroup(plot, text))
                self.next_slide(notes=note)
                self.play(FadeOut(self.aside), FadeIn(plot), run_time=0.8)
                text = VGroup()
            else:
                self.next_slide(notes=note)
            new = caption(words.format(100 * np.mean(np.abs(at - u) / u)), colour)
            keep = (T >= 30) & (T <= 65)
            line = VMobject(stroke_color=colour, stroke_width=5).set_points_smoothly([ax.c2p(a, b) for a, b in zip(T[keep], uT[keep])])
            if name == "CST":                                  # dashed: it hides Model II otherwise
                line = DashedVMobject(line.set_stroke(width=6), num_dashes=36, dashed_ratio=0.5)
            if name == "PINN":                                 # dots: the network evaluated at separate pulses
                line = VGroup(*[Circle(0.055, stroke_color=colour, stroke_width=3, fill_color=BG, fill_opacity=1)
                                .move_to(ax.c2p(t, np.interp(t, T, uT))) for t in np.arange(31, 65, 1.5)])
            label = Tex(name, color=colour).scale(0.75)
            at_T, side = {"CST": (31.6, UP), "PINN": (47.4, UP)}.get(name, (33.3, DOWN))
            label.next_to(ax.c2p(at_T, np.interp(at_T, T, uT)), side, buff=0.3)
            if name == "PINN":
                self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in line], lag_ratio=0.25), run_time=2.4)
            else:
                self.play(Create(line), run_time=2.0, rate_func=linear)
            self.bring_to_front(shots)
            self.play(FadeIn(label), FadeOut(text), FadeIn(new), run_time=0.8)
            drawn.add(VGroup(line, label))
            text = new

        # ---- the best pulse ---------------------------------------------------------------
        self.next_slide(notes="And this is why there is a best pulse. Switch off too early and the pull is cut short. Switch off too late and the "
                              "coil pulls the slug back. The best moment is when the slug crosses the centre.")
        best_t, best_u = curves()["best2"]
        x = best_t * 1e3
        mark = DashedLine(ax.c2p(x, 0), ax.c2p(x, best_u), color=MODEL2, stroke_width=2.5, dash_length=0.1)
        tag = Tex(f"{x:.0f} ms", color=MODEL2).scale(0.8).next_to(ax.c2p(x, 0.42), RIGHT, buff=0.15)
        early = VGroup(Tex("too short:\\\\still being pulled in", color=MUTED).scale(0.65).move_to(ax.c2p(38, 0.3)))
        late = VGroup(Tex("too long:\\\\pulled back", color=MUTED).scale(0.65).move_to(ax.c2p(57, 0.3)))
        new = caption("The best pulse ends as the slug crosses the centre.", ACCENT_DK)
        self.play(Create(mark), FadeIn(tag), FadeOut(text), FadeIn(new), run_time=1.2)
        self.play(FadeIn(early), run_time=0.8)
        self.play(FadeIn(late), run_time=0.8)
        text = new

        # ---- shot by shot --------------------------------------------------------------------
        self.next_slide(notes="Shot by shot. Model II is within five percent on four shots. The 40 and 55 millisecond shots came out about ten "
                              "percent faster than predicted while their neighbours agree. CST and the network miss the same two shots by the "
                              "same amount, so that looks like scatter between shots. With one shot per pulse we cannot prove it.")
        self.play(FadeOut(VGroup(frame, shots, drawn, mark, tag, early, late, text)), run_time=0.7)
        low = -40
        bx = Axes(x_range=[0, 6, 1], y_range=[low, 10, 10], x_length=10.2, y_length=4.4, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, include_ticks=False), x_axis_config=dict(stroke_opacity=0))
        bx.move_to([0.45, -0.1, 0])
        grid = VGroup(*[Line(bx.c2p(0, k), bx.c2p(6, k), color=INK if k == 0 else FAINT, stroke_width=2 if k == 0 else 1.2)
                        for k in range(low, 11, 10)])
        nums = VGroup(*[MathTex(rf"{k:+d}\%" if k else r"0\%").scale(0.55).next_to(bx.c2p(0, k), LEFT, buff=0.12) for k in range(low, 11, 10)])
        names = VGroup(*[Tex(f"{T * 1e3:.0f} ms").scale(0.65).move_to(bx.c2p(i + 0.5, 10) + 0.28 * UP) for i, T in enumerate(pulses)])
        w = 0.92 / len(models)
        groups = VGroup()
        for m, (name, colour, _, at, _, _) in enumerate(models):
            bars = VGroup()
            for i, d in enumerate(100 * (at - u) / u):
                xc = i + 0.5 + (m - (len(models) - 1) / 2) * w
                a, b = bx.c2p(xc - 0.46 * w, 0), bx.c2p(xc + 0.46 * w, d)
                bar = Rectangle(width=b[0] - a[0], height=abs(b[1] - a[1]), stroke_width=0, fill_color=colour, fill_opacity=0.9)
                bar.move_to([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0])
                val = MathTex(f"{d:+.0f}" if abs(d) >= 0.5 else "0", color=INK).scale(0.38).next_to(bar, UP if d > 0 else DOWN, buff=0.08)
                bars.add(VGroup(bar, val))
            groups.add(bars)
        legend = VGroup(*[VGroup(Square(0.2, stroke_width=0, fill_color=col, fill_opacity=0.9), Tex(name, color=INK).scale(0.65)).arrange(RIGHT, buff=0.12)
                          for name, col, *_ in models]).arrange(RIGHT, buff=0.5).move_to([0.45, -2.55, 0])
        text = caption("Error of each prediction, shot by shot")
        self.play(FadeIn(grid), FadeIn(nums), FadeIn(names), FadeIn(legend), FadeIn(text), run_time=0.8)
        for bars in groups:
            self.play(LaggedStart(*[GrowFromEdge(b[0], UP if b[0].get_y() < bx.c2p(0, 0)[1] else DOWN) for b in bars], lag_ratio=0.15), run_time=1.3)
            self.play(*[FadeIn(b[1]) for b in bars], run_time=0.4)

        # ---- the answer ---------------------------------------------------------------------------
        self.next_slide(notes="Which brings us back to the question from the beginning.")
        self.play(FadeOut(VGroup(grid, nums, names, groups, legend, text)), run_time=0.7)
        off = np.mean(np.abs(models[1][3] - u) / u) * 100
        question = Tex("Can we predict how fast the slug leaves?").scale(1.05).move_to([0, 0.9, 0])
        answer = Tex(rf"Yes, to about {off:.1f}\% on average.", color=ACCENT_DK).scale(1.35).move_to([0, -0.3, 0])
        price = Tex("But only if every part of the slug gets its own magnetization.", color=MUTED).scale(0.8).move_to([0, -1.5, 0])
        self.play(Write(question), run_time=1.4)
        self.wait(0.6)
        self.play(FadeIn(answer, shift=0.2 * UP), run_time=0.8)
        self.wait(0.4)
        self.play(FadeIn(price), run_time=0.8)

        self.next_slide(auto_next=True)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)

    def introduce_network(self, before):
        """Four clicks on what the network is; leaves everything it drew in self.aside."""
        self.next_slide(notes="One more prediction, and this one is a neural network. We tell it where the slug is and what the coil and slug look "
                              "like. It answers with one number: the magnetic energy.")
        edges, neurons, inputs, sizes, out = network()
        text = caption("A neural network learns the magnetic energy.", PINN)
        self.play(FadeOut(before), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(i, shift=0.2 * RIGHT) for i in inputs], lag_ratio=0.3), FadeIn(neurons[0]), run_time=1.4)
        for e, n in zip(edges, neurons[1:]):
            self.play(Create(e.set_z_index(-1), lag_ratio=0), run_time=0.7)
            self.play(FadeIn(n), run_time=0.3)
        self.play(FadeIn(sizes), FadeIn(out), FadeIn(text), run_time=0.8)
        for e in edges:                                        # one evaluation runs through
            self.play(*[ShowPassingFlash(l.copy().set_stroke(PINN, 2.5, 0.9).set_z_index(-1), time_width=0.5) for l in e], run_time=0.7)
        self.play(Indicate(out, color=PINN, scale_factor=1.12), run_time=0.8)

        self.next_slide(notes="This is the physics in it. We never ask for the force separately. The force has to be the slope of the energy, "
                              "so the two can never disagree. That is why it is called physics-informed.")
        law = MathTex(r"F_z", "=", r"\frac{\dd W}{\dd z_s}").scale(1.0)
        law[0].set_color(FORCE)
        law.next_to(out, DOWN, buff=0.75)
        arrow = Arrow(out.get_bottom(), law.get_top(), buff=0.12, color=MUTED, stroke_width=3, tip_length=0.16)
        new = caption("The physics: the force must be the slope of that energy.", PINN)
        self.play(GrowArrow(arrow), run_time=0.7)
        self.play(Write(law), FadeOut(text), FadeIn(new), run_time=1.2)
        text = new

        cst, model2 = pinn_designs()
        self.next_slide(notes="Each dot is one coil it learns from. These are CST simulations of small, tight coils. Ours is far outside, and a network "
                              "can only be trusted where it has seen examples.")
        ax, frame, d_cst, d_m2, ours = design_map()
        new = caption(f"It learns from {len(cst)} coils simulated in CST, all smaller than ours,", CST)
        self.play(FadeOut(VGroup(edges, neurons, inputs, sizes, out, law, arrow, text)), run_time=0.7)
        self.play(FadeIn(frame), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(d, scale=0.4) for d in d_cst], lag_ratio=0.04), FadeIn(new), run_time=1.8)
        self.play(FadeIn(ours), run_time=0.7)
        text = new

        self.next_slide(notes="The coils computed with Model II cover the region around ours. Our own coil is left out on purpose, so it can be the exam.")
        new = caption(f"and from {len(model2)} coils computed with Model II. Ours is kept out.", MODEL2)
        self.play(LaggedStart(*[FadeIn(d, scale=0.4) for d in d_m2], lag_ratio=0.04), FadeOut(text), FadeIn(new), run_time=2.0)
        self.play(Indicate(ours, color=PINN, scale_factor=1.15), run_time=0.9)
        self.aside = VGroup(frame, d_cst, d_m2, ours, new)
