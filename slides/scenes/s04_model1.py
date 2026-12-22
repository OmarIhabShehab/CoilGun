"""Scene 4: Model I, the slug as one magnet (report eqs. 3 and 4).

Storyboard (one click each):
  Why H_d exists:  tiny magnets / lined up by the coil / they cancel inside / charge left on the faces.
  Why it opposes M:  lines run from + to - / inside the slug that is backwards.
  A probe scans |H_d| along the slug / Model I keeps only the average, N_m.
  chi_eff against mu_r levels off at 1/N_m: shape beats steel.
  The Model I force; its work up to the centre sets the top speed.
  That top speed only matches the slowest measured shot.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403
from scipy.special import j1  # noqa: E402

from art import caption, column, header, turns  # noqa: E402
from coilgun.compare import MU_R, SLUG, Z_START  # noqa: E402
from data import curves, measured, trajectory  # noqa: E402
from style import (  # noqa: E402
    ACCENT_DK, FAINT, FORCE, MODEL1, MUTED, STEEL_DK, Slide, View, slug_body,
)

NM = SLUG.demag_factor()
MID = View(origin=(0.0, 0.0), scale=7.8 / SLUG.length)        # the slug, magnified, true proportions
CLOSE = View(origin=(0.0, 1.25), scale=MID.scale)
V = View(origin=(-2.95, -2.05), scale=50.0)


def self_field(z):
    """-H_d / M averaged over the cross-section at z, for uniform M.

    Field of the two charged end faces; its mean over the length is exactly N_m (report eq. 3)."""
    x = np.linspace(1e-6, 400, 200_001)
    a, half = SLUG.radius, SLUG.length / 2
    w = j1(x) ** 2 / x
    return np.array([np.trapezoid(w * (np.exp(-x * (half + zi) / a) + np.exp(-x * (half - zi) / a)), x)
                     for zi in np.atleast_1d(z)])


def end_face_lines(view, y_max=2.35, x_max=6.9):
    """Field lines of H_d: the two end faces as uniformly charged disks (+M front, -M back).

    Each line starts on the + face and is followed until it reaches the - face or leaves
    the picture; lines that leave come back as their mirror image on the - side."""
    a, half = SLUG.radius * view.scale, SLUG.length / 2 * view.scale
    rr = (np.arange(20) + 0.5) / 20 * a
    ph = (np.arange(48) + 0.5) / 48 * TAU
    R, P = np.meshgrid(rr, ph)
    src = np.stack([np.zeros(R.size), (R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()], axis=1)
    pts = np.vstack([src + [half, 0, 0], src - [half, 0, 0]])
    q = np.concatenate([R.ravel(), -R.ravel()])

    def direction(p):
        d = p - pts
        h = (q[:, None] * d / (np.sum(d * d, axis=1) ** 1.5)[:, None]).sum(0)
        h[2] = 0
        return h / np.linalg.norm(h)

    lines, step, eps = [], 0.03, 0.08 * a
    for side in (+1, -1):                                  # leaving outwards, and back into the slug
        for f in (0.12, 0.42, 0.72, 0.95):
            p, path = np.array([half + side * eps, f * a, 0.0]), []
            for _ in range(1500):
                path.append(p)
                k = direction(p)
                p = p + step * direction(p + step / 2 * k)
                if abs(p[1]) > y_max or abs(p[0]) > x_max or (abs(p[0] + half) < eps and abs(p[1]) < a):
                    break
            path = np.array(path)
            lines.append(path)
            if abs(p[1]) > y_max or abs(p[0]) > x_max:
                lines.append((path * [-1, 1, 1])[::-1])
    out = VGroup()
    centre = np.array([*view.origin, 0.0])
    for path in lines:
        for flip in (1, -1):
            c = path[::3] * [1, flip, 1] + centre
            line = VMobject(stroke_color=MODEL1, stroke_width=2.6).set_points_smoothly(c)
            k = len(c) // 2
            d = c[min(k + 1, len(c) - 1)] - c[k - 1]
            tip = Triangle(fill_color=MODEL1, fill_opacity=1, stroke_width=0).scale(0.075)
            tip.rotate(np.arctan2(d[1], d[0]) - PI / 2).move_to(c[k])
            out.add(VGroup(line, tip))
    return out


def moment(length):
    """One tiny magnet, drawn like the lectures' magnetic moments: a short arrow."""
    tip = Triangle(fill_color=ACCENT_DK, fill_opacity=1, stroke_width=0).rotate(-PI / 2)
    tip.stretch_to_fit_width(0.13).stretch_to_fit_height(0.12).move_to([length / 2 - 0.065, 0, 0])
    return VGroup(Line([-length / 2, 0, 0], [length / 2 - 0.12, 0, 0], color=ACCENT_DK, stroke_width=2.8), tip)


class Model1Scene(Slide):
    def construct(self):
        self.next_slide(notes="Steel is full of tiny magnets. Normally they point every way, so together they do nothing.")
        header(self, 3, "Model I: one simple magnet")
        half = SLUG.length / 2

        # ---- 0. why H_d exists ------------------------------------------------------------
        v = MID
        slug = slug_body(v).set_stroke(STEEL_DK, 2)
        slug.set_fill(opacity=0.35)
        rng = np.random.default_rng(4)
        cols, rows = 13, 4
        dx, dy = 7.8 / cols, 2 * SLUG.radius * v.scale / rows
        spots = [np.array([(c - (cols - 1) / 2) * dx, (r - (rows - 1) / 2) * dy, 0]) for c in range(cols) for r in range(rows)]
        angles = rng.uniform(-PI, PI, len(spots))
        magnets = VGroup(*[moment(0.29).rotate(a, about_point=ORIGIN).shift(q) for q, a in zip(spots, angles)])
        t0 = caption("Steel is full of tiny magnets.")
        self.play(FadeIn(slug), LaggedStart(*[FadeIn(m) for m in magnets], lag_ratio=0.02), FadeIn(t0), run_time=1.8)

        self.next_slide(notes="Switch the coil on and they all turn to follow its field. That alignment is the magnetization M.")
        t1 = caption(r"The coil lines them up: that is the magnetization $\vb{M}$.", ACCENT_DK)
        m_arrow = Arrow([-1.3, 1.25, 0], [1.3, 1.25, 0], buff=0, color=ACCENT_DK, stroke_width=7, tip_length=0.24)
        m_sym = MathTex(r"\vb{M}", color=ACCENT_DK).scale(0.95).next_to(m_arrow, UP, buff=0.1)
        self.play(*[Rotate(m, -a, about_point=q) for m, a, q in zip(magnets, angles, spots)], FadeOut(t0), FadeIn(t1), run_time=2.2)
        self.play(*[Transform(m, moment(dx - 0.05).shift(q)) for m, q in zip(magnets, spots)], GrowArrow(m_arrow), FadeIn(m_sym), run_time=1.2)

        self.next_slide(notes="Look at the inside. The head of each arrow is a plus end and the tail is a minus end. Every plus touches its neighbour's minus, and the two cancel.")

        t2 = caption("Inside, every $+$ sits against a $-$, and they cancel.")
        left, right, pairs = VGroup(), VGroup(), VGroup()
        for r in range(rows):
            y = spots[r][1] + 0.12
            for c in range(cols + 1):
                x = (c - cols / 2) * dx
                minus_ = MathTex("-", color=MODEL1).scale(0.55).move_to([x + 0.1, y, 0])
                plus_ = MathTex("+", color=MODEL1).scale(0.5).move_to([x - 0.1, y, 0])
                if c == 0:
                    left.add(minus_)
                elif c == cols:
                    right.add(plus_)
                else:
                    pairs.add(VGroup(plus_, minus_))
        self.play(FadeOut(t1), FadeIn(t2), magnets.animate.set_opacity(0.4), FadeIn(left, right, pairs), run_time=1.4)
        self.wait(0.5)
        self.play(*[pr[0].animate.shift(0.1 * RIGHT).set_opacity(0) for pr in pairs],
                  *[pr[1].animate.shift(0.1 * LEFT).set_opacity(0) for pr in pairs], run_time=1.5)
        self.remove(pairs)

        self.next_slide(notes="But the two end faces have no neighbour on the outside. Minus is left on the back face and plus on "
                              "the front. In the lecture notation, that surface charge is M dot a_n.")
        face = 7.8 / 2
        t3 = caption("At the two end faces nothing cancels, so magnetic charge is left.", MODEL1)
        minus = VGroup(*[MathTex("-", color=MODEL1).scale(1.0).move_to([-face - 0.17, m.get_y() - 0.12, 0]) for m in left])
        plus = VGroup(*[MathTex("+", color=MODEL1).scale(0.85).move_to([face + 0.18, m.get_y() - 0.12, 0]) for m in right])
        self.play(ReplacementTransform(left, minus), ReplacementTransform(right, plus), FadeOut(t2), FadeIn(t3),
                  run_time=1.6)
        self.wait(0.4)
        rho = VGroup(MathTex(r"\rho_{ms} = \vb{M}\cdot\ua{n} = -M", color=MODEL1).scale(0.7).move_to([-4.6, -1.15, 0]),
                     MathTex(r"\rho_{ms} = \vb{M}\cdot\ua{n} = +M", color=MODEL1).scale(0.7).move_to([4.6, -1.15, 0]))
        self.play(FadeIn(rho, shift=0.15 * UP), run_time=1.0)

        # ---- 1. why it opposes M -----------------------------------------------------------
        self.next_slide(notes="Charge makes a field, exactly like two charged disks in electrostatics. This field is H_d, and its "
                              "lines run from plus to minus.")
        lines = end_face_lines(v)
        t4 = caption(r"Field lines run from $+$ to $-$, like two charged disks.", MODEL1)
        self.play(FadeOut(rho), FadeOut(magnets), FadeOut(t3), FadeIn(t4),
                  m_arrow.animate.move_to([0, 1.1, 0]), m_sym.animate.scale(0.8).move_to([1.6, 1.1, 0]), run_time=0.8)
        self.play(*[Create(ln[0]) for ln in lines], run_time=3.0, rate_func=linear)
        self.play(*[FadeIn(ln[1]) for ln in lines], run_time=0.6)

        self.next_slide(notes="Now look only inside the slug. Plus is at the front and minus at the back, so going from plus to "
                              "minus means going backwards, against M. The slug weakens its own magnetization.")
        h_big = Arrow([1.3, -0.3, 0], [-1.3, -0.3, 0], buff=0, color=MODEL1, stroke_width=6, tip_length=0.2)
        h_sym = MathTex(r"\vb{H}_d", color=MODEL1).scale(0.75).next_to(h_big, RIGHT, buff=0.12)
        t5 = caption(r"Inside the slug, that way is backwards: $\vb{H}_d$ opposes $\vb{M}$.", MODEL1)
        dim = [ln[0].animate.set_stroke(opacity=0.35) for ln in lines] + [ln[1].animate.set_fill(opacity=0.35) for ln in lines]
        self.play(*dim, m_arrow.animate.move_to([0, 0.3, 0]), m_sym.animate.move_to([1.65, 0.3, 0]), run_time=1.3)
        self.play(GrowArrow(h_big), FadeIn(h_sym), FadeOut(t4), FadeIn(t5), run_time=1.6)

        # ---- 2. how strong it is along the slug ------------------------------------------------
        self.next_slide(notes="How strong is it? Scan along the slug. Near the charged ends it reaches half of M; in the middle "
                              "the ends are far away and there is almost nothing.")
        v = CLOSE
        self.play(FadeOut(VGroup(lines, h_big, h_sym, t5, minus, plus, m_arrow, m_sym)),
                  slug.animate.move_to(v.p(0)), run_time=0.8)
        m_arrows = VGroup(*[Arrow(v.p(z) + [-0.5, 0.33, 0], v.p(z) + [0.5, 0.33, 0], buff=0, color=ACCENT_DK,
                                  stroke_width=5, tip_length=0.17) for z in np.linspace(-0.8, 0.8, 5) * half])
        m_lab = MathTex(r"\vb{M}", color=ACCENT_DK).scale(0.8).next_to(v.p(-half, 0), LEFT, buff=0.2).shift(0.33 * UP)
        h_lab = MathTex(r"\vb{H}_d", color=MODEL1).scale(0.8).next_to(v.p(-half, 0), LEFT, buff=0.2).shift(0.33 * DOWN)
        z_h = np.linspace(-0.94, 0.94, 15) * half
        h_arrows = VGroup()
        for z, n in zip(z_h, self_field(z_h)):
            size = 1.7 * n
            h_arrows.add(Arrow(v.p(z) + [size / 2, -0.33, 0], v.p(z) + [-size / 2, -0.33, 0], buff=0, color=MODEL1,
                               stroke_width=5, tip_length=min(0.17, 0.6 * size), max_stroke_width_to_length_ratio=100,
                               max_tip_length_to_length_ratio=1) if size > 0.08 else
                         Dot(v.p(z) + [0, -0.33, 0], radius=0.025, color=MODEL1))
        ax = Axes(x_range=[-half, half, half], y_range=[0, 0.5, 0.5], x_length=7.8, y_length=2.3, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, include_ticks=False),
                  y_axis_config=dict(stroke_opacity=0))
        ax.shift(v.p(-half) * [1, 0, 0] + np.array([0, -2.95, 0]) - ax.c2p(-half, 0))
        y_lab = MathTex(r"\frac{|\vb{H}_d|}{M}", color=MODEL1).scale(0.75).next_to(ax.c2p(-half, 0.3), LEFT, buff=0.55)
        y_ticks = VGroup(*[MathTex(txt).scale(0.6).next_to(ax.c2p(-half, y), LEFT, buff=0.12)
                           for txt, y in (("0", 0), ("0.5", 0.5))])
        self.play(FadeIn(m_arrows), FadeIn(m_lab), FadeIn(h_lab), FadeIn(ax), FadeIn(y_lab), FadeIn(y_ticks), run_time=0.8)

        z_plot = -half * np.cos(np.linspace(0, PI, 241))                    # denser near the ends
        n_plot = self_field(z_plot)
        scan, level = ValueTracker(-half), ValueTracker(0.0)                 # level: 0 = true curve, 1 = its average

        def height(z):
            return (1 - level.get_value()) * np.interp(z, z_plot, n_plot) + level.get_value() * NM

        def graph():
            z1 = scan.get_value()
            zz = np.append(z_plot[z_plot < z1], z1)
            if zz.size < 2:
                return VGroup()
            top = [ax.c2p(z, height(z)) for z in zz]
            return VGroup(
                VMobject(stroke_width=0, fill_color=MODEL1, fill_opacity=0.18).set_points_as_corners(
                    [ax.c2p(zz[0], 0), *top, ax.c2p(z1, 0), ax.c2p(zz[0], 0)]),
                VMobject(stroke_color=MODEL1, stroke_width=4.5).set_points_as_corners(top))

        def probe():
            z1 = scan.get_value()
            return VGroup(DashedLine(v.p(z1, SLUG.radius), ax.c2p(z1, height(z1)), color=MUTED, stroke_width=1.6,
                                     dash_length=0.07), Dot(ax.c2p(z1, height(z1)), radius=0.08, color=MODEL1))

        area, needle = always_redraw(graph), always_redraw(probe)
        self.play(FadeIn(needle), run_time=0.3)
        self.add(area, needle)
        self.play(scan.animate.set_value(half), run_time=4.5, rate_func=rate_functions.ease_in_out_sine)
        self.play(FadeOut(needle), LaggedStart(*[FadeIn(a) for a in h_arrows], lag_ratio=0.03), run_time=0.8)

        # ---- 3. one number for all of it ----------------------------------------------------
        self.next_slide(notes="Model I replaces that whole curve with its average, the demagnetizing factor N_m. "
                              "Every point of the slug is treated as if it felt the same field.")
        avg = Tex(rf"Model I keeps only the average: $N_m = {NM:.3f}$", color=MODEL1).scale(0.85).move_to(ax.c2p(0, 0.27))
        self.play(level.animate.set_value(1.0), run_time=1.6)
        self.play(FadeIn(avg, shift=0.15 * UP), run_time=0.6)
        self.wait(0.3)
        area.clear_updaters()
        picture = VGroup(slug, m_arrows, m_lab, h_arrows, h_lab, ax, y_lab, y_ticks, area, avg)

        # ---- 4. shape beats steel ----------------------------------------------------------
        self.next_slide(notes="So does the choice of steel matter? Barely. Past mu_r of about 100 the curve is flat: the "
                              "slug's shape sets the limit. That is why we can live with an average mu_r of 500.")
        self.play(FadeOut(picture), run_time=0.7)
        bx = Axes(x_range=[0, 4, 1], y_range=[0, 16, 5], x_length=6.3, y_length=4.0, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05)).move_to([-3.1, -0.65, 0])
        ticks = VGroup(*[MathTex(str(10 ** k)).scale(0.6).next_to(bx.c2p(k, 0), DOWN, buff=0.14) for k in range(5)],
                       *[MathTex(str(y)).scale(0.6).next_to(bx.c2p(0, y), LEFT, buff=0.14) for y in (5, 10, 15)])
        names = VGroup(MathTex(r"\mu_r").scale(0.8).next_to(bx.c2p(2, 0), DOWN, buff=0.5),
                       MathTex(r"\chieff", color=MODEL1).scale(0.85).next_to(bx.c2p(0, 16), UR, buff=0.1))
        lg = np.linspace(0, 4, 200)
        chi = np.array([SLUG.chi_eff(10 ** x) for x in lg])
        curve = VMobject(stroke_color=MODEL1, stroke_width=5).set_points_smoothly(
            [bx.c2p(x, y) for x, y in zip(lg, chi)])
        cap = DashedLine(bx.c2p(0, 1 / NM), bx.c2p(4, 1 / NM), color=MUTED, stroke_width=2, dash_length=0.1)
        cap_lab = MathTex(rf"1/N_m = {1 / NM:.1f}", color=MUTED).scale(0.65).next_to(bx.c2p(1.2, 1 / NM), UP, buff=0.1)
        x500 = np.log10(MU_R)
        dot = Dot(bx.c2p(x500, SLUG.chi_eff(MU_R)), radius=0.09, color=ACCENT_DK)
        drop = DashedLine(dot.get_center(), bx.c2p(x500, 0), color=ACCENT_DK, stroke_width=2, dash_length=0.08)
        dot_lab = VGroup(MathTex(rf"\mu_r = {MU_R:g}", color=ACCENT_DK),
                         MathTex(rf"\chieff = {SLUG.chi_eff(MU_R):.1f}", color=ACCENT_DK)).scale(0.7)
        dot_lab.arrange(DOWN, buff=0.12, aligned_edge=LEFT).next_to(bx.c2p(x500, 8), RIGHT, buff=0.15)
        text = column(
            Tex("how strongly the slug magnetizes", color=MUTED).scale(0.65),
            MathTex(r"M = \chieff\,\frac{B_c}{\mu_0}").scale(0.85),
            MathTex(r"\chieff = \frac{\mu_r - 1}{1 + N_m(\mu_r - 1)}").scale(0.85),
            Tex("The slug's shape sets the limit,\\\\not the steel it is made of.", tex_environment="flushleft",
                color=ACCENT_DK).scale(0.75),
            top=2.1, buff=0.42)
        self.play(Create(bx), FadeIn(ticks), FadeIn(names), FadeIn(text[0]), Write(text[1]), run_time=1.0)
        self.play(Write(text[2]), Create(curve), run_time=1.8)
        self.play(Create(cap), FadeIn(cap_lab), run_time=0.6)
        self.play(FadeIn(dot), Create(drop), FadeIn(dot_lab), run_time=0.7)
        self.play(FadeIn(text[3], shift=0.15 * UP), run_time=0.7)

        # ---- 5. the force and the top speed ------------------------------------------------------
        self.next_slide(notes="Put that magnet into the force formula. The area under the force up to the centre is the "
                              "work, and all of it becomes kinetic energy.")
        self.play(FadeOut(VGroup(bx, ticks, names, curve, cap, cap_lab, dot, drop, dot_lab, text)), run_time=0.7)
        c = curves()
        z, f = c["z"], np.gradient(c["W1"], c["z"]) * 1e3                      # mN
        w = V
        axis = Line(w.p(-0.078), w.p(0.078), color=FAINT, stroke_width=1.5)
        coil = VGroup(turns(w, +1), turns(w, -1))
        fmax = 1.15 * f.max()
        fx = Axes(x_range=[-0.045, 0.045, 0.0275], y_range=[-fmax, fmax, fmax], x_length=0.09 * w.scale, y_length=2.7,
                  tips=False, axis_config=dict(color=MUTED, stroke_width=1.8, include_ticks=False))
        fx.shift(np.array([w.origin[0], 1.15, 0]) - fx.c2p(0, 0))
        f_lab = MathTex(r"F_z^{(\mathrm{I})}(z_s)", color=FORCE).scale(0.7).move_to(fx.c2p(-0.062, 0.85 * fmax))
        near = np.abs(z) <= 0.0451
        f_curve = VMobject(stroke_color=FORCE, stroke_width=4.5).set_points_smoothly(
            [fx.c2p(a, b) for a, b in zip(z[near][::4], f[near][::4])])
        t = ValueTracker(0.0)
        t_c, u_c = float(c["best1"][0]), float(c["best1"][1])
        z_of_t = trajectory(t_c, model=1)
        slug2 = slug_body(w, Z_START)
        slug2.add_updater(lambda m: m.move_to(w.p(z_of_t(t.get_value()))))

        def work():
            zz = z_of_t(t.get_value())
            g = np.linspace(Z_START, max(zz, Z_START + 1e-5), 60)
            pts = [fx.c2p(g[0], 0), *[fx.c2p(a, np.interp(a, z, f)) for a in g], fx.c2p(g[-1], 0), fx.c2p(g[0], 0)]
            return VMobject(stroke_width=0, fill_color=FORCE, fill_opacity=0.28).set_points_as_corners(pts)

        fill = always_redraw(work)
        joules = np.interp(0, z, c["W1"]) - np.interp(Z_START, z, c["W1"])
        text = column(
            MathTex(r"F_z^{(\mathrm{I})} = \frac{\chieff\,\pi a^2 L}{\mu_0}\,B_z\,\frac{\partial B_z}{\partial z}",
                    color=FORCE).scale(0.8),
            Tex(rf"work to the centre: $W = {joules * 1e3:.2f}$ mJ").scale(0.65),
            MathTex(r"\tfrac{1}{2}\,m\,u^2 = W").scale(0.85),
            Tex(rf"top speed: $u = {u_c:.2f}$ m/s", color=MODEL1).scale(0.95),
            top=2.35, buff=0.36)
        self.play(FadeIn(coil), Create(axis), Create(fx), FadeIn(f_lab), run_time=0.9)
        self.play(Create(f_curve), Write(text[0]), run_time=1.5)
        self.add(fill)
        self.play(FadeIn(slug2), run_time=0.4)
        self.bring_to_front(f_curve)
        self.play(t.animate.set_value(t_c), run_time=2.6, rate_func=linear)
        self.play(FadeIn(text[1], shift=0.15 * UP), run_time=0.6)
        self.play(Write(text[2]), run_time=0.7)
        self.play(FadeIn(text[3], shift=0.15 * UP), run_time=0.7)

        # ---- 6. not good enough ------------------------------------------------------------------
        _, u_m, err = measured()
        slowest, slowest_err = u_m.min(), err[u_m.argmin()]
        self.next_slide(notes="Here is the problem. That is the best Model I can do with a perfect pulse, and it only reaches "
                              "our slowest shot. One average for the whole slug is too crude.")
        shot = VGroup(Tex(rf"our slowest shot: ${slowest:.2f} \pm {slowest_err:.2f}$ m/s", color=ACCENT_DK).scale(0.75),
                      Tex("Even at its best, Model I only\\\\matches our worst launch.", tex_environment="flushleft").scale(0.8))
        shot.arrange(DOWN, buff=0.4, aligned_edge=LEFT).next_to(text[3], DOWN, buff=0.36, aligned_edge=LEFT)
        self.play(FadeIn(shot[0], shift=0.15 * UP), run_time=0.7)
        self.wait(0.5)
        self.play(Write(shot[1]), run_time=1.2)

        self.next_slide(auto_next=True)
        slug2.clear_updaters()
        fill.clear_updaters()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
