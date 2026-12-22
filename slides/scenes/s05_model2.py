"""Scene 5: Model II, the magnetization solved slice by slice (report section 6, Appendix D).

Storyboard (one click each):
  The method as "expected knowledge" / the punchline.
  Cut the slug into slices / every slice feels all the others.
  Galerkin: a mix of fixed shapes / Hankel: ripples with a known field / one linear system.
  The solved M against Model I's single value.
  The Model II force (report eq. 8) / both force curves / work, top speed and best pulse.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403
from scipy.special import j0, jn_zeros  # noqa: E402

from art import caption, header  # noqa: E402
from coilgun.compare import COIL, MODEL2_RESOLUTION, SLUG, Z_START  # noqa: E402
from data import curves  # noqa: E402
from style import (  # noqa: E402
    ACCENT, ACCENT_DK, ACCENT_SOFT, BG, COPPER, COPPER_DK, FAINT, INK, MODEL1, MODEL2, MUTED, STEEL_DK, Slide, View,
    slug_body,
)

NZ = MODEL2_RESOLUTION["nz"]
SHAPES = MODEL2_RESOLUTION["n_modes_z"] + MODEL2_RESOLUTION["n_modes_r"]
WIDTH = 7.8                                               # drawn length of the slug
V = View(origin=(0.0, 0.0), scale=WIDTH / SLUG.length)      # magnified, true proportions
HEIGHT = 2 * SLUG.radius * V.scale
N_DRAWN = 20                                              # slices drawn while explaining


def ripple(ka, width=3.3, height=2.0):
    """J0(kr) exp(-k|z|) around a slice at z = 0, blue positive and coral negative."""
    x = np.linspace(-width / 2, width / 2, 330)
    y = np.linspace(-1, 1, 200)
    f = j0(ka * np.abs(y))[:, None] * np.exp(-ka * np.abs(x) / (height / 2))[None]
    lo, blue, red = (np.array(c.to_rgb()) for c in (BG, ACCENT_DK, MODEL1))
    s = np.abs(f)[..., None] ** 0.6
    rgb = lo * (1 - s) + np.where(f[..., None] > 0, blue, red) * s
    img = ImageMobject((255 * rgb).astype(np.uint8))
    img.stretch_to_fit_width(width).stretch_to_fit_height(height)
    return img


class Model2Scene(Slide):
    def construct(self):
        c = curves()

        # ---- the gag ---------------------------------------------------------------------
        self.next_slide(notes="Say it fast and with a straight face, as if everyone learned this in school.")
        head = header(self, 4, "Model II: the easy part")
        gag = VGroup(
            Tex("As everyone learned in school, the slug's field is just a Hankel transform,").scale(0.7),
            MathTex(r"V_m(r,z) = \frac{1}{2}\int_0^\infty J_0(kr)\int \tilde\rho(k,z')\,e^{-k|z-z'|}\,\dd z'\,\dd k,"
                    r"\qquad \tilde\rho(k,z') = \int_0^\infty \rho_m(r',z')\,J_0(kr')\,r'\,\dd r'").scale(0.62),
            Tex(r"which we expand, naturally, in a Fourier--Bessel basis,").scale(0.7),
            MathTex(r"M_z = \sum_n p_{jn}\,J_0\!\left(\beta_n\frac{r}{a}\right),\quad "
                    r"M_r = \sum_n q_{jn}\,J_1\!\left(\gamma_n\frac{r}{a}\right),\quad "
                    r"\Phi_n(k) = \frac{a\,k\,J_1(ka)\,J_0(\beta_n)}{k^2-\beta_n^2/a^2}").scale(0.68),
            Tex("and one Galerkin projection later, obviously,").scale(0.7),
            MathTex(r"\big[\vb{W} - (\mu_r-1)\,\vb{G}\big]\,\vb{x} = (\mu_r-1)\,\vb{h}.").scale(0.8),
        ).arrange(DOWN, buff=0.26).move_to([0, 0.15, 0])
        for row in gag:
            self.play(FadeIn(row, shift=0.2 * UP), run_time=0.7)

        self.next_slide(notes="Pause here. Then admit it: we had to learn all of this for the project too.")
        joke = caption("The rest is left as an exercise for the audience.", MUTED)
        self.play(FadeIn(joke), run_time=0.8)

        # ---- slices ----------------------------------------------------------------------
        self.next_slide(notes="Now what it really does. Model I gave the whole slug one magnetization. Model II cuts the slug "
                              "into thin slices and lets each one have its own.")
        new_head = Tex("Model II: slice by slice", color=INK).scale(0.95).move_to(head[1], aligned_edge=LEFT)
        self.play(FadeOut(gag), FadeOut(joke), FadeOut(head[1]), FadeIn(new_head), run_time=0.8)
        slug = slug_body(V).set_stroke(STEEL_DK, 2).set_fill(opacity=0.35)
        w = WIDTH / N_DRAWN
        x_mid = (np.arange(N_DRAWN) + 0.5) * w - WIDTH / 2
        cuts = VGroup(*[Line([x + w / 2, -HEIGHT / 2, 0], [x + w / 2, HEIGHT / 2, 0], color=STEEL_DK, stroke_width=1.4)
                        for x in x_mid[:-1]])
        t = caption(f"Cut the slug into {NZ} thin slices. Each one gets its own magnetization.")
        note = Tex(f"({N_DRAWN} drawn here)", color=MUTED).scale(0.55).next_to(slug, DOWN, buff=0.2)
        self.play(FadeIn(slug), FadeIn(t), run_time=0.8)
        self.play(LaggedStart(*[Create(k) for k in cuts], lag_ratio=0.1), FadeIn(note), run_time=1.8)

        # ---- everything depends on everything ------------------------------------------------
        self.next_slide(notes="The catch: a slice is magnetized by the coil and by the field of every other slice. So M depends "
                              "on H_d, and H_d depends on M. We cannot do the slices one by one.")
        eq = MathTex(r"\vb{M}", "=", r"\chi\,\big(", r"\vb{H}_c", "+", r"\vb{H}_d[\vb{M}]", r"\big)").move_to([0, -1.75, 0])
        eq[3].set_color(COPPER_DK)
        eq[5].set_color(MODEL1)
        tags = VGroup(Tex("the coil", color=COPPER_DK).scale(0.6).next_to(eq[3], DOWN, buff=0.2),
                      Tex("all the slices", color=MODEL1).scale(0.6).next_to(eq[5], DOWN, buff=0.17))
        tags[0].align_to(tags[1], UP)
        t2 = caption("But every slice feels the coil and all the other slices.")

        def listen(k):
            cell = Rectangle(width=w, height=HEIGHT, stroke_width=0, fill_color=ACCENT, fill_opacity=0.85).move_to([x_mid[k], 0, 0])
            top = HEIGHT / 2 + 0.04
            arcs = VGroup(*[ArcBetweenPoints([x, top, 0], [x_mid[k], top, 0], angle=(-1 if x < x_mid[k] else 1) * 0.55 * PI,
                                             color=MODEL1, stroke_width=1.8) for x in x_mid if x != x_mid[k]])
            return cell, arcs

        cell, arcs = listen(6)
        self.play(FadeOut(note), FadeOut(t), FadeIn(t2), FadeIn(cell), run_time=0.7)
        self.play(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.04), run_time=1.5)
        self.play(Write(eq), FadeIn(tags), run_time=1.3)
        cell2, arcs2 = listen(15)
        self.play(ReplacementTransform(cell, cell2), ReplacementTransform(arcs, arcs2), run_time=1.6)

        # ---- Galerkin ---------------------------------------------------------------------------
        self.next_slide(notes="This is Galerkin's method. Inside a slice we do not solve for M at every point. We mix a few fixed "
                              "shapes and only ask how much of each. The first shape, uniform, is all that Model I had.")
        self.play(FadeOut(VGroup(slug, cuts, cell2, arcs2, eq, tags, t2)), run_time=0.7)
        title = Tex(r"\textbf{Galerkin}: describe each slice as a mix of a few fixed shapes").scale(0.8).move_to([0, 2.05, 0])
        betas = np.concatenate([[0.0], jn_zeros(1, MODEL2_RESOLUTION["n_modes_z"] - 1)])
        plots = VGroup()
        for n, b in enumerate(betas):
            bx = Axes(x_range=[0, 1, 1], y_range=[-0.6, 1.1, 1], x_length=2.1, y_length=1.8, tips=False,
                      axis_config=dict(color=MUTED, stroke_width=1.6, include_ticks=False))
            rr = np.linspace(0, 1, 80)
            line = VMobject(stroke_color=MODEL2, stroke_width=4.5).set_points_as_corners(
                [bx.c2p(q, j0(b * q)) for q in rr])
            amount = MathTex(rf"p_{n}\,\times", color=MODEL1).scale(0.85).next_to(bx, LEFT, buff=0.1)
            plots.add(VGroup(bx, line, amount))
        plots.arrange(RIGHT, buff=0.42).move_to([0, 0.25, 0])
        plus = VGroup(*[MathTex("+").scale(0.8).move_to([(p.get_right()[0] + q.get_left()[0]) / 2, p[2].get_y(), 0])
                        for p, q in zip(plots[:-1], plots[1:])])
        axis_note = Tex("from the slug's axis to its surface (plus four shapes for $M_r$)", color=MUTED).scale(0.6)
        axis_note.next_to(plots, DOWN, buff=0.4)
        first = Tex("Model I stops here", color=MUTED).scale(0.6).next_to(plots[0][0], UP, buff=0.12)
        t3 = caption("The shapes are known. Only the amounts $p_n$ are unknown.", MODEL1)
        self.play(FadeIn(title, shift=0.2 * UP), run_time=0.8)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(p[0]), FadeIn(p[2]), Create(p[1])) for p in plots], lag_ratio=0.45),
                  LaggedStart(*[FadeIn(k) for k in plus], lag_ratio=0.45), run_time=2.6)
        self.play(FadeIn(axis_note), FadeIn(first), FadeIn(t3), run_time=0.8)

        # ---- Hankel -------------------------------------------------------------------------------
        self.next_slide(notes="And this is the Hankel transform. It is a Fourier transform for round things: it splits the charge "
                              "of a slice into ripples across the radius. The field of one ripple is known exactly. "
                              "Broad ripples reach far along the slug, fine ones die out quickly.")
        self.play(FadeOut(VGroup(title, plots, plus, axis_note, first, t3)), run_time=0.7)
        title = Tex(r"\textbf{Hankel}: a Fourier transform for round things").scale(0.8).move_to([0, 2.05, 0])
        panels = Group()
        for ka, name in ((1.5, "broad ripple"), (5.0, "finer"), (14.0, "very fine")):
            img = ripple(ka)
            mark = DashedLine(img.get_top(), img.get_bottom(), color=INK, stroke_width=1.6, dash_length=0.08)
            panels.add(Group(img, SurroundingRectangle(img, color=FAINT, stroke_width=1.5, buff=0), mark,
                             Tex(name, color=MUTED).scale(0.65).next_to(img, DOWN, buff=0.15)))
        panels.arrange(RIGHT, buff=0.55, aligned_edge=UP).move_to([0, 0.0, 0])
        one = MathTex(r"J_0(kr)\,e^{-k|z-z'|}").scale(0.8).move_to([0, -2.15, 0])
        t4 = caption("Split a slice's charge into ripples. The field of each ripple is known exactly.")
        src = Tex("the slice", color=INK).scale(0.6).next_to(panels[0][0], UP, buff=0.1)
        self.play(FadeIn(title, shift=0.2 * UP), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(p, shift=0.2 * UP) for p in panels], lag_ratio=0.4), FadeIn(src), run_time=2.0)
        self.play(FadeIn(one), FadeIn(t4), run_time=0.8)

        # ---- the linear system -------------------------------------------------------------------------
        self.next_slide(notes="Put the two together and the problem is ordinary linear algebra. G says how strongly the slices act on "
                              "each other, h is the coil, x is what we want. This is the scary equation from before.")
        self.play(FadeOut(Group(title, panels, one, t4, src)), run_time=0.7)
        sys_eq = MathTex(r"\big[\,\vb{W} - (\mu_r-1)\,", r"\vb{G}", r"\,\big]\,", r"\vb{x}", r"= (\mu_r-1)\,", r"\vb{h}").scale(1.25)
        sys_eq.move_to([0, 1.0, 0])
        names = VGroup()
        for i, (col, words, x) in {1: (MODEL1, "how the slices\\\\act on each other", -2.5), 3: (MODEL2, "the unknown\\\\amounts", 0.8),
                                   5: (COPPER_DK, "the coil's\\\\field", 3.9)}.items():
            sys_eq[i].set_color(col)
            lab = Tex(words, color=col).scale(0.7).move_to([x, -0.75, 0])
            names.add(VGroup(Line(sys_eq[i].get_bottom() + 0.1 * DOWN, lab.get_top() + 0.1 * UP, color=col, stroke_width=2), lab))
        t5 = caption(rf"{NZ} slices $\times$ {SHAPES} shapes = {NZ * SHAPES} equations, solved together by the computer.")
        self.play(Write(sys_eq), run_time=1.5)
        self.play(LaggedStart(*[FadeIn(n) for n in names], lag_ratio=0.5), run_time=1.8)
        self.play(FadeIn(t5), run_time=0.8)

        # ---- the solution ------------------------------------------------------------------------------
        self.next_slide(notes="Here is our solution, with the slug at its starting position. The middle is magnetized about twice as "
                              "strongly as Model I assumed, and the ends are weak. The curve leans forward because the front "
                              "half is already inside the coil, where the field is stronger. At the coil's centre it is symmetric.")
        self.play(FadeOut(VGroup(sys_eq, names, t5)), run_time=0.7)
        rr = np.linspace(0, 1, c["Mz_map"].shape[1])
        m_z = np.trapezoid(c["Mz_map"] * rr, rr, axis=1) * 2 / 1e5          # average over each slice [1e5 A/m]
        m_1 = float(c["Mz_model1"]) / 1e5
        z_c = (np.arange(NZ) + 0.5) / NZ * SLUG.length - SLUG.length / 2
        lift = np.array([0, 1.45, 0])
        dz = WIDTH / NZ
        colours = [interpolate_color(ACCENT_SOFT, ACCENT_DK, m / m_z.max()) for m in m_z]
        fills = VGroup(*[Rectangle(width=1.25 * dz, height=HEIGHT, stroke_width=0, fill_color=k, fill_opacity=1).move_to(
            V.p(z) + lift) for z, k in zip(z_c, colours)])
        frame = Rectangle(width=WIDTH + 0.02, height=HEIGHT, color=STEEL_DK, stroke_width=2).move_to(lift)
        ax = Axes(x_range=[-SLUG.length / 2, SLUG.length / 2, SLUG.length], y_range=[0, 3.4, 1], x_length=WIDTH, y_length=2.7,
                  tips=False, axis_config=dict(color=MUTED, stroke_width=1.8, include_ticks=False), y_axis_config=dict(stroke_opacity=0))
        ax.shift(np.array([-WIDTH / 2, -2.45, 0]) - ax.c2p(-SLUG.length / 2, 0))
        y_num = VGroup(*[MathTex(str(k)).scale(0.6).next_to(ax.c2p(-SLUG.length / 2, k), LEFT, buff=0.12) for k in range(4)])
        y_lab = MathTex(r"M_z", color=INK).scale(0.8).next_to(ax.c2p(-SLUG.length / 2, 2.2), LEFT, buff=0.75)
        y_unit = MathTex(r"(10^5\ \mathrm{A/m})", color=MUTED).scale(0.5).next_to(y_lab, DOWN, buff=0.12)
        flat = Line(ax.c2p(-SLUG.length / 2, m_1), ax.c2p(SLUG.length / 2, m_1), color=MODEL1, stroke_width=4.5)
        curve = VMobject(stroke_color=MODEL2, stroke_width=5).set_points_as_corners([ax.c2p(z, m) for z, m in zip(z_c, m_z)])
        lab1 = Tex("Model I", color=MODEL1).scale(0.7).next_to(flat, RIGHT, buff=0.2)
        lab2 = Tex("Model II", color=MODEL2).scale(0.7).move_to([lab1.get_x(), ax.c2p(0, 2.6)[1], 0])
        t6 = caption(rf"The middle is {m_z.max() / m_1:.1f} times what Model I assumed. The ends are weak.")
        self.play(FadeIn(frame), FadeIn(ax), FadeIn(y_num), FadeIn(y_lab), FadeIn(y_unit), run_time=0.8)
        start = Tex("slug at its starting position, front end inside the coil", color=MUTED).scale(0.6).next_to(frame, UP, buff=0.12)
        self.play(Create(flat), FadeIn(lab1), FadeIn(start), run_time=0.9)
        self.bring_to_back(fills)
        self.play(LaggedStart(*[FadeIn(f) for f in fills], lag_ratio=0.03), Create(curve, rate_func=linear), run_time=3.0)
        self.play(FadeIn(lab2), FadeIn(t6), run_time=0.8)

        # ---- the force ---------------------------------------------------------------------------------------
        self.next_slide(notes="Now the force. It is the same law as before, m dot grad B, but added up over every bit of the slug, "
                              "each with its own M. Model I was one magnet at one point. Only the coil's field appears, because the "
                              "slug cannot pull itself.")
        self.play(FadeOut(VGroup(frame, fills, ax, y_num, y_lab, y_unit, flat, curve, lab1, lab2, t6, start)), run_time=0.7)
        law = VGroup(MathTex(r"\vb{F} = (\vb{m}\cdot\nabla)\,\vb{B}", color=MUTED).scale(0.95),
                     Tex("one magnet", color=MUTED).scale(0.65)).arrange(DOWN, buff=0.2)
        law2 = VGroup(MathTex(r"\vb{F} = \int_V (\vb{M}\cdot\nabla)\,\vb{B}_c\,\dd v").scale(0.95),
                      Tex("every bit of the slug").scale(0.65)).arrange(DOWN, buff=0.2)
        laws = VGroup(law, MathTex(r"\longrightarrow", color=MUTED), law2).arrange(RIGHT, buff=0.7).move_to([0, 1.55, 0])
        force = MathTex(r"F_z^{(\mathrm{II})}(z_s) = 2\pi\int_{z_s-L/2}^{z_s+L/2}\!\int_0^a \left(M_r\,\frac{\partial B_{c,z}}{\partial r}"
                        r" + M_z\,\frac{\partial B_{c,z}}{\partial z}\right) r\,\dd r\,\dd z", color=MODEL2).scale(0.95).move_to([0, -0.9, 0])
        t7 = caption("Same law as before, now summed over the whole slug.")
        self.play(FadeIn(law), run_time=0.8)
        self.play(FadeIn(laws[1]), FadeIn(law2, shift=0.2 * RIGHT), run_time=1.2)
        self.play(Write(force), run_time=2.2)
        self.play(FadeIn(t7), run_time=0.8)

        self.next_slide(notes="A stronger magnet is pulled harder. The shape of the force is similar, but the area up to the centre, the "
                              "work, is much larger.")
        self.play(FadeOut(VGroup(laws, force, t7)), run_time=0.7)
        z = c["z"]
        f1, f2 = (np.gradient(c[k], z) * 1e3 for k in ("W1", "W2"))                        # mN
        near = np.abs(z) <= 0.0451
        top = 1.12 * f2.max()
        fx = Axes(x_range=[-0.045, 0.045, 0.045], y_range=[-top, top, top], x_length=6.6, y_length=4.3, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, include_ticks=False))
        fx.shift(np.array([-3.0, 0.1, 0]) - fx.c2p(0, 0))
        half = COIL.length / 2
        bar = Rectangle(width=fx.c2p(half, 0)[0] - fx.c2p(-half, 0)[0], height=0.2, stroke_color=COPPER_DK, stroke_width=1.2,
                        fill_color=COPPER, fill_opacity=1).move_to([-3.0, -2.45, 0])
        bar_lab = Tex("coil", color=COPPER_DK).scale(0.65).next_to(bar, DOWN, buff=0.12)

        def plot(f, col):
            return VMobject(stroke_color=col, stroke_width=5).set_points_smoothly([fx.c2p(a, b) for a, b in zip(z[near], f[near])])

        def area(f, col):
            g = np.linspace(Z_START, 0, 120)
            return VMobject(stroke_width=0, fill_color=col, fill_opacity=0.22).set_points_as_corners(
                [fx.c2p(g[0], 0), *[fx.c2p(a, np.interp(a, z, f)) for a in g], fx.c2p(0, 0), fx.c2p(g[0], 0)])

        f_lab = MathTex(r"F_z(z_s)").scale(0.8).move_to(fx.c2p(0.009, 0.95 * top))
        legend = VGroup(*[VGroup(Line(ORIGIN, 0.5 * RIGHT, color=col, stroke_width=5), Tex(name, color=col).scale(0.7)).arrange(RIGHT, buff=0.15)
                          for col, name in ((MODEL1, "Model I"), (MODEL2, "Model II"))]).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        legend.move_to(fx.c2p(0.03, 0.6 * top))
        self.play(FadeIn(fx), FadeIn(f_lab), FadeIn(bar), FadeIn(bar_lab), run_time=0.8)
        self.play(FadeIn(area(f1, MODEL1)), Create(plot(f1, MODEL1)), FadeIn(legend[0]), run_time=1.3)
        self.play(FadeIn(area(f2, MODEL2)), Create(plot(f2, MODEL2)), FadeIn(legend[1]), run_time=1.6)

        # ---- the numbers ------------------------------------------------------------------------------------------
        w1, w2 = ((np.interp(0, z, c[k]) - np.interp(Z_START, z, c[k])) * 1e3 for k in ("W1", "W2"))
        b1, b2 = c["best1"], c["best2"]
        self.next_slide(notes="So Model II predicts more work, a higher top speed, and an earlier moment to switch off. "
                              "Now we have two predictions, and we need a measurement to decide.")
        rows = [("", "Model I", "Model II"), ("work", f"{w1:.2f} mJ", f"{w2:.2f} mJ"),
                ("top speed", f"{b1[1]:.2f} m/s", f"{b2[1]:.2f} m/s"),
                ("best pulse", f"{b1[0] * 1e3:.0f} ms", f"{b2[0] * 1e3:.0f} ms")]
        table = VGroup()
        for i, row in enumerate(rows):
            y = 1.7 - 0.75 * i
            table.add(VGroup(*[Tex(txt, color=col).scale(0.68).move_to([x, y, 0], aligned_edge=edge) for txt, col, x, edge in
                               zip(row, (MUTED, MODEL1, MODEL2), (1.35, 4.7, 6.55), (LEFT, RIGHT, RIGHT)) if txt]))
        rule = Line([1.35, 1.33, 0], [6.55, 1.33, 0], color=FAINT, stroke_width=2)
        ask = Tex("Which one is right?\\\\Ask the real slug.", tex_environment="flushleft").scale(0.9)
        ask.move_to([1.35, -2.0, 0], aligned_edge=LEFT)
        self.play(FadeIn(table[0]), Create(rule), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP) for r in table[1:]], lag_ratio=0.5), run_time=1.8)
        self.play(Write(ask), run_time=1.2)

        self.next_slide(auto_next=True)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
