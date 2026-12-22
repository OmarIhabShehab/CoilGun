"""Shared look of the coil-gun talk: light theme, light-blue accent.

Every scene imports from here. Do not hard-code colours or sizes in scenes.

Drawings are to scale: a `View` maps physical (z, r) in metres to scene
coordinates, and the coil and slug are built from the real dimensions in
coilgun.compare (the same numbers the analysis uses).

Notation follows the CIE 328 lectures (Cheng) and TheoryReport.pdf:
    vectors bold upright \\vb{B}; unit vectors \\ua{z} = a_z; cylindrical (r, phi, z);
    velocity u; coil N, I, ell, r_1, r_2; slug a, L, z_s; mu_r, chi, N_m, chi_eff.
    rho is magnetic charge density, never the radius.
"""
from dataclasses import dataclass

import numpy as np
from manim import (
    DOWN, Circle, Line, ManimColor, MathTex, RoundedRectangle, Tex, TexTemplate, VGroup,
    VMobject, config,
)
from manim_slides import Slide

from coilgun.compare import COIL, SLUG

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
BG = ManimColor("#FBFCFE")
INK = ManimColor("#1F2A37")
MUTED = ManimColor("#6B7785")
FAINT = ManimColor("#C9D3DE")

ACCENT = ManimColor("#5AB0EA")       # light blue
ACCENT_DK = ManimColor("#1F6FB2")    # for text and thin lines on white
ACCENT_SOFT = ManimColor("#E4F1FB")

COPPER = ManimColor("#D08A4E")
COPPER_DK = ManimColor("#9A5A2A")
STEEL_LT = ManimColor("#C3CBD4")
STEEL = ManimColor("#8C98A6")
STEEL_DK = ManimColor("#4D5967")
MODEL1 = ManimColor("#E07A5F")
MODEL2 = ACCENT_DK
CST = ManimColor("#2A9D8F")
PINN = ManimColor("#D4900F")
FORCE = ManimColor("#7C5CC4")

# --------------------------------------------------------------------------
# Global config: Computer Modern (the LaTeX default) for all text and maths, as in the PDE talk
# --------------------------------------------------------------------------
config.background_color = BG

TEMPLATE = TexTemplate()
TEMPLATE.add_to_preamble(r"\usepackage{amsmath,amssymb}")
TEMPLATE.add_to_preamble(r"\newcommand{\dd}{\mathrm{d}}")
TEMPLATE.add_to_preamble(r"\newcommand{\vb}[1]{\mathbf{#1}}")
TEMPLATE.add_to_preamble(r"\newcommand{\ua}[1]{\mathbf{a}_{#1}}")
TEMPLATE.add_to_preamble(r"\newcommand{\chieff}{\chi_{\mathrm{eff}}}")
MathTex.set_default(tex_template=TEMPLATE, color=INK)
Tex.set_default(tex_template=TEMPLATE, color=INK)

# The reversed copy of each slide video is only used to step backwards in the
# native presenter; the HTML export never uses it, and building it is slow.
Slide.skip_reversing = True
# Hold the finished frame briefly, so a slide never freezes on the last step of a fade.
Slide.wait_time_between_slides = 0.1
Slide.wait_between_looping_slides = False   # a hold would make loops stutter


# --------------------------------------------------------------------------
# To-scale drawings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class View:
    """Maps physical (z, r) [m] to scene points: z to the right, r up."""
    origin: tuple = (0.0, 0.0)        # scene point of z = 0, r = 0
    scale: float = 50.0               # scene units per metre

    def p(self, z, r=0.0):
        return np.array([self.origin[0] + self.scale * z, self.origin[1] + self.scale * r, 0.0])

    def polyline(self, z, r, **style):
        pts = [self.p(zi, ri) for zi, ri in zip(z, r)]
        return VMobject(**style).set_points_smoothly(pts) if len(pts) > 3 else VMobject(**style).set_points_as_corners(pts)


def coil_section(view: View, symbols=3):
    """r-z cut of the winding: two copper blocks, current out of the page above
    the axis and into it below (I along +a_phi), as in the report's Fig. 1(b)."""
    half = COIL.length / 2
    group = VGroup()
    for sign in (+1, -1):
        lo, hi = sorted((sign * COIL.r1, sign * COIL.r2))
        corner = view.p(-half, lo)
        w, h = view.scale * COIL.length, view.scale * (hi - lo)
        block = RoundedRectangle(corner_radius=min(0.06, h / 6), width=w, height=h, stroke_color=COPPER_DK,
                                 stroke_width=1.4, fill_color=COPPER, fill_opacity=1)
        block.move_to(corner + np.array([w / 2, h / 2, 0]))
        marks = VGroup()
        size = min(0.11, h / 5)
        for i in range(symbols):
            c = view.p(-half + (i + 0.5) / symbols * COIL.length, (lo + hi) / 2)
            ring = Circle(radius=size, stroke_color=BG, stroke_width=1.6).move_to(c)
            if sign > 0:          # out of the page: dot
                mark = VGroup(ring, Circle(radius=size * 0.28, stroke_width=0, fill_color=BG, fill_opacity=1).move_to(c))
            else:                 # into the page: cross
                d = size * 0.62
                mark = VGroup(ring, Line(c + [-d, -d, 0], c + [d, d, 0], color=BG, stroke_width=1.6),
                              Line(c + [-d, d, 0], c + [d, -d, 0], color=BG, stroke_width=1.6))
            marks.add(mark)
        group.add(VGroup(block, marks))
    return group


def slug_body(view: View, zs=0.0):
    """The slug, to scale, centred at z = zs on the axis."""
    w, h = view.scale * SLUG.length, view.scale * 2 * SLUG.radius
    body = RoundedRectangle(corner_radius=min(h * 0.3, 0.05), width=w, height=h, stroke_color=STEEL_DK,
                            stroke_width=1.2, fill_opacity=1)
    body.set_fill(color=[STEEL_LT, STEEL])
    body.set_sheen_direction(DOWN)
    return body.move_to(view.p(zs))


__all__ = [n for n in dir() if not n.startswith("_")]
