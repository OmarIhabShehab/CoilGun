"""Recurring artwork: the winding, the coil's real field lines, slide headers, dimension lines."""
import numpy as np
from manim import *  # noqa: F403
from scipy.interpolate import RegularGridInterpolator

from coilgun.compare import COIL
from data import ASSETS
from fieldlines import b_grid
from style import ACCENT, COPPER, COPPER_DK, INK, MUTED, View, slug_body

FLOW_PERIOD = 4.0                    # seconds for a pulse to run along a field line
N_SECTIONS = 7                       # sections after the title; places the slug on the header rule


def coil_field_lines(view, n=7, r_max=0.058, x_max=7.4):
    """Field lines of the real B, integrated by Manim's StreamLines.

    Seeds sit evenly across the bore at z = 0. One StreamLines follows +B and one
    follows -B; each pair is joined into a single line running along B.
    """
    z, r, br, bz = b_grid(ASSETS / "b_grid.npz")
    f_br = RegularGridInterpolator((z, r), br, bounds_error=False, fill_value=0.0)
    f_bz = RegularGridInterpolator((z, r), bz, bounds_error=False, fill_value=0.0)
    x0, y0 = view.origin

    def direction(p):
        zp, rp = (p[0] - x0) / view.scale, (p[1] - y0) / view.scale
        b = np.array([f_bz((zp, abs(rp))), f_br((zp, abs(rp))) * np.sign(rp), 0.0])
        size = np.linalg.norm(b)
        return b / size if size > 0 else np.zeros(3)

    step = view.scale * COIL.r1 / (n + 0.7)
    kw = dict(x_range=[x0, x0, 1], y_range=[y0 - n * step, y0 + (n - 0.5) * step, step], noise_factor=0,
              padding=7.6, dt=0.03, virtual_time=FLOW_PERIOD * 2.5, max_anchors_per_line=10_000,
              color=ACCENT, stroke_width=2)
    ahead = StreamLines(direction, **kw)
    behind = StreamLines(lambda p: -direction(p), **kw)

    def visible(line):
        pts = np.array(line.get_anchors())[::2]
        out = (np.abs(pts[:, 0] - x0) > x_max) | (np.abs(pts[:, 1] - y0) > r_max * view.scale)
        return pts[: np.argmax(out)] if out.any() else pts

    for fwd, back in zip(ahead.stream_lines, behind.stream_lines):
        pts = np.vstack([visible(back)[:0:-1], visible(fwd)])
        keep = np.append(True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6)
        fwd.set_points_smoothly(pts[keep][::3])
        fwd.duration = FLOW_PERIOD
    ahead.virtual_time = FLOW_PERIOD
    return ahead


def turn_positions():
    """(z, r) of every turn [m], in winding order (layer by layer, back and forth)."""
    n_layers = 6                                          # 6 x 50 = 300: about 50 turns are visible along the coil in the videos
    per_layer = COIL.n_turns // n_layers
    pitch_z, pitch_r = COIL.length / per_layer, (COIL.r2 - COIL.r1) / n_layers
    out = []
    for layer in range(n_layers):
        order = range(per_layer) if layer % 2 == 0 else range(per_layer - 1, -1, -1)
        out += [(-COIL.length / 2 + (i + 0.5) * pitch_z, COIL.r1 + (layer + 0.5) * pitch_r) for i in order]
    return np.array(out), 0.45 * min(pitch_z, pitch_r)


def turns(view, sign):
    """The winding's turns as wire cross-sections, above (+1) or below (-1) the axis."""
    pos, rad = turn_positions()
    return VGroup(*[Circle(radius=rad * view.scale, stroke_color=COPPER_DK, stroke_width=0.6, fill_color=COPPER,
                           fill_opacity=1).move_to(view.p(z, sign * r)) for z, r in pos])


def header(scene, number, text):
    """Slide header. A real field line of the coil straightens into the rule under
    the heading; the slug on the rule marks how far the talk has got."""
    y = 2.95
    head = Tex(text, color=INK).scale(0.95)
    head.move_to([-6.6, y + 0.42, 0], aligned_edge=LEFT)
    arc = coil_field_lines(View(origin=(0.0, y - 0.9), scale=46.0)).stream_lines[10].copy()
    arc.clear_updaters().set_stroke(ACCENT, width=3.5, opacity=1)
    rule = Line([-6.6, y, 0], [6.6, y, 0], color=ACCENT, stroke_width=3.5)
    slug = slug_body(View(origin=(0, 0), scale=26.0)).move_to([-6.6, y, 0])
    stop = -6.6 + 13.2 * number / N_SECTIONS
    scene.play(Create(arc), run_time=0.7)
    scene.play(Transform(arc, rule), Write(head), run_time=1.0)
    scene.play(FadeIn(slug, run_time=0.2), slug.animate(run_time=0.7).move_to([stop, y, 0]))
    return VGroup(arc, head, slug)


RIGHT_X = 1.55                       # left edge of the text column beside a drawing


def column(*rows, top, buff=0.3):
    """Left-aligned rows in the text column, starting at height `top`."""
    return VGroup(*rows).arrange(DOWN, buff=buff, aligned_edge=LEFT).move_to([RIGHT_X, top, 0], aligned_edge=UL)


def caption(text, color=INK):
    """The one sentence under a drawing."""
    return Tex(text, color=color).scale(0.8).move_to([0, -3.15, 0])


def speed_plot(pulses, u, err, values=True):
    """Exit speed against pulse length with the measured shots. Returns (axes, frame, shots)."""
    ax = Axes(x_range=[30, 65, 5], y_range=[0, 1.25, 0.25], x_length=9.6, y_length=4.3, tips=False,
              axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05)).move_to([0.2, 0.2, 0])
    frame = VGroup(
        ax,
        *[MathTex(str(k)).scale(0.6).next_to(ax.c2p(k, 0), DOWN, buff=0.14) for k in range(35, 65, 5)],
        *[MathTex(f"{k:.1f}").scale(0.6).next_to(ax.c2p(30, k), LEFT, buff=0.14) for k in (0, 0.5, 1.0)],
        Tex("pulse length $T$ (ms)", color=MUTED).scale(0.65).next_to(ax, DOWN, buff=0.42),
        MathTex(r"u\ (\mathrm{m/s})", color=INK).scale(0.75).next_to(ax.c2p(30, 1.25), LEFT, buff=0.25))
    shots = VGroup()
    for T, uu, e in zip(pulses * 1e3, u, err):
        caps = [Line(ax.c2p(T, y) + 0.08 * LEFT, ax.c2p(T, y) + 0.08 * RIGHT, color=INK, stroke_width=2.5) for y in (uu - e, uu + e)]
        shot = VGroup(Line(ax.c2p(T, uu - e), ax.c2p(T, uu + e), color=INK, stroke_width=2.5), *caps,
                      Dot(ax.c2p(T, uu), radius=0.08, color=INK))
        if values:
            shot.add(MathTex(f"{uu:.2f}").scale(0.65).next_to(ax.c2p(T, uu - e), DOWN, buff=0.18))
        shots.add(shot)
    return ax, frame, shots


def dimension(a, b, label, side, scale=0.6, buff=0.12):
    """Dimension line from a to b with end ticks and a label on `side`."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0], 0]) * 0.09
    line = DoubleArrow(a, b, buff=0, color=MUTED, stroke_width=1.8, tip_length=0.11,
                       max_tip_length_to_length_ratio=0.3)
    ticks = VGroup(*[Line(p - n, p + n, color=MUTED, stroke_width=1.8) for p in (a, b)])
    text = MathTex(label, color=INK).scale(scale).next_to(line, side, buff=buff)
    return VGroup(line, ticks, text)
