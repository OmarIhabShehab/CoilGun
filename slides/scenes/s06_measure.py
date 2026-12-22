"""Scene 6: how the exit speeds were measured (coilgun.measure).

Storyboard (one click each):
  The real 240 fps footage of the 45 ms launch, looping / the wall dashes as a ruler /
  the depth correction / tracking, with the distance graph filling in step /
  the slope at the exit is the speed / the six measured speeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *  # noqa: E402,F403
from PIL import Image as PILImage  # noqa: E402

from art import caption, header, speed_plot  # noqa: E402
from coilgun.measure import CAPTURE_FPS, DEPTH_FACTOR, DEPTH_FACTOR_ERR  # noqa: E402
from data import ASSETS, RESULTS, measured, track  # noqa: E402
from style import ACCENT, ACCENT_DK, BG, FAINT, INK, MODEL1, MUTED, STEEL, STEEL_DK, Slide  # noqa: E402

PULSE = 45
FLIGHT = ASSETS / f"flight_{PULSE}ms"
INFO = json.load(open(FLIGHT / "flight.json"))
SHOWN_FPS = 10                                            # footage frames per second of the talk
FRAMES = {i: np.array(PILImage.open(FLIGHT / f"{i:03d}.jpg")) for i in range(INFO["first"], INFO["last"] + 1)}


class Footage:
    """The launch footage at a given place and size; maps picture pixels to scene points."""

    def __init__(self, centre, width, crop=INFO["width"]):
        self.centre, self.width, self.crop = np.array([*centre, 0.0]), width, crop     # keeps the leftmost `crop` pixels
        self.k = width / crop
        self.height = INFO["height"] * self.k

    def image(self, frame):
        return ImageMobject(FRAMES[frame][:, :self.crop]).stretch_to_fit_width(self.width).stretch_to_fit_height(self.height).move_to(self.centre)

    def p(self, x, y):
        return self.centre + self.k * np.array([x - self.crop / 2, INFO["height"] / 2 - (y - INFO["y0"]), 0])

    def player(self, clock):
        """Shows the frame number held by the tracker `clock`."""
        def show(m):
            f = int(np.clip(np.floor(clock.get_value() + 1e-6), INFO["first"], INFO["last"]))
            m.pixel_array = self.image(f).pixel_array
        return self.image(INFO["first"]).add_updater(show)

    def border(self):
        return Rectangle(width=self.width, height=self.height, color=FAINT, stroke_width=2).move_to(self.centre)


class MeasureScene(Slide):
    def construct(self):
        pulses, u, err = measured()
        n45 = int(np.argmin(np.abs(pulses * 1e3 - PULSE)))
        n_frames = INFO["last"] - INFO["first"] + 1

        # ---- the footage --------------------------------------------------------------------
        self.next_slide(auto_next=True, notes="This is our real launch, filmed with a phone.")
        header(self, 5, "Asking the real slug")
        big = Footage((0, 0.35), 11.0)
        clock = ValueTracker(INFO["first"])
        film, edge = big.player(clock), big.border()
        t1 = caption(rf"We filmed every launch at {CAPTURE_FPS:.0f} frames per second (shown {CAPTURE_FPS / SHOWN_FPS:.0f}$\times$ slower).")
        joke = Tex("Runway sponsored by a protein bar (owner unknown).", color=MUTED).scale(0.6)
        joke.next_to(edge, DOWN, buff=0.3).align_to(edge, LEFT)
        point = CurvedArrow(joke.get_top() + 0.06 * UP + 1.2 * LEFT, big.p(215, INFO["y0"] + 330), angle=-0.6, color=ACCENT,
                            stroke_width=3, tip_length=0.14)
        self.play(FadeIn(film), FadeIn(edge), FadeIn(t1), run_time=0.8)
        self.wait(0.6)
        self.play(FadeIn(joke), Create(point), run_time=0.7)

        self.next_slide(loop=True, notes="Our real 45 ms launch, filmed with a phone in slow motion. The slug leaves the coil and flies to the left. "
                                         "It repeats until you click. Do not mention the sponsor; let them find it.")
        self.play(clock.animate.set_value(INFO["last"] + 0.99), run_time=n_frames / SHOWN_FPS, rate_func=linear)

        # ---- the ruler ------------------------------------------------------------------------
        self.next_slide(notes="To turn pixels into centimetres we drew dashes on the wall, one centimetre apart. The script finds them "
                              "and fits their spacing.")
        clock.set_value(INFO["first"])
        film.update()
        film.clear_updaters()
        wall_x = [x for x in INFO["dash_x"] if x < 540]                  # the last one lies on the coil's edge
        marks = VGroup(*[Line(big.p(x, INFO["dash_y"] - 16), big.p(x, INFO["dash_y"] + 10), color=ACCENT_DK, stroke_width=5)
                         for x in wall_x])
        a, b = wall_x[-3:-1]
        span = VGroup(DoubleArrow(big.p(a, INFO["dash_y"] - 38), big.p(b, INFO["dash_y"] - 38), buff=0, color=ACCENT_DK, stroke_width=3,
                                  tip_length=0.12, max_tip_length_to_length_ratio=0.4))
        span.add(Tex("1 cm", color=ACCENT_DK).scale(0.7).next_to(span[0], UP, buff=0.08))
        t2 = caption(rf"Dashes 1 cm apart on the wall are our ruler: 1 cm = {INFO['px_per_cm']:.1f} pixels.", ACCENT_DK)
        self.play(FadeOut(t1), FadeIn(t2), FadeOut(joke), FadeOut(point), run_time=0.7)
        self.play(LaggedStart(*[Create(m) for m in marks[::-1]], lag_ratio=0.25), run_time=1.6)
        self.play(FadeIn(span), run_time=0.7)

        # ---- depth ------------------------------------------------------------------------------
        self.next_slide(notes="One catch. The slug flies closer to the camera than the wall, so against the ruler it looks bigger, and faster, "
                              "than it is. We know its true size, so we can work out the factor and divide by it.")
        self.play(FadeOut(Group(film, edge, marks, span, t2)), run_time=0.7)
        eye, wall_x = np.array([-5.2, 0.3, 0]), 4.2
        slug_x = eye[0] + (wall_x - eye[0]) / DEPTH_FACTOR                       # drawn with the measured ratio
        s = 1.25
        cam = VGroup(RoundedRectangle(corner_radius=0.08, width=0.35, height=1.1, color=STEEL_DK, fill_color=STEEL_DK, fill_opacity=1),
                     Circle(radius=0.11, color=ACCENT, fill_color=ACCENT, fill_opacity=1).shift(0.18 * RIGHT)).move_to(eye + 0.2 * LEFT)
        wall = Line([wall_x, -1.9, 0], [wall_x, 2.4, 0], color=MUTED, stroke_width=5)
        slug = RoundedRectangle(corner_radius=0.05, width=0.24, height=2 * s, color=STEEL_DK, stroke_width=1.5, fill_color=STEEL, fill_opacity=1)
        slug.move_to([slug_x, eye[1], 0])
        rays = VGroup(*[Line(eye, [wall_x, eye[1] + sg * s * DEPTH_FACTOR, 0], color=ACCENT, stroke_width=2.5) for sg in (1, -1)])
        seen = Line([wall_x, eye[1] - s * DEPTH_FACTOR, 0], [wall_x, eye[1] + s * DEPTH_FACTOR, 0], color=MODEL1, stroke_width=9)
        words = VGroup(Tex("camera", color=MUTED).scale(0.7).next_to(cam, DOWN, buff=0.2), Tex("slug").scale(0.7).next_to(slug, DOWN, buff=0.3),
                       Tex("wall with\\\\the ruler", color=MUTED).scale(0.7).next_to(wall, RIGHT, buff=0.25).set_y(-1.3))
        looks = Tex("the size\\\\it seems", color=MODEL1).scale(0.7).next_to(seen, RIGHT, buff=0.25)
        t3 = caption(rf"The slug is closer than the wall, so it looks {DEPTH_FACTOR:.2f} times too big and too fast.", MODEL1)
        fix = Tex(rf"known size vs. apparent size: $\div\,({DEPTH_FACTOR:.2f} \pm {DEPTH_FACTOR_ERR:.2f})$", color=INK).scale(0.7).move_to([0, -2.4, 0])
        self.play(FadeIn(cam), FadeIn(wall), FadeIn(slug), FadeIn(words), run_time=0.9)
        self.play(Create(rays), run_time=1.4)
        self.bring_to_front(slug, cam)
        self.play(Create(seen), FadeIn(looks), FadeIn(t3), run_time=1.0)
        self.play(FadeIn(fix), run_time=0.8)

        # ---- tracking ------------------------------------------------------------------------------
        self.next_slide(notes="Now the script finds the slug in every frame and marks its centre. Each frame gives one point: "
                              "how far it has gone, and when.")
        self.play(FadeOut(VGroup(cam, wall, slug, rays, seen, words, looks, t3, fix)), run_time=0.7)
        tt, dist = track(PULSE)
        rec = next(r for r in json.load(open(RESULTS / "tracks.json")) if r["pulse_ms"] == PULSE)
        where = {d["frame"]: (d["cx"], d["cy"]) for d in rec["detections"]}
        fitted = rec["fitted_frames"]
        small = Footage((-3.45, 0.55), 6.3, crop=700)
        clock = ValueTracker(INFO["first"])
        film, edge = small.player(clock), small.border()
        ax = Axes(x_range=[0, 0.085, 0.02], y_range=[0, 0.08, 0.02], x_length=5.0, y_length=4.0, tips=False,
                  axis_config=dict(color=MUTED, stroke_width=1.8, tick_size=0.05)).move_to([4.0, 0.25, 0])
        nums = VGroup(*[MathTex(str(k)).scale(0.55).next_to(ax.c2p(k / 1e3, 0), DOWN, buff=0.12) for k in (0, 20, 40, 60, 80)],
                      *[MathTex(str(k)).scale(0.55).next_to(ax.c2p(0, k / 1e2), LEFT, buff=0.12) for k in (2, 4, 6, 8)])
        names = VGroup(Tex("time (ms)", color=MUTED).scale(0.6).next_to(ax, DOWN, buff=0.38),
                       Tex("distance (cm)", color=MUTED).scale(0.6).next_to(ax.c2p(0, 0.08), UP, buff=0.15))

        def dots(place, radius, colour):
            def draw():
                now = np.floor(clock.get_value() + 1e-6)
                return VGroup(*[Dot(place(i, f), radius=radius, color=colour, stroke_color=BG, stroke_width=1.2) for i, f in enumerate(fitted) if f <= now])
            return always_redraw(draw)

        on_film = dots(lambda i, f: small.p(*where[f]), 0.055, ACCENT_DK)
        on_plot = dots(lambda i, f: ax.c2p(tt[i], dist[i]), 0.06, ACCENT_DK)
        t4 = caption("Find the slug in every frame, and plot how far it has gone.")
        self.play(FadeIn(film), FadeIn(edge), FadeIn(ax), FadeIn(nums), FadeIn(names), FadeIn(t4), run_time=0.9)
        self.add(on_film, on_plot)
        self.play(clock.animate.set_value(INFO["last"] + 0.5), run_time=5.0, rate_func=linear)
        for m in (film, on_film, on_plot):
            m.clear_updaters()

        # ---- the slope ----------------------------------------------------------------------------------
        self.next_slide(notes="The slope of this curve is the speed. It bends a little because friction slows the slug, so we fit the curve and "
                              "take the slope at the moment it leaves the coil.")
        a2, a1, a0 = np.polyfit(tt, dist, 2)
        assert abs(a1 - u[n45]) < 5e-4
        g = np.linspace(0, tt[-1], 60)
        fit = VMobject(stroke_color=ACCENT, stroke_width=4).set_points_smoothly([ax.c2p(x, a0 + a1 * x + a2 * x * x) for x in g])
        t_end = 0.078
        tangent = DashedLine(ax.c2p(0, a0), ax.c2p(t_end, a0 + a1 * t_end), color=INK, stroke_width=3, dash_length=0.1)
        result = MathTex(rf"u = {u[n45]:.2f} \pm {err[n45]:.2f}\ \mathrm{{m/s}}", color=ACCENT_DK).scale(0.95).move_to([-3.45, -1.95, 0])
        t5 = caption("The slope as it leaves the coil is the exit speed.", ACCENT_DK)
        self.play(Create(fit), FadeOut(t4), FadeIn(t5), run_time=1.4)
        self.play(Create(tangent), run_time=1.2)
        self.play(FadeIn(result, shift=0.2 * UP), run_time=0.8)

        # ---- all six ---------------------------------------------------------------------------------------
        self.next_slide(notes="Same method for all six launches. The bars are the scatter of the tracking. The depth correction adds about "
                              "four percent that would move all six points together. The slug is fastest somewhere in the middle and "
                              "clearly slower at 60 milliseconds.")
        self.play(FadeOut(Group(film, edge, ax, nums, names, on_film, on_plot, fit, tangent, result, t5)), run_time=0.7)
        _, frame, shots = speed_plot(pulses, u, err)
        t6 = caption("Six launches, six measured speeds.")
        self.play(FadeIn(frame), FadeIn(t6), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(k, shift=0.2 * UP) for k in shots], lag_ratio=0.4), run_time=2.6)

        self.next_slide(auto_next=True)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
