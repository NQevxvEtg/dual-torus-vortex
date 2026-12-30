#!/usr/bin/env python3
"""
Direct, Verbatim Physics Port of s0xDk/ghostty-blackhole (blackhole.glsl, Pure Lens preset)
over a balanced, luminous twilight color-gradient sky (never dark near the poles, so the
black hole stays 100% geometrically round, and the emergent n=1 inner photon ring at b_crit
is resolved faithfully via 16x subpixel radial integration).

Checked line-for-line against https://github.com/s0xDk/ghostty-blackhole/blob/main/blackhole.glsl:
  - LENS_DEPTH = 13.0 (line 37)
  - Pure lens preset (line 184): disk gain = 0, disk opacity = 0, STAR_GAIN = 0.6
  - Exact Binet geodesic leapfrog (lines 480-564): a = -(3/2) h^2 x / r^5
  - Escaped background projection (lines 568-586):
      * 3D bent-ray procedural starfield stars(d) smeared into arcs & photon-ring glints
      * Sky-plane intersection at z = -LENS_DEPTH with mirrorUV(suv) & toward = smoothstep(0.05, 0.35, -d.z)
      * Keeps the real emergent n=1 photon ring at b ~ 2.59 r_s (never deleted!)
  - Far-field weak deflection with mild chromatic aberration ab = 0.035 (lines 453-473)
"""

import math
import os
import sys
import tempfile
import subprocess
import multiprocessing as mp
import numpy as np
import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo


B_CRIT = 2.5980762  # (3 * sqrt(3)) / 2


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_exact_glsl_lut(LENS_DEPTH=13.0, Z0=15.0, bmax=36.0):
    """
    Build ultra-fine radial lookup table of the EXACT blackhole.glsl geodesic integrator
    (lines 480-586), using dense non-uniform radial sampling around [2.50, 3.25] r_s so the
    narrow emergent n=1 inner photon ring (b ~ 2.585..2.604 r_s) and higher-order turns are
    captured without missing a single micro-radian!
    """
    # Dense sampling across photon sphere & inner turning region [2.50, 3.30]
    b1 = np.linspace(0.0, 2.50, 1000, endpoint=False)
    b2 = np.linspace(2.50, 2.66, 24000, endpoint=False)  # 0.0000067 r_s spacing across photon ring!
    b3 = np.linspace(2.66, 3.30, 8000, endpoint=False)
    b4 = np.linspace(3.30, bmax, 12000)
    b_vals = np.concatenate([b1, b2, b3, b4])
    b_safe = np.maximum(b_vals, 1e-6)

    rho = b_safe.copy()
    z = np.full_like(b_safe, Z0)
    vrho = np.zeros_like(b_safe)
    vz = np.full_like(b_safe, -1.0)
    h2 = b_safe * b_safe

    captured = np.zeros_like(b_vals, dtype=bool)
    done = np.zeros_like(b_vals, dtype=bool)

    # Use 180 symplectic leapfrog steps (same kick-drift-kick structure as blackhole.glsl lines 497-516,
    # with refined step size near r_ph = 1.5 r_s so n=1 and n=2 photon-ring orbits don't lose accuracy)
    for _ in range(180):
        active = ~(captured | done)
        if not np.any(active):
            break
        idx = np.where(active)[0]
        ra = rho[idx]
        za = z[idx]
        vra = vrho[idx]
        vza = vz[idx]
        h2a = h2[idx]

        r2 = ra * ra + za * za
        cap = r2 < 1.0
        esc = (~cap) & (((za < -Z0) & (vza < 0.0)) | (r2 > 4.0 * Z0 * Z0))
        if np.any(cap):
            captured[idx[cap]] = True
        if np.any(esc):
            done[idx[esc]] = True

        go = ~(cap | esc)
        if not np.any(go):
            break
        gi = idx[go]
        rg = ra[go]
        zg = za[go]
        vrg = vra[go]
        vzg = vza[go]
        h2g = h2a[go]

        r2g = r2[go]
        rl = np.sqrt(r2g)
        dt = np.clip(0.10 * rl, 0.014, 1.4)

        a1 = -1.5 * h2g / (r2g * r2g * rl)
        vrg += a1 * rg * (0.5 * dt)
        vzg += a1 * zg * (0.5 * dt)
        rg += vrg * dt
        zg += vzg * dt

        r2g = rg * rg + zg * zg
        rl = np.sqrt(np.maximum(r2g, 1e-12))
        a2 = -1.5 * h2g / (r2g * r2g * rl)
        vrg += a2 * rg * (0.5 * dt)
        vzg += a2 * zg * (0.5 * dt)

        rho[gi] = rg
        z[gi] = zg
        vrho[gi] = vrg
        vz[gi] = vzg

    # blackhole.glsl line 564: if (!captured && dot(x, x) < 4.0) captured = true;
    r2_end = rho * rho + z * z
    captured = captured | ((~captured) & (r2_end < 4.0))

    # Escaped ray direction d = normalize(v) in meridional plane: d = (dr_hat * cos/sin, dz_hat)
    vnorm = np.hypot(vrho, vz)
    dr_hat = np.where(captured, 0.0, vrho / np.maximum(vnorm, 1e-12))
    dz_hat = np.where(captured, -1.0, vz / np.maximum(vnorm, 1e-12))

    # Sky plane projection (blackhole.glsl lines 571-585):
    # DO NOT DELETE b < b_turn! Keep the real emergent n=1 (and n=2) photon ring!
    rho_hit = np.zeros_like(b_vals)
    toward = np.zeros_like(b_vals)
    ok = (~captured) & (dz_hat < -0.05)
    tpl = (-LENS_DEPTH - z[ok]) / dz_hat[ok]
    rho_hit[ok] = rho[ok] + dr_hat[ok] * tpl
    toward[ok] = smoothstep(0.05, 0.35, -dz_hat[ok])

    scale = np.where(ok, rho_hit / b_safe, 0.0)

    # Find primary Einstein ring R_E (where rho_hit crosses 0 in primary band b > 3.2)
    prim = np.where((b_vals > 3.2) & (rho_hit > 0.0))[0]
    R_E = float(b_vals[prim[0]])

    return {
        "b": b_vals,
        "captured": captured.astype(np.float32),
        "scale": scale.astype(np.float32),
        "toward": toward.astype(np.float32),
        "dr_hat": dr_hat.astype(np.float32),
        "dz_hat": dz_hat.astype(np.float32),
        "R_E": R_E,
    }


def mirror_uv(u):
    """Exact blackhole.glsl line 244: 1.0 - abs(1.0 - mod(u, 2.0))"""
    return 1.0 - np.abs(1.0 - np.mod(u, 2.0))


def eval_luminous_gradient_sky(u, v):
    """
    Luminous purple / ultraviolet / amethyst / lilac 2D nebula sky matching the
    Anti-Helmholtz dual-torus theme — with rich, organic 2D structure (NO grid,
    NO text, and NEVER near-black so the black hole shadow stays 100% round!).

    Why 2D structure matters for the transparent glass lens effect:
      A featureless vertical gradient changes almost nothing under horizontal
      deflection (u -> u + du), hiding the refraction. Organic curved nebula
      strata, silky lilac dust ribbons, and soft bokeh star-clouds let the eye
      immediately read the bending, magnification, dual-lobe inversion inside
      R_E, and concentric caustic compression around the photon ring.
    """
    um = mirror_uv(u)
    vm = mirror_uv(v)

    # Organic 2D domain warp for billowing amethyst nebula clouds (no grid lines)
    wx = um + 0.060 * np.sin(vm * 2.0 * math.pi * 2.0 + 0.7) + 0.025 * np.cos(um * 2.0 * math.pi * 3.0 - vm * 4.5)
    wy = vm + 0.045 * np.sin(um * 2.0 * math.pi * 2.0 - 0.5) + 0.020 * np.cos(vm * 2.0 * math.pi * 4.0 + um * 5.0)

    vw = np.clip(wy, 0.0, 1.0)

    # Balanced luminous purple palette (all stops well above black: L ~ 0.34..0.72)
    stops = np.array([0.00, 0.16, 0.34, 0.46, 0.50, 0.54, 0.66, 0.84, 1.00])
    cols = np.array([
        [0.24, 0.15, 0.48],  # luminous deep indigo-violet
        [0.34, 0.20, 0.62],  # rich royal amethyst
        [0.48, 0.30, 0.76],  # vibrant ultraviolet orchid
        [0.70, 0.54, 0.90],  # luminous soft lilac
        [0.90, 0.80, 0.98],  # pearlescent lavender equator
        [0.76, 0.52, 0.88],  # warm orchid-mauve
        [0.62, 0.32, 0.74],  # glowing plum-magenta
        [0.44, 0.20, 0.58],  # velvet violet-plum
        [0.30, 0.14, 0.46],  # luminous smoky amethyst
    ], dtype=np.float32)

    r = np.interp(vw, stops, cols[:, 0])
    g = np.interp(vw, stops, cols[:, 1])
    b = np.interp(vw, stops, cols[:, 2])
    base = np.stack([r, g, b], axis=-1)

    # Smooth 2D billowing cloud modulation + delicate curved silk filaments
    # so horizontal & vertical lens refraction both show dramatic glass warping!
    billow = (
        0.50
        + 0.26 * np.sin(wx * 2.0 * math.pi * 3.0 + wy * 2.0 * math.pi * 2.0)
        + 0.16 * np.cos(wx * 2.0 * math.pi * 5.0 - wy * 2.0 * math.pi * 4.0)
        + 0.08 * np.sin(wx * 2.0 * math.pi * 9.0 + wy * 2.0 * math.pi * 7.0)
    )
    ribbons = (
        0.50
        + 0.32 * np.sin(wy * 2.0 * math.pi * 7.0 + 0.85 * np.sin(wx * 2.0 * math.pi * 2.5))
        + 0.18 * np.cos(wy * 2.0 * math.pi * 13.0 - 0.55 * np.cos(wx * 2.0 * math.pi * 4.0))
    )
    # Sharp-yet-silky bright lilac ridges that bend into unmistakable glass arcs
    ridge = np.power(np.clip(ribbons, 0.0, 1.0), 4.0)

    mod = 0.78 + 0.28 * billow + 0.34 * ridge
    sky = base * mod[..., None]

    # Soft cool quartz-silver specular tint on the brightest nebula ridges
    ridge_col = np.array([0.94, 0.88, 1.00], dtype=np.float32)
    sky = sky * (1.0 - 0.32 * ridge[..., None]) + ridge_col * (0.32 * ridge[..., None])

    return np.clip(sky, 0.0, 1.0)


def hash21(px, py):
    """Exact vectorized port of blackhole.glsl lines 225-229."""
    x = np.mod(px * 234.34, 1.0)
    y = np.mod(py * 435.345, 1.0)
    d = x * (x + 34.23) + y * (y + 34.23)
    x = x + d
    y = y + d
    return np.mod(x * y, 1.0)


def eval_glsl_stars(dx, dy, dz, phase):
    """
    Exact vectorized port of blackhole.glsl stars(vec3 d) (lines 273-285),
    with periodic twinkle 2*pi*phase so the GIF loops seamlessly!
    Because it is indexed by the BENT 3D ray direction d, stars naturally smear into
    curved Einstein arcs AND concentrate into shimmering photon-ring arcs right around b_crit!
    """
    sph_x = np.arctan2(dx, -dz)
    sph_y = np.arcsin(np.clip(dy, -1.0, 1.0))
    gx = sph_x * 40.0
    gy = sph_y * 40.0
    idx = np.floor(gx)
    idy = np.floor(gy)

    h = hash21(idx, idy)
    mask = h >= 0.92
    out = np.zeros(dx.shape + (3,), dtype=np.float32)
    if not np.any(mask):
        return out

    fx = (gx[mask] - idx[mask]) - 0.5
    fy = (gy[mask] - idy[mask]) - 0.5
    ix = idx[mask]
    iy = idy[mask]
    hm = h[mask]

    off_x = (hash21(ix + 17.3, iy + 17.3) - 0.5) * 0.7
    off_y = (hash21(ix + 31.7, iy + 31.7) - 0.5) * 0.7
    dist = np.hypot(fx - off_x, fy - off_y)
    spark = 1.0 - smoothstep(0.0, 0.10, dist)

    # Integer harmonic twinkle (1 or 2 cycles per loop) for 100% seamless GIF wrap
    freq_int = 1.0 + np.floor(2.0 * hash21(ix + 5.1, iy + 5.1))
    tw = 0.74 + 0.26 * np.sin(2.0 * math.pi * phase * freq_int + 40.0 * hm)

    t_mix = hash21(ix + 2.9, iy + 2.9)[..., None]
    c_warm = np.array([1.0, 0.84, 0.64], dtype=np.float32)
    c_cool = np.array([0.78, 0.88, 1.0], dtype=np.float32)
    tint = c_warm * (1.0 - t_mix) + c_cool * t_mix

    amp = (spark * tw * ((hm - 0.92) / 0.08))[..., None]
    out[mask] = tint * amp
    return out


class VerbatimGhosttyGradientRenderer:
    def __init__(self, width=960, height=620):
        self.W = width
        self.H = height
        self.aspect = width / height
        self.hole_radius = 0.132
        self.LENS_DEPTH = 13.0  # actual blackhole.glsl line 37 default!
        self.STAR_GAIN = 0.60   # actual blackhole.glsl line 184 Pure lens preset!

        self.lut = build_exact_glsl_lut(LENS_DEPTH=self.LENS_DEPTH, Z0=15.0, bmax=38.0)
        self.R_E = self.lut["R_E"]
        self.world_H = B_CRIT / self.hole_radius

        xs = (np.arange(self.W) + 0.5) / self.W
        ys = (np.arange(self.H) + 0.5) / self.H
        self.uvx, self.uvy = np.meshgrid(xs, ys)

        # 4x4 subpixel grid (16 samples/pixel!) applied selectively in the near-horizon / photon-ring
        # annulus (b in [2.4, 3.5] r_s) so the narrow ~0.55 px emergent n=1 inner photon ring at b_crit
        # is resolved smoothly, crisply, and continuously around all 360 degrees with zero jaggies!
        g4 = (np.arange(4) + 0.5) / 4.0 - 0.5
        self.ss16 = [(ox / self.W, oy / self.H) for oy in g4 for ox in g4]
        self.ss4 = [
            (-0.25 / self.W, -0.25 / self.H),
            ( 0.25 / self.W, -0.25 / self.H),
            (-0.25 / self.W,  0.25 / self.H),
            ( 0.25 / self.W,  0.25 / self.H),
        ]

        self.overlay_rgba = self._build_overlay_layer()

    def _draw_math_subscript(self, ctx, base_text, sub_text, x, y, size, base_italic=True, sub_italic=False):
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC if base_italic else cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(size)
        ctx.move_to(x, y)
        ctx.show_text(base_text)
        ext = ctx.text_extents(base_text)
        x += ext.x_advance + (1.0 if base_italic else 0.4)

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC if sub_italic else cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(size * 0.64)
        ctx.move_to(x, y + size * 0.24)
        ctx.show_text(sub_text)
        sub_ext = ctx.text_extents(sub_text)
        return x + sub_ext.x_advance

    def _draw_rounded_rect(self, ctx, x, y, w, h, r):
        ctx.new_sub_path()
        ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        ctx.close_path()

    def _build_overlay_layer(self):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        ctx = cairo.Context(surf)
        ctx.set_antialias(cairo.ANTIALIAS_BEST)

        # ------------------------------------------------------------------
        # 1. Top Subtle Translucent Pill Header (doesn't darken the sky!)
        # ------------------------------------------------------------------
        ctx.save()
        top_grad = cairo.LinearGradient(0, 0, 0, 52)
        top_grad.add_color_stop_rgba(0.0, 0.05, 0.08, 0.16, 0.58)
        top_grad.add_color_stop_rgba(0.7, 0.05, 0.08, 0.16, 0.22)
        top_grad.add_color_stop_rgba(1.0, 0.05, 0.08, 0.16, 0.0)
        ctx.set_source(top_grad)
        ctx.rectangle(0, 0, self.W, 52)
        ctx.fill()

        layout = PangoCairo.create_layout(ctx)
        layout.set_markup(
            '<span font="DejaVu Sans Bold 9.2" letter_spacing="1600" foreground="#F2D6FF" alpha="96%">'
            'SCHWARZSCHILD BLACK HOLE</span>'
            '<span font="DejaVu Sans 9.0" letter_spacing="900" foreground="#D2B4FF" alpha="88%">'
            '   (DUAL-LOBE GRAVITATIONAL LENS)</span>'
        )
        t_w_px, _ = layout.get_pixel_size()
        assert 26 + t_w_px < self.W - 240, f"Header title too wide: {t_w_px}px"
        ctx.move_to(26, 15.0)
        PangoCairo.show_layout(ctx, layout)

        gx = self.W - 224
        gy = 26.0
        ctx.set_source_rgba(0.96, 0.97, 1.00, 0.95)
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(14.0)
        ctx.move_to(gx, gy)
        ctx.show_text("x")
        ctx.arc(gx + 2.8, gy - 11.0, 1.1, 0, 2 * math.pi)
        ctx.fill()
        ctx.arc(gx + 6.4, gy - 11.0, 1.1, 0, 2 * math.pi)
        ctx.fill()
        cur = gx + ctx.text_extents("x").x_advance + 4

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(13.5)
        ctx.move_to(cur, gy)
        ctx.show_text("= −")
        cur += ctx.text_extents("= −").x_advance + 4

        fx = cur
        ctx.set_font_size(10.5)
        ctx.move_to(fx + 2, gy - 7.0)
        ctx.show_text("3")
        ctx.move_to(fx + 2, gy + 6.5)
        ctx.show_text("2")
        ctx.set_line_width(1.0)
        ctx.move_to(fx, gy - 3.8)
        ctx.line_to(fx + 10.2, gy - 3.8)
        ctx.stroke()
        cur = fx + 14.5

        cur = self._draw_math_subscript(ctx, "r", "s", cur, gy, 13.0, base_italic=True, sub_italic=True) + 5.5

        fx2 = cur
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(11.0)
        ctx.move_to(fx2 + 1.5, gy - 6.8)
        ctx.show_text("h")
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(8.0)
        ctx.move_to(fx2 + 8.3, gy - 11.0)
        ctx.show_text("2")

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(11.0)
        ctx.move_to(fx2 + 2.0, gy + 6.6)
        ctx.show_text("r")
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(8.0)
        ctx.move_to(fx2 + 7.2, gy + 2.5)
        ctx.show_text("5")

        ctx.set_line_width(1.0)
        ctx.move_to(fx2, gy - 3.8)
        ctx.line_to(fx2 + 14.8, gy - 3.8)
        ctx.stroke()
        cur = fx2 + 18.5

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(14.0)
        ctx.move_to(cur, gy)
        ctx.show_text("x")
        cur += ctx.text_extents("x").x_advance + 8

        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(9.0)
        ctx.set_source_rgba(0.86, 0.92, 1.00, 0.85)
        ctx.move_to(cur, gy - 1)
        ctx.show_text("(null geodesic)")
        ctx.restore()

        # ------------------------------------------------------------------
        # 2. Bottom Frosted Glass Equation Plate
        # ------------------------------------------------------------------
        card_w = self.W - 52
        card_h = 114
        card_x = 26
        card_y = self.H - card_h - 16

        ctx.save()
        self._draw_rounded_rect(ctx, card_x, card_y, card_w, card_h, 11.0)
        bg_grad = cairo.LinearGradient(card_x, card_y, card_x + card_w, card_y + card_h)
        bg_grad.add_color_stop_rgba(0.0, 0.065, 0.055, 0.110, 0.82)
        bg_grad.add_color_stop_rgba(0.5, 0.055, 0.060, 0.115, 0.86)
        bg_grad.add_color_stop_rgba(1.0, 0.050, 0.070, 0.125, 0.82)
        ctx.set_source(bg_grad)
        ctx.fill_preserve()

        brd_grad = cairo.LinearGradient(card_x, card_y, card_x + card_w, card_y)
        brd_grad.add_color_stop_rgba(0.0, 0.82, 0.56, 0.98, 0.58)
        brd_grad.add_color_stop_rgba(0.5, 0.92, 0.84, 1.00, 0.44)
        brd_grad.add_color_stop_rgba(1.0, 0.66, 0.52, 0.96, 0.58)
        ctx.set_source(brd_grad)
        ctx.set_line_width(1.15)
        ctx.stroke()

        div_y = card_y + 56
        div_grad = cairo.LinearGradient(card_x + 22, div_y, card_x + card_w - 22, div_y)
        div_grad.add_color_stop_rgba(0.0, 0.82, 0.56, 0.98, 0.0)
        div_grad.add_color_stop_rgba(0.24, 0.84, 0.66, 0.98, 0.28)
        div_grad.add_color_stop_rgba(0.76, 0.72, 0.62, 0.96, 0.28)
        div_grad.add_color_stop_rgba(1.0, 0.66, 0.52, 0.96, 0.0)
        ctx.set_source(div_grad)
        ctx.set_line_width(0.85)
        ctx.move_to(card_x + 22, div_y)
        ctx.line_to(card_x + card_w - 22, div_y)
        ctx.stroke()

        # --- MAIN EQUATION ROW ---
        ey = card_y + 35.5
        ex = card_x + (card_w - 504.0) * 0.5

        ctx.set_source_rgba(0.98, 0.97, 1.00, 0.98)
        ex = self._draw_math_subscript(ctx, "y", "src", ex, ey, 21.5, base_italic=True, sub_italic=False) + 9

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(20.5)
        ctx.move_to(ex, ey)
        ctx.show_text("=")
        ex += ctx.text_extents("=").x_advance + 9

        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(21.5)
        ctx.move_to(ex, ey)
        ctx.show_text("y")
        ex += ctx.text_extents("y").x_advance + 4

        ctx.set_source_rgba(0.88, 0.86, 0.96, 0.92)
        ctx.set_line_width(1.55)
        ctx.move_to(ex + 6.0, ey - 22.0)
        ctx.curve_to(ex - 0.5, ey - 11.5, ex - 0.5, ey + 1.5, ex + 6.0, ey + 11.0)
        ctx.stroke()
        ex += 10.5

        ctx.set_source_rgba(0.98, 0.97, 1.00, 0.98)
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(20.5)
        ctx.move_to(ex, ey)
        ctx.show_text("1 −")
        ex += ctx.text_extents("1 −").x_advance + 8

        frac_w = 32.0
        ctx.set_source_rgba(0.96, 0.74, 0.78, 0.98)
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(16.0)
        ctx.move_to(ex + 3.0, ey - 10.2)
        ctx.show_text("R")
        ctx.set_font_size(10.0)
        ctx.move_to(ex + 14.8, ey - 7.2)
        ctx.show_text("E")
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(10.5)
        ctx.move_to(ex + 15.8, ey - 17.0)
        ctx.show_text("2")

        ctx.set_source_rgba(0.90, 0.88, 0.96, 0.86)
        ctx.set_line_width(1.2)
        ctx.move_to(ex, ey - 5.2)
        ctx.line_to(ex + frac_w, ey - 5.2)
        ctx.stroke()

        ctx.set_source_rgba(0.64, 0.84, 0.98, 0.98)
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(16.0)
        ctx.move_to(ex + 9.5, ey + 11.2)
        ctx.show_text("r")
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(10.5)
        ctx.move_to(ex + 17.8, ey + 5.2)
        ctx.show_text("2")
        ex += frac_w + 3.5

        ctx.set_source_rgba(0.88, 0.86, 0.96, 0.92)
        ctx.set_line_width(1.55)
        ctx.move_to(ex + 1.0, ey - 22.0)
        ctx.curve_to(ex + 7.5, ey - 11.5, ex + 7.5, ey + 1.5, ex + 1.0, ey + 11.0)
        ctx.stroke()
        ex += 14.0

        ctx.set_source_rgba(0.76, 0.78, 0.88, 0.50)
        ctx.arc(ex + 11, ey - 5.8, 2.0, 0, 2 * math.pi)
        ctx.fill()
        ex += 30.0

        ctx.set_source_rgba(0.90, 0.92, 0.98, 0.94)
        for var, sup, trail in [("r", "2", " = "), ("x", "2", " + "), ("y", "2", "")]:
            ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
            ctx.set_font_size(17.2)
            ctx.move_to(ex, ey)
            ctx.show_text(var)
            ex += ctx.text_extents(var).x_advance + 0.4
            ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            ctx.set_font_size(11.2)
            ctx.move_to(ex, ey - 8.2)
            ctx.show_text(sup)
            ex += ctx.text_extents(sup).x_advance
            if trail:
                ctx.set_font_size(17.2)
                ctx.move_to(ex, ey)
                ctx.show_text(trail)
                ex += ctx.text_extents(trail).x_advance

        ctx.set_source_rgba(0.76, 0.78, 0.88, 0.50)
        ctx.arc(ex + 16, ey - 5.8, 2.0, 0, 2 * math.pi)
        ctx.fill()
        ex += 34.0

        ctx.set_source_rgba(0.96, 0.74, 0.78, 0.96)
        ex = self._draw_math_subscript(ctx, "R", "E", ex, ey, 17.5, base_italic=True, sub_italic=True) + 6.5
        ctx.set_source_rgba(0.90, 0.92, 0.98, 0.94)
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(17.2)
        ctx.move_to(ex, ey)
        ctx.show_text("≈")
        ex += ctx.text_extents("≈").x_advance + 6.5

        rad_x = ex
        rad_top = ey - 16.5
        ctx.set_source_rgba(0.90, 0.90, 0.98, 0.92)
        ctx.set_line_width(1.25)
        ctx.move_to(rad_x, ey - 5.8)
        ctx.line_to(rad_x + 2.8, ey - 7.8)
        ctx.line_to(rad_x + 6.2, ey + 1.2)
        ctx.line_to(rad_x + 12.0, rad_top)
        ctx.line_to(rad_x + 65.0, rad_top)
        ctx.stroke()

        rx = rad_x + 14.5
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(16.2)
        ctx.move_to(rx, ey)
        ctx.show_text("2")
        rx += ctx.text_extents("2").x_advance + 3.0
        rx = self._draw_math_subscript(ctx, "r", "s", rx, ey, 16.2, base_italic=True, sub_italic=True) + 4.0
        ctx.select_font_face("DejaVu Serif", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(16.2)
        ctx.move_to(rx, ey)
        ctx.show_text("D")

        # --- THREE-COLUMN EXPLANATION ROW ---
        cols = [
            (
                "#E6CCFF",
                "PINCH WAIST  ·  y<sub>src</sub> = 0",
                '<i>y</i> = 0 ∪ <i>r</i> = <i>R</i><sub>E</sub>  at cusps (±<i>R</i><sub>E</sub>, 0)',
            ),
            (
                "#D2A2FF",
                "INVERTED LOBES  ·  b<sub>crit</sub> &lt; r &lt; R<sub>E</sub>",
                '1 − <i>R</i><sub>E</sub>²/<i>r</i>² &lt; 0  flips sky into inner domes',
            ),
            (
                "#B8D4FF",
                "PHOTON RING &amp; SHADOW  ·  b<sub>crit</sub>",
                '<i>r</i><sub>ph</sub> = 1.5 <i>r</i><sub>s</sub>  loops light; <i>b</i> &lt; 2.60 <i>r</i><sub>s</sub> falls in',
            ),
        ]

        inner_pad = 20.0
        col_w = (card_w - 2.0 * inner_pad) / 3.0
        for idx, (accent, heading, body) in enumerate(cols):
            cx_col = card_x + inner_pad + idx * col_w

            if idx > 0:
                ctx.set_source_rgba(0.84, 0.84, 0.94, 0.16)
                ctx.set_line_width(0.85)
                ctx.move_to(cx_col - 6, div_y + 10)
                ctx.line_to(cx_col - 6, card_y + card_h - 10)
                ctx.stroke()

            hr = int(accent[1:3], 16) / 255.0
            hg = int(accent[3:5], 16) / 255.0
            hb = int(accent[5:7], 16) / 255.0
            ctx.set_source_rgba(hr, hg, hb, 0.95)
            ctx.arc(cx_col + 8, div_y + 16.5, 2.8, 0, 2 * math.pi)
            ctx.fill()

            lay_h = PangoCairo.create_layout(ctx)
            lay_h.set_markup(
                f'<span font="DejaVu Sans Bold 7.6" letter_spacing="250" foreground="{accent}">{heading}</span>'
            )
            ctx.move_to(cx_col + 15, div_y + 10.5)
            PangoCairo.show_layout(ctx, lay_h)

            lay_b = PangoCairo.create_layout(ctx)
            lay_b.set_markup(
                f'<span font="DejaVu Serif 8.9" foreground="#E6ECF8" alpha="94%">{body}</span>'
            )
            ctx.move_to(cx_col + 15, div_y + 29.0)
            PangoCairo.show_layout(ctx, lay_b)

        ctx.restore()

        buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((self.H, self.W, 4))
        b_ch = buf[:, :, 0].astype(np.float32) / 255.0
        g_ch = buf[:, :, 1].astype(np.float32) / 255.0
        r_ch = buf[:, :, 2].astype(np.float32) / 255.0
        a_ch = buf[:, :, 3].astype(np.float32) / 255.0
        return np.stack([r_ch, g_ch, b_ch, a_ch], axis=-1)

    def _eval_samples(self, ux, uy, cx, cy, phase):
        """
        Verbatim evaluation of blackhole.glsl lines 427-586 on arbitrary 1D/2D coordinate arrays ux, uy!
        Includes:
          - Exact distance window: exp(-(plen / (7 * rh))^2)
          - Exact escaped background projection onto z = -LENS_DEPTH with mirrorUV & toward
          - Exact 3D bent-ray starfield stars(d) * STAR_GAIN * window
          - Mild chromatic aberration ab = 0.035 in far field (lines 462-468)
        """
        px = (ux - cx) * self.aspect
        py = (uy - cy)
        plen = np.hypot(px, py)
        plen_safe = np.maximum(plen, 1e-7)

        # World coordinates (pr.x = px*W, pr.y = -py*W, roll = 0 for upright Pure lens)
        b = plen * self.world_H
        window = np.exp(-((plen / (7.0 * self.hole_radius)) ** 2))

        b_lut = self.lut["b"]
        cap = np.interp(b, b_lut, self.lut["captured"])
        scale = np.interp(b, b_lut, self.lut["scale"])
        toward = np.interp(b, b_lut, self.lut["toward"])
        dr_hat = np.interp(b, b_lut, self.lut["dr_hat"])
        dz_hat = np.interp(b, b_lut, self.lut["dz_hat"])

        # Escaped 3D ray unit direction d = (dr_hat * (px/plen), dr_hat * (-py/plen), dz_hat)
        cos_phi = px / plen_safe
        sin_phi = -py / plen_safe
        dx_3d = dr_hat * cos_phi
        dy_3d = dr_hat * sin_phi

        # Lensed sky displacement spWin = p + (sp - p) * window
        sp_x = px * scale
        sp_y = py * scale
        disp_x = (sp_x - px) * window
        disp_y = (sp_y - py) * window

        # Mild chromatic aberration in outer field matching blackhole.glsl line 462
        ab = 0.035 * smoothstep(11.0, 22.0, b)
        has_ab = np.any(ab > 1e-4)
        if has_ab:
            su_r = cx + (px + disp_x * (1.0 - ab)) / self.aspect
            sv_r = cy + (py + disp_y * (1.0 - ab))
            su_g = cx + (px + disp_x) / self.aspect
            sv_g = cy + (py + disp_y)
            su_b = cx + (px + disp_x * (1.0 + ab)) / self.aspect
            sv_b = cy + (py + disp_y * (1.0 + ab))
            c_r = eval_luminous_gradient_sky(su_r, sv_r)[..., 0]
            c_g = eval_luminous_gradient_sky(su_g, sv_g)[..., 1]
            c_b = eval_luminous_gradient_sky(su_b, sv_b)[..., 2]
            sky_sample = np.stack([c_r, c_g, c_b], axis=-1)
        else:
            su = cx + (px + disp_x) / self.aspect
            sv = cy + (py + disp_y)
            sky_sample = eval_luminous_gradient_sky(su, sv)

        # Escaped procedural 3D stars(d) (blackhole.glsl line 570)
        star_col = eval_glsl_stars(dx_3d, dy_3d, dz_hat, phase) * (self.STAR_GAIN * window)[..., None]

        not_cap = (1.0 - cap)[..., None]
        bg = not_cap * (sky_sample * toward[..., None] + star_col)
        return bg

    def render_frame(self, phase):
        tau = 2.0 * math.pi * phase
        # Poised closed figure-8 orbit centered at (0.500, 0.435)
        cx = 0.500 + 0.068 * math.sin(tau)
        cy = 0.435 + 0.024 * math.sin(2.0 * tau)

        # Coarse b check to apply 16x subpixel supersampling across the photon-ring & inner-rim zone
        # [2.35, 3.65] r_s, and 4x supersampling everywhere else!
        b_center = np.hypot((self.uvx - cx) * self.aspect, self.uvy - cy) * self.world_H
        ring_zone = (b_center >= 2.35) & (b_center <= 3.65)
        outer_zone = ~ring_zone

        col = np.zeros((self.H, self.W, 3), dtype=np.float32)

        # 4x supersampling on smooth outer region
        ux_o = self.uvx[outer_zone]
        uy_o = self.uvy[outer_zone]
        acc_o = np.zeros((ux_o.shape[0], 3), dtype=np.float32)
        for ox, oy in self.ss4:
            acc_o += self._eval_samples(ux_o + ox, uy_o + oy, cx, cy, phase)
        col[outer_zone] = acc_o * 0.25

        # 16x supersampling on photon-ring & inner turning zone so the emergent n=1 inner photon ring
        # is 100% smooth, unbroken, and geometrically round!
        if np.any(ring_zone):
            ux_r = self.uvx[ring_zone]
            uy_r = self.uvy[ring_zone]
            acc_r = np.zeros((ux_r.shape[0], 3), dtype=np.float32)
            for ox, oy in self.ss16:
                acc_r += self._eval_samples(ux_r + ox, uy_r + oy, cx, cy, phase)
            col[ring_zone] = acc_r * (1.0 / 16.0)

        col = np.clip(col, 0.0, 1.0)

        # Composite crisp Cairo equation overlay
        ov_rgb = self.overlay_rgba[:, :, :3]
        ov_a = self.overlay_rgba[:, :, 3:4]
        out = col * (1.0 - ov_a) + ov_rgb
        return np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def save_png(rgb_u8, path):
    h, w, _ = rgb_u8.shape
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb_u8[:, :, 2]
    bgra[:, :, 1] = rgb_u8[:, :, 1]
    bgra[:, :, 2] = rgb_u8[:, :, 0]
    bgra[:, :, 3] = 255
    surf = cairo.ImageSurface.create_for_data(bgra, cairo.FORMAT_ARGB32, w, h)
    surf.write_to_png(path)


_WORKER_RENDERER = None


def _init_worker():
    global _WORKER_RENDERER
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_RENDERER = VerbatimGhosttyGradientRenderer(width=960, height=620)


def _render_worker(args):
    i, n_frames, frame_dir = args
    phase = i / n_frames
    frame = _WORKER_RENDERER.render_frame(phase)
    save_png(frame, os.path.join(frame_dir, f"frame_{i:04d}.png"))
    return i


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    default_out = (
        os.path.join(repo_root, "assets", "test_schwarzschild_lens.png")
        if mode == "test"
        else os.path.join(repo_root, "assets", "schwarzschild-dual-lobe-lens.gif")
    )
    out_path = sys.argv[2] if len(sys.argv) > 2 else default_out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if mode == "test":
        renderer = VerbatimGhosttyGradientRenderer(width=960, height=620)
        print(f"Exact blackhole.glsl LUT ready: b_crit={B_CRIT:.4f} r_s, R_E={renderer.R_E:.3f} r_s (D={renderer.LENS_DEPTH} r_s)")
        frame = renderer.render_frame(0.0)
        save_png(frame, out_path)
        print(f"Saved test frame -> {out_path}")
    elif mode == "gif":
        n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 96
        fps = int(sys.argv[4]) if len(sys.argv) > 4 else 24
        n_workers = min(12, os.cpu_count() or 4)
        with tempfile.TemporaryDirectory(prefix="schwarzschild_lens_") as frame_dir:
            tasks = [(i, n_frames, frame_dir) for i in range(n_frames)]
            with mp.Pool(processes=n_workers, initializer=_init_worker) as pool:
                done = 0
                for _ in pool.imap_unordered(_render_worker, tasks):
                    done += 1
                    if done % 16 == 0 or done == n_frames:
                        print(f"Rendered {done}/{n_frames} frames", flush=True)

            palette_path = os.path.join(frame_dir, "palette.png")
            subprocess.run([
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", os.path.join(frame_dir, "frame_%04d.png"),
                "-vf", "palettegen=max_colors=256:stats_mode=full",
                palette_path,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            subprocess.run([
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", os.path.join(frame_dir, "frame_%04d.png"),
                "-i", palette_path,
                "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                "-loop", "0",
                out_path,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Saved GIF -> {out_path} ({size_mb:.2f} MB, {n_frames} frames @ {fps} fps)")


if __name__ == "__main__":
    main()
