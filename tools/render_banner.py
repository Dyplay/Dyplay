"""Renders assets/banner.svg: DYPLAY as 2D ASCII text that turns into a lit 3D
ASCII object, spins while a donut orbits it, and flattens back again.

    pip install numpy pillow fonttools brotli
    python tools/render_banner.py [--sheet preview.png]
"""
import argparse
import base64
import io
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = "C:/Windows/Fonts/"
MONO = FONTS + "CascadiaMono.ttf"      # SIL Open Font License, embedded as a subset
FACE = FONTS + "ARLRDBD.TTF"           # only used as a shape for the 3D letters
FACE_FALLBACK = FONTS + "ariblk.ttf"

COLS, ROWS = 120, 30
CW, CH = 7, 14                          # cell size in SVG units
SX, SY = 4, 8                           # samples per cell (square samples)
W, H = COLS * SX, ROWS * SY
UNIT = CW / SX                          # SVG units per sample
SECONDS, FPS = 12, 12
FRAMES = SECONDS * FPS
STILL = 17                              # shown when animations are switched off

WORD = "DYPLAY"
TW, TH, DEPTH = 384.0, 112.0, 44.0       # letter block in samples
CAM = 980.0
CY = H * 0.445
FLOOR = 80.0
LINES = [
    "Frontend & Backend Web Developer",
    "Student from Austria",
    "web apps, desktop apps, games and tools",
]

BG = "#000000"
PALETTE = {
    # front of the letters, dark to light
    "a": "#8c8c8c", "b": "#b4b4b4", "c": "#d6d6d6", "d": "#f0f0f0", "e": "#ffffff",
    # sides
    "f": "#333333", "g": "#444444", "h": "#595959", "i": "#737373",
    # donut dough
    "j": "#3d3d3d", "k": "#5c5c5c", "l": "#7d7d7d",
    # donut icing
    "m": "#5e5e5e", "n": "#828282", "o": "#a6a6a6", "p": "#cfcfcf",
    # sprinkles, shadow, caption
    "q": "#ffffff", "r": "#ffffff", "s": "#2b2b2b", "t": "#b0b0b0", "u": "#ffffff",
}
KEYS = list(PALETTE)
FRONT, SIDE, DOUGH, ICING, SPR1, SPR2 = range(6)
RAMP = {FRONT: "abcde", SIDE: "fghi", DOUGH: "jkl", ICING: "mnop", SPR1: "q", SPR2: "r"}
GLYPHS = " .'`,:;-_~=+*!|/\\()[]{}?%#@$0OQXxvocsnuzYVTLJ7il1tfrIjM8WmwbdpqgHNUDAPKZESBRG"


# ---------------------------------------------------------------- geometry

def letter_points():
    """Points on the letter faces and walls: xyz, normal, material."""
    ss = 4
    path = FACE if os.path.exists(FACE) else FACE_FALLBACK
    font = ImageFont.truetype(path, 400)
    track = [0, 6, 22, 24, -4, -2]                  # extra space before each letter
    im = Image.new("L", (2400, 700), 0)
    d, x = ImageDraw.Draw(im), 60
    for c, extra in zip(WORD, track):
        x += extra
        d.text((x, 60), c, fill=255, font=font)
        x += font.getlength(c)
    im = im.filter(ImageFilter.MaxFilter(19))       # heavier strokes read better in ASCII
    im = im.crop(im.getbbox()).resize((int(TW * ss), int(TH * ss)), Image.LANCZOS)
    pad = Image.new("L", (im.width + 32, im.height + 32), 0)
    pad.paste(im, (16, 16))
    solid = np.asarray(pad, float) / 255
    soft = np.asarray(pad.filter(ImageFilter.GaussianBlur(5)), float) / 255
    gy, gx = np.gradient(soft)
    mask = solid > 0.5
    hgt, wid = mask.shape

    def centre(ix, iy):
        return (ix - wid / 2) / ss, (iy - hgt / 2) / ss

    # faces; the blurred mask gives a rounded edge that catches the light
    step = 2
    yy, xx = np.mgrid[0:hgt:step, 0:wid:step]
    keep = mask[yy, xx]
    yy, xx = yy[keep], xx[keep]
    x, y = centre(xx, yy)
    nx, ny = -gx[yy, xx] * 9, -gy[yy, xx] * 9
    parts = []
    for side in (-1, 1):
        n = np.stack([nx, ny, np.full_like(nx, side)], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        p = np.stack([x, y, np.full_like(x, side * 0.5)], 1)
        parts.append((p, n, np.full(len(p), FRONT if side < 0 else SIDE)))

    # walls
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    ey, ex = np.nonzero(edge)
    ey, ex = ey[::2], ex[::2]
    x, y = centre(ex, ey)
    n = np.stack([-gx[ey, ex], -gy[ey, ex], np.zeros(len(ex))], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    for z in np.linspace(-0.5, 0.5, 58):
        parts.append((np.stack([x, y, np.full_like(x, z)], 1), n, np.full(len(x), SIDE)))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def donut_points(major=27.0, minor=13.5):
    rng = np.random.default_rng(7)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 260, False), np.linspace(0, 2 * np.pi, 130, False))
    u, v = u.ravel(), v.ravel()
    n = np.stack([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)], 1)
    p = np.stack([(major + minor * np.cos(v)) * np.cos(u), minor * np.sin(v),
                  (major + minor * np.cos(v)) * np.sin(u)], 1)
    drip = -0.12 + 0.2 * np.sin(u * 5) + 0.1 * np.sin(u * 8 + 1)
    mat = np.where(-n[:, 1] > drip, ICING, DOUGH)
    for i in range(46):
        a, b = rng.uniform(0, 2 * np.pi), rng.uniform(-2.5, -0.65)
        d = np.stack([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)])
        c = np.array([(major + minor * np.cos(b)) * np.cos(a), minor * np.sin(b),
                      (major + minor * np.cos(b)) * np.sin(a)])
        near = (np.linalg.norm(p - c, axis=1) < 3.1) & (n @ d > 0.4)
        mat[near] = SPR1 if i % 2 else SPR2
    return p, n, mat


# ---------------------------------------------------------------- animation

def ease(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array({
        "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }[axis])


def pose(t):
    solid = ease(t, 1.7, 2.9) * (1 - ease(t, 9.5, 10.6))
    yaw = -29 * ease(t, 1.8, 3.3) + 58 * ease(t, 3.4, 5.4) + 331 * ease(t, 5.6, 9.9)
    return {
        "solid": solid,
        "yaw": yaw,
        "pitch": 13 * solid,
        "wave": (1 - ease(t, 1.2, 2.2)) + ease(t, 10.3, 11.2),
        "donut": ease(t, 2.4, 3.4) * (1 - ease(t, 9.2, 10.0)),
        "orbit": -200 + (t - 2.4) * 98,
    }


LIGHT = np.array([-0.45, -0.72, -0.62])
LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, -1.0])
HALF /= np.linalg.norm(HALF)


def project(p):
    k = CAM / (CAM + p[:, 2])
    return W / 2 + p[:, 0] * k, CY + p[:, 1] * k


def splat(buf, p, n, mat):
    zbuf, lum, mats = buf
    facing = (n * (p + [0, 0, CAM])).sum(1) < 0
    p, n, mat = p[facing], n[facing], mat[facing]
    diff = np.clip(n @ LIGHT, 0, 1)
    spec = np.clip(n @ HALF, 0, 1) ** 18
    val = np.clip(0.2 + 0.72 * diff + 0.45 * spec, 0, 1)
    x, y = project(p)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    idx, z = (iy * W + ix)[ok], p[ok, 2]
    order = np.argsort(-z, kind="stable")          # far first, near wins
    idx, z, val, mat = idx[order], z[order], val[ok][order], mat[ok][order]
    last = np.full(W * H, -1)
    last[idx] = np.arange(len(idx))
    hit = np.nonzero(last >= 0)[0]
    src = last[hit]
    win = z[src] < zbuf[hit]
    hit, src = hit[win], src[win]
    zbuf[hit], lum[hit], mats[hit] = z[src], val[src], mat[src]


# ---------------------------------------------------------------- glyph matching

def glyph_vectors():
    """Ink of every glyph in a 2x4 grid, so edges pick a glyph of the right shape."""
    size = 96
    font = ImageFont.truetype(MONO, size)
    adv = font.getlength("M")
    ch = adv * CH / CW
    asc = ch * 0.78
    out = []
    for g in GLYPHS:
        im = Image.new("L", (int(adv), int(ch)), 0)
        ImageDraw.Draw(im).text((0, asc), g, fill=255, font=font, anchor="ls")
        out.append(np.asarray(im.resize((2, 4), Image.BOX), float).ravel() / 255)
    v = np.array(out)
    return v / v.max(0).clip(0.25)


SHAPES = GVEC = DONUT = None


def init():
    global SHAPES, GVEC, DONUT
    SHAPES, DONUT, GVEC = letter_points(), donut_points(), glyph_vectors()


def caption(t):
    slot = SECONDS / len(LINES)
    i = int(t // slot)
    text, s = LINES[i], t - i * slot
    n = min(len(text), int(s * 26)) if s < 3.1 else max(0, int(len(text) * (1 - (s - 3.1) / 0.75)))
    return text[:n], len(text)


def frame(i):
    t = i / FPS
    s = pose(t)
    p, n, mat = SHAPES
    buf = (np.full(W * H, 1e9), np.zeros(W * H), np.full(W * H, -1))

    p = p * [1, 1, max(DEPTH * s["solid"], 0.02)]
    if s["wave"] > 0:
        p = p.copy()
        p[:, 1] += s["wave"] * 7.5 * np.sin(p[:, 0] / 46 - t * 2 * np.pi / 2)
    r = rot("x", -s["pitch"]) @ rot("y", s["yaw"])
    world = p @ r.T
    if s["solid"] < 0.02:
        keep = mat == FRONT
        splat(buf, world[keep], (n @ r.T)[keep], mat[keep])
    else:
        splat(buf, world, n @ r.T, mat)

    shadow = np.zeros(W * H, bool)

    def cast(points):
        q = points.copy()
        q[:, 0] += (FLOOR - q[:, 1]) * 0.12
        q[:, 1] = FLOOR
        x, y = project(q @ rot("x", -s["pitch"]).T)
        ix, iy = x.astype(int), y.astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        shadow[(iy * W + ix)[ok]] = True

    if s["solid"] > 0.35:
        cast((p @ rot("y", s["yaw"]).T)[::5])
    if s["donut"] > 0.03:
        dp, dn, dm = DONUT
        q = rot("y", 25) @ rot("x", 52 + 22 * math.sin(t * 1.7)) @ rot("y", t * 150)
        a = math.radians(s["orbit"])
        pos = np.array([math.cos(a) * 190, -8 + 26 * math.sin(a * 1.5 + 0.6), math.sin(a) * 150])
        dp = dp @ q.T * s["donut"] + pos
        tilt = rot("x", -s["pitch"])
        splat(buf, dp @ tilt.T, dn @ q.T @ tilt.T, dm)
        if s["solid"] > 0.35:
            cast(dp[::3])

    lum, mats = (b.reshape(H, W) for b in buf[1:])
    cover = mats >= 0
    cell = lambda a: a.reshape(ROWS, SY, COLS, SX).transpose(0, 2, 1, 3).reshape(ROWS, COLS, -1)
    cl, cm, cc = cell(lum), cell(mats), cell(cover)
    frac = cc.mean(2)
    mean = np.where(frac > 0, (cl * cc).sum(2) / np.maximum(cc.sum(2), 1), 0)
    ink = np.where(cover, 0.25 + 0.75 * lum, 0).reshape(ROWS, 4, SY // 4, COLS, 2, SX // 2).mean((2, 5))
    ink = ink.transpose(0, 2, 1, 3).reshape(ROWS, COLS, 8)
    top = ink.max(2, keepdims=True)
    sharp = np.where(top > 0, (ink / np.maximum(top, 1e-6)) ** 1.6 * top, 0)
    best = ((sharp[:, :, None, :] - GVEC[None, None]) ** 2).sum(3).argmin(2)
    shade = cell(shadow.reshape(H, W)).mean(2)

    rng = np.random.default_rng(11)
    noise = rng.random((ROWS, COLS))
    burst = np.random.default_rng(1000 + i)
    glitch = max(0.0, 1 - abs(t - 1.95) / 0.35, 1 - abs(t - 10.2) / 0.35) * 0.35
    chars = np.full((ROWS, COLS), " ", dtype="<U1")
    cols = np.full((ROWS, COLS), " ", dtype="<U1")
    for y in range(ROWS):
        for x in range(COLS):
            if frac[y, x] < 0.12:
                if shade[y, x] > 0.1:
                    chars[y, x], cols[y, x] = (":" if shade[y, x] > 0.55 else "."), "s"
                continue
            m = np.bincount(cm[y, x][cc[y, x]]).argmax()
            ramp = RAMP[m]
            lv = mean[y, x]
            if m == FRONT:
                sweep = math.exp(-(((x + y * 1.6 - (t % 3) * 75 + 20) / 9) ** 2))
                flat = 0.62 + 0.4 * sweep
                lv = (0.42 + 0.58 * lv) * s["solid"] + flat * (1 - s["solid"])
            elif m == SIDE:
                lv *= 0.82
            c = GLYPHS[best[y, x]]
            if m == FRONT and frac[y, x] > 0.8 and noise[y, x] > s["solid"] * 1.05:
                c = WORD[(x + 2 * y - int(t * 5)) % len(WORD)]
            if glitch and burst.random() < glitch:
                c = GLYPHS[burst.integers(1, len(GLYPHS))]
            if c == " ":
                c = "."
            chars[y, x] = c
            cols[y, x] = ramp[min(len(ramp) - 1, int(lv * len(ramp)))]

    text, full = caption(t)
    x0, y0 = (COLS - full - 2) // 2, ROWS - 2
    chars[y0, x0:x0 + full + 3] = " "
    for k, c in enumerate("> " + text):
        chars[y0, x0 + k], cols[y0, x0 + k] = c, "u" if k == 0 else "t"
    if (t * 2) % 1 < 0.6 or 0 < len(text) < full:
        chars[y0, x0 + 2 + len(text)], cols[y0, x0 + 2 + len(text)] = "_", "u"
    return ["".join(r) for r in chars], ["".join(r) for r in cols]


# ---------------------------------------------------------------- output

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def font_subset(text):
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    f = TTFont(MONO)
    if "fvar" in f:
        f = instancer.instantiateVariableFont(f, {"wght": 600})
    opt = subset.Options(flavor="woff2", hinting=False, layout_features=[], name_IDs=[0, 13, 14])
    sub = subset.Subsetter(opt)
    sub.populate(text="".join(sorted(set(text))))
    sub.subset(f)
    f.flavor = "woff2"
    out = io.BytesIO()
    f.save(out)
    adv = f["hmtx"][f.getBestCmap()[ord("D")]][0] / f["head"].unitsPerEm
    return base64.b64encode(out.getvalue()).decode(), adv


def write_card_font():
    b64, _ = font_subset("".join(map(chr, range(32, 127))))
    with open(os.path.join(ROOT, "assets", "mono.woff2"), "wb") as f:
        f.write(base64.b64decode(b64))


def text_rows(chars, cols, px, py):
    rows = []
    for y, (line, col) in enumerate(zip(chars, cols)):
        x, runs = 0, []
        while x < len(line):
            if line[x] == " ":
                x += 1
                continue
            e = x
            while e < len(line) and line[e] != " " and col[e] == col[x]:
                e += 1
            runs.append(f'<tspan x="{px + x * CW}" class="{col[x]}">{esc(line[x:e])}</tspan>')
            x = e
        if runs:
            rows.append(f'<text y="{py + y * CH + 11}">{"".join(runs)}</text>')
    return "".join(rows)


SECTIONS = {"about-me": "About Me", "repository": "Repository"}
SEC_W, SEC_H = 800, 168                # same 500:105 shape as the old picture banners


def section(title):
    """A still ASCII heading: the word with a short extrusion behind it."""
    cols_n, rows_n = SEC_W // CW, SEC_H // CH
    w, h, ss = cols_n * SX, rows_n * SY, 4
    path = FACE if os.path.exists(FACE) else FACE_FALLBACK
    font = ImageFont.truetype(path, 400)
    im = Image.new("L", (int(font.getlength(title.upper())) + 400, 700), 0)
    d, x = ImageDraw.Draw(im), 60
    for c in title.upper():
        d.text((x, 60), c, fill=255, font=font)
        x += font.getlength(c) + 14
    im = im.filter(ImageFilter.MaxFilter(15))
    im = im.crop(im.getbbox())
    # same letter height on both; the longer word is squeezed to fit
    size = h * ss * 0.70 / im.height
    im = im.resize((int(min(im.width * size * 0.76, w * ss * 0.9)), int(im.height * size)), Image.LANCZOS)
    big = Image.new("L", (w * ss, h * ss), 0)
    big.paste(im, ((big.width - im.width) // 2 - 2 * ss, (big.height - im.height) // 2 - 2 * ss))
    front = np.asarray(big) > 127
    wall = np.zeros_like(front)
    for k in range(1, 6 * ss):
        wall |= np.roll(np.roll(front, k, 1), int(k * 0.75), 0)
    wall &= ~front
    small = lambda a: a.reshape(h, ss, w, ss).mean((1, 3))
    front, wall = small(front), small(wall)

    yy, xx = np.mgrid[0:rows_n, 0:cols_n]
    u, v = xx / cols_n, yy / rows_n
    # two soft dithered corners instead of an empty background
    glow = np.clip(1 - np.hypot(u * 3.4, (1 - v) * 0.9), 0, 1) + np.clip(1 - np.hypot((1 - u) * 3.4, v * 0.9), 0, 1)
    cell = lambda a: a.reshape(rows_n, 4, SY // 4, cols_n, 2, SX // 2).mean((2, 5)).transpose(0, 2, 1, 3).reshape(rows_n, cols_n, 8)
    gvec = glyph_vectors()
    fc, wc = cell(front), cell(wall)
    pick = lambda ink: GLYPHS[((ink - gvec) ** 2).sum(1).argmin()]
    chars, cols = [], []
    for y in range(rows_n):
        line, col = "", ""
        for x in range(cols_n):
            f, b = fc[y, x].mean(), wc[y, x].mean()
            if f > 0.85:
                c, k = "@", "e"
            elif f > 0.12 and f >= b * 0.6:
                c, k = pick(fc[y, x]), "d"
            elif b > 0.12:
                c, k = pick(wc[y, x] * 0.42), "h"
            else:
                g = glow[y, x]
                c, k = " .:-=+"[min(5, int(g * 5.2 + ((x * 7 + y * 13) % 5) / 5 * 0.9))] if g > 0.02 else " ", "s"
            line, col = line + (c if c != " " or k == "s" else "."), col + k
        chars.append(line)
        cols.append(col)
    b64, adv = font_subset("D" + "".join(chars))
    css = "".join(f".{k}{{fill:{v}}}" for k, v in PALETTE.items() if k in "dehs")
    px, py = (SEC_W - cols_n * CW) // 2, (SEC_H - rows_n * CH) // 2
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SEC_W} {SEC_H}" width="{SEC_W}" height="{SEC_H}" '
        f'role="img" aria-label="{title}"><style>'
        f"@font-face{{font-family:B;src:url(data:font/woff2;base64,{b64}) format('woff2')}}"
        f"text{{font:600 {CW / adv:.3f}px B,ui-monospace,Menlo,Consolas,monospace;white-space:pre}}{css}</style>"
        f'<rect width="{SEC_W}" height="{SEC_H}" rx="16" fill="{BG}"/>{text_rows(chars, cols, px, py)}</svg>'
    )


def build(frames):
    used = "".join("".join(c) for c, _ in frames)
    b64, adv = font_subset(used)
    pad = 12
    w, h = COLS * CW + pad * 2, ROWS * CH + pad * 2
    body = []
    for i, (chars, cols) in enumerate(frames):
        rows = text_rows(chars, cols, pad, pad)
        delay = "" if i == 0 else f' style="animation-delay:{i / FPS:.3f}s"'
        body.append(f'<g class="F{" Z" if i == STILL else ""}"{delay}>{rows}</g>')
    css = "".join(f".{k}{{fill:{v}}}" for k, v in PALETTE.items())
    keep = 100 / FRAMES
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        f'aria-label="DYPLAY in animated 3D ASCII art with an orbiting donut">'
        f"<style>@font-face{{font-family:B;src:url(data:font/woff2;base64,{b64}) format('woff2')}}"
        f"text{{font:600 {CW / adv:.3f}px B,ui-monospace,Menlo,Consolas,monospace;white-space:pre}}{css}"
        f".F{{visibility:hidden;animation:k {SECONDS}s step-end infinite}}"
        f"@keyframes k{{0%{{visibility:visible}}{keep:.4f}%{{visibility:hidden}}}}"
        f"@media (prefers-reduced-motion:reduce){{.F{{animation:none}}.Z{{visibility:visible}}}}</style>"
        f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>{"".join(body)}</svg>'
    )


def sheet(frames, picks, path):
    font = ImageFont.truetype(MONO, 12)
    tw, th = COLS * CW, ROWS * CH
    im = Image.new("RGB", (tw * 2 + 10, (th + 10) * ((len(picks) + 1) // 2)), "#000")
    d = ImageDraw.Draw(im)
    for k, i in enumerate(picks):
        ox, oy = (k % 2) * (tw + 10), (k // 2) * (th + 10)
        d.rectangle([ox, oy, ox + tw, oy + th], fill=BG)
        chars, cols = frames[i]
        for y in range(ROWS):
            for x in range(COLS):
                if chars[y][x] != " ":
                    d.text((ox + x * CW, oy + y * CH), chars[y][x], fill=PALETTE[cols[y][x]], font=font)
    im.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet")
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4), initializer=init) as ex:
        frames = list(ex.map(frame, range(FRAMES), chunksize=6))
    svg = build(frames)
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    with open(os.path.join(ROOT, "assets", "banner.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    write_card_font()
    for name, title in SECTIONS.items():
        with open(os.path.join(ROOT, "assets", name + ".svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(section(title))
    print(f"{FRAMES} frames, {len(svg) / 1024:.0f} KB")
    if a.sheet:
        sheet(frames, [0, 14, 26, 38, 50, 66, 80, 92, 104, 124], a.sheet)
