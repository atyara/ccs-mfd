"""Pictures of a snapshot file (tools/x_snaps.py) as shaded spheres: PNG for print.

usage: python tools/render.py <snapshots.json> <out.png> [--snap -1] [--az 0] [--el 0]
           [--slab 0.35 0.65] [--slab-axis y] [--hide 16,17] [--only 1,3] [--px 1800] [--radius 0.45]
           [--legend "1=Kette,9=Carboxylat"] [--bar 5] [--crop] [--title "..."]

The view is orthographic: the screen is x (right) and z (up) of the snapshot window, y is the depth;
--az turns the window about z, --el tilts it towards the viewer (degrees). --slab keeps the beads
between two fractions of the window along --slab-axis (a section). --bar draws a scale bar of so
many nm, --legend the colour key. Beads are drawn from the back to the front as lit discs, the far
ones faded towards the paper.
"""
import base64
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COL = {1: "#3aa548", 2: "#9a6b3f", 3: "#f0c419", 4: "#5fbf9a", 8: "#ef8a1f", 9: "#d7263d", 10: "#3563d6", 16: "#2fb9dc", 17: "#8e5bd6",
       20: "#7b8a92", 24: "#dfe5e8", 25: "#f0c419", 26: "#5b7bd6", 28: "#9fb2c1", 29: "#9fd3f3", 30: "#2b3036"}
PAPER = np.array([255, 255, 255], float)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def opt(args, name, default, cast=float):
    return cast(args[args.index(name) + 1]) if name in args else default


KEY = "snaps"      # list in the snapshot file to draw from ("pore": the window around the largest discharge)


def load(path, k):
    s = json.load(open(path))[KEY][k]
    raw = np.frombuffer(base64.b64decode(s["b64"]), np.uint8)
    n = s["n"]
    q = raw[:3 * n].reshape(n, 3).astype(float)
    code = raw[3 * n:]
    size = np.array(s["size"])
    return (q + 0.5) / 256 * size + np.array(s["lo"]), code, size, s


def sprite(r):
    """Lit disc of radius r pixels: (weights of the colour, of white, coverage)."""
    k = int(np.ceil(r)) + 1
    y, x = np.mgrid[-k:k + 1, -k:k + 1].astype(float)
    d2 = (x * x + y * y) / (r * r)
    inside = d2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    lam = np.clip((x / r) * light[0] + (y / r) * light[1] + nz * light[2], 0.0, 1.0)
    shade = 0.30 + 0.78 * lam
    shade *= 0.55 + 0.45 * np.clip(nz * 2.2, 0.0, 1.0)          # dark rim: separates neighbours
    spec = np.clip(lam, 0.0, 1.0) ** 24 * 0.55
    cover = np.clip((1.0 - np.sqrt(d2)) * r, 0.0, 1.0) * inside   # soft edge of one pixel
    return shade, spec, cover, k


def project(Q, az, el):
    a, e = np.radians(az), np.radians(el)
    x = Q[:, 0] * np.cos(a) + Q[:, 1] * np.sin(a)
    y = -Q[:, 0] * np.sin(a) + Q[:, 1] * np.cos(a)
    z = Q[:, 2]
    return x, z * np.cos(e) + y * np.sin(e), y * np.cos(e) - z * np.sin(e)   # screen x, screen y, depth (grows away from the viewer)


def render(P, code, size, px=1800, az=0.0, el=0.0, radius=0.45, crop=False, margin=0.04, box=None, radii=None, haze=0.45, clip=False):
    """box = (lo, hi) in the coordinates of P: the picture frames this box whatever the beads do (same scale for a series).
    radii = {code: radius in r_c} for beads drawn smaller or larger than radius; haze: how far the rearmost beads fade;
    clip: beads that reach over the edge of the picture are cut there instead of being left out."""
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        c = (lo + hi) / 2
        corners = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - c
        bx, by, _ = project(corners, az, el)
        x0, x1, y0, y1 = bx.min(), bx.max(), by.min(), by.max()
    else:
        c = P.mean(0) if crop else (P.min(0) + P.max(0)) / 2
    sx, sy, depth = project(P - c, az, el)
    if box is None:
        x0, x1, y0, y1 = sx.min() - radius, sx.max() + radius, sy.min() - radius, sy.max() + radius
    w, h = x1 - x0, y1 - y0
    scale = px * (1 - 2 * margin) / max(w, h)
    W, H = int(np.ceil(w * scale + 2 * margin * px)), int(np.ceil(h * scale + 2 * margin * px))
    u = (sx - x0) * scale + margin * px
    v = H - ((sy - y0) * scale + margin * px)
    img = np.tile(PAPER, (H, W, 1))
    sprites = {None: sprite(radius * scale), **{int(cd): sprite(r * scale) for cd, r in (radii or {}).items()}}
    order = np.argsort(-depth)
    span = max(depth.max() - depth.min(), 1e-9)
    fog = haze * (depth - depth.min()) / span
    cols = {int(cd): rgb(COL.get(int(cd), "#8a8f98")) for cd in np.unique(code)}
    for i in order:
        shade, spec, cover, k = sprites.get(int(code[i]), sprites[None])
        ui, vi = int(round(u[i])), int(round(v[i]))
        x0, x1, y0, y1 = ui - k, ui + k + 1, vi - k, vi + k + 1
        base = cols[int(code[i])]
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            if not clip or x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
                continue
            a, b, c, e = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
            part = (slice(c - y0, e - y0), slice(a - x0, b - x0))
            col = np.clip(base[None, None, :] * shade[part][:, :, None] + 255.0 * spec[part][:, :, None], 0, 255)
            cv = cover[part][:, :, None]
            img[c:e, a:b] = img[c:e, a:b] * (1 - cv) + (col * (1 - fog[i]) + PAPER * fog[i]) * cv
            continue
        col = np.clip(base[None, None, :] * shade[:, :, None] + 255.0 * spec[:, :, None], 0, 255)
        col = col * (1 - fog[i]) + PAPER * fog[i]
        cv = cover[:, :, None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - cv) + col * cv
    return Image.fromarray(img.astype(np.uint8)), scale


def font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def decorate(im, scale, rc_A, bar_nm=None, legend=None, title=None):
    W, H = im.size
    fs = max(18, W // 55)
    f = font(fs)
    rows = (1 if legend else 0) + (1 if title else 0)
    out = Image.new("RGB", (W, H + rows * int(fs * 2.0)), (255, 255, 255))
    out.paste(im, (0, (int(fs * 2.0) if title else 0)))
    d = ImageDraw.Draw(out)
    if title:
        d.text((int(0.04 * W), int(fs * 0.4)), title, fill=(30, 30, 30), font=f)
    if bar_nm:
        L = bar_nm * 10.0 / rc_A * scale
        y = out.size[1] - (int(fs * 2.0) if legend else 0) - int(fs * 1.2)
        x1 = W - int(0.04 * W)
        d.rectangle([x1 - L, y, x1, y + max(4, fs // 5)], fill=(30, 30, 30))
        d.text((x1 - L, y - int(fs * 1.25)), ("%g nm" % bar_nm), fill=(30, 30, 30), font=f)
    if legend:
        x, y = int(0.04 * W), out.size[1] - int(fs * 1.6)
        for cd, lab in legend:
            d.ellipse([x, y, x + fs, y + fs], fill=tuple(int(v) for v in rgb(COL.get(cd, "#8a8f98"))))
            d.text((x + int(fs * 1.4), y - int(fs * 0.1)), lab, fill=(30, 30, 30), font=f)
            x += int(fs * 1.4 + d.textlength(lab, font=f) + fs * 1.5)
    return out


def picture(src, dst, snap=-1, az=0.0, el=0.0, slab=None, slab_axis="y", hide=(), only=(), px=1800, radius=0.45, legend=None, bar=None,
            crop=False, title=None, window=None, frame=None, radii=None):
    """frame: ((x0, x1), (y0, y1), (z0, z1)) as fractions of the snapshot window: the picture shows exactly this box."""
    P, code, size, s = load(src, snap)
    keep = np.ones(len(P), bool)
    lo = np.array(s["lo"])
    if slab:
        ax = "xyz".index(slab_axis)
        fr = (P[:, ax] - lo[ax]) / size[ax]
        keep &= (fr >= slab[0]) & (fr <= slab[1])
    if window:       # (axis, lo fraction, hi fraction), ...
        for ax, a, b in window:
            fr = (P[:, "xyz".index(ax)] - lo["xyz".index(ax)]) / size["xyz".index(ax)]
            keep &= (fr >= a) & (fr <= b)
    if hide:
        keep &= ~np.isin(code, hide)
    if only:
        keep &= np.isin(code, only)
    box = None
    if frame:
        fr = np.array(frame, float)
        box = (lo + fr[:, 0] * size, lo + fr[:, 1] * size)
        keep &= np.all((P >= box[0]) & (P <= box[1]), axis=1)
    im, scale = render(P[keep], code[keep], size, px=px, az=az, el=el, radius=radius, crop=crop, box=box, radii=radii)
    im = decorate(im, scale, s["rc"], bar, legend, title)
    im.save(dst, dpi=(300, 300))
    return dict(t_us=s.get("t_us"), n=int(keep.sum()), size=im.size)


def strip(src, dst, snaps, gap=0.02, labels=True, **kw):
    """Several time points of one snapshot file side by side, same frame and scale; the time under each."""
    data = json.load(open(src))["snaps"]
    tmp, ims = dst + ".part.png", []
    for k in snaps:
        picture(src, tmp, snap=k, **{**kw, "bar": None, "legend": None, "title": None})
        ims.append((Image.open(tmp).convert("RGB"), data[k].get("t_us")))
    os.remove(tmp)
    h = max(im.size[1] for im, _ in ims)
    g = int(gap * ims[0][0].size[0])
    fs = max(18, ims[0][0].size[0] // 28)
    W = sum(im.size[0] for im, _ in ims) + g * (len(ims) - 1)
    out = Image.new("RGB", (W, h + (int(fs * 1.8) if labels else 0)), (255, 255, 255))
    d, x, f = ImageDraw.Draw(out), 0, font(fs)
    for im, t in ims:
        out.paste(im, (x, 0))
        if labels and t is not None:
            d.text((x + im.size[0] // 2, h + int(fs * 0.2)), ("%.1f µs" % t).replace(".", ","), fill=(30, 30, 30), font=f, anchor="ma")
        x += im.size[0] + g
    bar = kw.get("bar")
    if bar:
        _, _, size, s0 = load(src, snaps[0])
        fr = np.array(kw.get("frame") or ((0, 1), (0, 1), (0, 1)), float)
        width_rc = (fr[0, 1] - fr[0, 0]) * size[0]          # az = 0: the frame is as wide as its x range
        L = bar * 10.0 / s0["rc"] * ims[0][0].size[0] * 0.92 / width_rc
        y = h + int(fs * 0.75)
        d.rectangle([W - int(0.01 * W) - L, y, W - int(0.01 * W), y + max(4, fs // 5)], fill=(30, 30, 30))
        d.text((W - int(0.01 * W) - L - int(fs * 0.4), y + max(2, fs // 10)), "%g nm" % bar, fill=(30, 30, 30), font=f, anchor="rm")
    out.save(dst, dpi=(300, 300))
    return out.size


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    ints = lambda v: tuple(int(x) for x in v.split(","))
    slab = (float(a[a.index("--slab") + 1]), float(a[a.index("--slab") + 2])) if "--slab" in a else None
    leg = [(int(x.split("=")[0]), x.split("=")[1]) for x in opt(a, "--legend", "", str).split(",") if x] or None
    r = picture(a[0], a[1], snap=opt(a, "--snap", -1, int), az=opt(a, "--az", 0.0), el=opt(a, "--el", 0.0), slab=slab, slab_axis=opt(a, "--slab-axis", "y", str),
                hide=opt(a, "--hide", (), ints), only=opt(a, "--only", (), ints), px=opt(a, "--px", 1800, int), radius=opt(a, "--radius", 0.45),
                legend=leg, bar=opt(a, "--bar", None), crop="--crop" in a, title=opt(a, "--title", None, str))
    print(a[1], r)


if __name__ == "__main__":
    main()
