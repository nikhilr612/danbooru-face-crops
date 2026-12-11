"""The derived release (v1.1.0, `derived/` on the Hub): the Fourier code of the parse, the layout vector, and the sketch renderer that reads only the layout.

    import dbanifaces
    from dbanifaces import layout
    ds = dbanifaces.load("val", fields=("layout",))         # derived fields load like any other field
    info = layout.info()                                    # fourier_layout.json, layout_schema.json, sketch_constants.json (downloaded once)
    row = ds[0]["layout"]                                   # (652,) float32
    layout.block(row, "palette", info)                      # one block by name (layout_schema.json)
    curves = layout.contours(row[:490], row[490:511] > 0.5, info)  # {(region, slot): (256,) complex contour, x + iy in pixels}
    parse = layout.parse(row[:490], row[490:511] > 0.5, info)       # (128, 128) uint8 label map in the released parse's classes
    sketch = layout.render(row, info)                       # (128, 128, 3) uint8

The Fourier code stores each slot (fourier_layout.json order) as [Re c_-K..c_K, Im c_-K..c_K] of a closed contour sampled at M = 256 points in the image
frame (x right, y down, pixels, start point made canonical). Slots of a region are filled even-odd (holes are later slots) in the paint order, so later
regions cover earlier ones; the hair slots are unioned. Pure numpy + scipy: no image of the face is read anywhere here.
"""
import json

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from dbanifaces.data import resolve
from dbanifaces.palette import oklab_to_srgb

DERIVED_FILES = ("fourier_layout.json", "layout_schema.json", "sketch_constants.json", "fourier_mean_shapes.npz")
CLASS = {"background": 0, "skin": 1, "face": 2, "hair": 3, "eyeL": 4, "eyeR": 5, "browL": 6, "browR": 7, "nose": 8, "mouth": 9, "clothes": 10}
REG5 = ("skin", "hair", "eyes", "background", "clothes")  # palette regions
RCLS = {"skin": (1, 2), "hair": (3,), "eyes": (4, 5), "background": (0,), "clothes": (10,)}
SHADE = ("skin", "hair", "background", "clothes", "eyeL", "eyeR")
BIG = (1, 2, 3, 10)  # skin, face, hair, clothes: the only labels small gaps and specks are merged into
S, KI = 4, 4  # supersampling of the sketch, harmonics of the iris contour


def info(root=None, *, revision=None) -> dict:
    """The derived metadata: {"fourier": fourier_layout.json, "schema": layout_schema.json, "constants": sketch_constants.json (as arrays),
    "mean_shapes": fourier_mean_shapes.npz (the mean contour per slot group that fixes the canonical start point), "idx": {block: slice}}. A local `root` is
    the release directory (the one holding `derived/`)."""
    d = resolve(root, revision=revision, extra=[f"derived/{f}" for f in DERIVED_FILES]) / "derived"
    c = json.loads((d / "sketch_constants.json").read_text())
    schema = json.loads((d / "layout_schema.json").read_text())
    return {"fourier": json.loads((d / "fourier_layout.json").read_text()), "schema": schema, "idx": {b["name"]: slice(b["offset"], b["offset"] + b["length"]) for b in schema["blocks"]},
            "constants": {"mean_primary": np.array(c["mean_primary"]), "part_colour": [np.array(w) for w in c["part_colour"]], "sclera": np.array(c["sclera"])},
            "mean_shapes": dict(np.load(d / "fourier_mean_shapes.npz"))}


def block(row, name: str, inf: dict):
    """One named block (layout_schema.json) of a layout row or a batch of rows."""
    return row[..., inf["idx"][name]]


def synth(c, K: int, n: int = 256):
    """Coefficients c_-K..c_K (2K + 1 complex) -> n contour points."""
    G = np.zeros(n, complex)
    G[:K + 1] = c[K:]
    G[-K:] = c[:K]
    return np.fft.ifft(G) * n


def contours(code, presence, inf: dict) -> dict:
    """{(region, slot): (256,) complex contour} for the present slots (a slot after an absent one of the same region is not drawn)."""
    out, o = {}, 0
    for k, s in enumerate(inf["fourier"]["slots"]):
        r, j, K = s["region"], s["slot"], s["K"]
        if presence[k] and (j == 0 or (r, j - 1) in out):
            v = np.asarray(code[o:o + 2 * (2 * K + 1)], float)
            out[(r, j)] = synth(v[:2 * K + 1] + 1j * v[2 * K + 1:], K, inf["fourier"]["M"])
        o += 2 * (2 * K + 1)
    return out


def raster(zs, n: int) -> np.ndarray:
    """Even-odd fill of closed contours (pixels of the 128 px frame) on an n x n grid by the pixel-centre test (a pixel is in when its centre is)."""
    out = np.zeros((n, n), bool)
    f = n / 128
    for z in zs:
        X, Y = (z.real + 0.5) * f - 0.5, (z.imag + 0.5) * f - 0.5
        x0, x1 = int(max(np.floor(X.min()), 0)), int(min(np.ceil(X.max()), n - 1))
        y0, y1 = int(max(np.floor(Y.min()), 0)), int(min(np.ceil(Y.max()), n - 1))
        if x1 < x0 or y1 < y0:
            continue
        Xa, Ya, Xb, Yb = X, Y, np.roll(X, -1), np.roll(Y, -1)
        xs = np.arange(x0, x1 + 1, dtype=float)
        for y in range(y0, y1 + 1):
            fa, fb = Ya >= y, Yb >= y
            e = fa != fb  # edges crossing the row (half-open in y)
            if not e.any():
                continue
            xa, ya, xb, yb = Xa[e], Ya[e], Xb[e], Yb[e]
            # crossing test (as matplotlib's point_in_path): the point is left of the edge's crossing, decided without a division
            right = ((yb - y)[:, None] * (xa - xb)[:, None] >= (xb[:, None] - xs[None]) * (ya - yb)[:, None]) == fb[e][:, None]
            out[y, x0:x1 + 1] ^= (right.sum(0) % 2).astype(bool)
    return out


def _nearest_fill(L, bad):
    src = np.isin(L, BIG) & ~bad
    if not bad.any() or not src.any():
        return L
    _, (iy, ix) = distance_transform_edt(~src, return_indices=True)
    L = L.copy()
    L[bad] = L[iy[bad], ix[bad]]
    return L


def _fix(L, f):
    """The renderer's clean-up of the code-rendered parse (f = n / 128): an enclosed background hole the face surrounds that touches no hair becomes hair
    (a lock with no slot); enclosed background holes under 40 px and specks of skin, face, hair or clothes under 6 px take the nearest of those labels."""
    lb, n = label(L == 0)
    border = set(np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]))
    L = L.copy()
    for k in range(1, n + 1):
        if k in border:
            continue
        h = lb == k
        nb = np.bincount(L[binary_dilation(h, iterations=f) & ~h], minlength=11)
        if np.argmax(nb) == 2 and nb[3] == 0:
            L[h] = 3
    lb, n = label(L == 0)
    border = set(np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]))
    sz = np.bincount(lb.ravel())
    L = _nearest_fill(L, np.isin(lb, [k for k in range(1, n + 1) if k not in border and sz[k] < 40 * f * f]))
    bad = np.zeros(L.shape, bool)
    for c in BIG:
        lb, n = label(L == c)
        if n:
            sz = np.bincount(lb.ravel())
            bad |= np.isin(lb, [k for k in range(1, n + 1) if sz[k] < 6 * f * f])
    return _nearest_fill(L, bad)


def parse(code, presence, inf: dict, n: int = 128, fix: bool = True) -> np.ndarray:
    """(n, n) uint8 label map (classes as the released parse, without class 11) painted from the Fourier code; `fix`: the renderer's clean-up (see _fix)."""
    cs = contours(code, np.asarray(presence) > 0.5, inf)
    L = np.zeros((n, n), np.uint8)
    for name in inf["fourier"]["paint_order"]:
        zs = [z for (r, _), z in cs.items() if r == name]
        if zs:
            L[np.logical_or.reduce([raster([z], n) for z in zs]) if name == "hair" else raster(zs, n)] = CLASS[name]
    return _fix(L, n // 128) if fix else L


def _iris(row, e, inf):
    v = block(row, f"{e}_iris", inf).astype(float)
    return synth(v[:2 * KI + 1] + 1j * v[2 * KI + 1:], KI)


def _geometry(m):
    yx = np.argwhere(m).astype(float)
    ctr = yx.mean(0)
    return ctr, np.sqrt(((yx - ctr) ** 2).sum(1).mean()) + 1e-6


def _score(yx, ctr, rad, cs, beta):
    u = ((yx - ctr) / rad)[:, ::-1]
    return u @ cs + beta * (u ** 2).sum(1)


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def render(row, inf: dict) -> np.ndarray:
    """Layout row (652,) -> (128, 128, 3) uint8 sketch: regions in their primary colour, shaded towards the secondary colour along the fitted direction and
    curvature, brows / nose / mouth coloured from the primaries, the iris on the sclera with its lash band and highlight; painted at 4x in OKLab and averaged down."""
    C = inf["constants"]
    code, pres = block(row, "code", inf), block(row, "code_presence", inf)
    P = block(row, "palette", inf).reshape(5, 10)
    V = block(row, "palette_valid", inf) > 0.5
    SH = block(row, "shading", inf).reshape(6, 4)
    SV = block(row, "shading_valid", inf) > 0.5
    L, Lh = parse(code, pres, inf, 128), parse(code, pres, inf, 128 * S)
    R1 = {r: np.isin(L, RCLS[r]) for r in ("skin", "hair", "background", "clothes")}
    for e, c in (("eyeL", 4), ("eyeR", 5)):
        R1[e] = (L == c) & raster([_iris(row, e, inf)], 128) if block(row, f"{e}_iris_present", inf)[0] > 0.5 else L == c
    prim = np.where(V[:, None], P[:, :3], C["mean_primary"])
    lab = np.zeros((128 * S, 128 * S, 3))
    for k, r in enumerate(REG5):
        lab[np.isin(Lh, RCLS[r])] = prim[k]
    a = np.r_[prim[0], prim[1], prim[2], 1.0]
    for j, cls in enumerate(((6, 7), (8,), (9,))):
        lab[np.isin(Lh, cls)] = a @ C["part_colour"][j]
    for j, name in enumerate(SHADE):
        k = REG5.index("eyes") if name.startswith("eye") else REG5.index(name)
        if name.startswith("eye"):
            mh = Lh == (4 if name == "eyeL" else 5)
            if not mh.any():
                continue
            if block(row, f"{name}_iris_present", inf)[0] > 0.5:
                lab[mh] = C["sclera"]
                mh = mh & raster([_iris(row, name, inf)], 128 * S)
                lab[mh] = prim[k]
        else:
            mh = np.isin(Lh, RCLS[name])
        m1 = R1[name]
        if not (SV[j] and V[k] and P[k, 8] > 0 and m1.sum() >= 6 and mh.any()):
            continue
        ctr, rad = _geometry(m1)
        cs, beta, tau = SH[j, :2], SH[j, 2], SH[j, 3]
        t = np.quantile(_score(np.argwhere(m1).astype(float), ctr, rad, cs, beta), 1 - P[k, 8])
        s = _score((np.argwhere(mh) + 0.5) / S - 0.5, ctr, rad, cs, beta)
        lab[mh] = P[k, :3] + _sig((s - t) / tau)[:, None] * (P[k, 4:7] - P[k, :3])
    for e, c in (("eyeL", 4), ("eyeR", 5)):
        mh = Lh == c
        if not mh.any():
            continue
        if block(row, f"{e}_lash_present", inf)[0] > 0.5:
            d, col = block(row, f"{e}_lash", inf)[0], block(row, f"{e}_lash", inf)[1:]
            top, has, Y = np.argmax(mh, 0), mh.any(0), np.arange(mh.shape[0])[:, None]
            lab[mh & has[None] & (Y < top[None] + d * S)] = col
        if block(row, f"{e}_highlight_present", inf)[0] > 0.5:
            cx, cy, r = block(row, f"{e}_highlight", inf)
            Y, X = np.mgrid[0:mh.shape[0], 0:mh.shape[1]]
            lab[mh & ((((X + 0.5) / S - 0.5 - cx) ** 2 + ((Y + 0.5) / S - 0.5 - cy) ** 2) <= max(r, 0.6) ** 2)] = [0.97, 0, 0]
    return oklab_to_srgb(lab.reshape(128, S, 128, S, 3).mean((1, 3)))
