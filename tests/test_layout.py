import numpy as np
import pytest

import dbanifaces
from dbanifaces import layout


def test_raster_circle():
    """A K = 1 contour is a circle: its fill has the circle's area, and the pixel-centre test is exact for a pixel-aligned square."""
    c = np.zeros(3, complex)
    c[1], c[2] = 64 + 64j, 20  # centre (64, 64), radius 20
    m = layout.raster([layout.synth(c, 1)], 128)
    assert abs(m.sum() - np.pi * 20**2) < 40 and m[64, 64] and not m[64, 90]
    sq = np.array([10.5 + 10.5j, 20.5 + 10.5j, 20.5 + 20.5j, 10.5 + 20.5j])
    assert layout.raster([sq], 128).sum() == 100


def test_raster_even_odd():
    """Two nested contours of one region: the inner one is a hole."""
    c = np.zeros(3, complex)
    c[1] = 64 + 64j
    outer, inner = layout.synth(c + [0, 0, 30], 1), layout.synth(c + [0, 0, 10], 1)
    m = layout.raster([outer, inner], 128)
    assert not m[64, 64] and m[64, 64 + 20]


@pytest.fixture(scope="module")
def derived(root):
    try:
        inf = layout.info(root)
        ds = dbanifaces.load("val", fields=("layout", "sketch", "fourier_code", "fourier_presence", "palette_ext", "palette", "parse"), root=root)
    except FileNotFoundError:
        pytest.skip("no derived/ in this release (v1.1.0+)")
    return inf, ds


def test_schema(derived):
    inf, ds = derived
    r = ds[0]
    assert r["sketch"].shape == (128, 128, 3) and r["layout"].shape == (inf["schema"]["dim"],) == (652,) and r["fourier_code"].shape == (490,) and r["fourier_presence"].shape == (21,)
    assert (layout.block(r["layout"], "code", inf) == r["fourier_code"]).all()
    assert len(inf["fourier"]["slots"]) == 21 and sum(2 * (2 * s["K"] + 1) for s in inf["fourier"]["slots"]) == 490
    # palette_ext extends the released palette: regions 0-3 hold its 8 numbers per region at these columns
    assert np.allclose(r["palette_ext"].reshape(5, 10)[:4][:, [0, 1, 2, 4, 5, 6, 8, 9]], r["palette"].reshape(4, 8))


def test_code_parse_agrees(derived):
    """The parse painted from the code agrees with the released parse (the code's fidelity: mean IoU over classes present, about 0.96)."""
    inf, ds = derived
    ious = []
    for i in range(0, 200, 10):
        r = ds[i]
        P, Q = layout.parse(r["fourier_code"], r["fourier_presence"], inf, fix=False), np.where(r["parse"] == 11, 3, r["parse"])
        ious += [((P == c) & (Q == c)).sum() / ((P == c) | (Q == c)).sum() for c in range(11) if ((P == c) | (Q == c)).sum() >= 20]
    assert np.mean(ious) > 0.85


def test_render(derived):
    inf, ds = derived
    s = layout.render(ds[3]["layout"], inf)
    assert s.shape == (128, 128, 3) and s.dtype == np.uint8 and s.std() > 5


def test_render_matches_stored(derived):
    inf, ds = derived
    r = ds[11]
    assert (layout.render(r["layout"], inf) == r["sketch"]).all()
