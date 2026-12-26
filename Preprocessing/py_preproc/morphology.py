"""Binary morphology equivalents of bwmorph(...,'bridge'), imfill(...,'holes'), bwlabeln."""
import numpy as np
from scipy import ndimage

_WEIGHTS = (2 ** np.arange(9)).reshape(3, 3)
_S8 = np.ones((3, 3), dtype=bool)


def _build_bridge_lut():
    """A 0-pixel becomes 1 if its 8 neighbours form >= 2 unconnected (8-conn) groups."""
    lut = np.zeros(512, dtype=bool)
    for idx in range(512):
        nb = np.array([(idx >> k) & 1 for k in range(9)], dtype=bool).reshape(3, 3)
        if nb[1, 1]:
            lut[idx] = True
            continue
        _, n = ndimage.label(nb, structure=_S8)
        lut[idx] = n >= 2
    return lut


_BRIDGE_LUT = _build_bridge_lut()


def bwmorph_bridge(bw):
    idx = ndimage.correlate(bw.astype(np.int32), _WEIGHTS, mode="constant", cval=0)
    return _BRIDGE_LUT[idx]


def imfill_holes_2d(bw):
    # imfill(...,'holes') on 2-D: background connectivity 4 == scipy default structure
    return ndimage.binary_fill_holes(bw)


def imfill_3d_3views(mk_in):
    """imfill_3d_3views.m: bridge + hole fill slice-by-slice along dim1, dim2, dim3."""
    mk = mk_in.astype(bool).copy()
    for i in range(mk.shape[0]):
        mk[i, :, :] = imfill_holes_2d(bwmorph_bridge(mk[i, :, :]))
    for i in range(mk.shape[1]):
        mk[:, i, :] = imfill_holes_2d(bwmorph_bridge(mk[:, i, :]))
    for i in range(mk.shape[2]):
        mk[:, :, i] = imfill_holes_2d(bwmorph_bridge(mk[:, :, i]))
    return mk


def label_components(mk):
    """bwlabel (2-D, 8-conn) / bwlabeln (3-D, 26-conn)."""
    structure = ndimage.generate_binary_structure(mk.ndim, mk.ndim)
    return ndimage.label(mk != 0, structure=structure)


def kmeans_1d(values, init_centers, max_iter=10_000_000):
    """1-D k-means (Lloyd) started from init_centers. Returns (idx 0..k-1, centers)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    c = np.asarray(init_centers, dtype=np.float64).copy()
    idx = None
    for _ in range(max_iter):
        order = np.argsort(c)
        cs = c[order]
        bounds = (cs[:-1] + cs[1:]) / 2.0
        new_idx = order[np.digitize(values, bounds)]
        if idx is not None and np.array_equal(new_idx, idx):
            break
        idx = new_idx
        for k in range(len(c)):
            sel = values[idx == k]
            if sel.size:
                c[k] = sel.mean()
    return idx, c
