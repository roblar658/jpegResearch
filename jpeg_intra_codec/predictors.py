import numpy as np

MODE_NAMES = [
    "0: DC",
    "1: Horisontal",
    "2: Vertikal",
    "3: Planar",
    "4: Diag Ned-Høyre (135°)",
    "5: Diag Ned-Venstre (45°)",
    "6: Vertikal-Høyre (117°)",
    "7: Horisontal-Ned (153°)",
]

MODE_SHORT = ["DC", "H", "V", "Planar", "DDR", "DDL", "VR", "HD"]

_Y, _X = np.mgrid[0:8, 0:8].astype(np.float64)
_DDR_IDX = (_X - _Y + 8).astype(np.int32)
_DDR_M1 = _DDR_IDX - 1
_DDR_P1 = _DDR_IDX + 1
_DDL_IDX = (_X + _Y + 1).astype(np.int32)
_DDL_M1 = _DDL_IDX - 1
_DDL_P1 = _DDL_IDX + 1

_PLANAR_W_L = (7.0 - _X) / 16.0
_PLANAR_W_R = (_X + 1.0) / 16.0
_PLANAR_W_T = (7.0 - _Y) / 16.0
_PLANAR_W_B = (_Y + 1.0) / 16.0

# Forhåndsberegnede indekser og vekter for modus 6 (VR) og modus 7 (HD)
_VR_XTOP = _X - 0.5 * (_Y + 1.0)
_VR_USE_TOP = _VR_XTOP >= -1.0
_VR_TPOS = np.clip(_VR_XTOP + 1.0, 0.0, 8.0)
_VR_TIDX = np.minimum(np.floor(_VR_TPOS).astype(np.int32), 7)
_VR_TFRAC = _VR_TPOS - _VR_TIDX
_VR_LPOS = np.clip(_Y - 2.0 * (_X + 1.0) + 1.0, 0.0, 8.0)
_VR_LIDX = np.minimum(np.floor(_VR_LPOS).astype(np.int32), 7)
_VR_LFRAC = _VR_LPOS - _VR_LIDX

_HD_YLEFT = _Y - 0.5 * (_X + 1.0)
_HD_USE_LEFT = _HD_YLEFT >= -1.0
_HD_LPOS = np.clip(_HD_YLEFT + 1.0, 0.0, 8.0)
_HD_LIDX = np.minimum(np.floor(_HD_LPOS).astype(np.int32), 7)
_HD_LFRAC = _HD_LPOS - _HD_LIDX
_HD_TPOS = np.clip(_X - 2.0 * (_Y + 1.0) + 1.0, 0.0, 8.0)
_HD_TIDX = np.minimum(np.floor(_HD_TPOS).astype(np.int32), 7)
_HD_TFRAC = _HD_TPOS - _HD_TIDX

_CONST_128 = np.full(8, 128.0, dtype=np.float64)


def _get_boundaries(recon: np.ndarray, r: int, c: int):
    """Hent rekonstruerte kantpiksler rundt blokken ved (r, c)."""
    _, w = recon.shape
    has_top = r > 0
    has_left = c > 0
    has_tr = has_top and (c + 8 < w)

    t = recon[r - 1, c : c + 8] if has_top else _CONST_128
    l = recon[r : r + 8, c - 1] if has_left else _CONST_128

    if has_top and has_left:
        tl = float(recon[r - 1, c - 1])
    elif has_top:
        tl = float(t[0])
    elif has_left:
        tl = float(l[0])
    else:
        tl = 128.0

    tr = recon[r - 1, c + 8 : c + 16] if has_tr else np.full(8, t[7], dtype=np.float64)
    return t, l, tl, tr, has_top, has_left


def predict_all_modes(recon: np.ndarray, r: int, c: int) -> np.ndarray:
    """Beregn alle 8 intra-prediksjoner samtidig. Returnerer (8, 8, 8) float64."""
    t, l, tl, tr, has_top, has_left = _get_boundaries(recon, r, c)
    preds = np.empty((8, 8, 8), dtype=np.float64)

    # 0: DC (gjennomsnitt av tilgjengelige naboer)
    if has_top and has_left:
        dc_val = (float(t.sum()) + float(l.sum())) / 16.0
    elif has_top:
        dc_val = float(t.mean())
    elif has_left:
        dc_val = float(l.mean())
    else:
        dc_val = 128.0
    preds[0] = dc_val

    # 1: Horisontal (repliker venstre kolonne)
    preds[1] = l[:, None]

    # 2: Vertikal (repliker topp-rad)
    preds[2] = t[None, :]

    # 3: Planar (bilineær overgang mellom venstre, topp, høyre og bunn)
    preds[3] = (
        _PLANAR_W_L * l[:, None]
        + _PLANAR_W_R * tr[0]
        + _PLANAR_W_T * t[None, :]
        + _PLANAR_W_B * l[7]
    )

    # 4: Diagonal Ned-Høyre (135°) med [1, 2, 1]/4 glatting
    raw_ddr = np.empty(17, dtype=np.float64)
    raw_ddr[:8] = l[::-1]
    raw_ddr[8] = tl
    raw_ddr[9:] = t
    preds[4] = (
        0.25 * raw_ddr[_DDR_M1]
        + 0.50 * raw_ddr[_DDR_IDX]
        + 0.25 * raw_ddr[_DDR_P1]
    )

    # 5: Diagonal Ned-Venstre (45°) med [1, 2, 1]/4 glatting
    raw_ddl = np.empty(17, dtype=np.float64)
    raw_ddl[:8] = t
    raw_ddl[8:16] = tr
    raw_ddl[16] = tr[7]
    preds[5] = (
        0.25 * raw_ddl[_DDL_M1]
        + 0.50 * raw_ddl[_DDL_IDX]
        + 0.25 * raw_ddl[_DDL_P1]
    )

    # 6 & 7: Delte 9-punkts topp- og venstrelinjer
    top_line = np.empty(9, dtype=np.float64)
    top_line[0] = tl
    top_line[1:] = t
    left_line = np.empty(9, dtype=np.float64)
    left_line[0] = tl
    left_line[1:] = l

    # 6: Vertikal-Høyre (~116.6°, stigning dx/dy = +0.5)
    vr_top = (1.0 - _VR_TFRAC) * top_line[_VR_TIDX] + _VR_TFRAC * top_line[_VR_TIDX + 1]
    vr_left = (1.0 - _VR_LFRAC) * left_line[_VR_LIDX] + _VR_LFRAC * left_line[_VR_LIDX + 1]
    preds[6] = np.where(_VR_USE_TOP, vr_top, vr_left)

    # 7: Horisontal-Ned (~153.4°, stigning dy/dx = +0.5)
    hd_left = (1.0 - _HD_LFRAC) * left_line[_HD_LIDX] + _HD_LFRAC * left_line[_HD_LIDX + 1]
    hd_top = (1.0 - _HD_TFRAC) * top_line[_HD_TIDX] + _HD_TFRAC * top_line[_HD_TIDX + 1]
    preds[7] = np.where(_HD_USE_LEFT, hd_left, hd_top)

    np.clip(preds, 0.0, 255.0, out=preds)
    return preds


def predict_block(recon: np.ndarray, r: int, c: int, mode: int) -> np.ndarray:
    """Returner én enkelt 8x8-prediksjon for valgt modus (0..7)."""
    t, l, tl, tr, has_top, has_left = _get_boundaries(recon, r, c)

    if mode == 0:
        if has_top and has_left:
            val = (float(t.sum()) + float(l.sum())) / 16.0
        elif has_top:
            val = float(t.mean())
        elif has_left:
            val = float(l.mean())
        else:
            val = 128.0
        return np.full((8, 8), val, dtype=np.float64)
    if mode == 1:
        return np.broadcast_to(l[:, None], (8, 8)).copy()
    if mode == 2:
        return np.broadcast_to(t[None, :], (8, 8)).copy()
    if mode == 3:
        return np.clip(
            _PLANAR_W_L * l[:, None]
            + _PLANAR_W_R * tr[0]
            + _PLANAR_W_T * t[None, :]
            + _PLANAR_W_B * l[7],
            0.0,
            255.0,
        )
    if mode == 4:
        raw_ddr = np.empty(17, dtype=np.float64)
        raw_ddr[:8] = l[::-1]
        raw_ddr[8] = tl
        raw_ddr[9:] = t
        return np.clip(
            0.25 * raw_ddr[_DDR_M1] + 0.50 * raw_ddr[_DDR_IDX] + 0.25 * raw_ddr[_DDR_P1],
            0.0,
            255.0,
        )
    if mode == 5:
        raw_ddl = np.empty(17, dtype=np.float64)
        raw_ddl[:8] = t
        raw_ddl[8:16] = tr
        raw_ddl[16] = tr[7]
        return np.clip(
            0.25 * raw_ddl[_DDL_M1] + 0.50 * raw_ddl[_DDL_IDX] + 0.25 * raw_ddl[_DDL_P1],
            0.0,
            255.0,
        )

    top_line = np.empty(9, dtype=np.float64)
    top_line[0] = tl
    top_line[1:] = t
    left_line = np.empty(9, dtype=np.float64)
    left_line[0] = tl
    left_line[1:] = l

    if mode == 6:
        vr_top = (1.0 - _VR_TFRAC) * top_line[_VR_TIDX] + _VR_TFRAC * top_line[_VR_TIDX + 1]
        vr_left = (1.0 - _VR_LFRAC) * left_line[_VR_LIDX] + _VR_LFRAC * left_line[_VR_LIDX + 1]
        return np.clip(np.where(_VR_USE_TOP, vr_top, vr_left), 0.0, 255.0)

    hd_left = (1.0 - _HD_LFRAC) * left_line[_HD_LIDX] + _HD_LFRAC * left_line[_HD_LIDX + 1]
    hd_top = (1.0 - _HD_TFRAC) * top_line[_HD_TIDX] + _HD_TFRAC * top_line[_HD_TIDX + 1]
    return np.clip(np.where(_HD_USE_LEFT, hd_left, hd_top), 0.0, 255.0)
