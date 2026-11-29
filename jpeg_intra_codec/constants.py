import numpy as np

# ITU-T T.81 (Annex K) standard luminans-kvantiseringstabell (Q=50)
LUMINANCE_QTABLE = np.array([
    [16, 11, 10, 16,  24,  40,  51,  61],
    [12, 12, 14, 19,  26,  58,  60,  55],
    [14, 13, 16, 24,  40,  57,  69,  56],
    [14, 17, 22, 29,  51,  87,  80,  62],
    [18, 22, 37, 56,  68, 109, 103,  77],
    [24, 35, 55, 64,  81, 104, 113,  92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103,  99],
], dtype=np.float64)

# ITU-T T.81 (Annex K) standard krominans-kvantiseringstabell (Q=50)
CHROMINANCE_QTABLE = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float64)


def _build_zigzag_indices() -> np.ndarray:
    """Generer flat 0..63 zigzag-rekkefølge for en 8x8-blokk."""
    order = []
    for s in range(15):
        if s % 2 == 0:
            r_start = min(s, 7)
            c_start = s - r_start
            while r_start >= 0 and c_start <= 7:
                order.append(r_start * 8 + c_start)
                r_start -= 1
                c_start += 1
        else:
            c_start = min(s, 7)
            r_start = s - c_start
            while c_start >= 0 and r_start <= 7:
                order.append(r_start * 8 + c_start)
                r_start += 1
                c_start -= 1
    return np.array(order, dtype=np.int32)


ZIGZAG_FLAT = _build_zigzag_indices()
INV_ZIGZAG_FLAT = np.argsort(ZIGZAG_FLAT)


def scale_qtable(base_q: np.ndarray, quality: int) -> np.ndarray:
    """Standard IJG-skalering av kvantiseringstabell for kvalitet 1..100."""
    q = int(np.clip(quality, 1, 100))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((base_q * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0)
