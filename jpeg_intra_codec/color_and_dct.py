import numpy as np


def _build_dct_matrix(n: int = 8) -> np.ndarray:
    """Ortonormal 8x8 DCT-II transformmatrise."""
    m = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        alpha = np.sqrt(1.0 / n) if u == 0 else np.sqrt(2.0 / n)
        for x in range(n):
            m[u, x] = alpha * np.cos(((2 * x + 1) * u * np.pi) / (2 * n))
    return m


DCT_M = _build_dct_matrix(8)
DCT_MT = DCT_M.T


def dct2(block: np.ndarray) -> np.ndarray:
    return DCT_M @ block @ DCT_MT


def idct2(coeffs: np.ndarray) -> np.ndarray:
    return DCT_MT @ coeffs @ DCT_M


def dct2_batch(blocks: np.ndarray) -> np.ndarray:
    """Rask matrisemultiplikasjon for (N, 8, 8) 2D DCT-II."""
    return (DCT_M @ blocks) @ DCT_MT


def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-range JPEG BT.601 RGB -> (Y, Cb, Cr) i [0, 255]."""
    img = rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.clip(y, 0.0, 255.0), np.clip(cb, 0.0, 255.0), np.clip(cr, 0.0, 255.0)


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Full-range JPEG BT.601 (Y, Cb, Cr) -> RGB uint8."""
    cb_s = cb - 128.0
    cr_s = cr - 128.0
    r = y + 1.402 * cr_s
    g = y - 0.344136 * cb_s - 0.714136 * cr_s
    b = y + 1.772 * cb_s
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def pad_to_multiple(rgb: np.ndarray, multiple: int = 16) -> np.ndarray:
    """Kant-replikerende padding til nærmeste multiplum av 16 (kreves for 4:2:0)."""
    h, w = rgb.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return rgb
    return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def downsample_420(ch: np.ndarray) -> np.ndarray:
    """2x2 gjennomsnitts-nedsampling for Cb og Cr."""
    h, w = ch.shape
    return ch.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def upsample_420(ch: np.ndarray) -> np.ndarray:
    """2x2 oppsampling tilbake til full oppløsning."""
    return np.repeat(np.repeat(ch, 2, axis=0), 2, axis=1)
