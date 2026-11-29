import os
import numpy as np
from PIL import Image, ImageOps


def generate_synthetic_test_image(size: int = 256) -> np.ndarray:
    """
    Lager et strukturert RGB-testbilde (256x256) med ulike retningsstrukturer:
    - Myke gradienter (Planar / DC)
    - Vertikale søyler (Vertikal)
    - Horisontale bølger/linjer (Horisontal)
    - 45° og 135° diagonale mønstre (DDL / DDR)
    - Skrå linjer med bratt/slak vinkel (VR / HD)
    """
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)

    q = size // 2
    img[:q, :q, 0] = 40 + 180 * (x[:q, :q] / q)
    img[:q, :q, 1] = 60 + 160 * (y[:q, :q] / q)
    img[:q, :q, 2] = 200 - 120 * ((x[:q, :q] + y[:q, :q]) / (2 * q))

    s_v = 128 + 85 * np.sin(2 * np.pi * x[:q, q:] / 16.0)
    s_vr = 128 + 85 * np.sin(2 * np.pi * (x[:q, q:] - 0.5 * y[:q, q:]) / 14.0)
    split_x = q + q // 2
    img[:q, q:split_x, 0] = s_v[:, : q // 2]
    img[:q, q:split_x, 1] = s_v[:, : q // 2] * 0.85 + 20
    img[:q, q:split_x, 2] = 220 - s_v[:, : q // 2] * 0.5

    img[:q, split_x:, 0] = 210 - s_vr[:, q // 2 :] * 0.4
    img[:q, split_x:, 1] = s_vr[:, q // 2 :]
    img[:q, split_x:, 2] = s_vr[:, q // 2 :] * 0.7 + 40

    split_y = q + q // 2
    s_h = 128 + 85 * np.sin(2 * np.pi * y[q:split_y, :q] / 16.0)
    s_hd = 128 + 85 * np.sin(2 * np.pi * (y[split_y:, :q] - 0.5 * x[split_y:, :q]) / 14.0)
    img[q:split_y, :q, 0] = s_h * 0.6 + 60
    img[q:split_y, :q, 1] = s_h
    img[q:split_y, :q, 2] = 230 - s_h * 0.6

    img[split_y:, :q, 0] = s_hd
    img[split_y:, :q, 1] = 200 - s_hd * 0.4
    img[split_y:, :q, 2] = s_hd * 0.8 + 20

    sub_x = x[q:, q:] - q
    sub_y = y[q:, q:] - q
    ddr_mask = sub_x >= sub_y
    s_ddr = 128 + 90 * np.sin(2 * np.pi * (sub_x - sub_y) / 18.0)
    s_ddl = 128 + 90 * np.sin(2 * np.pi * (sub_x + sub_y) / 18.0)
    diag = np.where(ddr_mask, s_ddr, s_ddl)
    img[q:, q:, 0] = np.where(ddr_mask, diag, 220 - diag * 0.5)
    img[q:, q:, 1] = diag * 0.85 + 20
    img[q:, q:, 2] = np.where(ddr_mask, 220 - diag * 0.5, diag)

    dist = np.sqrt((x - q) ** 2 + (y - q) ** 2)
    ring = (dist < 32) & (dist > 22)
    inner = dist <= 22
    img[ring] = [245, 220, 70]
    img[inner, 0] = 35 + 140 * (1.0 - dist[inner] / 22.0)
    img[inner, 1] = 45 + 90 * (1.0 - dist[inner] / 22.0)
    img[inner, 2] = 160 + 70 * (1.0 - dist[inner] / 22.0)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Konverterer alle bildeformater (EXIF, 16-bit, gråtone, alfa, animert GIF) trygt til RGB."""
    # Bruk første bilde dersom animert (f.eks. GIF/WebP)
    if getattr(img, "is_animated", False):
        img.seek(0)

    # Korriger rotasjon fra EXIF-metadata
    img = ImageOps.exif_transpose(img)

    # Håndter 16-bit gråtone (I;16, I, F) korrekt uten klipping
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(img, dtype=np.float64)
        a_min, a_max = float(arr.min()), float(arr.max())
        if a_max > 255.0:
            arr = (arr - a_min) * (255.0 / max(1e-9, a_max - a_min))
        arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")

    # Kompositer gjennomsiktighet over hvit bakgrunn i stedet for svart
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")

    return img.convert("RGB")


def clean_file_path(raw_path: str) -> str:
    """Rens limt filsti (fjerner anførselstegn og mellomrom) og utvid ~."""
    cleaned = raw_path.strip().strip('"').strip("'")
    return os.path.expanduser(cleaned)


def load_image(path: str | None, max_size: int = 384) -> np.ndarray:
    """Last eget bilde fra filsti (RGB uint8) eller generer syntetisk testbilde."""
    if path is None or not str(path).strip():
        return generate_synthetic_test_image(256)

    resolved = clean_file_path(path)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Fant ikke bildefilen: {resolved}")

    resampler = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(resolved) as src:
        img = _normalize_to_rgb(src)
        if max_size and max(img.size) > max_size:
            img.thumbnail((max_size, max_size), resampler)
        return np.array(img, dtype=np.uint8)
