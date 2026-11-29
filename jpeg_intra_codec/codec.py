import struct
from dataclasses import dataclass
import numpy as np

from constants import (
    CHROMINANCE_QTABLE,
    INV_ZIGZAG_FLAT,
    LUMINANCE_QTABLE,
    ZIGZAG_FLAT,
    scale_qtable,
)
from color_and_dct import (
    dct2,
    dct2_batch,
    downsample_420,
    idct2,
    pad_to_multiple,
    rgb_to_ycbcr,
    upsample_420,
    ycbcr_to_rgb,
)
from entropy import (
    decode_channel_blocks,
    decode_mode_stream,
    encode_channel_blocks,
    encode_mode_stream,
    estimate_block_bits,
)
from predictors import MODE_NAMES, predict_all_modes, predict_block

MODE_BASELINE = -1
MODE_ADAPTIVE = 8
MAGIC = b"JPIG"


@dataclass
class CompressionResult:
    name: str
    mode_flag: int
    quality: int
    original_shape: tuple[int, int, int]
    payload: bytes
    reconstructed: np.ndarray
    total_bytes: int
    total_bits: int
    bpp: float
    compression_ratio: float
    psnr_db: float
    mse: float
    y_residual_energy: float
    y_residual_map: np.ndarray
    y_prediction_map: np.ndarray
    y_mode_map: np.ndarray | None
    roundtrip_verified: bool


def mode_flag_to_name(mode_flag: int) -> str:
    if mode_flag == MODE_BASELINE:
        return "Baseline JPEG"
    if mode_flag == MODE_ADAPTIVE:
        return "Adaptiv (Beste av 8)"
    return MODE_NAMES[mode_flag]


def _encode_channel(
    channel: np.ndarray,
    qtable: np.ndarray,
    mode_flag: int,
) -> tuple[bytes, bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Lukket-sløyfe enkoding av én kanal.
    Returnerer (coeff_bytes, mode_bytes, recon, residual_map, pred_map, mode_map).
    """
    h, w = channel.shape
    bh, bw = h // 8, w // 8
    num_blocks = bh * bw

    recon = np.zeros((h, w), dtype=np.float64)
    residual_map = np.zeros((h, w), dtype=np.float64)
    pred_map = np.full((h, w), 128.0, dtype=np.float64)
    zz_blocks = np.zeros((num_blocks, 64), dtype=np.int32)
    mode_map = np.zeros((bh, bw), dtype=np.uint8) if mode_flag == MODE_ADAPTIVE else None

    q_eff = float(np.mean(qtable[:4, :4]))
    rdo_lambda = 0.134 * (q_eff ** 2)
    q_inv = 1.0 / qtable

    idx = 0
    for by in range(bh):
        r = by * 8
        for bx in range(bw):
            c = bx * 8
            block = channel[r : r + 8, c : c + 8]

            if mode_flag == MODE_BASELINE:
                shifted = block - 128.0
                residual_map[r : r + 8, c : c + 8] = shifted
                coeffs = dct2(shifted)
                q_block = np.rint(coeffs * q_inv).astype(np.int32)
                q_flat = q_block.ravel()[ZIGZAG_FLAT]
                q_flat[0] = np.clip(q_flat[0], -16383, 16383)
                q_flat[1:] = np.clip(q_flat[1:], -16383, 16383)
                zz_blocks[idx] = q_flat

                deq = q_flat[INV_ZIGZAG_FLAT].reshape(8, 8) * qtable
                recon[r : r + 8, c : c + 8] = np.clip(idct2(deq) + 128.0, 0.0, 255.0)

            elif 0 <= mode_flag <= 7:
                pred = predict_block(recon, r, c, mode_flag)
                res = block - pred
                pred_map[r : r + 8, c : c + 8] = pred
                residual_map[r : r + 8, c : c + 8] = res

                coeffs = dct2(res)
                q_block = np.rint(coeffs * q_inv).astype(np.int32)
                q_flat = q_block.ravel()[ZIGZAG_FLAT]
                q_flat[0] = np.clip(q_flat[0], -32767, 32767)
                q_flat[1:] = np.clip(q_flat[1:], -16383, 16383)
                zz_blocks[idx] = q_flat

                deq = q_flat[INV_ZIGZAG_FLAT].reshape(8, 8) * qtable
                recon[r : r + 8, c : c + 8] = np.clip(pred + idct2(deq), 0.0, 255.0)

            else:
                preds = predict_all_modes(recon, r, c)
                residuals = block[None, :, :] - preds
                dct_all = dct2_batch(residuals)
                q_all = np.rint(dct_all * q_inv[None, :, :]).astype(np.int32)
                np.clip(q_all, -16383, 16383, out=q_all)
                deq_all = q_all * qtable[None, :, :]
                diff_all = dct_all - deq_all
                distortions = np.sum(diff_all * diff_all, axis=(1, 2))
                zz_all = q_all.reshape(8, 64)[:, ZIGZAG_FLAT]

                best_mode = 0
                best_cost = float("inf")
                for m in range(8):
                    cost = float(distortions[m]) + rdo_lambda * estimate_block_bits(zz_all[m])
                    if cost < best_cost:
                        best_cost = cost
                        best_mode = m

                mode_map[by, bx] = best_mode
                pred = preds[best_mode]
                pred_map[r : r + 8, c : c + 8] = pred
                residual_map[r : r + 8, c : c + 8] = residuals[best_mode]
                zz_blocks[idx] = zz_all[best_mode]

                recon[r : r + 8, c : c + 8] = np.clip(pred + idct2(deq_all[best_mode]), 0.0, 255.0)

            idx += 1

    use_dpcm = (mode_flag == MODE_BASELINE)
    coeff_bytes = encode_channel_blocks(zz_blocks, use_dc_dpcm=use_dpcm)
    mode_bytes = encode_mode_stream(mode_map) if mode_map is not None else b""
    return coeff_bytes, mode_bytes, recon, residual_map, pred_map, mode_map


def _decode_channel(
    coeff_bytes: bytes,
    mode_bytes: bytes,
    shape: tuple[int, int],
    qtable: np.ndarray,
    mode_flag: int,
) -> np.ndarray:
    """Dekoder kanal fra bytestrøm med eksakt samme lukkede prediksjonssløyfe."""
    h, w = shape
    bh, bw = h // 8, w // 8
    use_dpcm = (mode_flag == MODE_BASELINE)
    zz_blocks = decode_channel_blocks(coeff_bytes, bh * bw, use_dc_dpcm=use_dpcm)
    mode_map = decode_mode_stream(mode_bytes, (bh, bw)) if mode_flag == MODE_ADAPTIVE else None

    recon = np.zeros((h, w), dtype=np.float64)
    idx = 0
    for by in range(bh):
        r = by * 8
        for bx in range(bw):
            c = bx * 8
            deq = zz_blocks[idx][INV_ZIGZAG_FLAT].reshape(8, 8) * qtable
            spatial = idct2(deq)
            if mode_flag == MODE_BASELINE:
                recon[r : r + 8, c : c + 8] = np.clip(spatial + 128.0, 0.0, 255.0)
            else:
                m = int(mode_map[by, bx]) if mode_flag == MODE_ADAPTIVE else mode_flag
                pred = predict_block(recon, r, c, m)
                recon[r : r + 8, c : c + 8] = np.clip(pred + spatial, 0.0, 255.0)
            idx += 1
    return recon


def decode_payload(payload: bytes) -> np.ndarray:
    """Full dekoding fra komprimert binærformat tilbake til RGB uint8."""
    magic, orig_h, orig_w, pad_h, pad_w, quality, mode_flag = struct.unpack_from(
        "<4sHHHHBb", payload, 0
    )
    if magic != MAGIC:
        raise ValueError("Ugyldig filheader for JPIG-strøm.")
    offset = struct.calcsize("<4sHHHHBb")

    q_y = scale_qtable(LUMINANCE_QTABLE, quality)
    q_c = scale_qtable(CHROMINANCE_QTABLE, quality)

    shapes = [(pad_h, pad_w), (pad_h // 2, pad_w // 2), (pad_h // 2, pad_w // 2)]
    qtables = [q_y, q_c, q_c]
    channels = []

    for shp, qt in zip(shapes, qtables):
        (c_len, m_len) = struct.unpack_from("<II", payload, offset)
        offset += 8
        c_bytes = payload[offset : offset + c_len]
        offset += c_len
        m_bytes = payload[offset : offset + m_len]
        offset += m_len
        channels.append(_decode_channel(c_bytes, m_bytes, shp, qt, mode_flag))

    y_rec = channels[0]
    cb_rec = upsample_420(channels[1])
    cr_rec = upsample_420(channels[2])
    rgb_pad = ycbcr_to_rgb(y_rec, cb_rec, cr_rec)
    return rgb_pad[:orig_h, :orig_w]


def compute_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def compress_image(rgb: np.ndarray, quality: int = 50, mode_flag: int = MODE_BASELINE) -> CompressionResult:
    """Komprimerer, pakker til binærstrøm, dekoder og verifiserer rundturs-likhet."""
    orig_h, orig_w = rgb.shape[:2]
    padded = pad_to_multiple(rgb, 16)
    pad_h, pad_w = padded.shape[:2]

    y, cb, cr = rgb_to_ycbcr(padded)
    cb_sub = downsample_420(cb)
    cr_sub = downsample_420(cr)

    q_y = scale_qtable(LUMINANCE_QTABLE, quality)
    q_c = scale_qtable(CHROMINANCE_QTABLE, quality)

    y_cb, y_mb, y_rec_enc, y_res, y_pred, y_modes = _encode_channel(y, q_y, mode_flag)
    cb_cb, cb_mb, cb_rec_enc, _, _, _ = _encode_channel(cb_sub, q_c, mode_flag)
    cr_cb, cr_mb, cr_rec_enc, _, _, _ = _encode_channel(cr_sub, q_c, mode_flag)

    header = struct.pack("<4sHHHHBb", MAGIC, orig_h, orig_w, pad_h, pad_w, quality, mode_flag)
    parts = [header]
    for c_bytes, m_bytes in [(y_cb, y_mb), (cb_cb, cb_mb), (cr_cb, cr_mb)]:
        parts.append(struct.pack("<II", len(c_bytes), len(m_bytes)))
        parts.append(c_bytes)
        parts.append(m_bytes)
    payload = b"".join(parts)

    rgb_enc = ycbcr_to_rgb(y_rec_enc, upsample_420(cb_rec_enc), upsample_420(cr_rec_enc))[:orig_h, :orig_w]
    rgb_dec = decode_payload(payload)
    verified = bool(np.array_equal(rgb_enc, rgb_dec))

    mse, psnr = compute_metrics(rgb, rgb_dec)
    total_bytes = len(payload)
    total_bits = total_bytes * 8
    raw_bytes = orig_h * orig_w * 3

    return CompressionResult(
        name=mode_flag_to_name(mode_flag),
        mode_flag=mode_flag,
        quality=quality,
        original_shape=rgb.shape,
        payload=payload,
        reconstructed=rgb_dec,
        total_bytes=total_bytes,
        total_bits=total_bits,
        bpp=total_bits / (orig_h * orig_w),
        compression_ratio=raw_bytes / total_bytes,
        psnr_db=psnr,
        mse=mse,
        y_residual_energy=float(np.mean(y_res[:orig_h, :orig_w] ** 2)),
        y_residual_map=y_res[:orig_h, :orig_w],
        y_prediction_map=y_pred[:orig_h, :orig_w],
        y_mode_map=y_modes,
        roundtrip_verified=verified,
    )
