# actual_alg.py
# Lógica de reparación (proxy) con normalización robusta de canales.
# repair_proxy_from_path(img_gray) -> np.array(Image [.png]) (RGB)

from __future__ import annotations
from io import BytesIO
import numpy as np
import cv2
from PIL import Image


def _ensure_u8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == bool:
        return (arr.astype(np.uint8) * 255)
    if np.issubdtype(arr.dtype, np.floating):
        a = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if a.max() <= 1.0:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        else:
            a = np.clip(a, 0.0, 255.0).astype(np.uint8)
        return a
    a = np.clip(arr.astype(np.int64), 0, 255).astype(np.uint8)
    return a


def _ensure_bgr_u8(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray):
        raise TypeError("La imagen debe ser np.ndarray")

    a = _ensure_u8(img)

    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)

    if a.ndim == 3:
        c = a.shape[2]
        if c == 1:
            return cv2.cvtColor(a[:, :, 0], cv2.COLOR_GRAY2BGR)
        if c == 3:
            return a
        if c == 4:
            return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)

    if a.ndim > 3:
        a = a.squeeze()
        if a.ndim == 3 and a.shape[2] in (1, 3, 4):
            return _ensure_bgr_u8(a)
        if a.ndim != 2:
            a = a.reshape(a.shape[0], a.shape[1])

    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def _png_array_from_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    pil_im = Image.fromarray(rgb_u8, mode="RGB")
    from io import BytesIO
    bio = BytesIO()
    pil_im.save(bio, format="PNG")
    bio.seek(0)
    roundtrip = Image.open(bio).convert("RGB")
    return np.array(roundtrip, dtype=np.uint8)


def _repair_proxy_bgr(bgr: np.ndarray) -> np.ndarray:
    bgr = _ensure_bgr_u8(bgr)

    den = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=5, hColor=4, templateWindowSize=7, searchWindowSize=21
    )
    lab = cv2.cvtColor(den, cv2.COLOR_BGR2LAB)
    L, a, bb = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L2 = clahe.apply(L)
    bgr2 = cv2.cvtColor(cv2.merge([L2, a, bb]), cv2.COLOR_LAB2BGR)

    g = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    bin_inv = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    text = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, k3, iterations=1)

    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    bridged = cv2.dilate(text, k_h, iterations=1)
    bridged = cv2.erode(bridged, k_h, iterations=1)
    bridged = cv2.dilate(bridged, k_v, iterations=1)
    bridged = cv2.erode(bridged, k_v, iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    clean = np.zeros_like(bridged)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 16:
            clean[labels == i] = 255

    clean = cv2.GaussianBlur(clean, (3, 3), 0.6)

    out_gray = np.full_like(g, 255, dtype=np.uint8)
    out_gray[clean > 0] = 20
    out_bgr = cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)
    return out_bgr


def ChanVeseSegmentation(img_gray: np.ndarray) -> np.ndarray:
    """
    Entrada: img_gray (np.uint8, 2D o (H,W,1)).
    Salida:  np.array(Image [.png]) RGB (reparada).
    """
    if not isinstance(img_gray, np.ndarray):
        raise TypeError("img_gray debe ser np.ndarray")
    bgr = _ensure_bgr_u8(img_gray)
    out_bgr = _repair_proxy_bgr(bgr)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    return _png_array_from_rgb(out_rgb)


