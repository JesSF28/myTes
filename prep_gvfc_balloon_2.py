# car_roto.py
# Entrada:  img_gray (np.ndarray, HxW, uint8)
# Salida:   np.ndarray RGB (HxWx3, uint8) — imagen lista para PNG

from typing import Tuple
import numpy as np
import cv2

def _ensure_gray_u8(img_gray: np.ndarray) -> np.ndarray:
    if img_gray is None:
        raise ValueError("img_gray es None.")
    arr = np.asarray(img_gray)
    if arr.ndim == 3:
        # Si llega RGB/BGR, convertir a gris para respetar la firma pedida
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            raise ValueError("img_gray tiene 3 canales pero no es RGB/BGR de 3 canales.")
    elif arr.ndim != 2:
        raise ValueError("img_gray debe ser 2D (HxW).")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr

def _gray_to_bgr(gray_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

def _bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def grayworld_white_balance(bgr: np.ndarray) -> np.ndarray:
    eps = 1e-6
    b, g, r = cv2.split(bgr.astype(np.float32))
    mb, mg, mr = [ch.mean() + eps for ch in (b, g, r)]
    mgray = (mb + mg + mr) / 3.0
    kb, kg, kr = mgray / mb, mgray / mg, mgray / mr
    b = np.clip(b * kb, 0, 255)
    g = np.clip(g * kg, 0, 255)
    r = np.clip(r * kr, 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)

def denoise_nlm(bgr: np.ndarray, h: float = 6.0) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(
        bgr, None, h, hColor=h * 0.8, templateWindowSize=7, searchWindowSize=21
    )

def clahe_on_l_in_lab(bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    L2 = clahe.apply(L)
    lab2 = cv2.merge([L2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def unsharp_mask(bgr: np.ndarray, radius: float = 1.0, amount: float = 1.3) -> np.ndarray:
    blurred = cv2.GaussianBlur(bgr, ksize=(0, 0), sigmaX=radius, sigmaY=radius)
    sharp = cv2.addWeighted(bgr, 1 + amount, blurred, -amount, 0)
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32) / 255.0
    gyx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gyy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gyx, gyy)
    mag = np.clip(mag * 2.0, 0.0, 1.0)
    mag = cv2.GaussianBlur(mag, (0, 0), 0.8)
    mag3 = np.dstack([mag, mag, mag])
    out = (bgr.astype(np.float32) * (1 - mag3) + sharp.astype(np.float32) * mag3).astype(np.uint8)
    return out

def auto_gamma_from_median(bgr: np.ndarray, strength: float = 0.25) -> np.ndarray:
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    med = np.median(y) / 255.0 + 1e-6
    target = 0.55
    delta = (target - med) * strength
    gamma = float(np.clip(1.0 - delta, 0.5, 1.5))
    inv = 1.0 / gamma
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip((x ** inv) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)

#def process_image_from_gray(
def preproc2(
    img_gray: np.ndarray,
    denoise_strength: float = 6.0,
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
    sharp_radius: float = 1.0,
    sharp_amount: float = 1.3,
) -> np.ndarray:
    """
    Entrada: SOLO img_gray (HxW, uint8)
    Salida:  RGB (HxWx3, uint8)
    """
    gray = _ensure_gray_u8(img_gray)
    bgr = _gray_to_bgr(gray)

    bgr = grayworld_white_balance(bgr)
    bgr = denoise_nlm(bgr, h=denoise_strength)
    bgr = clahe_on_l_in_lab(bgr, clip_limit=clahe_clip, tile_grid=clahe_tiles)
    bgr = unsharp_mask(bgr, radius=sharp_radius, amount=sharp_amount)
    bgr = auto_gamma_from_median(bgr, strength=0.25)

    return _bgr_to_rgb(bgr)



