# prep_gvfc_balloon_2.py
# Entrada:  img_gray (np.ndarray, HxW, uint8)
# Salida:   np.ndarray RGB (HxWx3, uint8) — resultado binario visualizado como RGB

import numpy as np
import cv2
from scipy.ndimage import laplace

def _ensure_gray_u8(img_gray: np.ndarray) -> np.ndarray:
    if img_gray is None:
        raise ValueError("img_gray es None.")
    arr = np.asarray(img_gray)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    elif arr.ndim != 2:
        raise ValueError("img_gray debe ser 2D (HxW).")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr

def calculate_gvf(image_bin_u8: np.ndarray, mu: float, gvf_iterations: int, kappa_1: float = 0.0):
    # Normalizar a [0,1]
    fmin = float(image_bin_u8.min())
    fmax = float(image_bin_u8.max())
    denom = (fmax - fmin) if (fmax - fmin) != 0 else 1.0
    image_normalized = (image_bin_u8.astype(float) - fmin) / denom

    dy, dx = np.gradient(image_normalized.astype(float))
    u = dx.copy()
    v = dy.copy()
    norm_square = dx ** 2 + dy ** 2
    magnitude = np.sqrt(norm_square) + 1e-8

    for _ in range(gvf_iterations):
        u_xx = laplace(u)
        v_yy = laplace(v)
        u = u + (mu * u_xx) - (norm_square * (u - dx)) + kappa_1 * dx / magnitude
        v = v + (mu * v_yy) - (norm_square * (v - dy)) + kappa_1 * dy / magnitude

    return u, v

def _apply_dilate(image_matrix, kernel_size=(3,3), iterations=1):
    kernel = np.ones(kernel_size, np.uint8)
    return cv2.dilate(image_matrix, kernel, iterations=iterations)

def _fill_concavities(binary_image, kernel_size=(5,5), iterations=2):
    kernel = np.ones(kernel_size, np.uint8)
    return cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel, iterations=iterations)

def _bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def process_matrix(u, v, kernel_size_1=(2,2), iterations_1=2, kernel_size_2=(2,2), iterations_2=3):
    # magnitud GVF
    result = np.sqrt(u**2 + v**2)

    # rellenado
    result = _fill_concavities(result, kernel_size_1, iterations_1)

    # dilatación
    result = _apply_dilate(result, kernel_size_2, iterations_2)

    # binarización Otsu
    result = (result * 255.0)
    _, binaria = cv2.threshold(result.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaria = (binaria // 255).astype(np.uint8)

    # invertir (opcional para tener texto=1)
    binaria = (binaria == 0).astype(np.uint8)
    return binaria

#def process_gvfc_balloon_2(img_gray: np.ndarray) -> np.ndarray:
def preproc2(img_gray: np.ndarray) -> np.ndarray:
    """
    Entrada: SOLO img_gray (HxW, uint8)
    Salida:  RGB (HxWx3, uint8) con la máscara binaria visualizada (blanco/negro)
    """
    gray = _ensure_gray_u8(img_gray)

    # Otsu inicial
    _, bin_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin_01 = (bin_otsu // 255).astype(np.uint8)

    # Inversión vertical usada en tu referencia para el cálculo
    bin_01 = bin_01[::-1]

    # parámetros GVF
    mu = 0.2
    gvf_iterations = 1
    kappa_1 = 0.0

    u, v = calculate_gvf(bin_01, mu, gvf_iterations, kappa_1)

    mask = process_matrix(
        u, v,
        kernel_size_1=(2,1), iterations_1=1,
        kernel_size_2=(1,1), iterations_2=1
    )

    # intersección con la binaria (ambas en el sistema invertido)
    mask = np.bitwise_and(mask, bin_01)

    # === CORRECCIÓN DE ORIENTACIÓN PARA VISUALIZAR ===
    # Volvemos a la orientación original antes de devolver
    mask = mask[::-1]
    # ================================================

    # visualizar en RGB
    mask_u8 = (mask * 255).astype(np.uint8)
    bgr = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
    rgb = _bgr_to_rgb(bgr)
    return rgb

