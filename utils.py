# utils.py — versión completa y robusta
from __future__ import annotations

import os
import time
import datetime
from typing import Tuple, Dict, Callable

import cv2
import numpy as np
from PIL import Image

# --------------------- Paquetes opcionales (con fallback) ---------------------
try:
    from skimage.filters import threshold_sauvola, threshold_otsu as sk_threshold_otsu
    from skimage.segmentation import active_contour, chan_vese
    from skimage.morphology import reconstruction
    from skimage import img_as_ubyte
except Exception:
    threshold_sauvola = None
    sk_threshold_otsu = None
    active_contour = None
    chan_vese = None
    reconstruction = None
    img_as_ubyte = None

try:
    import skfuzzy as fuzz
except Exception:
    fuzz = None

import pytesseract

# --------------------------- Configuración Tesseract --------------------------
# Ajusta esta ruta si fuese necesario en tu entorno Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Config genérica; el idioma final se inyecta por archivo .traineddata elegido
tessdata_dir_config = f'--tessdata-dir {"tessdata"} --oem 1 --psm 3 -l spa'

# ----------------------------- Utilidades varias ------------------------------

def tiempo(t: str, d: int):
    """h=hora, m=minuto, s=segundo, l=milisegundo."""
    if t == "l":
        tt = time.time() * 1000
    elif t == "s":
        tt = time.time()
    elif t == "m":
        tt = datetime.datetime.now().minute
    else:
        tt = datetime.datetime.now().hour
    return round(tt, d)

def preprocess_image(image_path: str) -> np.ndarray:
    """Lee imagen (cualquier formato) y devuelve gris suavizada."""
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")

    # A RGBA → BGR si corresponde
    if img.ndim == 3 and img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Si ya es gris, no convertir
    if img.ndim == 3 and img.shape[-1] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray

# ============================== Modelos de mejora ==============================

def otsu_threshold(img: np.ndarray) -> np.ndarray:
    """Entrada gris/BGR; salida binaria 0/255."""
    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("Imagen inválida en otsu_threshold")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, otsu_result = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return otsu_result

def apply_retinex(gray_or_bgr: np.ndarray) -> np.ndarray:
    """Retinex simple sobre imagen (convierte a gris si viene en BGR)."""
    if gray_or_bgr.ndim == 3:
        gray_u8 = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = gray_or_bgr
    g = cv2.normalize(gray_u8.astype("float32"), None, 0.0, 1.0, cv2.NORM_MINMAX)
    # Retinex log y suavizado
    return np.log1p(g) - np.log1p(cv2.GaussianBlur(g, (0, 0), 30))

def adaptive_threshold(img: np.ndarray) -> np.ndarray:
    """Robusto a gris o BGR."""
    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
    )

def sauvola_threshold(img: np.ndarray) -> np.ndarray:
    """Robusto a gris o BGR + pre-retinex, con fallback a Otsu si no hay scikit-image."""
    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    retinex = apply_retinex(gray)
    norm = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

    if threshold_sauvola is None or img_as_ubyte is None:
        # Fallback a Otsu si no está scikit-image
        return otsu_threshold(norm)

    window_size = 25
    thr = threshold_sauvola(norm, window_size=window_size)
    binary = norm > thr
    return img_as_ubyte(binary)

def kmeans_thresholding(img: np.ndarray, k: int = 2) -> np.ndarray:
    """Segmentación por KMeans en color + Otsu final."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    Z = img.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, label, center = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    res = np.uint8(center)[label.flatten()].reshape(img.shape)
    res_gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
    return otsu_threshold(res_gray)

def fuzzy_cmeans_thresholding(image_gray: np.ndarray, n_clusters: int = 2) -> np.ndarray:
    """FCM sobre gris. Si no hay skfuzzy, cae a Otsu."""
    if image_gray.ndim == 3:
        image_gray = cv2.cvtColor(image_gray, cv2.COLOR_BGR2GRAY)
    if fuzz is None:
        return otsu_threshold(image_gray)
    img = image_gray.astype(np.float64)
    pixel_values = img.flatten()
    data = np.expand_dims(pixel_values, axis=0)
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        data, c=n_clusters, m=2, error=0.005, maxiter=1000, init=None
    )
    cluster_membership = np.argmax(u, axis=0)
    thresholded_img = cluster_membership.reshape(image_gray.shape).astype(np.uint8) * 255 // max(1, (n_clusters - 1))
    return thresholded_img

def telea_thresholding(img: np.ndarray) -> np.ndarray:
    """Inpainting Telea + Otsu; espera gris o lo fuerza."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_inv = 255 - img
    _, mask = cv2.threshold(img_inv, 200, 255, cv2.THRESH_BINARY)
    inpainted = cv2.inpaint(img_inv, mask, 3, cv2.INPAINT_TELEA)
    restored = 255 - inpainted
    denoised = cv2.medianBlur(restored, 3)
    _, denoised = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return denoised

def apply_gvf_active_contour(image_path: str) -> np.ndarray:
    """GVF (simulado) + active_contour + Otsu."""
    gray = preprocess_image(image_path)
    try:
        from skimage.filters import sobel
        from scipy.ndimage import gaussian_filter
    except Exception:
        return otsu_threshold(gray)

    img_norm = gray / 255.0
    edge_map = sobel(img_norm)
    gvf = gaussian_filter(edge_map, sigma=2)

    s = np.linspace(0, 2*np.pi, 400)
    r = 0.5 * gray.shape[0] + 0.4 * gray.shape[0] * np.sin(s)
    c = 0.5 * gray.shape[1] + 0.4 * gray.shape[1] * np.cos(s)
    init = np.array([r, c]).T

    if active_contour is None:
        return otsu_threshold(gray)

    snake = active_contour(gvf, init, alpha=0.015, beta=10, gamma=0.001)

    result = np.copy(gray)
    for y, x in snake.astype(np.int32):
        if 0 <= y < result.shape[0] and 0 <= x < result.shape[1]:
            result[y, x] = 0

    try:
        thr_val = sk_threshold_otsu(result) if sk_threshold_otsu else 0
        if thr_val == 0:
            _, thr_val = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr_val = thr_val or 127
    except Exception:
        _, thr_val = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr_val = thr_val or 127

    binary = (result < thr_val).astype(np.uint8) * 255
    binary = cv2.bitwise_not(binary)
    return binary

# ---- PSO ----
class Particle:
    def __init__(self):
        self.position = np.random.uniform(0, 255)
        self.velocity = 0.0
        self.best_position = self.position
        self.best_score = -np.inf

def fitness_function(img, threshold):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
    foreground = img[binary == 0]
    background = img[binary == 255]
    if len(foreground) == 0 or len(background) == 0:
        return 0.0
    w0 = len(foreground) / img.size
    w1 = len(background) / img.size
    mu0 = float(np.mean(foreground))
    mu1 = float(np.mean(background))
    return w0 * w1 * (mu0 - mu1) ** 2

def pso_threshold(img, n_particles=15, max_iter=30):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    particles = [Particle() for _ in range(n_particles)]
    global_best_score = -np.inf
    global_best_position = 127.0

    for _ in range(max_iter):
        for p in particles:
            score = fitness_function(img, p.position)
            if score > p.best_score:
                p.best_score = score
                p.best_position = p.position
            if score > global_best_score:
                global_best_score = score
                global_best_position = p.position
        for p in particles:
            r1, r2 = np.random.rand(), np.random.rand()
            w, c1, c2 = 0.7, 1.5, 1.5
            p.velocity = w * p.velocity + c1 * r1 * (p.best_position - p.position) + c2 * r2 * (global_best_position - p.position)
            p.position += p.velocity
            p.position = float(np.clip(p.position, 0, 255))

    _, binarized = cv2.threshold(img, int(global_best_position), 255, cv2.THRESH_BINARY)
    return binarized

def apply_chan_vese(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"No se pudo leer imagen: {image_path}")
    _, bin_img = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(bin_img)
    float_img = inverted / 255.0
    if chan_vese is None:
        return cv2.bitwise_not(bin_img)
    cv_result = chan_vese(float_img, mu=0.25, lambda1=1, lambda2=1.5, tol=1e-3,
                          max_num_iter=200, dt=0.5, init_level_set="checkerboard")
    result = (cv_result * 255).astype(np.uint8)
    final_result = cv2.bitwise_not(result)
    return final_result

def process_image_with_genetic_algorithm(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"No se pudo leer imagen: {image_path}")
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    def fitness(mask):
        edges = cv2.Canny(mask, 50, 150)
        return -float(np.sum(edges)) / 255.0

    def mutate(mask):
        k = int(np.random.choice([1, 3]))
        kernel = np.ones((k, k), np.uint8)
        return cv2.dilate(mask, kernel, 1) if np.random.rand() > 0.5 else cv2.erode(mask, kernel, 1)

    population = [binary.copy() for _ in range(10)]
    for _ in range(15):
        scores = [fitness(ind) for ind in population]
        best = population[int(np.argmin(scores))]
        new_population = [best.copy()]
        for _ in range(9):
            new_population.append(mutate(best.copy()))
        population = new_population

    final = population[0]
    final = cv2.medianBlur(final, 3)
    if np.mean(final) < 127:
        final = cv2.bitwise_not(final)
    return final

def apply_morphological_reconstruction(img_path: str) -> np.ndarray:
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"No se pudo leer imagen: {img_path}")
    inverted = cv2.bitwise_not(image)
    kernel = np.ones((3, 3), np.uint8)
    marker = cv2.erode(inverted, kernel, 1)
    if reconstruction is None:
        # Fallback: apertura + Otsu
        opened = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel, 1)
        _, binary = cv2.threshold(opened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    rec = reconstruction(marker, inverted, method="dilation")
    rec = (rec * 255).astype(np.uint8)
    _, binary = cv2.threshold(rec, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

# ---- Módulos prp4 / prp2 (usados desde procesar.py como prp4.* y prp2.*) ----
import prep_chan_vese_s_1 as prp4
import prep_gvfc_balloon_2 as prp2
# Ejemplo de uso:
#   bin_img = prp4.ChanVeseSegmentation(image_bgr)
#   bin_img = prp2.preproc2(img_gray)

# ========================= Métricas básicas para OCR/UI ========================

def calcular_metricas(img_gray, bin_img, output_dir, modelo, traineddata_file):
    """
    Devuelve:
      metrics: dict con Entropía y #chars (más Tiempo que añade procesar.py)
      text:    string OCR
    """
    if bin_img is None or not isinstance(bin_img, np.ndarray):
        raise ValueError("bin_img inválida en calcular_metricas")

    # Asegurar gris para entropía
    gray = bin_img
    if gray.ndim == 3 and gray.shape[2] == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    elif gray.ndim == 3 and gray.shape[2] == 1:
        gray = gray[:, :, 0]
    elif gray.ndim != 2:
        raise ValueError(f"Imagen con forma inesperada en métricas: {gray.shape}")

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    s = hist.sum()
    if s > 0:
        hist /= s
        entropia = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    else:
        entropia = 0.0

    # OCR con idioma del .traineddata elegido
    lang = "eng"
    if traineddata_file:
        lang = traineddata_file.split(".")[0]
    try:
        texto = pytesseract.image_to_string(bin_img, config=f'--tessdata-dir tessdata -l {lang}')
    except Exception as e:
        texto = f"OCR error: {e}"

    metrics = {
        "Entropía media": round(entropia, 4),
        "OCR chars detectados": len(texto or "")
    }
    return metrics, texto

# ================== Métricas estructurales (para todos los modelos) ==================

def _ensure_gray_u8(gray: np.ndarray) -> np.ndarray:
    arr = np.asarray(gray)
    if arr.ndim == 3 and arr.shape[2] == 3:
        # Acepta BGR/RGB indistinto para gris
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif arr.ndim != 2:
        raise ValueError("Se esperaba imagen en gris HxW.")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr

def _ensure_bool(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        # Convención: 1/255 = primer plano (texto), 0 = fondo
        if m.dtype == np.uint8:
            m = m > 0
        else:
            m = m.astype(bool)
    return m

def _otsu_masks_from_gray(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    thr, bin_ = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Texto oscuro (=0) y fondo claro (=255). Asegurar convención:
    try:
        mean_0 = float(gray_u8[bin_ == 0].mean())
        mean_1 = float(gray_u8[bin_ == 255].mean())
    except Exception:
        mean_0, mean_1 = 0.0, 1.0
    if mean_0 > mean_1:
        bin_ = cv2.bitwise_not(bin_)
    text_mask = (bin_ == 0)
    bg_mask   = (bin_ == 255)
    return text_mask, bg_mask, int(thr)

def _class_stats(gray: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    vals = gray[_ensure_bool(mask)].astype(np.float32)
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(vals.mean()), float(vals.std() + 1e-12)

# ---- Binarización (Sauvola) y utilidades de máscara ----

def sauvola_binarize(gray_u8: np.ndarray, window: int = 25, k: float = 0.3, R: float = 128.0,
                     invert_for_text_dark: bool = True) -> np.ndarray:
    """
    Devuelve máscara booleana con convención: True=texto, False=fondo.
    """
    gray = _ensure_gray_u8(gray_u8).astype(np.float32)
    mean = cv2.boxFilter(gray, ddepth=-1, ksize=(window, window), normalize=True)
    mean_sq = cv2.boxFilter(gray * gray, ddepth=-1, ksize=(window, window), normalize=True)
    var = np.clip(mean_sq - mean * mean, 0, None)
    std = np.sqrt(var)
    thresh = mean * (1 + k * ((std / (R + 1e-6)) - 1))
    bin_ = (gray <= thresh).astype(np.uint8)  # texto oscuro => menor que t
    if invert_for_text_dark:
        g_text = gray[bin_ == 1].mean() if (bin_ == 1).any() else 255.0
        g_bg   = gray[bin_ == 0].mean() if (bin_ == 0).any() else 0.0
        if g_text > g_bg:
            bin_ = 1 - bin_
    return (bin_ == 1)

def mask_from_rgb_like(rgb: np.ndarray, thr: int = 127) -> np.ndarray:
    """
    Convierte RGB/BGR a máscara booleana de texto (texto oscuro=True).
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Se esperaba imagen HxWx3.")
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _, bin_ = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    tmask = (bin_ == 0)
    if gray[tmask].mean() > gray[~tmask].mean():
        tmask = ~tmask
    return tmask

# ---- Dice / IoU ----

def dice_iou(mask_pred: np.ndarray, mask_ref: np.ndarray) -> Tuple[float, float]:
    """
    Calcula Dice e IoU entre dos máscaras booleanas (texto=True).
    """
    p = _ensure_bool(mask_pred)
    r = _ensure_bool(mask_ref)
    inter = np.logical_and(p, r).sum()
    union = np.logical_or(p, r).sum()
    size_sum = p.sum() + r.sum()
    dice = (2.0 * inter) / (size_sum + 1e-12)
    iou  = inter / (union + 1e-12)
    return float(dice), float(iou)

# ---- Continuidad de esqueletos (A.2) ----

def zhang_suen_thinning(bw: np.ndarray) -> np.ndarray:
    """
    Thinning de Zhang-Suen para máscara booleana (True=texto).
    """
    img = (bw.copy()).astype(np.uint8)
    img = (img > 0).astype(np.uint8)

    def neighbors(x, y, I):
        return [I[x-1, y], I[x-1, y+1], I[x, y+1], I[x+1, y+1],
                I[x+1, y], I[x+1, y-1], I[x, y-1], I[x-1, y-1]]

    def transitions(nb):
        return sum((nb[i] == 0 and nb[(i+1) % 8] == 1) for i in range(8))

    I = img.copy()
    changed = True
    while changed:
        changed = False
        to_remove = []
        # Paso 1
        for x in range(1, I.shape[0]-1):
            for y in range(1, I.shape[1]-1):
                P1 = I[x, y]
                if P1 != 1: 
                    continue
                nb = neighbors(x, y, I)
                C = transitions(nb)
                N = sum(nb)
                if (2 <= N <= 6 and C == 1 and nb[0]*nb[2]*nb[4] == 0 and nb[2]*nb[4]*nb[6] == 0):
                    to_remove.append((x, y))
        if to_remove:
            changed = True
            for x, y in to_remove:
                I[x, y] = 0

        to_remove = []
        # Paso 2
        for x in range(1, I.shape[0]-1):
            for y in range(1, I.shape[1]-1):
                P1 = I[x, y]
                if P1 != 1: 
                    continue
                nb = neighbors(x, y, I)
                C = transitions(nb)
                N = sum(nb)
                if (2 <= N <= 6 and C == 1 and nb[0]*nb[2]*nb[6] == 0 and nb[0]*nb[4]*nb[6] == 0):
                    to_remove.append((x, y))
        if to_remove:
            changed = True
            for x, y in to_remove:
                I[x, y] = 0
    return (I == 1)

def skeleton_continuity_index(mask_text: np.ndarray) -> float:
    """
    Longitud media de componentes del esqueleto (px por componente).
    Mayor = mejor continuidad (menos roturas).
    """
    m = _ensure_bool(mask_text)
    if m.sum() == 0:
        return float("nan")
    skel = zhang_suen_thinning(m)
    skel_u8 = (skel.astype(np.uint8) * 255)
    num, labels = cv2.connectedComponents(skel_u8, connectivity=8)
    if num <= 1:
        return float("nan")
    lengths = []
    for lab in range(1, num):
        lengths.append(int((labels == lab).sum()))
    if not lengths:
        return float("nan")
    return float(np.mean(lengths))

# ---- Consistencia del ancho de trazo (SWT proxy) ----

def swt_consistency(mask_text: np.ndarray) -> Tuple[float, float]:
    """
    Estimación del ancho de trazo usando DT en esqueleto:
      width ≈ 2 * distance_transform(skeleton_pixel)
    Devuelve (std, cv) del ancho estimado; menor = mejor consistencia.
    """
    m = _ensure_bool(mask_text)
    if m.sum() == 0:
        return float("nan"), float("nan")
    inv = (~m).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    skel = zhang_suen_thinning(m)
    widths = (2.0 * dist[skel]).astype(np.float32)
    widths = widths[widths > 0.0]
    if widths.size == 0:
        return float("nan"), float("nan")
    std = float(widths.std())
    mean = float(widths.mean()) + 1e-12
    cv = float(std / mean)
    return std, cv

# ---- Helpers públicos para el pipeline (procesar.py los usa) ----

def mask_from_bin_gray(bin_gray_u8: np.ndarray) -> np.ndarray:
    """
    Convierte imagen binaria 0/255 (o gris) a máscara booleana (True=texto).
    Detecta automáticamente si hay que invertir la convención.
    """
    g = _ensure_gray_u8(bin_gray_u8)
    # Si es gris (no estrictamente binaria), umbraliza con Otsu
    if not ((g.max() == 255 and g.min() == 0) and np.isin(g, [0, 255]).all()):
        _, bin_ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bin_ = g
    # Texto oscuro (=0) por convención; invertimos si no se cumple
    tmask = (bin_ == 0)
    if g[tmask].mean() > g[~tmask].mean():
        tmask = ~tmask
    return tmask

def ref_text_mask_from_gray(original_gray_u8: np.ndarray) -> np.ndarray:
    """
    Pseudo-GT a partir de la imagen original (Sauvola; fallback Otsu).
    """
    try:
        return sauvola_binarize(original_gray_u8)
    except Exception:
        tmask, _, _ = _otsu_masks_from_gray(_ensure_gray_u8(original_gray_u8))
        return tmask



