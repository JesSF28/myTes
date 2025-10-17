# utils.py — versión corregida/robusta
from __future__ import annotations

import os
import time
import datetime
from typing import Tuple, Dict, Callable

import cv2
import numpy as np
from PIL import Image

# Paquetes opcionales (si no están instalados, algunas funciones no se usarán)
try:
    from skimage.metrics import adapted_rand_error  # no usado directo, pero lo conservamos
except Exception:
    adapted_rand_error = None

try:
    from skimage.filters.rank import entropy as sk_entropy
    from skimage.morphology import disk
    import skimage.measure
    from skimage.filters import threshold_sauvola, threshold_otsu as sk_threshold_otsu
    from skimage.segmentation import active_contour, chan_vese
    from skimage.morphology import reconstruction
    from skimage import img_as_ubyte
except Exception:
    sk_entropy = None
    disk = None
    skimage = None
    threshold_sauvola = None
    active_contour = None
    chan_vese = None
    reconstruction = None
    img_as_ubyte = None

try:
    import skfuzzy as fuzz
except Exception:
    fuzz = None

import pytesseract

# ------------------------- Config Tesseract -------------------------
# Ajusta si tu ruta es distinta
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
tessdata_dir_config = f'--tessdata-dir {"tessdata"} --oem 1 --psm 3 -l spa'

# ------------------------- Utilidades varias ------------------------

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

    # Si es ya gris, no convertir de nuevo
    if img.ndim == 3 and img.shape[-1] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray

# ------------------------- Modelos / filtros ------------------------

def otsu_threshold(img: np.ndarray) -> np.ndarray:
    """Espera gris uint8 o convertible a gris."""
    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("Imagen inválida en otsu_threshold")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, otsu_result = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return otsu_result

def apply_retinex(gray_u8: np.ndarray) -> np.ndarray:
    """Retinex simple sobre gris (evita errores de color)."""
    if gray_u8.ndim == 3:
        gray_u8 = cv2.cvtColor(gray_u8, cv2.COLOR_BGR2GRAY)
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
    """Robusto a gris o BGR + pre-retinex."""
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
    """Inpainting Telea + Otsu; espera gris uint8 o lo fuerza."""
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
        # fallback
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
        thresh = sk_threshold_otsu(result) if sk_threshold_otsu else threshold_otsu(result)
    except Exception:
        _, thresh = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = thresh or 127
    binary = (result < thresh).astype(np.uint8) * 255
    binary = cv2.bitwise_not(binary)
    return binary

# === PSO ===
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
    cv_result = chan_vese(float_img, mu=0.25, lambda1=1, lambda2=1.5, tol=1e-3, max_num_iter=200, dt=0.5, init_level_set="checkerboard")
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

# prp4 / prp2 (según tu nota)
import prep_chan_vese_s_1 as prp4
import prep_gvfc_balloon_2 as prp2
# (se usan como prp4.ChanVeseSegmentation(image) y prp2.preproc2(img))

# ------------------------- Métricas OCR/Básicas ----------------------

def calcular_metricas(img_gray, bin_img, output_dir, modelo, traineddata_file):
    """
    Devuelve:
      metrics: dict con Entropía y #chars (más lo que agregue procesar.py)
      text:    string OCR
    """
    if bin_img is None or not isinstance(bin_img, np.ndarray):
        raise ValueError("bin_img inválida en calcular_metricas")

    # Asegurar gris p/entropía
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

# ------------------------- Métricas externas (para gráficos extra) ---

def _read_gray_u8(path: str) -> np.ndarray:
    """Lee imagen y retorna escala de grises uint8 [0..255]."""
    with Image.open(path) as im:
        im = im.convert("L")
        arr = np.array(im, dtype=np.uint8)
    return arr

def _otsu_masks(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    thr, bin_ = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Convención: texto=0, fondo=255 → si no, invertimos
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

def _variance_of_laplacian_from_gray(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    vals = lap[mask].ravel() if mask is not None else lap.ravel()
    return float(vals.var()) if vals.size else float("nan")

def _tenengrad_from_gray(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy
    vals = mag2[mask].ravel() if mask is not None else mag2.ravel()
    return float(vals.mean()) if vals.size else float("nan")

def _class_stats(gray: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    vals = gray[mask].astype(np.float32)
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(vals.mean()), float(vals.std() + 1e-12)

def _entropy_from_gray(gray_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """ENTROPÍA sobre gris uint8, opcionalmente restringida a una máscara booleana."""
    if mask is not None:
        vals = gray_u8[mask]
    else:
        vals = gray_u8.ravel()
    if vals.size == 0:
        return 0.0
    hist = np.bincount(vals, minlength=256).astype(np.float64)
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

# ---- Procedimientos expuestos a procesar.py (ruta -> float) -----

def tenengrad_text(image_path: str) -> float:
    gray = _read_gray_u8(image_path)
    tmask, _, _ = _otsu_masks(gray)
    return _tenengrad_from_gray(gray, tmask)

def dprime(image_path: str) -> float:
    gray = _read_gray_u8(image_path)
    tmask, bmask, _ = _otsu_masks(gray)
    mu_fg, sd_fg = _class_stats(gray, tmask)
    mu_bg, sd_bg = _class_stats(gray, bmask)
    if any(map(np.isnan, [mu_fg, sd_fg, mu_bg, sd_bg])):
        return float("nan")
    pooled = np.sqrt(0.5 * (sd_fg**2 + sd_bg**2)) + 1e-12
    return float(abs(mu_fg - mu_bg) / pooled)

def cnr(image_path: str) -> float:
    gray = _read_gray_u8(image_path)
    tmask, bmask, _ = _otsu_masks(gray)
    mu_fg, sd_fg = _class_stats(gray, tmask)
    mu_bg, sd_bg = _class_stats(gray, bmask)
    if any(map(np.isnan, [mu_fg, sd_fg, mu_bg, sd_bg])):
        return float("nan")
    denom = np.sqrt(sd_fg**2 + sd_bg**2) + 1e-12
    return float(abs(mu_fg - mu_bg) / denom)

def entropy_text(image_path: str) -> float:
    gray = _read_gray_u8(image_path)
    tmask, _, _ = _otsu_masks(gray)
    return _entropy_from_gray(gray, tmask)

# Catálogo de métricas externas (exactamente las que espera procesar.py)
AVAILABLE_METRICS = [
    "dprime",
    "cnr",
    "entropy_text",
]

METRIC_FUNCTIONS: Dict[str, Callable[[str], float]] = {
    name: globals()[name] for name in AVAILABLE_METRICS
}



