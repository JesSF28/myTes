# -*- coding: utf-8 -*-
# dividir.py — mantiene funcionalidad; evalua: segmenta SOLO texto, 2x y 312x241 con mismo nombre.
# ACTUALIZADO: acepta start_seq y nombra {prefijo}_{seq:04d}.tif,
# incrementando en 1 por cada hoja dividida (cada salida .tif).

from pathlib import Path
import random
import shutil
import numpy as np
import cv2
from PIL import Image
import fitz  # PyMuPDF

DEST_DIR  = Path("static") / "descarga"
EVAL_DIR  = Path("static") / "evalua"
TRAIN_DIR = Path("static") / "entrena"
for d in (DEST_DIR, EVAL_DIR, TRAIN_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- PDF -> imágenes ----------
def _pdf_to_images(pdf_path: Path, dpi=300):
    doc = fitz.open(str(pdf_path))
    images = []
    mat = fitz.Matrix(dpi/72.0, dpi/72.0)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    doc.close()
    return images

def _save_single_tif_from_bgr(img_bgr: np.ndarray, out_path: Path, dpi=300):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(img_rgb).save(str(out_path), format="TIFF", dpi=(dpi, dpi))
    print(f"Archivo generado: {out_path.name}")

# ---------- segmentación estricta de texto ----------
def _build_strict_text_mask(gray):
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (31,31))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    bh = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, em = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    em = cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)), iterations=1)

    sm = cv2.adaptiveThreshold(
        bh.astype(np.uint8), 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
        31, 10
    )

    mask = cv2.bitwise_and(sm, em)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)), iterations=1)

    # eliminar bandas oscuras exteriores
    h, w = gray.shape
    col = (mask>0).sum(axis=0).astype(np.float32)
    row = (mask>0).sum(axis=1).astype(np.float32)
    col_s = cv2.GaussianBlur(col.reshape(1,-1), (1,51), 0).ravel()
    row_s = cv2.GaussianBlur(row.reshape(-1,1), (51,1), 0).ravel()
    col_thr = max(1, int(0.004 * h))
    row_thr = max(1, int(0.004 * w))

    def first_run(profile, thr, run_len, from_left=True):
        n = len(profile); rng = range(n) if from_left else range(n-1, -1, -1)
        streak = 0
        for i in rng:
            if profile[i] >= thr:
                streak += 1
                if streak >= run_len:
                    return i - run_len + 1 if from_left else i + run_len - 1
            else:
                streak = 0
        return 0 if from_left else n-1

    run_c = max(5, w // 200)
    run_r = max(5, h // 200)
    L = first_run(col_s, col_thr, run_c, True)
    R = first_run(col_s, col_thr, run_c, False)
    T = first_run(row_s, row_thr, run_r, True)
    B = first_run(row_s, row_thr, run_r, False)

    L = min(L, int(0.15 * w)); R = max(R, w - 1 - int(0.15 * w))
    T = min(T, int(0.15 * h)); B = max(B, h - 1 - int(0.15 * h))

    m2 = mask.copy()
    if L > 0:   m2[:, :L] = 0
    if R < w-1: m2[:, R+1:] = 0
    if T > 0:   m2[:T, :] = 0
    if B < h-1: m2[B+1:, :] = 0

    # quitar componentes pequeñas
    num, labels, stats, _ = cv2.connectedComponentsWithStats((m2>0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(m2)
    area_min = max(1, int(0.001 * (h*w)))
    for i in range(1, num):
        x, y, ww, hh, area = stats[i]
        if area >= area_min:
            keep[labels == i] = 255
    return keep

def _strict_text_crop(bgr):
    """Recorta solo el texto a partir de la máscara; si no detecta, devuelve la imagen."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = _build_strict_text_mask(gray)
    if mask.sum() == 0:
        return bgr
    ys, xs = np.where(mask > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return bgr[y0:y1+1, x0:x1+1].copy()

# ---------- split en 2 columnas ----------
def _find_vertical_gutter(bgr, min_x_ratio=0.25, max_x_ratio=0.75):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = _build_strict_text_mask(gray)
    proj = mask.sum(axis=0).astype(np.float32)
    ps = cv2.GaussianBlur(proj.reshape(1, -1), (1, 51), 0).ravel()
    w = bgr.shape[1]
    x0 = int(w * min_x_ratio); x1 = int(w * max_x_ratio)
    seg = ps[x0:x1]
    if seg.size == 0:
        return w // 2
    gi = int(np.argmin(seg)); gutter = x0 + gi
    q25 = np.quantile(seg, 0.25)
    return gutter if seg[gi] <= 0.9 * q25 else (w // 2)

# ---------- 2x y fijar tamaño EXACTO 312x241 ----------
def _double_and_fix_312x241(bgr, target_w=312, target_h=241):
    """
    1) Escala 2x (200%) con INTER_CUBIC.
    2) Si sobra: recorte centrado a 312x241.
       Si falta: centrar y rellenar con blanco hasta 312x241.
    """
    h, w = bgr.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_h, target_w, 3), 255, dtype=np.uint8)

    up = cv2.resize(bgr, (w*2, h*2), interpolation=cv2.INTER_CUBIC)

    uh, uw = up.shape[:2]
    # Si es más grande: recorte centrado
    if uw >= target_w and uh >= target_h:
        x0 = (uw - target_w) // 2
        y0 = (uh - target_h) // 2
        return up[y0:y0+target_h, x0:x0+target_w].copy()

    # Si es más pequeño en cualquier dimensión: centrado y relleno blanco
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    x0 = max(0, (target_w - uw)//2)
    y0 = max(0, (target_h - uh)//2)
    xs = 0; ys = 0
    xe = min(uw, target_w - x0)
    ye = min(uh, target_h - y0)
    canvas[y0:y0+ye, x0:x0+xe] = up[ys:ys+ye, xs:xs+xe]
    return canvas

# ---------- principal ----------
def dividir(nombre_descarga: str,
            dpi=300,
            pentren: float = 0.2,
            *,
            start_seq: int | None = None):
    """
    - Renderiza el PDF static\\descarga\\{nombre_descarga}.pdf
    - Por cada página, detecta gutter y genera 2 columnas (.tif) con nombres:
        {prefijo}_{seq:04d}.tif, incrementando seq en 1 por cada .tif generado.
      * Si start_seq es None, se sigue el esquema anterior con _01, _02 (compatibilidad).
    - Copia pentren% a static\\entrena.
    - Toma 1 .tif al azar de static\\descarga, SEGMENTA SOLO TEXTO, 2x y deja EXACTO 312x241,
      guardándolo en static\\evalua\\ con el mismo nombre.
    - Elimina el PDF original al final.
    """
    pdf_path = DEST_DIR / f"{nombre_descarga}.pdf"
    if not pdf_path.exists():
        print(f"No existe: {pdf_path}")
        return

    pages = _pdf_to_images(pdf_path, dpi=dpi)
    if not pages:
        print("El PDF no tiene páginas renderizables.")
        return

    created_paths = []

    # Descomponer prefijo (antes de _#### si lo hay) para uniformidad
    prefijo = nombre_descarga
    if "_" in nombre_descarga:
        # Si viene "img_0001", el prefijo deseado es "img"
        parts = nombre_descarga.split("_", 1)
        if parts[0]:
            prefijo = parts[0]

    # Si no hay start_seq, compatibilidad: enumeración _01, _02 como antes
    # Si hay start_seq, usamos {prefijo}_{seq:04d}.tif (0001..)
    use_seq4 = start_seq is not None
    seq = int(start_seq) if use_seq4 else None

    # ==== ciclo de páginas → 2 columnas ====
    consecutivo = 1  # solo para compatibilidad vieja
    for bgr in pages:
        H, W = bgr.shape[:2]
        gutter = _find_vertical_gutter(bgr)
        gutter = int(np.clip(gutter, int(0.2*W), int(0.8*W)))

        left  = bgr[:, :gutter].copy()
        right = bgr[:, gutter:].copy()

        # LEFT
        cropA = _strict_text_crop(left)
        if use_seq4:
            outA = DEST_DIR / f"{prefijo}_{seq:04d}.tif"
            seq += 1
        else:
            outA = DEST_DIR / f"{nombre_descarga}_{consecutivo:02d}.tif"
            consecutivo += 1
        _save_single_tif_from_bgr(cropA, outA, dpi=dpi)
        created_paths.append(outA)

        # RIGHT
        cropB = _strict_text_crop(right)
        if use_seq4:
            outB = DEST_DIR / f"{prefijo}_{seq:04d}.tif"
            seq += 1
        else:
            outB = DEST_DIR / f"{nombre_descarga}_{consecutivo:02d}.tif"
            consecutivo += 1
        _save_single_tif_from_bgr(cropB, outB, dpi=dpi)
        created_paths.append(outB)

    # ---- Elegir 1 .tif al azar de static\descarga\ ----
    all_tifs = sorted(DEST_DIR.glob("*.tif"))
    pick = random.choice(all_tifs) if all_tifs else (random.choice(created_paths) if created_paths else None)

    if pick is not None:
        img = cv2.imread(str(pick), cv2.IMREAD_COLOR)
        if img is not None:
            # a) segmentar SOLO texto (recorte al área de texto)
            seg = _strict_text_crop(img)
            # b) aumentar texto al 200% y fijar EXACTAMENTE 312x241
            out_img = _double_and_fix_312x241(seg, target_w=312, target_h=241)
            # c) grabar con el MISMO nombre en static\evalua\
            eval_out = EVAL_DIR / pick.name
            Image.fromarray(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)).save(str(eval_out), format="TIFF", dpi=(dpi, dpi))
            print(f"Evalua generado: {eval_out.name}")

    # entrena: subset aleatorio pentren%
    n = len(created_paths)
    k = max(0, int(round(pentren * n)))
    if k > 0:
        for p in random.sample(created_paths, k):
            shutil.copy2(p, TRAIN_DIR / p.name)
        print(f"Copias a entrena: {k} de {n}")

    # eliminar PDF origen
    try:
        pdf_path.unlink()
        print(f"Eliminado: {pdf_path.name}")
    except Exception:
        pass

if __name__ == "__main__":
    # dividir("img_0001", start_seq=1, pentren=0.2)
    pass







