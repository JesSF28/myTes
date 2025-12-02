# angulo_t.py
import os
import cv2
import numpy as np


def _hough_skew(gray: np.ndarray, max_skew: float = 15.0) -> float:
    """
    Estima el ángulo (en grados) de inclinación de líneas casi horizontales
    usando la transformada de Hough. El signo puede ser positivo o negativo.
    """

    # Suavizar y binarizar
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bin_img = cv2.threshold(
        gray_blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Queremos texto oscuro y fondo claro
    black = np.count_nonzero(bin_img == 0)
    white = np.count_nonzero(bin_img == 255)
    if white < black:
        bin_img = cv2.bitwise_not(bin_img)

    # Bordes y Hough
    edges = cv2.Canny(bin_img, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=120)
    if lines is None:
        return 0.0

    angles = []
    for ln in lines:
        rho, theta = ln[0]
        # theta (rad) -> ángulo de la LÍNEA (grados) relativo a horizontal
        angle_deg = theta * 180.0 / np.pi - 90.0

        # Normalizar a [-90, 90]
        if angle_deg < -90.0:
            angle_deg += 180.0
        elif angle_deg > 90.0:
            angle_deg -= 180.0

        # Filtrar líneas razonablemente horizontales
        if abs(angle_deg) <= 45.0:
            angles.append(angle_deg)

    if not angles:
        return 0.0

    skew = float(np.median(angles))

    # Limitar a un rango típico de skew de documentos escaneados
    if skew > max_skew:
        skew = max_skew
    elif skew < -max_skew:
        skew = -max_skew

    return skew


def enderezar_imagen(path_tif: str):
    """
    Recibe: path_tif = 'ruta\\nom_arch.tif' (puede estar en cualquier carpeta).

    1) Calcula ángulo original de las líneas de texto (ang_or).
    2) Define un límite de horizontalidad ang_li.

    - Si |ang_or| <= ang_li:
        * NO corrige, NO toca ningún archivo.
        * Retorna: ang_or, ang_li, 0

    - Si |ang_or| > ang_li:
        * Calcula el ángulo de corrección probando +|ang_or| y -|ang_or|
          sobre una versión reducida, elige el que deja las líneas más horizontales.
        * Graba el archivo ORIGINAL como:
              static\\uploads\\nom_arch_or.tif
        * Graba el archivo CORREGIDO como:
              static\\uploads\\nom_arch.tif   (sobrescribe si ya existe)
        * Retorna: ang_or, ang_li, 1
    """

    # Leer imagen original desde path_tif (donde esté)
    img = cv2.imread(path_tif)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {path_tif}")

    # Escala reducida solo para estimar ángulos
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    max_dim = max(h, w)
    scale = 800.0 / max_dim if max_dim > 800 else 1.0
    if scale < 1.0:
        gray_small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        gray_small = gray

    # Ángulo original del texto
    ang_or = _hough_skew(gray_small)

    # Ángulo límite de horizontalidad
    ang_li = 0.8  # grados, ajustable

    # Si ya está dentro del límite, no se corrige ni se graban nuevos archivos
    if abs(ang_or) <= ang_li:
        return ang_or, ang_li, 0

    # Hay que corregir: probamos +|ang_or| y -|ang_or|
    angle_mag = abs(ang_or)
    hs, ws = gray_small.shape[:2]
    centro_small = (ws // 2, hs // 2)

    best_angle = 0.0
    best_residual = float("inf")

    for sign in (1, -1):
        a = sign * angle_mag
        M_small = cv2.getRotationMatrix2D(centro_small, a, 1.0)
        rot_small = cv2.warpAffine(
            gray_small, M_small, (ws, hs),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )
        residual = abs(_hough_skew(rot_small))
        if residual < best_residual:
            best_residual = residual
            best_angle = a

    # Rotar imagen original con el mejor ángulo
    H, W = img.shape[:2]
    centro = (W // 2, H // 2)
    M = cv2.getRotationMatrix2D(centro, best_angle, 1.0)
    img_rot = cv2.warpAffine(
        img, M, (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    # === Guardar SIEMPRE en static\\uploads ===
    base_dir = os.path.abspath(os.path.dirname(__file__))
    uploads_dir = os.path.join(base_dir, "static", "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # Nombre base del archivo (sin ruta, sin extensión)
    nom_arch = os.path.splitext(os.path.basename(path_tif))[0]

    # Rutas destino en uploads
    original_dest = os.path.join(uploads_dir, nom_arch + "_or.tif")
    corrected_dest = os.path.join(uploads_dir, nom_arch + ".tif")

    # Guardar ORIGINAL como *_or.tif (desde la imagen cargada en memoria)
    cv2.imwrite(original_dest, img)

    # Guardar CORREGIDA como nom_arch.tif (sobrescribiendo si existe)
    cv2.imwrite(corrected_dest, img_rot)

    return ang_or, ang_li, 1
