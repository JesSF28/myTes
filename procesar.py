# procesar.py
import os
import glob
import time
import shutil
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from flask import current_app, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename

import utils
import post_pnorv_1 as norvig_corrector
import palabr_clave as pcl

# ==========================
# Carpetas y utilitarios FS
# ==========================

RESULTS_SUBDIR = os.path.join("static", "result1")   # carpeta de resultados
BEST_SUBDIR    = os.path.join("static", "mejor")     # carpeta de “mejor”
TESS_DIR_NAME  = "tessdata"
TESS_SRC_NAME  = "tessdata_"

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def _root(*parts):
    return os.path.join(current_app.root_path, *parts)

def _results_dir():
    return _ensure_dir(_root(RESULTS_SUBDIR))

def _best_dir():
    return _ensure_dir(_root(BEST_SUBDIR))

def _tess_dir():
    return _ensure_dir(_root(TESS_DIR_NAME))

def _tess_src_dir():
    return _ensure_dir(_root(TESS_SRC_NAME))

def _tess_files():
    patt = os.path.join(_tess_dir(), "*.traineddata")
    return [os.path.basename(p) for p in glob.glob(patt)]

def _sync_tessdata_on_demand():
    """Copia faltantes y más nuevos desde /tessdata_ a /tessdata (se ejecuta antes de leer combo/imagen)."""
    src, dst = _tess_src_dir(), _tess_dir()
    if not os.path.isdir(src):
        return
    for s in glob.glob(os.path.join(src, "*.traineddata")):
        name = os.path.basename(s)
        d = os.path.join(dst, name)
        try:
            if not os.path.exists(d) or os.path.getmtime(s) > os.path.getmtime(d):
                shutil.copy2(s, d)
        except Exception:
            pass

def _wipe_folder(abs_folder_path: str):
    """Elimina todos los archivos y subcarpetas en una ruta dada (creándola si no existe)."""
    _ensure_dir(abs_folder_path)
    try:
        for nm in os.listdir(abs_folder_path):
            p = os.path.join(abs_folder_path, nm)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    os.remove(p)
                elif os.path.isdir(p):
                    shutil.rmtree(p)
            except Exception:
                continue
    except FileNotFoundError:
        _ensure_dir(abs_folder_path)

def _wipe_results_dir():
    """Borra TODO el contenido de /static/result1 y reinicia variables de sesión clave."""
    _wipe_folder(_results_dir())
    # reset duro de sesión
    session["resultados"] = []
    for k in ("model_codes","label_map","imagen","traineddata","out_format",
              "post_text","post_keywords","num_keywords","usar_ocr"):
        session.pop(k, None)
    session.pop("process_error", None)
    session["results_cleared_once"] = True

def _wipe_best_dir():
    """Borra TODO el contenido de /static/mejor."""
    _wipe_folder(_best_dir())

def _clear_results_dir_once():
    """Limpia /static/result1 sólo una vez por sesión (antes de leer combo/imagen)."""
    if session.get("results_cleared_once"):
        return
    _wipe_results_dir()
    session["results_cleared_once"] = True

# ==========================
# Modelos disponibles
# ==========================

MODELOS = [
    ("otsu_threshold", "Otsu"),
    ("sauvola_threshold", "Sauvola"),
    ("adaptive_threshold", "Adaptive"),
    ("kmeans_thresholding", "KMeans"),
    ("fuzzy_cmeans_thresholding", "Fuzzy C-Means"),
    ("telea_thresholding", "Telea"),
    ("apply_gvf_active_contour", "GVF Active Contour"),
    ("pso_threshold", "PSO"),
    ("apply_chan_vese", "Chan-Vese"),
    ("process_image_with_genetic_algorithm", "Algoritmo Genético"),
    ("apply_morphological_reconstruction", "Morph. Reconstruction"),
    ("prp4.ChanVeseSegmentation", "damaged-repaired image pairs DiffHDR"),
    ("prp2.preproc2", "Modelo Propuesto")
]

# Modelos que esperan path (string)
PATH_MODELS = {
    "apply_gvf_active_contour",
    "apply_chan_vese",
    "process_image_with_genetic_algorithm",
    "apply_morphological_reconstruction",
}

# ==========================
# Resolvedor y normalización de imágenes
# ==========================

def _resolve_func(name):
    """Soporta 'prp4.ChanVeseSegmentation' y 'prp2.preproc2' además de utils.<func>."""
    if "." in name:
        alias, fname = name.split(".", 1)
        mod = getattr(utils, alias, None)
        return getattr(mod, fname, None) if mod is not None else None
    return getattr(utils, name, None)

def _normalize_uint8_gray(arr):
    if arr is None:
        raise ValueError("Modelo devolvió None")
    if isinstance(arr, (list, tuple)):
        arr = next((x for x in arr if isinstance(x, np.ndarray)), arr[0] if arr else None)
        if arr is None:
            raise ValueError("Modelo devolvió una lista sin ndarray")
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"Salida no ndarray: {type(arr)}")
    if arr.dtype == bool:
        arr = (arr.astype("uint8") * 255)
    elif np.issubdtype(arr.dtype, np.floating):
        rng = float(arr.max() - arr.min())
        arr = (np.zeros_like(arr) if rng <= 1e-12 else (255.0 * (arr - arr.min()) / (rng + 1e-12))).astype("uint8")
    elif arr.dtype != np.uint8:
        arr = arr.astype("uint8")
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Formato inesperado: {arr.shape}")

def _run_model(modelo, img_gray, img_color, img_path):
    f = _resolve_func(modelo)
    if f is None:
        raise ValueError(f"Función {modelo} no encontrada en utils")
    if modelo in PATH_MODELS:
        return f(img_path)
    try:
        return f(img_gray)
    except Exception as e1:
        msg = str(e1).lower()
        if "vscn::contains" in msg or "cvtcolor" in msg or "invalid number of channels" in msg:
            try:
                return f(img_color)
            except Exception as e2:
                if "imread" in str(e2).lower() and "expected 'filename'" in str(e2).lower():
                    return f(img_path)
                raise e2
        if "imread" in msg and "expected 'filename'" in msg:
            return f(img_path)
        return f(img_color)

# ==========================
# Auxiliares OCR/Texto
# ==========================

def _safe_write(path, text):
    try:
        with open(path, "w", encoding="utf-8") as h:
            h.write(text if text is not None else "")
    except Exception:
        pass

def _read_txt(path):
    try:
        with open(path, "r", encoding="utf-8") as h:
            return h.read()
    except Exception:
        return ""

def _entropy_of(img_gray_u8):
    hist = cv2.calcHist([img_gray_u8],[0],None,[256],[0,256]).ravel()
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def _normalize_ext(fmt):
    """Normaliza extensión; .tiff -> .tif"""
    if not fmt:
        return ".tif"
    f = fmt.strip().lower()
    if not f.startswith("."):
        f = "." + f
    mapping = {
        ".tiff": ".tif", ".tif": ".tif",
        ".png": ".png",
        ".jpg": ".jpg", ".jpeg": ".jpg",
        ".bmp": ".bmp"
    }
    return mapping.get(f, ".tif")

def _ocr_with_lang(img_bgr, trained_file):
    lang = trained_file.split(".")[0] if trained_file else ""
    cfg  = f'--tessdata-dir {TESS_DIR_NAME} -l {lang}' if lang else ""
    try:
        return utils.pytesseract.image_to_string(img_bgr, config=cfg)
    except Exception as e:
        return f"OCR error: {e}"

# ==========================
# Post-proceso: corrección (Norvig) y keywords (TF-IDF)
# ==========================

def _run_text_corrections_and_keywords(out_dir_abs: str, base_name: str,
                                       want_corr: bool, want_kw: bool, n_kw: int):
    """
    out_dir_abs: carpeta absoluta (.../static/result1)
    base_name:   base del archivo SIN extensión (p.ej., 'otsu_threshold' o 'Limg_0001')
    """
    corr_txt = ""
    kw_txt   = ""

    try:
        if want_corr:
            corr_txt = norvig_corrector.palabr(out_dir_abs, base_name) or ""
    except Exception as e:
        corr_txt = f"Error corrección: {e}"

    try:
        if want_kw:
            kws, _avl, _year, _sender, _receiver = pcl.palabr_c(out_dir_abs, base_name, n_kw)
            if isinstance(kws, (list, tuple)):
                kw_txt = ", ".join(map(str, kws))
            else:
                kw_txt = str(kws)
    except Exception as e:
        kw_txt = f"Error keywords: {e}"

    return corr_txt, kw_txt

# ==========================
# Resultados en sesión
# ==========================

def _append_result(resultados, modelo, imagen, preview, ocr, metricas, corr, kw):
    resultados.append({
        "modelo": modelo,
        "imagen": imagen,   # archivo guardado con la extensión elegida
        "preview": preview, # SIEMPRE PNG para navegador
        "ocr": ocr,
        "metricas": metricas,
        "correccion": corr,
        "keyword": kw
    })

def _save_best_entropy_copy(resultados):
    best_val = None
    best_img = None
    for r in resultados:
        if r.get("modelo") == "Original":
            continue
        mets = r.get("metricas", {})
        try:
            ent = float(mets.get("Entropía media", 0))
        except Exception:
            ent = 0.0
        if best_val is None or ent > best_val:
            best_val = ent
            best_img = r.get("imagen")
    if best_img:
        src = _root(RESULTS_SUBDIR, best_img)
        if os.path.exists(src):
            dst_dir = _best_dir()
            dst = os.path.join(dst_dir, os.path.basename(best_img))
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass

# ==========================
# Pipeline principal
# ==========================

def _process_models_and_store(imagen_fullpath, modelos_sel, traineddata_file,
                              do_post_text=False, do_keywords=False, num_keywords=3,
                              use_ocr=True, out_format=".tif"):
    """
    Calcula:
      - Métricas base: Entropía, OCR chars (si usar_ocr)
      - Métricas estructurales: Dice, IoU, Continuidad A.2, Consistencia SWT (cv) para todos los modelos.
    Genera:
      - Imagen de salida en el formato elegido y una preview PNG para mostrar.
    """
    UP = _results_dir()
    img_color = cv2.imread(imagen_fullpath)
    if img_color is None:
        raise RuntimeError("No se pudo leer la imagen subida.")
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    resultados = []

    # --- Fila ORIGINAL ---
    orig_fname = os.path.basename(imagen_fullpath)
    orig_stem  = os.path.splitext(orig_fname)[0]

    # Preview PNG original
    orig_prev = f"{orig_stem}_preview.png"
    cv2.imwrite(os.path.join(UP, orig_prev), img_color)

    # OCR original
    if use_ocr:
        text_orig = _ocr_with_lang(img_color, traineddata_file)
        _safe_write(os.path.join(UP, f"{orig_stem}.txt"), text_orig)
    else:
        text_orig = ""

    # Pseudo-GT UNA VEZ desde la original:
    ref_mask_text = utils.ref_text_mask_from_gray(img_gray)

    # Métricas extra para "Original":
    try:
        orig_model_mask = utils.ref_text_mask_from_gray(img_gray)
        dice_o, iou_o = utils.dice_iou(orig_model_mask, ref_mask_text)
        cont_o        = utils.skeleton_continuity_index(orig_model_mask)
        _, swt_cv_o   = utils.swt_consistency(orig_model_mask)
        extra_orig = {
            "Dice": round(float(dice_o), 5) if dice_o == dice_o else "-",
            "IoU":  round(float(iou_o), 5)  if iou_o == iou_o  else "-",
            "Continuidad A.2": round(float(cont_o), 3) if cont_o == cont_o else "-",
            "SWT cv": round(float(swt_cv_o), 5) if swt_cv_o == swt_cv_o else "-",
        }
    except Exception:
        extra_orig = {"Dice":"-","IoU":"-","Continuidad A.2":"-","SWT cv":"-"}

    base_metrics_orig = {"Entropía media": "-", "OCR chars detectados": "-", "Tiempo (ms)": "-"}
    base_metrics_orig.update(extra_orig)

    # Corrección y Keywords para ORIGINAL (si OCR activo)
    corr_o, kw_o = "", ""
    if use_ocr and (do_post_text or do_keywords):
        try:
            corr_o, kw_o = _run_text_corrections_and_keywords(
                UP,            # .../static/result1
                orig_stem,     # base sin extensión
                want_corr=do_post_text,
                want_kw=do_keywords,
                n_kw=num_keywords
            )
        except Exception:
            pass

    if use_ocr:
        _append_result(resultados, "Original", orig_fname, orig_prev, text_orig, base_metrics_orig, corr_o, kw_o)
    else:
        _append_result(resultados, "Original", orig_fname, orig_prev, "", base_metrics_orig, "", "")

    # --- Iterar modelos ---
    ext = _normalize_ext(out_format)
    for modelo in modelos_sel:
        t0 = time.time()
        try:
            raw = _run_model(modelo, img_gray, img_color, imagen_fullpath)
            bin_img = _normalize_uint8_gray(raw)
            bin_bgr = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)
        except Exception as e:
            _append_result(resultados, modelo, "", "", f"Error: {e}",
                           {"Entropía media":"-","OCR chars detectados":"-","Tiempo (ms)":"-"}, "", "")
            continue

        elapsed = round((time.time() - t0) * 1000.0, 2)

        # Guardar en formato elegido
        out_img  = f"{modelo}{ext}"
        cv2.imwrite(os.path.join(UP, out_img), bin_img)
        # Preview PNG para navegador
        out_prev = f"{modelo}_preview.png"
        cv2.imwrite(os.path.join(UP, out_prev), bin_img)

        # Métricas base (entropía + OCR chars)
        if use_ocr:
            try:
                metrics, text = utils.calcular_metricas(img_gray, bin_bgr, UP, modelo, traineddata_file)
                if not isinstance(metrics, dict):
                    metrics = {}
            except Exception as e:
                metrics, text = {"Entropía media":"-","OCR chars detectados":"-"}, f"Error métricas: {e}"
            metrics.setdefault("Entropía media", "-")
            metrics.setdefault("OCR chars detectados", "-")
            _safe_write(os.path.join(UP, f"{modelo}.txt"), text)
        else:
            ent = _entropy_of(bin_img)
            metrics = {"Entropía media": round(ent, 5)}
            text = ""

        metrics["Tiempo (ms)"] = elapsed

        # ===== Métricas estructurales =====
        try:
            model_mask = utils.mask_from_bin_gray(bin_img)         # True=texto
            dice, iou = utils.dice_iou(model_mask, ref_mask_text)  # máx mejor
            cont_a2   = utils.skeleton_continuity_index(model_mask) # máx mejor
            _, swt_cv = utils.swt_consistency(model_mask)           # min mejor
            metrics["Dice"] = round(float(dice), 5) if dice == dice else "-"
            metrics["IoU"]  = round(float(iou), 5)  if iou == iou  else "-"
            metrics["Continuidad A.2"] = round(float(cont_a2), 3) if cont_a2 == cont_a2 else "-"
            metrics["SWT cv"] = round(float(swt_cv), 5) if swt_cv == swt_cv else "-"
        except Exception:
            metrics.setdefault("Dice","-")
            metrics.setdefault("IoU","-")
            metrics.setdefault("Continuidad A.2","-")
            metrics.setdefault("SWT cv","-")
        # ==================================

        # ===== Post-proceso de texto / keywords (solo si OCR activo) =====
        corr_txt, kw_txt = "", ""
        if use_ocr and (do_post_text or do_keywords):
            try:
                corr_txt, kw_txt = _run_text_corrections_and_keywords(
                    UP,
                    modelo,             # base name SIN extensión
                    want_corr=do_post_text,
                    want_kw=do_keywords,
                    n_kw=num_keywords
                )
            except Exception as e:
                if do_post_text:
                    corr_txt = f"Error corrección: {e}"
                if do_keywords:
                    kw_txt   = f"Error keywords: {e}"
        # =================================================================

        _append_result(resultados, modelo, out_img, out_prev, text if use_ocr else "", metrics, corr_txt, kw_txt)

    # Códigos y etiquetas para leyenda
    session["model_codes"] = {m: i+1 for i, m in enumerate(modelos_sel)}
    session["label_map"]   = dict(MODELOS)
    session["resultados"]  = resultados

    # Mejor entropía si no se hace OCR (requerimiento previo histórico)
    if not use_ocr:
        _save_best_entropy_copy(resultados)

    return resultados

# ==========================
# Vista principal (form + proceso)
# ==========================

def procesar(app_data=None):
    """
    Vista 'procesar'
    """
    _clear_results_dir_once()
    _sync_tessdata_on_demand()

    traineddata_files = _tess_files()
    selected_trained  = session.get("traineddata", traineddata_files[0] if traineddata_files else "")
    usar_ocr          = session.get("usar_ocr", "1")   # "1" Sí, "0" No
    out_format        = session.get("out_format", ".tiff")

    if request.method == "POST":

        # === ACCIÓN: REINICIAR ===
        if request.form.get("reiniciar") == "1":
            _wipe_results_dir()  # limpia static/result1 y estado
            _wipe_best_dir()     # limpia static/mejor
            return redirect(url_for("procesar"))

        # Si/No OCR
        usar_ocr = request.form.get("usar_ocr", usar_ocr)
        session["usar_ocr"] = usar_ocr

        # Imagen
        file = request.files.get("imagen")
        if not file or file.filename == "":
            return redirect(url_for("procesar"))
        filename  = secure_filename(file.filename)
        save_path = os.path.join(_results_dir(), filename)
        file.save(save_path)
        session["imagen"] = filename

        # Combo traineddata
        selected_trained = request.form.get("traineddata", selected_trained)
        session["traineddata"] = selected_trained

        # Tipo de salida
        out_format = request.form.get("out_format", out_format) or ".tiff"
        session["out_format"] = out_format

        # Modelos (checkboxes o CSV oculto models_csv)
        modelos_sel = request.form.getlist("modelos")
        if not modelos_sel:
            models_csv = request.form.get("models_csv", "")
            if models_csv:
                modelos_sel = [m.strip() for m in models_csv.split(",") if m.strip()]
        if not modelos_sel:
            modelos_sel = [MODELOS[0][0]]  # por defecto primero
        if "ALL" in modelos_sel:
            modelos_sel = [m[0] for m in MODELOS]
        session["modelos"] = modelos_sel

        # Post-proceso
        do_post_text = (request.form.get("post_text") == "1") if usar_ocr == "1" else False
        do_keywords  = (request.form.get("post_keywords") == "1") if usar_ocr == "1" else False
        try:
            nk = int(request.form.get("num_keywords", "3"))
        except Exception:
            nk = 3
        session["post_text"]     = do_post_text
        session["post_keywords"] = do_keywords
        session["num_keywords"]  = nk

        # Ejecutar
        try:
            _process_models_and_store(
                save_path, modelos_sel, selected_trained,
                do_post_text=do_post_text, do_keywords=do_keywords, num_keywords=nk,
                use_ocr=(usar_ocr == "1"),
                out_format=out_format
            )
            session.pop("process_error", None)
        except Exception as e:
            session["process_error"] = str(e)
            session["resultados"]   = []

        return redirect(url_for("procesar"))

    resultados_exist = bool(session.get("resultados"))
    return render_template(
        "procesar.html",
        traineddata_files=traineddata_files,
        selected_trained=selected_trained,
        MODELOS=MODELOS,
        resultados_exist=resultados_exist,
        usar_ocr=usar_ocr,
        out_format=out_format,
        app_data=app_data
    )

# ==========================
# Vistas de iframes
# ==========================

def iframe1():
    return render_template("iframe1.html")

def iframe1_opts():
    selected_models = session.get("modelos")
    return render_template("iframe1_opts.html", MODELOS=MODELOS, selected_models=selected_models)

def iframe2():
    resultados = session.get("resultados")
    if not resultados:
        return "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Resultados</title></head><body bgcolor='#DDDDDD'></body></html>"
    usar_ocr  = session.get("usar_ocr", "1")
    label_map = session.get("label_map", {})
    post_text = session.get("post_text", False)
    return render_template("iframe2.html",
                           resultados=resultados,
                           usar_ocr=usar_ocr,
                           label_map=label_map,
                           post_text=post_text)

def iframe3():
    resultados = session.get("resultados")
    if not resultados:
        return "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Gráficos</title></head><body bgcolor='#DDDDDD'></body></html>"

    usar_ocr    = session.get("usar_ocr", "1")
    model_codes = session.get("model_codes", {})
    label_map   = session.get("label_map", {})
    UP          = _results_dir()

    def sf(v):
        try:
            return float(v)
        except Exception:
            return float("nan")

    # 1) Reunir métricas crudas por modelo (excluye "Original")
    ent, chs, tms = {}, {}, {}
    dice_m, iou_m, cont_m, swtcv_m = {}, {}, {}, {}

    for r in resultados:
        m = r.get("modelo")
        if not m or m == "Original":
            continue
        cur = r.get("metricas", {})
        if "Entropía media" in cur:
            ent[m] = sf(cur.get("Entropía media"))
        if usar_ocr == "1":
            if "OCR chars detectados" in cur:
                chs[m] = sf(cur.get("OCR chars detectados"))
            if "Tiempo (ms)" in cur:
                tms[m] = sf(cur.get("Tiempo (ms)"))
        if "Dice" in cur: dice_m[m] = sf(cur.get("Dice"))
        if "IoU"  in cur: iou_m[m]  = sf(cur.get("IoU"))
        if "Continuidad A.2" in cur: cont_m[m] = sf(cur.get("Continuidad A.2"))
        if "SWT cv" in cur: swtcv_m[m] = sf(cur.get("SWT cv"))

    # 2) Normalizar [0,1] con 2 decimales; mayor es mejor (tiempo y swt se invierten para integración)
    def _norm_round_2(data: dict, maximize: bool) -> dict:
        vals = [v for v in data.values() if v == v]  # filtra NaN
        if not vals:
            # todos NaN o vacíos -> 0.00 (evita NaN en integración)
            return {k: 0.00 for k in data.keys()}
        vmin, vmax = min(vals), max(vals)
        if vmax - vmin == 0:
            # todos iguales -> 1.00 para no penalizar
            return {k: 1.00 for k in data.keys()}
        out = {}
        for k, v in data.items():
            if v != v:  # NaN
                out[k] = 0.00
            else:
                x = (v - vmin) / (vmax - vmin) if maximize else (vmax - v) / (vmax - vmin)
                out[k] = round(float(np.clip(x, 0.0, 1.0)), 2)
        return out

    ent_n  = _norm_round_2(ent, True)
    chs_n  = _norm_round_2(chs, True) if usar_ocr == "1" else {}
    tms_n  = _norm_round_2(tms, False) if usar_ocr == "1" else {}
    dice_n = _norm_round_2(dice_m, True)
    iou_n  = _norm_round_2(iou_m, True)
    cont_n = _norm_round_2(cont_m, True)
    swt_n  = _norm_round_2(swtcv_m, False)  # se usa para integración (no para el gráfico “real”)

    # 3) Valor integrado (ponderado) -> entero 0..100
    W_OCR, W_DICE, W_IOU, W_A2, W_SWT, W_ENT, W_TMS = 0.40, 0.25, 0.05, 0.15, 0.10, 0.03, 0.02

    def _safe_get(d: dict, k: str) -> float:
        v = d.get(k, 0.0)
        return 0.0 if v != v else float(v)  # NaN -> 0.0

    integrated = {}
    present_models = [rr.get("modelo") for rr in resultados if rr.get("modelo") != "Original"]
    for m in model_codes.keys():
        if m not in present_models:
            continue
        total = 0.0
        total += _safe_get(chs_n,  m) * W_OCR
        total += _safe_get(dice_n, m) * W_DICE
        total += _safe_get(iou_n,  m) * W_IOU
        total += _safe_get(cont_n, m) * W_A2
        total += _safe_get(swt_n,  m) * W_SWT
        total += _safe_get(ent_n,  m) * W_ENT
        total += _safe_get(tms_n,  m) * W_TMS

        score = 100.0 * total
        if (score != score) or (not np.isfinite(score)):  # NaN o inf -> 0
            score = 0.0
        integrated[m] = int(round(score))

    # 4) Elegir mejor por Valor Integrado y guardar TIFF en static/mejor
    best_model = None
    if integrated:
        best_model = max(integrated.items(), key=lambda x: x[1])[0]
        src_img_name = None
        for r in resultados:
            if r.get("modelo") == best_model:
                src_img_name = r.get("imagen")
                break
        if src_img_name:
            src_path = os.path.join(UP, src_img_name)
            if os.path.exists(src_path):
                try:
                    img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
                    dst = os.path.join(_best_dir(), f"{best_model}.tiff")
                    cv2.imwrite(dst, img)
                except Exception:
                    pass

    # 5) Preparación datos para gráficos
    def order(data):
        items = [(c, m, data[m]) for m, c in model_codes.items() if m in data]
        return [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]

    plots = []
    plots.append(("entropia.png", ent_n, "Entropía (normalizada)", "max"))
    if usar_ocr == "1":
        plots.append(("caracteres.png", chs_n, "Caracteres OCR (normalizado)", "max"))
        plots.append(("tiempo.png",     tms_n, "Tiempo (normalizado, menor→mejor)", "max"))
    plots.append(("dice.png",     dice_n,    "Dice (normalizado)",            "max"))
    plots.append(("iou.png",      iou_n,     "IoU (normalizado)",             "max"))
    plots.append(("cont_a2.png",  cont_n,    "Continuidad A.2 (normalizada)", "max"))
    # === Consistencia SWT: USAR VALOR REAL (cv) y ÓPTIMO = MÍNIMO ===
    plots.append(("swt_cv.png",   swtcv_m,   "Consistencia SWT (cv) [valor real]", "min"))
    # ================================================================
    plots.append(("integrado.png", integrated, "Valor Integrado (0–100)",   "max"))

    # 6) Graficación (barras) + leyenda a la derecha
    for fname, raw, ylabel, optimal in plots:
        codes, ids, vals = order(raw)
        if not codes:
            if model_codes:
                plt.figure(figsize=(12,4)); plt.axis('off')
                handles, labels = [], []
                for mm, c in sorted(model_codes.items(), key=lambda x: x[1]):
                    handles.append(mpatches.Patch(facecolor="tab:blue", edgecolor="black"))
                    labels.append(f"{c}: {label_map.get(mm, mm)}")
                plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1, 0.5))
                plt.tight_layout()
                plt.savefig(os.path.join(UP, fname), bbox_inches="tight"); plt.close()
            continue

        # === Tratamiento especial para SWT REAL: auto-escalado para visibilidad ===
        if fname == "swt_cv.png":
            # Reemplazar NaN por 0.0 para graficar
            vals_plot = [(0.0 if not (v == v) else float(v)) for v in vals]
            vmax = max(vals_plot) if vals_plot else 0.0
            scale_factor = 1.0
            ylab = ylabel
            # Si los valores son muy pequeños, escalar ×100 para mejor visibilidad
            if vmax > 0 and vmax < 0.5:
                scale_factor = 100.0
                ylab = "Consistencia SWT (cv ×100)"
            vals_scaled = [v * scale_factor for v in vals_plot]

            colors = ["tab:blue"] * len(codes)
            try:
                idx_opt = int(np.argmin(vals_plot))  # menor es mejor en SWT real
                colors[idx_opt] = "tab:orange"
            except Exception:
                idx_opt = 0

            plt.figure(figsize=(14,4))
            plt.bar(codes, vals_scaled, color=colors)
            plt.ylabel(ylab)
            plt.xticks(codes, codes)

            # Leyenda numerada
            handles, labels = [], []
            id_by_code = {c: mid for c, mid in zip(codes, ids)}
            for mm, c in sorted(model_codes.items(), key=lambda x: x[1]):
                face = "tab:blue"
                if c in id_by_code and codes[idx_opt] == c:
                    face = "tab:orange"
                handles.append(mpatches.Patch(facecolor=face, edgecolor="black"))
                labels.append(f"{c}: {label_map.get(mm, mm)}")

            plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1, 0.5))
            plt.tight_layout()
            plt.savefig(os.path.join(UP, fname), bbox_inches="tight")
            plt.close()
            continue
        # ========================================================================

        # Resto de gráficos (normalizados o integrado)
        colors = ["tab:blue"] * len(codes)
        try:
            idx_opt = int(np.argmax(vals)) if optimal == "max" else int(np.argmin(vals))
            colors[idx_opt] = "tab:orange"
        except Exception:
            idx_opt = 0

        plt.figure(figsize=(14,4))
        plt.bar(codes, vals, color=colors)
        plt.ylabel(ylabel)
        plt.xticks(codes, codes)

        # Leyenda numerada (a la derecha)
        handles, labels = [], []
        id_by_code = {c: mid for c, mid in zip(codes, ids)}
        for mm, c in sorted(model_codes.items(), key=lambda x: x[1]):
            face = "tab:blue"
            if c in id_by_code and codes[idx_opt] == c:
                face = "tab:orange"
            handles.append(mpatches.Patch(facecolor=face, edgecolor="black"))
            labels.append(f"{c}: {label_map.get(mm, mm)}")

        plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1, 0.5))
        plt.tight_layout()
        plt.savefig(os.path.join(UP, fname), bbox_inches="tight")
        plt.close()

    return render_template("iframe3.html", usar_ocr=usar_ocr)
