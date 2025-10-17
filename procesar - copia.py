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

import utils  # Debe contener las funciones de modelos y las nuevas métricas pedidas

# ==========================
# Carpetas y utilitarios FS
# ==========================

RESULTS_SUBDIR = os.path.join("static", "resultados")
BEST_SUBDIR    = os.path.join("static", "mejor")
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

def _clear_results_dir_once():
    """Limpia /static/resultados sólo una vez por sesión (antes de leer combo/imagen)."""
    if session.get("results_cleared_once"):
        return
    out = _results_dir()
    try:
        for nm in os.listdir(out):
            p = os.path.join(out, nm)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    os.remove(p)
                elif os.path.isdir(p):
                    shutil.rmtree(p)
            except Exception:
                continue
    except FileNotFoundError:
        _ensure_dir(out)
    # reset sesión
    session["resultados"] = []
    for k in ("model_codes","label_map"):
        session.pop(k, None)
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
#    ("prp4.ChanVeseSegmentation", "prp4.ChanVeseSegmentation"),
    ("prp4.ChanVeseSegmentation", "damaged-repaired image pairs DiffHDR"),
#    ("prp2.preproc2", "prp2.preproc2"),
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
# Resolvedor y normalización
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

# ==========================
# Formato de salida
# ==========================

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

# ==========================
# OCR con idioma (Tesseract)
# ==========================

def _ocr_with_lang(img_bgr, trained_file):
    lang = trained_file.split(".")[0] if trained_file else ""
    cfg  = f'--tessdata-dir {TESS_DIR_NAME} -l {lang}' if lang else ""
    try:
        return utils.pytesseract.image_to_string(img_bgr, config=cfg)
    except Exception as e:
        return f"OCR error: {e}"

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
      - Metricas base: Entropía, OCR chars (si usar_ocr)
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

    # OCR
    if use_ocr:
        text_orig = _ocr_with_lang(img_color, traineddata_file)
        _safe_write(os.path.join(UP, f"{orig_stem}.txt"), text_orig)
    else:
        text_orig = ""

    # Métricas estructurales requieren referencia (pseudo-GT) y máscara del modelo.
    # Generamos pseudo-GT UNA VEZ desde la original:
    ref_mask_text = utils.ref_text_mask_from_gray(img_gray)

    # Métricas extra para "Original": se derivan de máscara de la propia original
    # Para la original, extraemos máscara desde la propia original con Otsu/Sauvola:
    orig_model_mask = utils.ref_text_mask_from_gray(img_gray)
    # Continuidad y SWT:
    try:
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

    # Post-proceso/keywords solo si usar_ocr
    orig_corr, orig_kw = "", ""
    if use_ocr:
        _append_result(resultados, "Original", orig_fname, orig_prev, text_orig, base_metrics_orig, "", "")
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

        # ===== Métricas estructurales (nuevas) =====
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
        # ===========================================

        _append_result(resultados, modelo, out_img, out_prev, text if use_ocr else "", metrics, "", "")

    # Códigos y etiquetas para leyenda
    session["model_codes"] = {m: i+1 for i, m in enumerate(modelos_sel)}
    session["label_map"]   = dict(MODELOS)
    session["resultados"]  = resultados

    # Mejor entropía si no se hace OCR (requerimiento previo)
    if not use_ocr:
        _save_best_entropy_copy(resultados)

    return resultados

# ==========================
# Vista principal (form + proceso)
# ==========================

def procesar(app_data=None):
    """
    Vista 'procesar':
      - Sincroniza tessdata y limpia resultados (una vez por sesión).
      - Controles superiores:
          * imagen (file)
          * 'usar_ocr' (Si/No)
          * combo .traineddata
          * tipo de salida (.tiff/.png/.jpg/.bmp)
      - Modelos se eligen en iframe1 (checklist).
      - Resultados visibles tras procesar en iframe2/iframe3.
    """
    _clear_results_dir_once()
    _sync_tessdata_on_demand()

    traineddata_files = _tess_files()
    selected_trained  = session.get("traineddata", traineddata_files[0] if traineddata_files else "")
    usar_ocr          = session.get("usar_ocr", "1")   # "1" Sí, "0" No
    out_format        = session.get("out_format", ".tiff")

    if request.method == "POST":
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

        # Modelos (checkboxes en iframe1 o CSV oculto models_csv)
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

        # Post-proceso (se mantienen variables, aunque no son el foco ahora)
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
            return 0.0

    # Acumuladores para gráficos
    ent, chs, tms = {}, {}, {}
    dice_m, iou_m, cont_m, swtcv_m = {}, {}, {}, {}

    for r in resultados:
        m = r.get("modelo")
        if m and m != "Original" and isinstance(r.get("metricas"), dict):
            cur = r["metricas"]
            # existentes
            ent[m] = sf(cur.get("Entropía media", 0))
            if usar_ocr == "1":
                chs[m] = sf(cur.get("OCR chars detectados", 0))
                tms[m] = sf(cur.get("Tiempo (ms)", 0))
            # nuevas estructurales
            if "Dice" in cur: dice_m[m] = sf(cur.get("Dice", 0))
            if "IoU"  in cur: iou_m[m]  = sf(cur.get("IoU", 0))
            if "Continuidad A.2" in cur: cont_m[m] = sf(cur.get("Continuidad A.2", 0))
            if "SWT cv" in cur: swtcv_m[m] = sf(cur.get("SWT cv", 0))

    def order(data):
        items = [(c, m, data[m]) for m, c in model_codes.items() if m in data]
        return [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]

    plots = []
    # Entropía siempre
    plots.append(("entropia.png", ent, "Entropía", "max"))
    # OCR dependientes
    if usar_ocr == "1":
        plots.append(("caracteres.png", chs, "Caracteres", "max"))
        plots.append(("tiempo.png",     tms, "Tiempo (ms)", "min"))
    # Nuevos (sin dprime/cnr/entropy_text)
    plots.append(("dice.png",     dice_m,  "Dice",            "max"))
    plots.append(("iou.png",      iou_m,   "IoU",             "max"))
    plots.append(("cont_a2.png",  cont_m,  "Continuidad A.2", "max"))
    plots.append(("swt_cv.png",   swtcv_m, "SWT (cv)",        "min"))

    for fname, raw, ylabel, optimal in plots:
        codes, ids, vals = order(raw)
        if not codes:
            # Si no hay datos para esta métrica, generamos una leyenda con modelos
            if model_codes:
                plt.figure(figsize=(6,3)); plt.axis('off')
                handles, labels = [], []
                for mm, c in sorted(model_codes.items(), key=lambda x: x[1]):
                    handles.append(mpatches.Patch(facecolor="tab:blue", edgecolor="black"))
                    labels.append(f"{c}: {label_map.get(mm, mm)}")
                plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1, 0.5))
                plt.tight_layout()
                plt.savefig(os.path.join(UP, fname), bbox_inches="tight"); plt.close()
            continue

        colors = ["tab:blue"] * len(codes)
        idx_opt = int(np.argmax(vals)) if optimal == "max" else int(np.argmin(vals))
        colors[idx_opt] = "tab:orange"

        plt.figure(figsize=(6,3))
        plt.bar(codes, vals, color=colors)
        plt.ylabel(ylabel)
        plt.xticks(codes, codes)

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













