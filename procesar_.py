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

from flask import (
    current_app, render_template, request, redirect, url_for, session
)
from werkzeug.utils import secure_filename
import utils

# ----- Módulos opcionales (post-proceso y keywords) -----
try:
    import post_pnorv_1   # palabr(ruta, fn)
except Exception:
    post_pnorv_1 = None

try:
    import palabr_clave   # palabr_c(ruta, fn, num_keywords)
except Exception:
    palabr_clave = None

# ----- Métricas externas dprime/cnr/entropy_text (pueden estar en quality_metrics.py o en utils) -----
try:
    from quality_metrics import METRIC_FUNCTIONS as QMET
except Exception:
    QMET = getattr(utils, "METRIC_FUNCTIONS", None)

# ================ Rutas y helpers de FS ================
RESULTS_SUBDIR = os.path.join("static", "resultados")
BEST_SUBDIR    = os.path.join("static", "mejor")
TESS_DIR_NAME  = "tessdata"
TESS_SRC_NAME  = "tessdata_"

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def _root(*parts):
    return os.path.join(current_app.root_path, *parts)

def _upload_folder():
    return _ensure_dir(_root(RESULTS_SUBDIR))

def _best_folder():
    return _ensure_dir(_root(BEST_SUBDIR))

def _tess_dir():
    return _ensure_dir(_root(TESS_DIR_NAME))

def _tess_src_dir():
    return _ensure_dir(_root(TESS_SRC_NAME))

def _tess_files():
    tess = os.path.join(_tess_dir(), "*.traineddata")
    return [os.path.basename(p) for p in glob.glob(tess)]

def _sync_tessdata_on_demand():
    """Copia faltantes y reemplaza si origen es más reciente (antes de leer combo/imagen)."""
    src_dir, dst_dir = _tess_src_dir(), _tess_dir()
    if not os.path.isdir(src_dir):
        return
    for src in glob.glob(os.path.join(src_dir, "*.traineddata")):
        name = os.path.basename(src)
        dst  = os.path.join(dst_dir, name)
        try:
            if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                shutil.copy2(src, dst)
        except Exception:
            pass

def _clear_results_dir_once():
    """Limpia /static/resultados sólo una vez por sesión (antes de leer combo/imagen)."""
    if session.get("results_cleared_once"):
        return
    folder = _upload_folder()
    try:
        for name in os.listdir(folder):
            p = os.path.join(folder, name)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    os.remove(p)
                elif os.path.isdir(p):
                    shutil.rmtree(p)
            except Exception:
                continue
    except FileNotFoundError:
        _ensure_dir(folder)
    # coherencia de sesión
    session["resultados"] = []
    session.pop("model_codes", None)
    session.pop("label_map", None)
    session["results_cleared_once"] = True

# ================ Modelos disponibles ================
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
    ("prp4.ChanVeseSegmentation", "prp4.ChanVeseSegmentation"),
    ("prp2.preproc2", "prp2.preproc2")
]

# Funciones que esperan ruta (string) en lugar de imagen
PATH_MODELS = {
    "apply_gvf_active_contour",
    "apply_chan_vese",
    "process_image_with_genetic_algorithm",
    "apply_morphological_reconstruction"
}

# ================ Resolvedores / normalizadores ================
def _resolve_func(name):
    """Soporta 'prp4.ChanVeseSegmentation' y 'prp2.preproc2' además de utils.<func>."""
    if "." in name:
        mod_alias, func_name = name.split(".", 1)
        mod = getattr(utils, mod_alias, None)
        return getattr(mod, func_name, None) if mod is not None else None
    return getattr(utils, name, None)

def _normalize_uint8_gray(arr):
    if arr is None:
        raise ValueError("El modelo devolvió None")
    if isinstance(arr, (list, tuple)):
        arr = next((x for x in arr if isinstance(x, np.ndarray)), arr[0] if arr else None)
        if arr is None:
            raise ValueError("El modelo devolvió lista sin ndarray")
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
    func = _resolve_func(modelo)
    if func is None:
        raise ValueError(f"Función {modelo} no encontrada en utils")
    if modelo in PATH_MODELS:
        return func(img_path)
    try:
        return func(img_gray)
    except Exception as e1:
        msg = str(e1).lower()
        if "vscn::contains" in msg or "cvtcolor" in msg or "invalid number of channels" in msg:
            try:
                return func(img_color)
            except Exception as e2:
                if "imread" in str(e2).lower() and "expected 'filename'" in str(e2).lower():
                    return func(img_path)
                raise e2
        if "imread" in msg and "expected 'filename'" in msg:
            return func(img_path)
        return func(img_color)

# ================ OCR / Texto helpers ================
def _safe_write(path, text):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text if text is not None else "")
    except Exception:
        pass

def _read_txt(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""

def _entropy_of(img_gray_u8):
    hist = cv2.calcHist([img_gray_u8], [0], None, [256], [0,256]).ravel()
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def _find_post_base(ruta_abs, base):
    cand = [
        os.path.join(ruta_abs, base + "1"),
        os.path.join(ruta_abs, base + "1.txt"),
        os.path.join(ruta_abs, base + "_hist_0"),
        os.path.join(ruta_abs, base + "_hist_0.txt"),
    ]
    for c in cand:
        if os.path.exists(c):
            return os.path.splitext(os.path.basename(c))[0]
    files = glob.glob(os.path.join(ruta_abs, base + "*.txt"))
    if files:
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return os.path.splitext(os.path.basename(files[0]))[0]
    return None

def _run_palabr_c_robusto(ruta_rel, base_detectado, num_keywords):
    if palabr_clave is None or not hasattr(palabr_clave, "palabr_c"):
        return "Error keywords: módulo no disponible"
    candidates, seen = [], set()
    def add(x):
        if x and x not in seen:
            candidates.append(x); seen.add(x)
    add(base_detectado or "")
    if base_detectado:
        if base_detectado.endswith("1"):
            add(base_detectado[:-1])
        else:
            add(base_detectado + "1")
        add(base_detectado + "_hist_0")
        add(base_detectado + "_post")
        add(base_detectado + "_proc1")
        for suf in ("_hist_0", "_post", "_proc1"):
            if base_detectado.endswith(suf):
                add(base_detectado[: -len(suf)])
    last_err = None
    for fn in [c for c in candidates if c]:
        try:
            out = palabr_clave.palabr_c(ruta_rel, fn, int(num_keywords))
            if isinstance(out, (list, tuple)) and len(out) >= 1:
                kws = out[0]
                return (", ".join(map(str, kws)) if isinstance(kws, (list, tuple)) else str(kws))
            return str(out)
        except Exception as e:
            last_err = e
    return "Error keywords: {}".format(last_err or "base no encontrada")

# ================ Formato de salida imágenes ================
def _normalize_ext(fmt):
    """Normaliza extensión a una soportada por OpenCV; .tiff -> .tif"""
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

# ================ OCR con idioma (Tesseract) ================
def _ocr_with_lang(img_bgr, trained_file):
    lang = trained_file.split(".")[0] if trained_file else ""
    cfg  = f'--tessdata-dir {TESS_DIR_NAME} -l {lang}' if lang else ""
    try:
        return utils.pytesseract.image_to_string(img_bgr, config=cfg)
    except Exception as e:
        return f"OCR error: {e}"

# ================ Métricas extra (dprime/cnr/entropy_text) ================
def _compute_extra_metrics(img_path: str) -> dict:
    out = {}
    keys = ("dprime", "cnr", "entropy_text")
    if not QMET:
        for k in keys:
            out[k] = "-"
        return out
    for k in keys:
        f = QMET.get(k)
        if callable(f):
            try:
                v = float(f(img_path))
                out[k] = round(v, 5)
            except Exception:
                out[k] = "-"
        else:
            out[k] = "-"
    return out

# ================ Acumulación de resultados ================
def _append_result(resultados, modelo, imagen, preview, ocr, metricas, corr, kw):
    resultados.append({
        "modelo": modelo,
        "imagen": imagen,     # archivo guardado en formato elegido (tif/png/jpg/bmp)
        "preview": preview,   # SIEMPRE PNG para mostrar en navegador
        "ocr": ocr,
        "metricas": metricas,
        "correccion": corr,
        "keyword": kw
    })

def _save_best_entropy_copy(resultados):
    """Copia la imagen del modelo con mayor entropía a static/mejor/ (excluye 'Original')."""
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
            dst_dir = _best_folder()
            dst = os.path.join(dst_dir, os.path.basename(best_img))
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass

# ================ Pipeline principal ================
def _process_models_and_store(imagen_fullpath, modelos_sel, traineddata_file,
                              do_post_text=False, do_keywords=False, num_keywords=3,
                              use_ocr=True, out_format=".tif"):
    UP = _upload_folder()
    img_color = cv2.imread(imagen_fullpath)
    if img_color is None:
        raise RuntimeError("No se pudo leer la imagen subida.")
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    resultados = []

    # ------- Fila ORIGINAL -------
    orig_fname = os.path.basename(imagen_fullpath)
    orig_stem  = os.path.splitext(orig_fname)[0]

    # Preview PNG para navegador
    orig_prev = f"{orig_stem}_preview.png"
    cv2.imwrite(os.path.join(UP, orig_prev), img_color)

    if use_ocr:
        text_orig = _ocr_with_lang(img_color, traineddata_file)
        _safe_write(os.path.join(UP, f"{orig_stem}.txt"), text_orig)
    else:
        text_orig = ""

    # Métricas extra para original (sobre preview)
    extra_orig = _compute_extra_metrics(os.path.join(UP, orig_prev))

    orig_corr, orig_kw = "", ""
    if use_ocr and do_post_text and post_pnorv_1 is not None and hasattr(post_pnorv_1, "palabr"):
        try:
            post_pnorv_1.palabr(RESULTS_SUBDIR + "/", orig_stem)
        except Exception as e:
            orig_corr = f"Error post-proceso: {e}"

    if use_ocr:
        post_base_original = _find_post_base(UP, orig_stem)
        if post_base_original:
            txt1 = os.path.join(UP, post_base_original + ".txt")
            orig_corr = _read_txt(txt1) if os.path.exists(txt1) else _read_txt(os.path.join(UP, post_base_original))
        if do_keywords:
            orig_kw = _run_palabr_c_robusto(RESULTS_SUBDIR + "/", post_base_original, num_keywords)

    base_metrics_orig = {"Entropía media": "-", "OCR chars detectados": "-", "Tiempo (ms)": "-"}
    base_metrics_orig.update(extra_orig)
    _append_result(resultados, "Original", orig_fname, orig_prev, text_orig,
                   base_metrics_orig,
                   orig_corr if use_ocr else "", orig_kw if use_ocr else "")

    # ------- Por modelo -------
    ext = _normalize_ext(out_format)
    for modelo in modelos_sel:
        t0 = time.time()
        corr_txt, kw_txt = "", ""
        try:
            raw = _run_model(modelo, img_gray, img_color, imagen_fullpath)
            bin_img = _normalize_uint8_gray(raw)
            bin_bgr = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)
        except Exception as e:
            _append_result(resultados, modelo, "", "", f"Error: {e}",
                           {"Entropía media":"-","OCR chars detectados":"-","Tiempo (ms)":"-"},
                           "", "")
            continue

        elapsed = round((time.time() - t0) * 1000.0, 2)

        # Guardar imagen en formato elegido (tif/png/jpg/bmp)
        out_img = f"{modelo}{ext}"
        cv2.imwrite(os.path.join(UP, out_img), bin_img)

        # Guardar SIEMPRE una previsualización PNG para mostrar en navegador
        out_prev = f"{modelo}_preview.png"
        cv2.imwrite(os.path.join(UP, out_prev), bin_img)

        # Métricas extra del modelo (sobre preview)
        extra_mets = _compute_extra_metrics(os.path.join(UP, out_prev))

        if use_ocr:
            try:
                metrics, text = utils.calcular_metricas(img_gray, bin_bgr, UP, modelo, traineddata_file)
                if not isinstance(metrics, dict):
                    metrics = {}
            except Exception as e:
                metrics, text = {"Entropía media":"-","OCR chars detectados":"-"}, f"Error métricas: {e}"
            metrics.setdefault("Entropía media", "-")
            metrics.setdefault("OCR chars detectados", "-")
            metrics["Tiempo (ms)"] = elapsed
            metrics.update(extra_mets)
            _safe_write(os.path.join(UP, f"{modelo}.txt"), text)
        else:
            # Sólo ENTROPÍA (sin OCR)
            ent = _entropy_of(bin_img)
            metrics = {"Entropía media": round(ent, 5)}
            metrics.update(extra_mets)
            text = ""

        if use_ocr and do_post_text and post_pnorv_1 is not None and hasattr(post_pnorv_1, "palabr"):
            try:
                post_pnorv_1.palabr(RESULTS_SUBDIR + "/", modelo)
            except Exception as e:
                corr_txt = f"Error post-proceso: {e}"

        if use_ocr:
            post_base_modelo = _find_post_base(UP, modelo)
            if post_base_modelo:
                txtm = os.path.join(UP, post_base_modelo + ".txt")
                corr_txt = _read_txt(txtm) if os.path.exists(txtm) else _read_txt(os.path.join(UP, post_base_modelo))
            if do_keywords:
                kw_txt = _run_palabr_c_robusto(RESULTS_SUBDIR + "/", post_base_modelo, num_keywords)

        _append_result(resultados, modelo, out_img, out_prev, text, metrics,
                       corr_txt if use_ocr else "", kw_txt if use_ocr else "")

    # Códigos y sesión
    session["model_codes"] = {m: i+1 for i, m in enumerate(modelos_sel)}
    session["label_map"]   = dict(MODELOS)
    session["resultados"]  = resultados

    # Si OCR desactivado: guardar MEJOR entropía
    if not use_ocr:
        _save_best_entropy_copy(resultados)

    return resultados

# ================ Vistas invocadas desde app.py ================
def procesar(app_data=None):
    """
    - Limpia /static/resultados la PRIMERA vez de la sesión.
    - Sincroniza tessdata ANTES de leer combo/imagen.
    - Controles superiores: imagen, usar_ocr, traineddata, out_format.
    - Si usar_ocr='0': sólo entropía y se genera gráfico de entropía igualmente.
    """
    _clear_results_dir_once()
    _sync_tessdata_on_demand()

    traineddata_files = _tess_files()
    selected_trained  = session.get("traineddata", traineddata_files[0] if traineddata_files else "")
    usar_ocr          = session.get("usar_ocr", "1")  # "1"=Sí, "0"=No
    out_format        = session.get("out_format", ".tiff")

    if request.method == "POST":
        # OCR Sí/No
        usar_ocr = request.form.get("usar_ocr", usar_ocr)
        session["usar_ocr"] = usar_ocr

        # Imagen (obligatoria)
        file = request.files.get("imagen")
        if not file or file.filename == "":
            return redirect(url_for("procesar"))
        filename  = secure_filename(file.filename)
        save_path = os.path.join(_upload_folder(), filename)
        file.save(save_path)
        session["imagen"] = filename

        # Combo traineddata
        selected_trained = request.form.get("traineddata", selected_trained)
        session["traineddata"] = selected_trained

        # Formato de salida
        out_format = request.form.get("out_format", out_format) or ".tiff"
        session["out_format"] = out_format

        # Modelos seleccionados: desde checkboxes o desde models_csv (postMessage desde iframe)
        modelos_sel = request.form.getlist("modelos")
        if not modelos_sel:
            modelos_csv = request.form.get("models_csv", "")
            if modelos_csv:
                modelos_sel = [m.strip() for m in modelos_csv.split(",") if m.strip()]
        if not modelos_sel:
            modelos_sel = [MODELOS[0][0]]
        if "ALL" in modelos_sel:
            modelos_sel = [m[0] for m in MODELOS]
        session["modelos"] = modelos_sel

        # Post-proceso / keywords (sólo si usar_ocr == "1")
        do_post_text = (request.form.get("post_text") == "1") if usar_ocr == "1" else False
        do_keywords  = (request.form.get("post_keywords") == "1") if usar_ocr == "1" else False
        num_keywords = request.form.get("num_keywords", "3")
        try:
            nk = int(num_keywords)
        except Exception:
            nk = 3
        session["post_text"]     = do_post_text
        session["post_keywords"] = do_keywords
        session["num_keywords"]  = nk

        # Ejecutar pipeline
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

def iframe1():
    # El contenido HTML (checkboxes de modelos y post-proceso) está en templates/iframe1.html
    return render_template("iframe1.html")

def iframe1_opts():
    selected_models = session.get("modelos")
    return render_template("iframe1_opts.html", MODELOS=MODELOS, selected_models=selected_models)

def iframe2():
    resultados = session.get("resultados")
    if not resultados:
        # Vacío si aún no se procesa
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
    UP          = _upload_folder()

    def sf(v):
        try:
            return float(v)
        except Exception:
            return 0.0

    # Acumuladores
    ent, chs, tms = {}, {}, {}
    dpm, cnr_m, ent_t = {}, {}, {}

    for r in resultados:
        m = r.get("modelo")
        if m and m != "Original" and isinstance(r.get("metricas"), dict):
            cur = r["metricas"]
            # Métricas existentes
            ent[m] = sf(cur.get("Entropía media", 0))
            if usar_ocr == "1":
                chs[m] = sf(cur.get("OCR chars detectados", 0))
                tms[m] = sf(cur.get("Tiempo (ms)", 0))
            # Nuevas
            dpm[m]   = sf(cur.get("dprime", 0))
            cnr_m[m] = sf(cur.get("cnr", 0))
            ent_t[m] = sf(cur.get("entropy_text", 0))

    def order(data):
        items = [(c, m, data[m]) for m, c in model_codes.items() if m in data]
        return [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]

    plots = []
    # Siempre entropía:
    plots.append(("entropia.png", ent, "Entropía", "max"))
    # Con OCR: caracteres y tiempo
    if usar_ocr == "1":
        plots.append(("caracteres.png", chs, "Caracteres", "max"))
        plots.append(("tiempo.png",     tms, "Tiempo (ms)", "min"))
    # Nuevas (siempre)
    plots.append(("dprime.png",        dpm,   "dprime",        "max"))
    plots.append(("cnr.png",           cnr_m, "cnr",           "max"))
    plots.append(("entropy_text.png",  ent_t, "entropy_text",  "max"))

    for fname, raw, ylabel, optimal in plots:
        codes, ids, vals = order(raw)
        if not codes:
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













