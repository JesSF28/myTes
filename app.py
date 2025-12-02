# TESIS: Doctorado Jesús Martín Silva Fernández
# Mayo 2025
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROCESO ALGORITMICO DE RECUPERACION EFICIENTE DE TEXTO HISTORICO EN GESTION DOCUMENTAL DIGITAL
UNSA-FIPS-DCC, 2025
JMSF
"""
filename=""
pr=0
from flask import Flask, render_template, request, abort, redirect, url_for, send_file, jsonify
#from flask import Flask, render_template, request, abort, redirect, url_for, send_file
from pathlib import Path

import os
from werkzeug.utils  import secure_filename
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pytesseract
try:
    import Image
except ImportError:
    from PIL import Image
import time
import prep_gvfc_balloon_1 as prp1       # Algoritmo Preproceso 1
import prep_gvfc_balloon_2 as prp2       # Algoritmo Preproceso 2,3
import prep_chan_vese_s_1 as prp4        # Algoritmo Preproceso 4
import post_pnorv_1 as postp1            # Algoritmo Postproceso
import palabr_clave as palc              # Algoritmo Palabras clave
import estadistica as est                # Conteo estadistica
import subprocess
from procesar import procesar, iframe1, iframe1_opts, iframe2, iframe3

from prep_lines_palmer_tsv import (
    # Modelos / opciones
    prepare_models,
    # Handlers de flujo
    handle_check_action, handle_split_action, handle_change_gt_action,
    handle_finish_edit_action, handle_reprocess_action,
    # Imagen -> PNG y utilidades
    tif_to_png_bytes, exists_line_triplets_for_base,   # <--- usar verificación por L{base}_????
)

from entrenar import (
    entrenar,
    get_vars,
    get_var2,
    set_vars,
    get_labels,
    execute_selected,
    get_logs,
    get_final_result,
    get_last_train_line,
    stream_image_tif,
    stream_image_png,
    reset_for_new_image,
    get_itera,          # <-- ya agregado
    get_progress_json,  # <-- NUEVO
    clear_train_dirs,   # <-- NUEVO
)

import proceso_vol
import sys, os, shutil
from genera_box import procesar_box
from compara_gt import compara_gt
from angulo_t import enderezar_imagen


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ESTAD_DIR = os.path.join(BASE_DIR, "static", "estadistica")

DEVELOPMENT_ENV = True
TESSDATA_DIR = os.path.join(os.getcwd(), "tessdata")
tess_cfg = f'--tessdata-dir {"tessdata"} --oem 1 --psm 3 -l spa'
# Ruta de Tesseract usada en toda la tesis (misma que en ocrt())
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


app = Flask(__name__)
app.secret_key = "secret_key_for_session"

# ------------------- Carpetas bajo static/ -------------------
STATIC_ROOT = "static"
IMAGES_DIR  = str(Path(STATIC_ROOT) / "images")    # acumulados
IMAGESP_DIR = str(Path(STATIC_ROOT) / "imagesp")   # imagen de trabajo (modelo u original)
WORK_DIR    = str(Path(STATIC_ROOT) / "imagest")   # trabajo (líneas divididas)
UPLOAD_DIR  = str(Path(STATIC_ROOT) / "uploads")   # imagen original subida (frame 3)
MODELS_DIR  = str(Path(STATIC_ROOT) / "mejor")     # nombres de procedimientos en utils.py

Path(IMAGES_DIR).mkdir(parents=True, exist_ok=True)
Path(IMAGESP_DIR).mkdir(parents=True, exist_ok=True)
Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)

app_data = {
    "titulo": "Proceso Algorítmico de Recuperación Eficiente de Texto Histórico en Gestión Documental Digital",
    "especial": "Ciencias de la Computación",
    "name": "Peter's Starter Template for a Flask Web App",
    "descripcion": "Proceso documental histórico:",
    "referencia": "Referencia Bibliográfica de Tesis:",
    "recursos": "Recursos utilizados en Tesis:",
    "presenta": "Presentación:",
    "autor": "Jesús Martín Silva Fernández",
    "html_title": "TESIS: Jesús Martín Silva Fernández",
    "project_name": "TESIS: J Silva F",
    "keywords": "flask, webapp, template, basic",
}

def get_traineddata_files():
    """Obtiene lista de archivos .traineddata dentro de tessdata/"""
    return [f for f in os.listdir(TESSDATA_DIR) if f.endswith(".traineddata")]

@app.route("/")
def index():
    return render_template("index.html", app_data=app_data)

# ------- Proceso en lote -------
@app.route("/proceso/lote", methods=["GET"])
def lote():
    ctx = proceso_vol.estado_inicial()
    return render_template("lote.html", app_data=app_data, **ctx)

#@app.route("/", methods=["GET"])
#def index():
#    ctx = proceso_vol.estado_inicial()
#    return render_template("index.html", **ctx)

@app.route("/descargar", methods=["POST"])
def descargar():
    img = (request.form.get("img") or "").strip()
    url = (request.form.get("url") or "").strip()
    pg1 = request.form.get("pg1")
    pg2 = request.form.get("pg2")
    try:
        proceso_vol.run_descargar_y_dividir(img, url, pg1, pg2)
        ctx = proceso_vol.estado_inicial(
            mensaje="Descarga y división completadas.",
            show_descargas_box=True
        )
    except Exception as e:
        ctx = proceso_vol.estado_inicial(mensaje=f"Error en descarga/dividir: {e}", show_descargas_box=True)
    return render_template("lote.html", app_data=app_data, **ctx)

# -- RENOMBRADO --
@app.route("/procesar_l", methods=["POST"])
def procesar_l():
    modelo  = request.form.get("modelo", "")    # <select name="modelo">
    entrena = request.form.get("entrena", "")   # <select name="entrena">
    arch    = request.form.get("arch", "")      # <select name="arch">
    ppr     = bool(request.form.get("ppr"))     # checkbox
    pcl     = bool(request.form.get("pcl"))     # checkbox
    qplb    = request.form.get("qplb", "3")     # cantidad palabra-clave

    # Si se pulsó el botón "Otra Imagen"
    if "otra" in request.form:
        ctx = proceso_vol.estado_inicial(
            mensaje="Seleccione una nueva imagen.",
            show_descargas_box=True
        )
    else:
        # Procesar una imagen o todas
        ctx = proceso_vol.flujo_procesar(modelo, entrena, arch, ppr, pcl, qplb)

    # Seguridad: si por algún error flujo_procesar no devolviera dict
    if not isinstance(ctx, dict):
        ctx = proceso_vol.estado_inicial(
            mensaje="(Error interno: contexto vacío en procesar_l)",
            show_descargas_box=True
        )

    return render_template("lote.html", app_data=app_data, **ctx)

@app.route("/eliminar_archivos", methods=["POST"])
def eliminar_archivos():
    try:
        ctx = proceso_vol.flujo_eliminar()
    except Exception as e:
        ctx = proceso_vol.estado_inicial(mensaje=f"Error eliminando archivos: {e}", show_descargas_box=True)
    return render_template("lote.html", app_data=app_data, **ctx)

# === NUEVO: endpoint mínimo para calcular similitud (JSON) ===
@app.route("/simil", methods=["POST"])
def simil():
    data = request.get_json(force=True) or {}
    arch   = data.get("arch", "")
    ppr    = bool(data.get("ppr"))
    modelo = data.get("modelo", "")
    entrena = data.get("entrena", "")
    res = proceso_vol.calc_simil_json(arch, ppr, modelo, entrena)
    return jsonify(res)

@app.route("/guardar_result2", methods=["POST"])
def guardar_result2():
    """
    Guarda (reemplazando filas viejas) una línea en static/estadistica/result2 con formato:
    modelo \t trained \t imagen \t s1_c \t s1_r \t s2_c \t p1_c \t p2_c

    - Si ya existen filas para la misma combinación trained+imagen (o con imagen igual y trained vacío),
      se eliminan TODAS esas filas viejas.
    - Se limpia cualquier línea corrupta que tenga más de 8 columnas, quedándonos solo con las 8 primeras.
    - Se añade UNA sola fila nueva con modelo+trained correctos.
    """

    # ---------- 1) Leer JSON enviado desde lote.html ----------
    data = request.get_json(silent=True) or {}

    modelo  = str(data.get("modelo", "")).strip()
    trained = str(data.get("trained", "")).strip()   # combo name="entrena"
    imagen  = str(data.get("imagen", "")).strip()    # combo name="arch"

    # Si no hay trained o imagen, no grabamos
    if not trained or not imagen:
        return jsonify({"ok": False, "error": "Faltan campos trained o imagen"}), 400

    def _to_int_safe(x):
        try:
            return int(x)
        except Exception:
            return 0

    s1_c = _to_int_safe(data.get("s1_c"))
    s1_r = _to_int_safe(data.get("s1_r"))
    s2_c = _to_int_safe(data.get("s2_c"))
    p1_c = _to_int_safe(data.get("p1_c"))
    p2_c = _to_int_safe(data.get("p2_c"))

    # ---------- 2) Ubicar archivo result2 ----------
    base_dir   = os.path.dirname(os.path.abspath(__file__))
    estad_dir  = os.path.join(base_dir, "static", "estadistica")
    os.makedirs(estad_dir, exist_ok=True)
    path_res2  = os.path.join(estad_dir, "result2")

    # ---------- 3) Leer todas las líneas existentes ----------
    lines = []
    if os.path.exists(path_res2):
        with open(path_res2, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()

    # Detectar cabecera "modelo\ttrained\timagen..."
    header = None
    start_idx = 0
    if lines:
        first = lines[0]
        if first.startswith("modelo") and "\ttrained\t" in first:
            header = first
            start_idx = 1

    new_lines = []
    if header is not None:
        # Cabecera se deja tal cual
        new_lines.append(header)

    # ---------- 4) Limpiar líneas viejas y eliminar duplicados ----------
    for line in lines[start_idx:]:
        if not line.strip():
            continue

        cols = line.split("\t")

        # Normalizar: quedarnos solo con los primeros 8 campos
        # (modelo, trained, imagen, s1_c, s1_r, s2_c, p1_c, p2_c)
        if len(cols) >= 8:
            cols = cols[:8]
        else:
            # Rellenar faltantes con vacío hasta 8 columnas
            while len(cols) < 8:
                cols.append("")

        modelo0  = cols[0].strip()
        trained0 = cols[1].strip()
        imagen0  = cols[2].strip()

        # Si la cabecera antigua se coló como línea normal, conservarla
        if modelo0 == "modelo" and trained0 == "trained":
            # Si por alguna razón no teníamos header detectado antes
            if header is None:
                header = "\t".join(cols)
                new_lines.insert(0, header)
            continue

        # Si es la misma imagen y el trained coincide o está vacío → descartar fila vieja
        if imagen0 == imagen and (trained0 == trained or trained0 == "" or trained0 is None):
            # NO agregamos esta línea; será reemplazada por la nueva
            continue

        # En cualquier otro caso, preservamos la línea (ya limpia a 8 cols)
        new_lines.append("\t".join(cols))

    # ---------- 5) Añadir la NUEVA línea con modelo+trained ----------
    nueva_linea = f"{modelo}\t{trained}\t{imagen}\t{s1_c}\t{s1_r}\t{s2_c}\t{p1_c}\t{p2_c}"
    new_lines.append(nueva_linea)

    # ---------- 6) Reescribir el archivo COMPLETO ----------
    try:
        with open(path_res2, "w", encoding="utf-8") as f:
            for i, l in enumerate(new_lines):
                if i > 0:
                    f.write("\n")
                f.write(l)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
        
# ------- Fin Proceso en lote -------

# ------- Prepara entrenamiento -------
# ------- Endpoints para servir imágenes como PNG -------
@app.route("/workimg/<path:tif_name>")
def workimg(tif_name):
    try:
        buf = tif_to_png_bytes(WORK_DIR, tif_name)
        return send_file(buf, mimetype="image/png")
    except FileNotFoundError:
        abort(404)
    except Exception:
        abort(500)

@app.route("/origimg/<path:fname>")
def origimg(fname):
    try:
        buf = tif_to_png_bytes(UPLOAD_DIR, fname)
        return send_file(buf, mimetype="image/png")
    except FileNotFoundError:
        abort(404)
    except Exception:
        abort(500)

@app.route("/imagesimg/<path:fname>")
def imagesimg(fname):
    try:
        buf = tif_to_png_bytes(IMAGES_DIR, fname)
        return send_file(buf, mimetype="image/png")
    except FileNotFoundError:
        abort(404)
    except Exception:
        abort(500)

# ------------------ prepara entrena ------------------
@app.route("/proceso/prepara", methods=["GET", "POST"])
def p_entrena():
    ui = {
        "message": "",
        "logs": "",
        "psm_options": list(range(6, 14)),  # 6..13
        "psm": 6,
        "show_psm_stage": False,
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
        "orig_name": "",
        "page_base": "",
        "prueba_on": False,          # <- ya estaba
        "editor": "qt-box-editor",  # <- NUEVO: editor por defecto
    }

    models = prepare_models(MODELS_DIR)
    model_options = models["model_options"]
    selected_model = models["selected_model"]

    if request.method == "POST":
        action = request.form.get("action", "")
        selected_model = request.form.get("modelo", selected_model)

        # Leer editor (combo superior) y conservarlo
        editor_sel = (request.form.get("editor") or ui["editor"] or "jTessBoxEditor").strip()
        ui["editor"] = editor_sel

        # Nuevo: leer radio "prueba"
        prueba_val = (request.form.get("prueba") or "No").strip()
        ui["prueba_on"] = (prueba_val.lower() == "si")

        if action == "check":
            result = handle_check_action(
                file=request.files.get("infile"),
                selected_model=selected_model,
                model_options=model_options,
                uploads_dir=UPLOAD_DIR,
                images_dir=IMAGES_DIR,
                imagesp_dir=IMAGESP_DIR,
                work_dir=WORK_DIR,
                test_mode=ui["prueba_on"],     # <- NUEVO
            )
            ui.update(result)

        elif action == "split":
            psm = int(request.form.get("psm", "6") or "6")
            page_base = (request.form.get("page_base") or "").strip()
            orig_name = (request.form.get("orig_name") or "").strip()

            prueba_val = (request.form.get("prueba") or "No").strip()
            ui["prueba_on"] = (prueba_val.lower() == "si")

            # ============================
            # NUEVO: enderezar_imagen() y
            #        releer la imagen corregida
            # ============================
            puede_dividir = True

            if not orig_name:
                ui["message"] = "[ERROR] No se recibió el nombre del archivo original para enderezar."
                puede_dividir = False
            else:
                # Ruta al .tif tal como se guardó desde el file "infile"
                path_tif = os.path.join(UPLOAD_DIR, orig_name)

                try:
                    # 1) Enderezar la imagen subida
                    ang_or, ang_li, corregido = enderezar_imagen(path_tif)

                    # Debe devolver necesariamente 0 ó 1 en 'corregido'
                    if corregido not in (0, 1):
                        ui["message"] = "[ERROR] El procedimiento enderezar_imagen devolvió un valor inválido en 'corregido'."
                        puede_dividir = False
                    else:
                        # 2) Releer (obligatoriamente) la imagen corregida
                        #    y copiarla a static/imagesp/{page_base}.tif,
                        #    que es la que usará handle_split_action.
                        try:
                            if not page_base:
                                # Si por alguna razón no hay base, la derivamos del nombre del archivo
                                page_base = os.path.splitext(orig_name)[0]

                            dest_tif = os.path.join(IMAGESP_DIR, f"{page_base}.tif")
                            shutil.copy2(path_tif, dest_tif)
                        except Exception as e_copy:
                            ui["message"] = f"[ERROR] Fallo al preparar la imagen corregida para la división de líneas: {e_copy}"
                            puede_dividir = False

                except Exception as e:
                    ui["message"] = f"[ERROR] Fallo al enderezar la imagen: {e}"
                    puede_dividir = False

            # Solo si se pudo enderezar y copiar la imagen corregida, se divide en líneas
            if puede_dividir:
                result = handle_split_action(
                    page_base=page_base,
                    psm=psm,
                    images_dir=IMAGES_DIR,
                    imagesp_dir=IMAGESP_DIR,
                    work_dir=WORK_DIR
                )
                ui.update(result)
            else:
                # No se hace la división; se muestra el mensaje de error
                ui["show_psm_stage"] = False

            ui["orig_name"] = orig_name
            ui["page_base"] = page_base
            ui["psm"] = psm

        elif action == "reprocess":
            psm = int(request.form.get("psm", "6") or "6")
            prueba_val = (request.form.get("prueba") or "No").strip()
            ui["prueba_on"] = (prueba_val.lower() == "si")

            result = handle_reprocess_action(
                psm=psm,
                imagesp_dir=IMAGESP_DIR,
                work_dir=WORK_DIR
            )
            ui.update(result)
            ui["page_base"] = result.get("derived_page_base", ui["page_base"])
            ui["psm"] = psm

        elif action == "change_gt":
            page_base = (request.form.get("page_base") or "").strip()
            prev_gt = (request.form.get("current_gt") or "").strip()
            new_gt  = (request.form.get("gt_file") or "").strip()
            prev_text = request.form.get("gt_text", "")
            prueba_val = (request.form.get("prueba") or "No").strip()
            ui["prueba_on"] = (prueba_val.lower() == "si")

            result = handle_change_gt_action(
                page_base=page_base,
                prev_gt=prev_gt,
                new_gt=new_gt,
                prev_text=prev_text,
                work_dir=WORK_DIR
            )
            ui.update(result)
            ui["orig_name"] = (request.form.get("orig_name") or "").strip()
            ui["page_base"] = page_base

        elif action == "finish_edit":
            page_base = (request.form.get("page_base") or "").strip()
            selected_gt = (request.form.get("current_gt") or "").strip()
            raw_text = request.form.get("gt_text", "")

            prueba_val = (request.form.get("prueba") or "No").strip()
            ui["prueba_on"] = (prueba_val.lower() == "si")

            # IMPORTANTE:
            # - Si prueba_on=True => mover a imagesp/
            # - Si prueba_on=False => mover a images/
            target_dir = IMAGESP_DIR if ui["prueba_on"] else IMAGES_DIR

            result = handle_finish_edit_action(
                page_base=page_base,
                selected_gt=selected_gt,
                raw_text=raw_text,
                work_dir=WORK_DIR,
                target_images_dir=target_dir
            )
            ui.update(result)
            ui["orig_name"] = ""
            ui["page_base"] = page_base

    # Botón "Reprocesar": igual que antes
    show_reprocess_button = exists_line_triplets_for_base(IMAGES_DIR, ui["page_base"])

    return render_template(
        "p_entrena.html",
        app_data=app_data,
        model_options=model_options,
        selected_model=selected_model,
        show_reprocess_button=show_reprocess_button,
        **ui
    )

def _generar_box(tif_path, images_dir, stem, psm_val, gt_name=None):
    """
    Intenta generar .box con Tesseract (lstmbox).
    Si queda vacío y hay gt_name, genera un .box dummy a partir del .gt.txt.
    """
    images_dir = Path(images_dir)
    tif_path = Path(tif_path)

    if not tif_path.exists():
        raise RuntimeError("No se encontró la imagen .tif/.tiff para generar el .box.")

    # Comando Tesseract (igual que si lo llamaras a mano)
    cmd = [
        TESSERACT_EXE,
        str(tif_path),
        str(images_dir / stem),
        "--psm", str(psm_val),
        "-l", "spa",          # cambia a 'spa_palm' si ése es tu modelo principal
        "lstmbox",
    ]

    # Ejecutar Tesseract y capturar salida
    proc = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True
    )

    box_path = images_dir / (stem + ".box")
    contenido = ""
    if box_path.exists():
        with open(box_path, "r", encoding="utf-8", errors="ignore") as f:
            contenido = f.read().strip()

    # Si Tesseract no generó nada, usar fallback basado en .gt.txt
    if not contenido and gt_name:
        _generar_box_dummy_desde_gt(stem, images_dir, gt_name)

def _generar_box_dummy_desde_gt(stem, images_dir, gt_name):
    """
    Si Tesseract no genera contenido en el .box, construye un .box
    con una línea por cada carácter del .gt.txt, repartiendo la línea
    sobre todo el ancho de la imagen.

    Formato: <car> left bottom right top 0
    """
    images_dir = Path(images_dir)
    tif_path = images_dir / (stem + ".tif")
    gt_path = images_dir / gt_name

    if not tif_path.exists() or not gt_path.exists():
        return  # no podemos generar nada

    # Leer texto del .gt.txt (usamos solo la primera línea)
    with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip("\r\n")

    if not text:
        return  # texto vacío, nada que hacer

    # Tamaño de imagen
    with Image.open(tif_path) as im:
        w, h = im.size

    n = len(text)
    if n == 0:
        return

    # Repartir el ancho en n segmentos
    dx = max(w // n, 1)
    x0 = 0
    lines = []

    for ch in text:
        x1 = min(x0 + dx, w - 1)
        left = x0
        right = x1
        bottom = 0
        top = h - 1
        # Una fila por carácter
        lines.append(f"{ch} {left} {bottom} {right} {top} 0")
        x0 = x1
        break

    box_path = images_dir / (stem + ".box")
    with open(box_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

# ---- Lanzar jTessBoxEditor sin bloquear la UI ----
# ---- Regenerar .box siguiendo reglas y lanzar jTessBoxEditor ----
# ---- Crear / sobrescribir .box al pulsar "Edita" y lanzar jTessBoxEditor ----
@app.route("/jtessboxeditor", methods=["POST"])
def jtessboxeditor():
    try:
        data = request.get_json(force=True) or {}
        selected_gt = (data.get("selected_gt") or "").strip()
        regen_box   = bool(data.get("regen_box"))
        psm_raw     = str(data.get("psm") or "6")
        editor_name = (data.get("editor") or "jTessBoxEditor").strip()

        try:
            psm_val = int(psm_raw)
        except ValueError:
            psm_val = 6

        if not selected_gt or not selected_gt.endswith(".gt.txt"):
            return jsonify({"error": "Parámetro 'selected_gt' inválido."}), 400

        # nom_gt = antes del primer punto, por ejemplo Lpalm_01_01
        nom_gt = selected_gt.split(".", 1)[0]

        images_dir = BASE_DIR / "static" / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        # Localiza TIFF asociado en static/images
        tif_path = None
        for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
            cand = images_dir / f"{nom_gt}{ext}"
            if cand.exists():
                tif_path = cand
                break

        stem = nom_gt
        box_path = images_dir / f"{stem}.box"

        # 1) Si NO existe .box -> SIEMPRE generarlo (Tesseract + fallback)
        if not box_path.exists():
            _generar_box(tif_path, images_dir, stem, psm_val, gt_name=selected_gt)

        # ================== CASO: qt-box-editor ==================
        if editor_name == "qt-box-editor":
            if not tif_path:
                return jsonify({
                    "error": f"No se encontró imagen .tif para '{nom_gt}' en static/images."
                }), 500

            if not sys.platform.startswith("win"):
                return jsonify({"error": "qt-box-editor solo está configurado para Windows."}), 500

            cmd = [
                r"..\qt-box-editor\qt-box-editor",
                os.path.join("static", "images", nom_gt + ".tif"),
            ]

            subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                close_fds=True
            )
            return ("", 204)

        # ================== CASO: jTessBoxEditor ==================
        # 2) Si existe .box y marcaste "Regenera box" -> volver a generar
        if box_path.exists() and regen_box:
            _generar_box(tif_path, images_dir, stem, psm_val, gt_name=selected_gt)

        # Localiza jTessBoxEditor.jar
        jar_candidates = []
        env_jar = os.environ.get("JTESSBOXEDITOR_JAR")
        if env_jar:
            jar_candidates.append(Path(env_jar))

        jar_candidates.extend([
            BASE_DIR / "jTessBoxEditor" / "jTessBoxEditor.jar",
            BASE_DIR.parent / "jTessBoxEditor" / "jTessBoxEditor.jar"
        ])

        jar_path = None
        for cand in jar_candidates:
            if cand and Path(cand).exists():
                jar_path = Path(cand)
                break

        if not jar_path:
            return jsonify({
                "error": "No se encontró jTessBoxEditor.jar.",
                "buscado_en": [str(p) for p in jar_candidates]
            }), 500

        if sys.platform.startswith("win"):
            try:
                os.startfile(str(jar_path))
                return ("", 204)
            except OSError:
                pass

            javaw = shutil.which("javaw") or shutil.which("java")
            if not javaw:
                return jsonify({
                    "error": "No se encontró 'java' ni 'javaw' en PATH y no hay asociación .jar."
                }), 500

            subprocess.Popen(
                [javaw, "-jar", str(jar_path)],
                cwd=str(jar_path.parent),
                close_fds=True
            )
            return ("", 204)
        else:
            java = shutil.which("java")
            if not java:
                return jsonify({"error": "No se encontró 'java' en PATH."}), 500

            subprocess.Popen(
                [java, "-jar", str(jar_path)],
                cwd=str(jar_path.parent),
                close_fds=True
            )
            return ("", 204)

    except subprocess.CalledProcessError as e:
        return jsonify({"error": f"Fallo ejecutando tesseract (lstmbox): {e}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/procesar_box", methods=["POST"])
def procesar_box_route():
    """
    Llama a genera_box.procesar_box(nom_gt, images_dir) y devuelve el dict como JSON.
    - nom_gt = selected_gt (nombre del .gt.txt elegido en el combo gt_file)
    - images_dir = static/images
    """
    try:
        data = request.get_json(force=True) or {}
        selected_gt = (data.get("selected_gt") or "").strip()

        if not selected_gt:
            return jsonify({"error": "Parámetro 'selected_gt' inválido."}), 400

        images_dir = os.path.join(BASE_DIR, "static", "images")
        resultado = procesar_box(selected_gt, images_dir)

        # resultado ya es un diccionario con: cant_c, cant_f, est, est1, msg, etc.
        return jsonify(resultado)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/editabox_txt", methods=["POST"])
def editabox_txt():
    """
    Abre static\\images\\{nom_gt}.box en Notepad, donde:
    - selected_gt es algo como Lxxx_yy.gt.txt
    - nom_gt = selected_gt.split('.')[0]
    Solo funciona en Windows (notepad).
    """
    try:
        data = request.get_json(force=True) or {}
        selected_gt = (data.get("selected_gt") or "").strip()
        if not selected_gt or not selected_gt.endswith(".gt.txt"):
            return jsonify({"error": "Parámetro 'selected_gt' inválido."}), 400

        nom_gt = selected_gt.split(".")[0]
        images_dir = BASE_DIR / "static" / "images"
        box_path = images_dir / (nom_gt + ".box")

        if not box_path.exists():
            return jsonify({
                "error": f"No existe el archivo .box para '{nom_gt}' en static/images."
            }), 404

        if not sys.platform.startswith("win"):
            return jsonify({
                "error": "El comando 'notepad' solo está disponible en Windows."
            }), 500

        subprocess.Popen(["notepad", str(box_path)], close_fds=True)
        return ("", 204)

    except Exception as e:
        return jsonify({"error": str(e)}), 500



@app.route("/entrenar/progress", methods=["GET"])
def entrenar_progress():
    # Devuelve {"running": bool, "progress": 0..100}
    return jsonify(get_progress_json())

@app.route("/entrenar/reinic", methods=["POST"])
def entrenar_reinic():
    # Elimina archivos de:
    #   static/ground-truth/
    #   static/output/
    #   static/traineddata_parts/
    try:
        clear_train_dirs()
        # Opcional: también resetea el estado en memoria para que f1 quede limpio
        reset_for_new_image()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/entrenar/resultados")
def entrenar_resultados():
    """
    Lee static/estadistica/result y arma una lista de filas
    con: itera, cant_arch, BCER, BWER, tiempo, fecha.
    """
    path = os.path.join(ESTAD_DIR, "result")
    filas = []

    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Cada línea es tipo:
                    # tipo=..., psm=..., itera=..., BCER=..., BWER=..., skip-ratio=...,
                    # cant_arch=..., tiempo=..., fecha=...
                    partes = {}
                    for trozo in line.split(","):
                        trozo = trozo.strip()
                        if "=" in trozo:
                            k, v = trozo.split("=", 1)
                            partes[k.strip()] = v.strip()
                    filas.append({
                        "itera":      partes.get("itera", ""),
                        "cant_arch":  partes.get("cant_arch", ""),
                        "BCER":       partes.get("BCER", ""),
                        "BWER":       partes.get("BWER", ""),
                        "skip_ratio": partes.get("skip-ratio", ""),
                        "tiempo":     partes.get("tiempo", ""),
                        "fecha":      partes.get("fecha", ""),
                    })
        except Exception as e:
            # En caso de error, se muestra tabla vacía con mensaje en la plantilla
            filas = []

    return render_template("entrenar_resultados.html", filas=filas)

@app.route("/proceso/compara_gt", methods=["GET"])
def compara_gt_view():
    """
    Muestra la evaluación de .box en emerge_gt.html

    - Si nom_arch viene vacío o no se envía: procesa todos los .box de IMAGES_DIR.
    - Si nom_arch viene, por ejemplo 'palm_0122.tif':
      compara_gt leerá static/images/Lpalm_0122_*.box
    """
    nom_arch = (request.args.get("nom_arch") or "").strip()

    if nom_arch:
        resultados = compara_gt(nom_arch=nom_arch, images_dir=IMAGES_DIR)
    else:
        resultados = compara_gt(nom_arch=None, images_dir=IMAGES_DIR)

    return render_template("emerge_gt.html", resultados=resultados)


# ------------------ Fin prepara entrenamiento ------------------

# ---------------- Rutas del flujo de proceso - Evalua Modelos ----------------
# Importante: endpoint="procesar" para coincidir con url_for('procesar') en el navbar
@app.route("/proceso/procesar", methods=["GET", "POST"], endpoint="procesar")
#@app.route("/procesar", methods=["GET", "POST"], endpoint="procesar")
def proceso():
    return procesar(app_data=app_data)

@app.route("/iframe1", endpoint="iframe1")
def ruta_iframe1():
    return iframe1()

@app.route("/iframe1_opts", endpoint="iframe1_opts")
def ruta_iframe1_opts():
    return iframe1_opts()

@app.route("/iframe2", endpoint="iframe2")
def ruta_iframe2():
    return iframe2()

@app.route("/iframe3", endpoint="iframe3")
def ruta_iframe3():
    return iframe3()
# ---------------- Rutas del flujo de proceso ----------------

# ------------------- Entrenamiento -------------------
# Página principal: contenedor con 6 iframes

@app.route("/proceso/entrenar", methods=["GET", "POST"], endpoint="entrenar")
#@app.route("/entrenar", methods=["GET", "POST"], endpoint="entrenar")
#def proceso():
def entrena():
    return entrenar(app_data=app_data)

# Frame 1: Principal (ingreso de archivo .tif/.tiff y var_1)
@app.route("/entrenar/f1", methods=["GET"])
def f1_principal():
    var_0, var_1 = get_vars()
    var_2 = get_var2()
    itera = get_itera()                     # <-- NUEVO
    return render_template("entrenar_f1.html", var_0=var_0, var_1=var_1, var_2=var_2, itera=itera)

# Frame 2: Contenedor (arriba opciones, abajo botón)
@app.route("/entrenar/f2", methods=["GET"])
def f2_contenedor():
    return render_template("entrenar_f2.html")

# Subframe de opciones (título fijo + checkboxes)
@app.route("/entrenar/f2/opts", methods=["GET"])
def f2_opciones_opts():
    var_0, var_1 = get_vars()
    labels = get_labels()
    return render_template("entrenar_f2_opts.html", labels=labels, var_0=var_0, var_1=var_1)

# Subframe del botón (Ejecutar / Otra imagen)
@app.route("/entrenar/f2/exec", methods=["GET", "POST"])
def f2_opciones_exec():
    if request.method == "POST":
        var_0 = request.form.get("var_0", "").strip()
        var_1 = request.form.get("var_1", "").strip()
        var_2 = request.form.get("var_2", "").strip() or "6"
        itera = request.form.get("itera", "").strip() or "400"   # <-- NUEVO

        set_vars(var_0, var_1, var_2, itera)                     # <-- PASAR itera
        selected = request.form.getlist("steps")
        execute_selected(selected, var_0, var_1, var_2, itera)   # <-- PASAR itera
        return render_template("entrenar_f2_exec_done.html")
    return render_template("entrenar_f2_exec.html")

# Botón "Otra imagen": reinicia variables/estado y restaura UI inicial
@app.route("/entrenar/reset", methods=["POST"])
def reset():
    reset_for_new_image()
    # Devuelve una página que limpia f1, recarga paneles y vuelve a mostrar "Ejecutar"
    return render_template("entrenar_reset_done.html")

# Frame 3: Mensajes CMD
@app.route("/entrenar/f3", methods=["GET"])
def f3_mensajes():
    logs = get_logs()
    return render_template("entrenar_f3.html", logs=logs)

# Frame 4: Resultado (t_resultado.txt) con título fijo
@app.route("/entrenar/f4", methods=["GET"])
def f4_resultado():
    final_result = get_final_result()
    return render_template("entrenar_f4.html", final_result=final_result)

# Frame 5: Imagen (título fijo, TIFF 70% con fallback PNG)
@app.route("/entrenar/f5", methods=["GET"])
def f5_imagen():
    var_0, _ = get_vars()
    return render_template("entrenar_f5.html", var_0=var_0)

# Streams de imagen para Frame 5
@app.route("/entrenar/f5/tif", methods=["GET"])
def f5_imagen_stream_tif():
    var_0 = request.args.get("var_0", "").strip()
    if not var_0:
        abort(404)
    return stream_image_tif(var_0)

@app.route("/entrenar/f5/png", methods=["GET"])
def f5_imagen_stream_png():
    var_0 = request.args.get("var_0", "").strip()
    if not var_0:
        abort(404)
    return stream_image_png(var_0)

# Frame 6: Última línea de entrenamiento
@app.route("/entrenar/f6", methods=["GET"])
def f6_ultima_linea():
    last_line = get_last_train_line()
    return render_template("entrenar_f6.html", last_line=last_line)

# ------------------- Fin Entrenamiento -------------------

@app.route("/resumen")
def about():
    return render_template("jsf_res_tesis_1_1.html", app_data=app_data)

@app.route("/presenta")
def presenta():
#    return render_template("presenta.html", app_data=app_data)
    return render_template("jsf_pres_tesis_0_2.html", app_data=app_data)

@app.route("/documento")
def service():
#    return render_template("jsf_doc_tesis_14_0.html", app_data=app_data)
    return render_template("jsf_doc_tesis_15_1.html", app_data=app_data)

@app.route("/proceso/codigo_1")
#@app.route("/codigo_1")
def codigo_1():
    global filename
    global selected_model
    traineddata_files = get_traineddata_files()
    # Valor por defecto: spa.traineddata si existe, sino el primero
    selected_model = "spa.traineddata" if "spa.traineddata" in traineddata_files else traineddata_files[0]
    return render_template(
        "codigo1.html",
        app_data=app_data,
        fn=filename,
        traineddata_files=traineddata_files,
        selected_model=selected_model,
    )


@app.route("/recursos")
def recursos():
    return render_template("recursos.html", app_data=app_data)

@app.route("/referencia")
def referencia():
    return render_template("referencia.html", app_data=app_data)

@app.route("/contacto")
def contacto():
    return render_template("contacto.html", app_data=app_data)

@app.route("/uploader", methods=['POST'])
def uploader():
    global filename,pr
    traineddata_files = get_traineddata_files()
    # Valor por defecto: spa.traineddata si existe, sino el primero
    selected_model = "spa.traineddata" if "spa.traineddata" in traineddata_files else traineddata_files[0]

    if request.method == "POST":

        selected_model = request.form.get("modelo")
#       tessdata_dir_config = f'--tessdata-dir tessdata --oem 1 --psm 3 -l {selected_model.replace(".traineddata", "")}'
        tess_cfg = f'--tessdata-dir {"tessdata"} --oem 1 --psm 3 -l {selected_model.replace(".traineddata", "")}'

        oimg = request.form.get('otra')
        if oimg=='Otra Imagen':
            filename=""
            return render_template("codigo1.html", app_data=app_data, fn=filename)
#        ruta0="assets"
        ruta0="static"
        ruta1="static/result"
        if filename=="":
            f = request.files['archivo']
#        f = request.FILES['ufile'].file.name
            filename = secure_filename(f.filename)       # Nom Arch
            if filename=="":
               return render_template("codigo1.html", app_data=app_data, fn=filename)
                
        filename0 = os.path.join(ruta0, filename)         # Ruta+nom Arch origen
        filename1 = os.path.join(ruta1, filename)         # Ruta+nom Arch destino
        fn,ex = os.path.splitext(filename)               # Nom Arch, Ext
        print("filename: ",filename)
        print("filename0: ",filename0)
        print("filename1: ",filename1)
        print("Long filename: ",len(filename))
        imagen = cv2.imread(filename0, cv2.IMREAD_GRAYSCALE)
#        imagen1 = cv2.imread(filename0, 1)

        su =  request.form.getlist("act")
        su2 = request.form.getlist("act2")
        mtxt = []
        mimg = []
        mnum = []
        mpst = []
        mkyw = []

        mtp=[]
        mtc=[]
        mp= []                                                        # % palbr corregidas
        mt= []                                                        # Tiempo miliseg
        mn= []                                                        # Nomb Alg
        n=0
        ti=[]
        alg = ["","gvf-snake","Umb-Otsu","gvf+Trnf","Chan-Vese"]
        for s in su:
            print(int(s))
            if int(s)==0:                                             # Imagen original
                nu="0"
                mimg.append(filename0)                                # Nomb imagen original
                if "3" in su2: mtxt.append(ocrt(fn+nu,imagen,ruta1,tess_cfg))        # Agrega texto de ocr 0
                if "4" in su2: mpst.append(postp1.palabr(ruta1,fn+nu)) # Agrega texto corregido
                if "5" in su2: 
                    kyw,akyw,yr,se,re=palc.palabr_c(ruta1,fn+nu,3) 
                    mkyw.append(kyw)                                  # Agrega palabras clave
                mnum.append(n)                                        # Agrega Num opcion
                ti.append("Imagen Original")                          # Agrega titulo Imagen
            if int(s)==1:                                             # Alg 1 - Prepr       
                nu="1"
                t1=tiempo("l")
                img,fn1 = prp1.preproc(imagen,fn+nu,ruta1)
                mt.append(tiempo("l")-t1)      
                mimg.append(fn1)                                      # preproceso 1
                tx1=""
                if "3" in su2: 
                    tx1=ocrt(fn+nu,img,ruta1,tess_cfg)                         # ocr 1
                    mtxt.append(tx1)           
                if "4" in su2: 
                    tx2=postp1.palabr(ruta1,fn+nu)
                    mpst.append(tx2)                                  # Txt corregido 1
                    tp,tc,p=est.gen_estad(tx1, tx2)                   # Estadística
                    mtp.append(tp)
                    mtc.append(tc)
                    mp.append(p)
                if "5" in su2: 
                    kyw,akyw,yr,se,re=palc.palabr_c(ruta1,fn+nu,3) 
                    mkyw.append(kyw)                                  # Agrega palabras clave
                mnum.append(n)
                mn.append(nu+":"+alg[int(nu)])
                ti.append("Resultados Algoritmo 1: "+alg[int(nu)])
            if int(s)==2:                                             # Alg 2 - Prepr
                nu="2"
                t1=tiempo("l")
                img,fn2 = prp2.preproc2(imagen,fn,nu,ruta1)     
                mt.append(tiempo("l")-t1)      
                mimg.append(fn2)
                tx1=""                                      
                if "3" in su2:
                    tx1=ocrt(fn+nu,img,ruta1,tess_cfg)                               # ocr 2
                    mtxt.append(tx1)           
                if "4" in su2:
                    tx2=postp1.palabr(ruta1,fn+nu)                     # postpoceso
                    mpst.append(tx2)                                  # Txt corregido 2
                    tp,tc,p=est.gen_estad(tx1, tx2)                   # Estadística
                    mtp.append(tp)
                    mtc.append(tc)
                    mp.append(p)
                if "5" in su2: 
                    kyw,akyw,yr,se,re=palc.palabr_c(ruta1,fn+nu,3) 
                    mkyw.append(kyw)                                  # Agrega palabras clave
                mnum.append(n)
                mn.append(nu+":"+alg[int(nu)])
                ti.append("Resultados Algoritmo 2: "+alg[int(nu)])
            if int(s)==3:                                             # Alg 3 - Prepr
                nu="3"
                t1=tiempo("l")
                img,fn2 = prp2.preproc2(imagen,fn,nu,ruta1)            # preproceso 3
                mt.append(tiempo("l")-t1)      
                mimg.append(fn2)
                tx1=""
                if "3" in su2: 
                    tx1=ocrt(fn+nu,img,ruta1,tess_cfg)                               # ocr 3
                    mtxt.append(tx1)           
                if "4" in su2: 
                    tx2=postp1.palabr(ruta1,fn+nu)                     # Txt corregido 3
                    mpst.append(tx2)                                  
                    tp,tc,p=est.gen_estad(tx1, tx2)                   # Estadística
                    mtp.append(tp)
                    mtc.append(tc)
                    mp.append(p)
                if "5" in su2: 
                    kyw,akyw,yr,se,re=palc.palabr_c(ruta1,fn+nu,3) 
                    mkyw.append(kyw)                                  # Agrega palabras clave
                mnum.append(n)
                mn.append(nu+":"+alg[int(nu)])
                ti.append("Resultados Algoritmo 3: "+alg[int(nu)])
            if int(s)==4:                                                           # Alg 4 - Prepr Chanvese
                nu="4"
                multiple=False
                num=20
                imagen1 = cv2.imread(filename0, 1)
                t1=tiempo("l")
                img,fn2 = prp4.ChanVeseSegmentation(imagen1,fn+nu,ruta1,multiple,num) # preproceso 4
                mt.append(tiempo("l")-t1)      
                mimg.append(fn2)
                tx1=""
                if "3" in su2: 
                    tx1=ocrt(fn+nu,img,ruta1,tess_cfg)                                       # ocr 4
                    mtxt.append(tx1)           
                if "4" in su2: 
                    tx2=postp1.palabr(ruta1,fn+nu)                                  # Txt corregido 3
                    mpst.append(tx2)                                  
                    tp,tc,p=est.gen_estad(tx1, tx2)                                 # Estadística
                    mtp.append(tp)
                    mtc.append(tc)
                    mp.append(p)
                if "5" in su2: 
                    kyw,akyw,yr,se,re=palc.palabr_c(ruta1,fn+nu,3) 
                    mkyw.append(kyw)                                  # Agrega palabras clave
                mnum.append(n)
                mn.append(nu+":"+alg[int(nu)])
                ti.append("Resultados Algoritmo 4: "+alg[int(nu)])
            n += 1
            print("mtxt: ",mtxt)
            print("mimg: ",mimg)
            print("mnum: ",mnum)
            print("mpst: ",mpst)
            print("mkyw: ",mkyw)
            print("% corr: ",mp)
            print("Alg Nu: ",mn)
    pr+=1    
    print("prueba: ",pr)
    fng1=""
    fng2=""
    if len(mn)>0 and len(mp)>0:
        fng1=est.est_graf("1",mn, mp,fn,ruta1,"EVALUACION: % de palabras reemplazadas")                       # Grafico % palbrs corregidas
        fng2=est.est_graf("2",mn, mt,fn,ruta1,"EVALUACION: tiempo miliseg proceso")                       # Gráfico tiempo x alg
    return render_template("codigo2.html", app_data=app_data, fn1=mimg, txt=mtxt,tcorr=mpst,plbc=mkyw,nu=mnum,ti=ti,pr=pr,su2=su2,fng1=fng1,fng2=fng2)

def ocrt(fn,img,ruta1,tess_cfg):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
#    txt = pytesseract.image_to_string(img)
    txt = pytesseract.image_to_string(img, config=tess_cfg)
    fn1=os.path.join(ruta1,fn+".txt")
    print("&&&&fn1:",fn1)                                    # Genera texto
    tx = open (fn1,'w', encoding="utf-8")
    tx.write(txt)
    tx.close()
    return txt

def tiempo(t):                              # h=hora,m=minuto,s=segundo,l=milisegundo
    if t=="l":
        tt = time.time()*1000
    elif t=="s":
        tt = time.time()
    elif t=="m":
        tt = datetime.datetime.now().minute
    else:
        tt = datetime.datetime.now().hour
    return tt

# ----------------- Gestion de _navbar.html--------------------
#
BASE_DIR = Path(__file__).resolve().parent

def collect_navbar_data():
    r"""
    Datos para el frame derecho superior:
    - Columna 1 (Entrena): TODOS los archivos *.traineddata de tessdata/
    - Columna 2 (Procesa Imagen): por cada archivo en static/uploads/ (nombre base),
      contar en static/images/ los archivos L{nombre}_????.tif y mostrar "{nombre} --> {cantidad}"
    """
    # Columna 1: SOLO *.traineddata
    tess_dir = BASE_DIR / 'tessdata'
    tess_files = sorted([p.name for p in tess_dir.glob('*.traineddata')]) if tess_dir.exists() else []

    # Columna 2: usar static/uploads como fuente de nombres, contar en static/images
    uploads_dir = BASE_DIR / 'static' / 'uploads'
    images_dir  = BASE_DIR / 'static' / 'images'
    proc_counts = []
    if uploads_dir.exists():
        upload_files = sorted([p for p in uploads_dir.iterdir() if p.is_file()])
        for up in upload_files:
            base = up.stem  # {nombre_archivo}
            count = 0
            if images_dir.exists():
                # Patrón: L{nombre_archivo}_????.tif
#                count = len(list(images_dir.glob(f"L{base}_????.tif")))
                count = len(list(images_dir.glob(f"L{base}_??.tif")))
            proc_counts.append(f"{base} --> {count}")

    return {"tess_files": tess_files, "proc_counts": proc_counts}

@app.context_processor
def inject_navbar_data():
    # Inyecta datos del frame y app_data en todas las plantillas
    return {"navbar_data": collect_navbar_data(), "app_data": app_data}

def _clear_dir_files(dir_path: Path, preserve_names=None):
    """Elimina solo archivos directos del directorio dado. No borra carpetas."""
    if not dir_path.exists() or not dir_path.is_dir():
        return
    for p in dir_path.iterdir():
        if p.is_file():
            if preserve_names and p.name in preserve_names:
                continue
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

@app.route("/actualiza_proceso", methods=["POST"])
def actualiza_proceso():
    r"""Elimina archivos en:
        static/images/
        static/imagest/
        static/imagesp/
        static/ground-truth/
        static/output/
        static/traineddata_parts/
        (YA NO toca la carpeta tessdata/)
    """
    static_dir = BASE_DIR / 'static'
    dirs_to_clear = [
#        static_dir / 'images',
        static_dir / 'imagest',
        static_dir / 'imagesp',
        static_dir / 'ground-truth',
        static_dir / 'output',
        static_dir / 'traineddata_parts',
    ]
    for d in dirs_to_clear:
        _clear_dir_files(d)

        next_url = request.referrer or url_for('index')
    return redirect(next_url)

if __name__ == "__main__":
    app.run(debug=DEVELOPMENT_ENV)
