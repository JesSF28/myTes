# entrenar.py
# ------------------------------------------------------------
# Lógica central del flujo de entrenamiento Tesseract (Windows)
# ------------------------------------------------------------

import os
import shutil
import subprocess
from io import BytesIO
from flask import render_template, send_file, abort

# =========================
#   ESTADO EN MEMORIA
# =========================
_ULTIMO_VAR_0 = ""        # nombre base de imagen (sin extensión)
_ULTIMO_VAR_1 = ""        # etiqueta/version (arial, goth, etc.)
_ULTIMO_VAR_2 = "13"      # PSM (6..13), por defecto 13
_ULTIMO_ITERA = "400"     # ITERACIONES por defecto
_LOGS = []                # bloques de salida de comandos
_FINAL_RESULT = []        # líneas de static/output/t_resultado.txt
_LAST_TRAIN_LINE = ""     # última línea de lstmtraining

# =========================
#   RUTAS BASE (bajo /static)
# =========================
STATIC_DIR = "static"
IMAGES_DIR = os.path.join(STATIC_DIR, "images")
GT_DIR = os.path.join(STATIC_DIR, "ground-truth")
OUTPUT_DIR = os.path.join(STATIC_DIR, "output")
TP_DIR = os.path.join(STATIC_DIR, "traineddata_parts")

# =========================
#   COMANDOS (Windows)
# =========================
COMMANDS = {
    # PREPARACIÓN
    "1": 'copy "C:\\Program Files\\Tesseract-OCR\\tessdata_best\\spa.traineddata" tessdata\\.',
    "2": 'combine_tessdata -e tessdata\\spa.traineddata tessdata\\spa.lstm',
    "3": f'combine_tessdata -u tessdata\\spa.traineddata {TP_DIR}\\spa.',
    "4": f'echo spa_{{var_1}} > {TP_DIR}\\spa.version',

#    "5": f'for %i in ({IMAGES_DIR}\\L{{var_1}}_????_??.tif) do tesseract "%i" "{IMAGES_DIR}\\%~ni" --psm {{var_2}} lstmbox',

    # 7) Generar .lstmf de entrenamiento (PSM dinámico)
    "5": f'for %I in ({IMAGES_DIR}\\L{{var_1}}_????_??.tif) do if exist "{IMAGES_DIR}\\%~nI.gt.txt" tesseract "%I" "{GT_DIR}\\%~nI" --psm {{var_2}} lstm.train',

    # 8) Crear list.txt sin salto inicial (en static/ground-truth)
    "6": (
        f'(del "{GT_DIR}\\list.txt" 2>nul & '
        f'(for %F in ({GT_DIR}\\*.lstmf) '
        f'do @echo {GT_DIR}/%~nxF)>>"%TEMP%\\list_crlf.tmp" & '
        f'>"%TEMP%\\lf.hex" echo 0A & certutil -f -decodehex "%TEMP%\\lf.hex" '
        f'"%TEMP%\\lf.bin" >nul & (for /f "usebackq delims=" %L in '
        f'("%TEMP%\\list_crlf.tmp") do (set /p="%L"<nul>>"{GT_DIR}\\list.txt" & '
        f'type "%TEMP%\\lf.bin">>"{GT_DIR}\\list.txt")) & del "%TEMP%\\lf.hex" '
        f'"%TEMP%\\lf.bin" "%TEMP%\\list_crlf.tmp" 2>nul)'
    ),

    # 9) Entrenar (usa {itera} dinámico)
    "7": (
        f'lstmtraining --model_output {OUTPUT_DIR}\\spa_{{var_1}} '
        f'--continue_from tessdata\\spa.lstm '
        f'--traineddata tessdata\\spa.traineddata '
        f'--train_listfile {GT_DIR}\\list.txt --max_iterations {{itera}}'
    ),

    # 10) Copiar mejor .checkpoint a ...\spa.lstm
    "8": (
        f'for /f "skip=1 delims=" %a in (\'dir /b /a-d /o-d /t:w {OUTPUT_DIR}\\\') do '
        f'(copy "{OUTPUT_DIR}\\%a" "{TP_DIR}\\spa.lstm" & exit /b)'
    ),

    # 11) Generar spa.traineddata (Entrenado) en traineddata_parts
    "9": f'combine_tessdata {TP_DIR}\\spa.',

    # 12) Copiar spa.traineddata a tessdata\spa_{var_1}.traineddata
    "10": f'copy {TP_DIR}\\spa.traineddata tessdata\\spa_{{var_1}}.traineddata',

    # PRUEBA
    "11": (
        f'tesseract {IMAGES_DIR}\\{{var_0}}.tif {OUTPUT_DIR}\\t_resultado '
        f'--tessdata-dir tessdata --oem 1 -l spa_{{var_1}}'
    ),
    "12": f'type {OUTPUT_DIR}\\t_resultado.txt'
}

# =========================
#   ETIQUETAS (UI)
# =========================
_LABELS = {
    "1": 'Copiar :/Archivos de programa/Tesseract-OCR/tessdata/spa.traineddata a /tessdata',
    "2": 'Generar .lstm base de inicio',
    "3": 'Generar componentes de spa.traineddata en /static/traineddata_parts',
    "4": 'Modificar spa.version con texto "spa_"+[var_1]',
#    "5": 'Generar archivo [var_0].box',
    "5": 'Generar [var_0].lstmf de entrenamiento en /static/ground-truth con PSM (var_2)',
    "6": 'Crear/Editar list.txt en /static/ground-truth con rutas de *.lstmf',
    "7": 'Entrenar con list.txt y crear .checkpoint en /static/output',
    "8": 'Copiar mejor .checkpoint como spa_[var_1].lstm en /static/traineddata_parts',
    "9": 'Generar spa.traineddata (Entrenado) en /static/traineddata_parts',
    "10": 'Copiar spa.traineddata a /tessdata/spa_[var_1].traineddata',
    "11": 'Evaluación y prueba spa_[var_1].traineddata entrenado → /static/output/t_resultado.txt',
    "12": 'Exhibir t_resultado.txt'
}

# =========================
#   GETTERS / SETTERS
# =========================
def get_vars():
    """Devuelve (var_0, var_1) actuales (compatibilidad con app.py)."""
    return _ULTIMO_VAR_0, _ULTIMO_VAR_1

def get_var2():
    """Devuelve var_2 actual (PSM)."""
    return _ULTIMO_VAR_2

def get_itera():
    """Devuelve iteraciones actuales."""
    return _ULTIMO_ITERA

def set_vars(v0, v1, v2=None, itera=None):
    """Actualiza (var_0, var_1, var_2, itera)."""
    global _ULTIMO_VAR_0, _ULTIMO_VAR_1, _ULTIMO_VAR_2, _ULTIMO_ITERA
    _ULTIMO_VAR_0 = (v0 or "").strip()
    _ULTIMO_VAR_1 = (v1 or "").strip()

    if v2 is not None and str(v2).strip() != "":
        _ULTIMO_VAR_2 = str(v2).strip()
    elif not _ULTIMO_VAR_2:
        _ULTIMO_VAR_2 = "6"

    if itera is not None and str(itera).strip() != "":
        _ULTIMO_ITERA = str(itera).strip()
    elif not _ULTIMO_ITERA:
        _ULTIMO_ITERA = "400"

def get_labels():
    return _LABELS

def get_logs():
    return _LOGS

def get_last_train_line():
    return _LAST_TRAIN_LINE

# =========================
#   UTILIDADES
# =========================
def _append_log(text):
    _LOGS.append(text)

def _sanitize_psm(v):
    try:
        p = int(str(v).strip())
        if p < 6 or p > 13:
            p = 6
    except Exception:
        p = 6
    return str(p)

def _sanitize_itera(v):
    try:
        it = int(str(v).strip())
        if it <= 0:
            it = 400
    except Exception:
        it = 400
    return str(it)

def _run_cmd(step, var_0, var_1, var_2, itera):
    """Ejecuta un comando del diccionario y captura salida/errores, formateando var_0,var_1,var_2,itera."""
    global _LAST_TRAIN_LINE

    var_2  = _sanitize_psm(var_2)
    itera  = _sanitize_itera(itera)

    cmd = COMMANDS[step].format(var_0=var_0, var_1=var_1, var_2=var_2, itera=itera)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    block = "$ " + cmd + "\n" + (res.stdout or "") + (res.stderr or "")
    _append_log(block)

    # Guardar la PENÚLTIMA línea de salida de lstmtraining de forma segura
    if step == "7":
        raw = (res.stdout or "") + (res.stderr or "")
        lines = [ln for ln in raw.splitlines() if ln.strip() != ""]
        if len(lines) >= 2:
            _LAST_TRAIN_LINE = lines[-2]
        elif len(lines) == 1:
            _LAST_TRAIN_LINE = lines[0]
        else:
            _LAST_TRAIN_LINE = ""

def _refresh_final_result():
    """Lee static/output/t_resultado.txt si existe y actualiza _FINAL_RESULT."""
    global _FINAL_RESULT
    _FINAL_RESULT = []
    candidates = [
        os.path.join(OUTPUT_DIR, "t_resultado.txt"),
        "static/output/t_resultado.txt",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    _FINAL_RESULT = f.readlines()
            except Exception as e:
                _append_log(f"[WARN] No se pudo leer {path}: {e}")
            break

def get_final_result():
    _refresh_final_result()
    return _FINAL_RESULT

# ====== Helpers robustos post-proceso ======
def _ensure_traineddata_and_copy_to_tessdata_underscore(var_1):
    src_tessdata = os.path.join("tessdata", f"spa_{var_1}.traineddata")
    dst_dir = "tessdata_"
    dst_tessdata_ = os.path.join(dst_dir, f"spa_{var_1}.traineddata")
    parts_trained = os.path.join(TP_DIR, "spa.traineddata")

    if not os.path.exists(src_tessdata):
        if os.path.exists(parts_trained):
            try:
                shutil.copy2(parts_trained, src_tessdata)
                _append_log(f'$ copy (py) "{parts_trained}" "{src_tessdata}"\nOK\n')
            except Exception as e:
                _append_log(f'$ copy (py) "{parts_trained}" "{src_tessdata}"\nERROR: {e}\n')
                return
        else:
            _append_log(f"⚠️ AVISO: Falta {parts_trained}; no se puede crear {src_tessdata}")
            return

    if os.path.exists(dst_tessdata_):
        _append_log(f"ℹ️ Destino ya existe, no se copia: {dst_tessdata_}")
        return

    try:
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src_tessdata, dst_tessdata_)
        _append_log(f'$ copy (py) "{src_tessdata}" "{dst_tessdata_}"\nOK\n')
    except Exception as e:
        _append_log(f'$ copy (py) "{src_tessdata}" "{dst_tessdata_}"\nERROR: {e}\n')

def _maybe_backup_box_to_tessdata_underscore(var_0):
    src = os.path.join(IMAGES_DIR, f"{var_0}.box")
    dst_dir = "tessdata_"
    dst = os.path.join(dst_dir, f"{var_0}.box")

    if not os.path.exists(src):
        _append_log(f"ℹ️ No hay .box en images para respaldar: {src}")
        return

    try:
        os.makedirs(dst_dir, exist_ok=True)
    except Exception as e:
        _append_log(f"$ mkdir (py) \"{dst_dir}\"\nERROR: {e}\n")
        return

    do_copy = False
    if not os.path.exists(dst):
        do_copy = True
    else:
        try:
            if os.path.getmtime(src) > os.path.getmtime(dst):
                do_copy = True
        except Exception as e:
            _append_log(f"⚠️ AVISO: No se pudo comparar tiempos mtime: {e}")
            do_copy = False

    if do_copy:
        try:
            shutil.copy2(src, dst)
            _append_log(f'$ copy (py) "{src}" "{dst}"\nOK\n')
        except Exception as e:
            _append_log(f'$ copy (py) "{src}" "{dst}"\nERROR: {e}\n')
    else:
        _append_log(f"ℹ️ Respaldo no necesario: ya existe y no es más antiguo: {dst}")

# =========================
#   EJECUCIÓN SELECCIONADA
# =========================
def execute_selected(selected_steps, var_0, var_1, var_2=None, itera=None):
    """
    Ejecuta los pasos seleccionados validando previamente:
    - Debe existir static/images/<var_0>.tif (o .tiff)
    - PSM y --max_iterations se sanea (rangos/enteros)
    Al finalizar:
      - asegura traineddata en tessdata\ y copia a tessdata_/
      - respalda static/images/<var_0}.box en tessdata_\
    """
    # Resolver valores efectivos
    psm_effective = (var_2 or _ULTIMO_VAR_2 or "6")
    itera_effective = (itera or _ULTIMO_ITERA or "400")

    # Validación imagen
    tif_path  = os.path.join(IMAGES_DIR, f"{var_0}.tif")
    tiff_path = os.path.join(IMAGES_DIR, f"{var_0}.tiff")
    img_ok = os.path.exists(tif_path) or os.path.exists(tiff_path)
    if not img_ok:
        _append_log(f"❌ ERROR: No se encontró {IMAGES_DIR}\\{var_0}.tif ni {IMAGES_DIR}\\{var_0}.tiff")
        return

    # Ejecutar pasos en el orden marcado
    for s in selected_steps:
        if s in COMMANDS:
            _run_cmd(s, var_0, var_1, psm_effective, itera_effective)

    # Actualizar resultado de prueba (si se generó)
    _refresh_final_result()

    # Asegurar traineddata en tessdata\ y espejo en tessdata_\
    _ensure_traineddata_and_copy_to_tessdata_underscore(var_1)

    # Respaldar/actualizar {var_0}.box en tessdata_
    _maybe_backup_box_to_tessdata_underscore(var_0)

# =========================
#   STREAMING DE IMAGEN
# =========================
def stream_image_tif(var_0):
    path = os.path.join(IMAGES_DIR, f"{var_0}.tif")
    if not os.path.exists(path):
        path = os.path.join(IMAGES_DIR, f"{var_0}.tiff")
        if not os.path.exists(path):
            abort(404)
    return send_file(path, mimetype="image/tiff")

def stream_image_png(var_0):
    tif = os.path.join(IMAGES_DIR, f"{var_0}.tif")
    if not os.path.exists(tif):
        tif = os.path.join(IMAGES_DIR, f"{var_0}.tiff")
        if not os.path.exists(tif):
            abort(404)

    try:
        from PIL import Image
    except Exception:
        abort(415)

    try:
        with Image.open(tif) as im:
            buf = BytesIO()
            im.convert("RGBA").save(buf, format="PNG")
            buf.seek(0)
            return send_file(buf, mimetype="image/png")
    except Exception:
        abort(500)

# =========================
#   RESETEO
# =========================
def reset_for_new_image():
    global _ULTIMO_VAR_0, _ULTIMO_VAR_1, _ULTIMO_VAR_2, _ULTIMO_ITERA, _LOGS, _FINAL_RESULT, _LAST_TRAIN_LINE
    _ULTIMO_VAR_0 = ""
    _ULTIMO_VAR_1 = ""
    _ULTIMO_VAR_2 = "6"
    _ULTIMO_ITERA = "400"
    _LOGS = []
    _FINAL_RESULT = []
    _LAST_TRAIN_LINE = ""

# =========================
#   VISTA PRINCIPAL
# =========================
def entrenar(app_data=None):
    """Renderiza la página contenedora con los 6 iframes."""
    return render_template("entrenar.html", app_data=app_data)
