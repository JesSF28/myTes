# entrenar.py
# ------------------------------------------------------------
# Lógica central del flujo de entrenamiento Tesseract (Windows)
# + Progreso en tiempo real + Escritura de métricas al finalizar
# ------------------------------------------------------------

import os
import re
import glob
import shutil
import subprocess
from datetime import datetime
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
_LAST_TRAIN_LINE = ""     # última línea de lstmtraining (penúltima real, ver _run_cmd)

# Progreso en tiempo real
_RUNNING = False          # si hay ejecución en curso
_PROGRESS = 0            # 0..100

# =========================
#   RUTAS BASE (bajo /static)
# =========================
STATIC_DIR = "static"
IMAGES_DIR = os.path.join(STATIC_DIR, "images")
GT_DIR = os.path.join(STATIC_DIR, "ground-truth")
OUTPUT_DIR = os.path.join(STATIC_DIR, "output")
TP_DIR = os.path.join(STATIC_DIR, "traineddata_parts")
ESTAD_DIR = os.path.join(STATIC_DIR, "estadistica")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")

# =========================
#   COMANDOS (Windows)
# =========================
COMMANDS = {
    # PREPARACIÓN
    "1": 'copy "C:\\Program Files\\Tesseract-OCR\\tessdata_best\\spa.traineddata" tessdata\\.',
    "2": 'combine_tessdata -e tessdata\\spa.traineddata tessdata\\spa.lstm',
    "3": f'combine_tessdata -u tessdata\\spa.traineddata {TP_DIR}\\spa.',
    "4": f'echo spa_{{var_1}} > {TP_DIR}\\spa.version',

    # 5) Generar .lstmf (PSM dinámico) solo si existe su .gt.txt
    "5": f'for %I in ({IMAGES_DIR}\\L{{var_1}}_????_??.tif) do if exist "{IMAGES_DIR}\\%~nI.gt.txt" tesseract "%I" "{GT_DIR}\\%~nI" --psm {{var_2}} lstm.train',

    # 6) Crear list.txt (LF correcto, sin línea vacía inicial)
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

    # 7) Entrenar (usa {itera})
    "7": (
        f'lstmtraining --model_output {OUTPUT_DIR}\\spa_{{var_1}} '
        f'--continue_from tessdata\\spa.lstm '
        f'--traineddata tessdata\\spa.traineddata '
        f'--train_listfile {GT_DIR}\\list.txt --max_iterations {{itera}}'
    ),

    # 8) Copiar mejor .checkpoint a traineddata_parts\spa.lstm
    "8": (
        f'for /f "skip=1 delims=" %a in (\'dir /b /a-d /o-d /t:w {OUTPUT_DIR}\\\') do '
        f'(copy "{OUTPUT_DIR}\\%a" "{TP_DIR}\\spa.lstm" & exit /b)'
    ),

    # 9) Generar spa.traineddata (Entrenado) en traineddata_parts
    "9": f'combine_tessdata {TP_DIR}\\spa.',

    # 10) Copiar spa.traineddata a tessdata\spa_[var_1].traineddata
    "10": f'copy {TP_DIR}\\spa.traineddata tessdata\\spa_{{var_1}}.traineddata',

    # PRUEBA
    "11": (
        f'tesseract {UPLOAD_DIR}\\{{var_0}}.tif {OUTPUT_DIR}\\t_resultado '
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
    return _ULTIMO_VAR_0, _ULTIMO_VAR_1

def get_var2():
    return _ULTIMO_VAR_2

def get_itera():
    return _ULTIMO_ITERA

def set_vars(v0, v1, v2=None, itera=None):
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

def _set_running(flag: bool):
    global _RUNNING
    _RUNNING = bool(flag)

def _set_progress(p: int):
    global _PROGRESS
    if p < 0: p = 0
    if p > 100: p = 100
    _PROGRESS = int(p)

def get_progress_json():
    """Usado por /entrenar/progress"""
    return {"running": _RUNNING, "progress": _PROGRESS}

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

def _contar_archivos_filtrados(_var_0_ignored: str = "") -> int:
    """
    Agrupa los archivos de static/images por los primeros 10 caracteres
    de su nombre (sin extensión) y devuelve la cantidad de grupos.

    Ejemplo:
      static/images/Lpalm_0101_01.tif
      static/images/Lpalm_0101_01.box
      static/images/Lpalm_0102_02.tif
      static/images/Lpalm_0103_03.tif

    Nombres base:
      Lpalm_0101_01 -> 'Lpalm_0101'
      Lpalm_0102_02 -> 'Lpalm_0102'
      Lpalm_0103_03 -> 'Lpalm_0103'

    => grupos = {'Lpalm_0101', 'Lpalm_0102', 'Lpalm_0103'} -> 3
    """
    grupos = set()

    if not os.path.isdir(IMAGES_DIR):
        return 0

    try:
        for fname in os.listdir(IMAGES_DIR):
            fn_lower = fname.lower()
            # Consideramos .tif/.tiff/.box (puedes ajustar extensiones si quieres)
            if not (fn_lower.endswith(".tif") or
                    fn_lower.endswith(".tiff") or
                    fn_lower.endswith(".box")):
                continue

            base, _ = os.path.splitext(fname)
            if len(base) < 10:
                continue

            clave = base[:10]  # nom_arch[:10]
            grupos.add(clave)

    except Exception as e:
        _append_log(f"[WARN] No se pudo contar archivos en {IMAGES_DIR}: {e}\n")

    # Número de grupos distintos
    return len(grupos)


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

# ====== Limpiar SOLO las 3 carpetas pedidas (para /entrenar/reinic) ======
def _clear_dir_files(dir_path):
    if not os.path.isdir(dir_path):
        return
    for p in os.listdir(dir_path):
        fp = os.path.join(dir_path, p)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
            except Exception:
                pass

def clear_train_dirs():
    os.makedirs(GT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TP_DIR, exist_ok=True)
    _clear_dir_files(GT_DIR)
    _clear_dir_files(OUTPUT_DIR)
    _clear_dir_files(TP_DIR)

# ====== Parseo de métricas desde _LAST_TRAIN_LINE ======

_rx_bcer  = re.compile(r"\bBCER\b[^\d]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_rx_bwer  = re.compile(r"\bBWER\b[^\d]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_rx_skip  = re.compile(
    r"\b(skip[-\s]?ratio|skip[_\s]?rate)\b[^\d]*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE
)

def _parse_metrics(last_line: str):
    """
    Extrae BCER, BWER y skip-ratio de la última línea conocida.
    Si no se encuentran ahí, busca hacia atrás en los logs (_LOGS).
    """
    text = last_line or ""
    bcer = _rx_bcer.search(text)
    bwer = _rx_bwer.search(text)
    skip = _rx_skip.search(text)

    # Fallback: buscar en los logs si alguno salió NA
    if (not bcer or not bwer or not skip) and _LOGS:
        for block in reversed(_LOGS):
            # Solo mirar bloques con alguna palabra clave
            if "BCER" not in block and "BWER" not in block and "skip" not in block.lower():
                continue

            if not bcer:
                bcer = _rx_bcer.search(block)
            if not bwer:
                bwer = _rx_bwer.search(block)
            if not skip:
                skip = _rx_skip.search(block)

            if bcer and bwer and skip:
                break

    return {
        "BCER": bcer.group(1) if bcer else "NA",
        "BWER": bwer.group(1) if bwer else "NA",
        "skip-ratio": (skip.group(2) if skip and skip.lastindex else "NA")
    }


def _write_estadistica_result(var_1, var_2, itera, last_line, cant_a=0, tiem="0"):
    try:
        os.makedirs(ESTAD_DIR, exist_ok=True)
        path = os.path.join(ESTAD_DIR, "result")
        m = _parse_metrics(last_line or "")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Formato de línea:
        # tipo=..., psm=..., itera=..., BCER=..., BWER=..., skip-ratio=...,
        # cant_arch=..., tiempo=..., fecha=...
        line = (
            f"tipo={var_1}, psm={var_2}, itera={itera}, "
            f"BCER={m['BCER']}, BWER={m['BWER']}, skip-ratio={m['skip-ratio']}, "
            f"cant_arch={cant_a}, tiempo={tiem}, fecha={now}\n"
        )

        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        _append_log(f"[WARN] No se pudo escribir {ESTAD_DIR}\\result: {e}\n")

# =========================
#   EJECUCIÓN SELECCIONADA
# =========================
# === Reemplazar COMPLETO en entrenar.py ===
def execute_selected(selected_steps, var_0, var_1, var_2=None, itera=None):
    """
    Ejecuta los pasos seleccionados SIN exigir que exista static/images/{var_0}.tif/.tiff.
    - Mantiene _RUNNING/_PROGRESS para la barra de progreso.
    - Registra logs de cada comando.
    - Al finalizar, intenta escribir métricas en static/estadistica/result
      (si _LAST_TRAIN_LINE contiene BCER/BWER/skip-ratio), además de:
        * cant_arch = cantidad de archivos filtrados por nom_arch[:10]
        * tiempo = duración total del proceso en segundos
    """
    global _LAST_TRAIN_LINE
    _LAST_TRAIN_LINE = ""  # limpiar rastro previo

    # Medir tiempo total del proceso
    start_dt = datetime.now()

    # Cantidad de archivos filtrados en static/images según nom_arch[:10]
    cant_a = _contar_archivos_filtrados(var_0)

    # Resolver valores efectivos
    psm_effective   = (var_2   or _ULTIMO_VAR_2 or "6")
    itera_effective = (itera   or _ULTIMO_ITERA or "400")

    # Filtrar a los que existan en COMMANDS, pero NO validar imagen
    steps = [s for s in selected_steps if s in COMMANDS]
    if not steps:
        _append_log("⚠️ AVISO: No se recibieron pasos válidos para ejecutar.\n")
        return

    total = max(1, len(steps))
    _set_running(True)
    _set_progress(1)

    try:
        for idx, s in enumerate(steps, start=1):
            _run_cmd(s, var_0, var_1, psm_effective, itera_effective)
            _set_progress(int(100 * idx / total))

        # Actualizar resultado de prueba (si se generó)
        _refresh_final_result()

        # Asegurar traineddata en tessdata\ y espejo en tessdata_\
        _ensure_traineddata_and_copy_to_tessdata_underscore(var_1)

        # Respaldar/actualizar {var_0}.box en tessdata_  (si existiese)
        _maybe_backup_box_to_tessdata_underscore(var_0)

        # Calcular tiempo total (en segundos con 3 decimales)
        elapsed = datetime.now() - start_dt
        tiem_str = f"{elapsed.total_seconds():.3f}"

        # Escribir métricas (si las hubiera) + cant_arch + tiempo
        _write_estadistica_result(
            var_1,
            psm_effective,
            itera_effective,
            _LAST_TRAIN_LINE,
            cant_a=cant_a,
            tiem=tiem_str,
        )

    finally:
        _set_progress(100)
        _set_running(False)

# =========================
#   STREAMING DE IMAGEN
# =========================
def stream_image_tif(var_0):
    """
    Devuelve la imagen .tif/.tiff asociada a var_0.
    Primero busca en static/uploads y luego en static/images.
    """
    # posibles rutas en orden de prioridad
    candidates = [
        os.path.join(UPLOAD_DIR, f"{var_0}.tif"),
        os.path.join(UPLOAD_DIR, f"{var_0}.tiff"),
        os.path.join(IMAGES_DIR, f"{var_0}.tif"),
        os.path.join(IMAGES_DIR, f"{var_0}.tiff"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return send_file(path, mimetype="image/tiff")

    abort(404)


def stream_image_png(var_0):
    """
    Convierte la imagen .tif/.tiff asociada a var_0 a PNG y la envía.
    Primero busca en static/uploads y luego en static/images.
    """
    # buscar el TIF/TIFF original
    tif_candidates = [
        os.path.join(UPLOAD_DIR, f"{var_0}.tif"),
        os.path.join(UPLOAD_DIR, f"{var_0}.tiff"),
        os.path.join(IMAGES_DIR, f"{var_0}.tif"),
        os.path.join(IMAGES_DIR, f"{var_0}.tiff"),
    ]

    tif = None
    for path in tif_candidates:
        if os.path.exists(path):
            tif = path
            break

    if not tif:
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
    global _ULTIMO_VAR_0, _ULTIMO_VAR_1, _ULTIMO_VAR_2, _ULTIMO_ITERA, _LOGS, _FINAL_RESULT, _LAST_TRAIN_LINE, _RUNNING, _PROGRESS
    _ULTIMO_VAR_0 = ""
    _ULTIMO_VAR_1 = ""
    _ULTIMO_VAR_2 = "6"
    _ULTIMO_ITERA = "400"
    _LOGS = []
    _FINAL_RESULT = []
    _LAST_TRAIN_LINE = ""
    _RUNNING = False
    _PROGRESS = 0

# =========================
#   VISTA PRINCIPAL
# =========================
def entrenar(app_data=None):
    """Renderiza la página contenedora con los 6 iframes."""
    return render_template("entrenar.html", app_data=app_data)
