# -*- coding: utf-8 -*-
"""
proceso_vol.py (sin CSS)
- Previews PNG en static/temp/{base}_orig.png para cada .tif de static/descarga
- Descarga PDF, divide y numera {img}_{seq:04d}.tif donde seq = ult 4 dígitos de ((pg1*2-1)+10000)
- Flujo de borrado: elimina todos los archivos en static\\descarga, static\\entrena, static\\evalua, static\\temp
- "Procesar todos": si arch == "__ALL__", procesa en lote todas las .tif de static\\descarga
"""

import os
import glob
import shutil
import numpy as np
import cv2
from PIL import Image
import pytesseract

from descargar import descargar as descargar_impl
from dividir import dividir as dividir_impl

import utils
import post_pnorv_1
import palabr_clave

DIR_DESCARGA = r"static\descarga"
DIR_TEMP     = r"static\temp"
DIR_MEJOR    = r"static\mejor"
DIR_TESSDATA = r"tessdata"
DIR_ENTRENA  = r"static\entrena"
DIR_EVALUA   = r"static\evalua"
# === NUEVO: carpeta de destino para copias tras descargar ===
DIR_UPLOADS  = r"static\uploads"

DEFAULT_STALL_TIMEOUT = 25
DEFAULT_TIMEOUT_TOTAL = 1200


# ---------- Utilitarios ----------

def _to_int_or_none(x):
    try:
        s = str(x).strip()
        if s == "":
            return None
        return int(s)
    except Exception:
        return None

def _listar_modelos():
    stems = []
    for f in sorted(glob.glob(os.path.join(DIR_MEJOR, "*"))):
        if os.path.isfile(f):
            base = os.path.basename(f)
            stem, _ = os.path.splitext(base)
            if stem and stem not in stems:
                stems.append(stem)
    return stems

def _listar_traineddata():
    files = sorted(glob.glob(os.path.join(DIR_TESSDATA, "*.traineddata")))
    return [os.path.basename(f) for f in files]

def _listar_descargas():
    files = sorted(glob.glob(os.path.join(DIR_DESCARGA, "*.tif")))
    return [os.path.basename(f) for f in files]

def _descargas_textarea_content():
    lst = _listar_descargas()
    return "\n".join(lst) if lst else "(sin archivos)"

def _save_preview_png(src_path, out_rel_under_static):
    out_abs = os.path.join("static", out_rel_under_static)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    try:
        im = Image.open(src_path)
        if im.mode not in ("L", "RGB", "RGBA"):
            im = im.convert("L")
        im.save(out_abs, format="PNG", optimize=True)
    except Exception:
        arr = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            arr = np.full((200, 200), 240, np.uint8)
        cv2.imwrite(out_abs, arr)
    return out_rel_under_static

def _leer_texto(path):
    if not path or not os.path.exists(path):
        return ""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except Exception:
            continue
    try:
        with open(path, "r") as f:
            return f.read()
    except Exception:
        return ""

def _escribir_texto(path, contenido):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("" if contenido is None else str(contenido))

def _safe_remove(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass

# === NUEVO: copiar .tif de descarga a uploads si no existen ===
def _copy_descargas_to_uploads_if_missing():
    """
    Copia todos los .tif de static\\descarga a static\\uploads
    únicamente si no existen aún en uploads (no sobrescribe).
    """
    try:
        os.makedirs(DIR_UPLOADS, exist_ok=True)
        for src in glob.glob(os.path.join(DIR_DESCARGA, "*.tif")):
            dst = os.path.join(DIR_UPLOADS, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
    except Exception:
        # Evitar romper flujo principal por un problema de copia
        pass


# ---------- Previews ----------

def _ensure_previews_for_descargas():
    os.makedirs(DIR_TEMP, exist_ok=True)
    for tif_abs in sorted(glob.glob(os.path.join(DIR_DESCARGA, "*.tif"))):
        base = os.path.splitext(os.path.basename(tif_abs))[0]
        rel_png = f"temp/{base}_orig.png"
        abs_png = os.path.join("static", rel_png)
        if not os.path.exists(abs_png) or os.path.getsize(abs_png) == 0:
            _save_preview_png(tif_abs, rel_png)


# ---------- Estado inicial ----------

def estado_inicial(mensaje="", reset=False, show_descargas_box=False):
    _ensure_previews_for_descargas()
    return {
        "mensaje": mensaje,
        "procesado": False,
        "modelos": _listar_modelos(),
        "entrenas": _listar_traineddata(),
        "archivos_descarga": _listar_descargas(),
        "seleccion_actual": "",
        "frame3_img_rel": None,
        "frame4_img_rel": None,
        "frame5_txt": "",
        "frame6_txt": "",
        "frame7_txt": "",
        "show_descargas_box": show_descargas_box,
        "descargas_text": _descargas_textarea_content()
    }


# ---------- Borrado de archivos ----------

def _delete_all_files_in_dir(dir_path):
    """
    Elimina SOLO archivos (no subcarpetas) en dir_path.
    Devuelve cantidad de archivos eliminados.
    """
    try:
        os.makedirs(dir_path, exist_ok=True)
        cnt = 0
        for name in os.listdir(dir_path):
            p = os.path.join(dir_path, name)
            if os.path.isfile(p):
                try:
                    os.remove(p)
                    cnt += 1
                except Exception:
                    pass
        return cnt
    except Exception:
        return 0

def flujo_eliminar():
    """
    Elimina todos los archivos en:
      - static\\descarga
      - static\\evalua
      - static\\entrena
      - static\\temp
    y retorna el contexto actualizado.
    """
    c_desc = _delete_all_files_in_dir(DIR_DESCARGA)
    c_eval = _delete_all_files_in_dir(DIR_EVALUA)
    c_ent  = _delete_all_files_in_dir(DIR_ENTRENA)
    c_temp = _delete_all_files_in_dir(DIR_TEMP)

    _ensure_previews_for_descargas()

    msg = (f"Eliminados: descarga={c_desc}, evalua={c_eval}, "
           f"entrena={c_ent}, temp={c_temp}.")
    return estado_inicial(mensaje=msg, show_descargas_box=True)


# ---------- Descargar + dividir ----------

def run_descargar_y_dividir(nombre_img, url, pg1, pg2):
    os.makedirs(DIR_DESCARGA, exist_ok=True)
    nombre_img = (nombre_img or "img").strip()

    pg1_i = _to_int_or_none(pg1)
    pg2_i = _to_int_or_none(pg2)
    if pg1_i is None:
        pg1_i = 1
    if pg2_i is None:
        pg2_i = pg1_i

    # Numeración requerida
    num_calc_raw = (pg1_i * 2 - 1) + 10000
    start_seq = int(str(num_calc_raw)[-4:])  # 0001..9999
    nombre_base = f"{nombre_img}_{start_seq:04d}"

    try:
        descargar_impl(
            nombre_base, url, pg1_i, pg2_i,
            stall_timeout=DEFAULT_STALL_TIMEOUT,
            timeout_total=DEFAULT_TIMEOUT_TOTAL
        )
    except TypeError as e:
        if "unexpected keyword argument" in str(e):
            descargar_impl(nombre_base, url, pg1_i, pg2_i)
        else:
            raise

    dividir_impl(nombre_base, start_seq=start_seq)

    # Previews para nuevas descargas
    _ensure_previews_for_descargas()

    # === NUEVO: tras descargar/dividir, copiar a uploads si aún no existen ===
    _copy_descargas_to_uploads_if_missing()


# ---------- Núcleo de procesamiento por imagen ----------

def _procesar_uno(modelo, entrena, arch, ppr, pcl, qplb_int):
    """
    Procesa una imagen .tif específica:
      - Aplica modelo (utils.<modelo>) -> guarda static/temp/{base}1.tif y su preview PNG
      - OCR con traineddata -> static/temp/{base}1.txt
      - ppr: post_pnorv_1.palabr
      - pcl: palabr_clave.palabr_c
    """
    ruta_arch = os.path.join(DIR_DESCARGA, arch)
    base = os.path.splitext(os.path.basename(arch))[0]

    # Previews original y de modelo
    _save_preview_png(ruta_arch, f"temp/{base}_orig.png")

    salida_modelo_tif = _aplicar_modelo(modelo or "modelo_identidad", ruta_arch, base)
    _save_preview_png(salida_modelo_tif, f"temp/{base}1.png")

    # OCR
    _ocr_con_traineddata(entrena, base)

    # Post-proceso opcional
    if ppr:
        try:
            _ppr_generar_txt2(base)
        except FileNotFoundError:
            pass

    # Palabra-clave opcional
    if pcl:
        try:
            _pcl_generar_txt3(base, qplb_int)
        except FileNotFoundError:
            pass


# ---------- Flujo principal (uno o todos) ----------

def flujo_procesar(modelo, entrena, arch, ppr, pcl, qplb):
    """
    - Si arch == "__ALL__", procesa todas las .tif en static\\descarga.
    - Si arch es un nombre concreto .tif, procesa solo esa.
    """
    # Normaliza qplb
    try:
        qplb_int = int(qplb or "3")
    except Exception:
        qplb_int = 3

    # "Procesar todos"
    if arch in ("__ALL__", "*", "ALL", "__all__"):
        archivos = _listar_descargas()
        total = 0
        for a in archivos:
            try:
                _procesar_uno(modelo, entrena, a, ppr, pcl, qplb_int)
                total += 1
            except Exception:
                # Continúa con las demás aunque una falle
                continue

        ctx = estado_inicial(
            mensaje=f"Procesar todos: {total} archivo(s) procesado(s).",
            show_descargas_box=True
        )
        ctx["procesado"] = True
        # No fijamos seleccion_actual para que el usuario elija y se actualicen
        return ctx

    # ----- Procesamiento de UNA imagen (flujo original) -----
    ctx = estado_inicial()
    if not arch:
        ctx["mensaje"] = "Seleccione una imagen en 'Seleccione imagen'."
        return ctx

    # Procesa esa imagen
    _procesar_uno(modelo, entrena, arch, ppr, pcl, qplb_int)

    # Construye contexto para mostrar esa selección
    base = os.path.splitext(os.path.basename(arch))[0]
    frame3_rel = f"temp/{base}_orig.png"
    frame4_rel = f"temp/{base}1.png"

    ctx.update({
        "procesado": True,
        "mensaje": "Procesamiento completado.",
        "modelos": _listar_modelos(),
        "entrenas": _listar_traineddata(),
        "archivos_descarga": _listar_descargas(),
        "seleccion_actual": arch,
        "frame3_img_rel": frame3_rel,
        "frame4_img_rel": frame4_rel,
        "show_descargas_box": True,
        "descargas_text": _descargas_textarea_content(),
        "frame5_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}1.txt")),
        "frame6_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}2.txt")),
        "frame7_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}3.txt")),
    })
    return ctx


# ---------- Aplicar modelo ----------

def _aplicar_modelo(modelo_nombre, ruta_entrada_tif, base_nombre):
    os.makedirs(DIR_TEMP, exist_ok=True)
    salida_tif = os.path.join(DIR_TEMP, f"{base_nombre}1.tif")

    fn = getattr(utils, modelo_nombre, None)
    if not callable(fn):
        shutil.copyfile(ruta_entrada_tif, salida_tif)
        return salida_tif

    def _save_result_to_tif(res, out_path):
        if isinstance(res, tuple) and len(res) > 0:
            res = res[0]
        if isinstance(res, np.ndarray):
            arr = res
            if arr.dtype == np.bool_:
                arr = (arr.astype(np.uint8) * 255)
            elif arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                Image.fromarray(arr, mode="L").save(out_path, compression="tiff_deflate")
            elif arr.ndim == 3 and arr.shape[2] in (3, 4):
                if arr.shape[2] == 3:
                    arr_rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    Image.fromarray(arr_rgb, mode="RGB").save(out_path, compression="tiff_deflate")
                else:
                    arr_rgba = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
                    Image.fromarray(arr_rgba, mode="RGBA").save(out_path, compression="tiff_deflate")
            else:
                Image.fromarray(arr.squeeze().astype(np.uint8), mode="L").save(out_path, compression="tiff_deflate")
            return True
        if isinstance(res, Image.Image):
            res.save(out_path, compression="tiff_deflate")
            return True
        if isinstance(res, str) and os.path.exists(res):
            shutil.copyfile(res, out_path)
            return True
        return False

    # (1) fn(in_path, out_path)
    try:
        fn(ruta_entrada_tif, salida_tif)
        if os.path.exists(salida_tif) and os.path.getsize(salida_tif) > 0:
            return salida_tif
    except TypeError:
        pass
    # (2) fn(ndarray)
    try:
        arr_bgr = cv2.imread(ruta_entrada_tif, cv2.IMREAD_UNCHANGED)
        if arr_bgr is None:
            arr_bgr = np.array(Image.open(ruta_entrada_tif).convert("L"))
        res = fn(arr_bgr)
        if _save_result_to_tif(res, salida_tif):
            return salida_tif
    except Exception:
        pass
    # (3) fn(in_path)
    try:
        res = fn(ruta_entrada_tif)
        if _save_result_to_tif(res, salida_tif):
            return salida_tif
    except Exception:
        pass

    if not (os.path.exists(salida_tif) and os.path.getsize(salida_tif) > 0):
        shutil.copyfile(ruta_entrada_tif, salida_tif)
    return salida_tif


# ---------- OCR y post ----------

def _ocr_con_traineddata(trained_filename, base_nombre):
    lang = os.path.splitext(trained_filename)[0] if trained_filename else "spa"
    tif_path = os.path.join(DIR_TEMP, f"{base_nombre}1.tif")
    txt_path = os.path.join(DIR_TEMP, f"{base_nombre}1.txt")
    os.environ["TESSDATA_PREFIX"] = os.path.abspath(DIR_TESSDATA)
    texto = pytesseract.image_to_string(Image.open(tif_path), lang=lang)
    _escribir_texto(txt_path, texto)
    return txt_path

def _ppr_generar_txt2(base_nombre):
    src_stage1 = os.path.join(DIR_TEMP, f"{base_nombre}1.txt")
    tmp_base   = f"__tmp_ppr__{base_nombre}"
    tmp_in     = os.path.join(DIR_TEMP, f"{tmp_base}.txt")
    out_stage2 = os.path.join(DIR_TEMP, f"{base_nombre}2.txt")

    shutil.copyfile(src_stage1, tmp_in)
    texto2 = post_pnorv_1.palabr(DIR_TEMP + os.sep, tmp_base)
    _escribir_texto(out_stage2, texto2)
    _safe_remove(tmp_in)
    _safe_remove(os.path.join(DIR_TEMP, f"{tmp_base}1.txt"))
    return out_stage2

def _pcl_generar_txt3(base_nombre, qplb_int):
    in_stage1  = os.path.join(DIR_TEMP, f"{base_nombre}1.txt")
    in_stage2  = os.path.join(DIR_TEMP, f"{base_nombre}2.txt")
    out_stage3 = os.path.join(DIR_TEMP, f"{base_nombre}3.txt")

    if not os.path.exists(in_stage2):
        shutil.copyfile(in_stage1, in_stage2)

    tmp_base = f"__tmp_pcl__{base_nombre}"
    tmp_in1  = os.path.join(DIR_TEMP, f"{tmp_base}1.txt")
    shutil.copyfile(in_stage2, tmp_in1)

    keywords, avl_keywords, year, sender, receiver = palabr_clave.palabr_c(
        DIR_TEMP + os.sep, tmp_base, qplb_int
    )

    lines = []
    lines.append("PALABRAS CLAVE (TF-IDF):")
    lines.append(", ".join(keywords) if keywords else "(sin datos)")
    lines.append("")
    lines.append("AVL PRE-ORDER:")
    lines.append(", ".join(avl_keywords) if avl_keywords else "(sin datos)")
    lines.append("")
    lines.append(f"AÑO DETECTADO: {year if year else '(ninguno)'}")
    lines.append("")
    lines.append("REMITENTE(S): " + (", ".join(sender) if sender else "(ninguno)"))
    lines.append("DESTINATARIO(S): " + (", ".join(receiver) if receiver else "(ninguno)"))
    texto3 = "\n".join(lines)

    _escribir_texto(out_stage3, texto3)
    _safe_remove(tmp_in1)
    return texto3
