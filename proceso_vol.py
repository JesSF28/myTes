# -*- coding: utf-8 -*-
"""
proceso_vol.py (sin CSS)
- Previews PNG en static/temp/{base}_orig.png para cada .tif de static/descarga
- Descarga PDF, divide y numera {img}_{seq:04d}.tif donde seq = ult 4 dígitos de ((pg1*2-1)+10000)
- Flujo de borrado: elimina todos los archivos en static\\descarga, static\\entrena, static\\evalua, static\\temp
- "Procesar todos": si arch == "__ALL__", procesa en lote todas las .tif de static\\descarga

Extensiones:
1) Combo 'arch' lista los nombres base de static\\descarga\\*.tif y marca:
   - '+' si existe static\\imagespe\\{base}3.txt (o static\\imagespe\\L{base}3.txt)
   - '#' si existen static\\imagesp\\L{base}_??.gt.* (GT por líneas)
2) Botón "Calc Similitud" calcula:
   - cad1 = static\\temp\\{base}1.txt
   - cad2 = static\\imagespe\\{base}3.txt (o L{base}3.txt) si existe; si no, concat de static\\imagesp\\L{base}_??.gt.txt
   - si ppr=True y existe static\\temp\\{base}2.txt: cad3 vs cad2
3) Frame 8 muestra cad2 (texto base usado en la similitud).

Extensión adicional:
- Graba en static\\estadistica\\result2:
    modelo, trained, imagen, s1_c, s1_r, s2_c, p1_c, p2_c
  donde:
    s1_c = cant1 (Simil1 OCR)
    s1_r = cant2 (Refer)
    s2_c = coinc_w (Simil2 OCR)
    p1_c = cant3 (Simil1 Post)
    p2_c = coinc_w2 (Simil2 Post)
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

# Para similitud
import similitud       # calcular_similitud(...)
import similitud2      # calcular_similitud2(...)

from typing import Dict
import re

# --- Directorios ---
DIR_DESCARGA    = r"static\descarga"
DIR_TEMP        = r"static\temp"
DIR_MEJOR       = r"static\mejor"
DIR_TESSDATA    = r"tessdata"
DIR_ENTRENA     = r"static\entrena"
DIR_EVALUA      = r"static\evalua"
DIR_UPLOADS     = r"static\uploads"
DIR_IMAGESP     = r"static\imagesp"      # GT por líneas L{base}_??.gt.*
DIR_IMAGESPE    = r"static\imagespe"     # texto base alternativo {base}3.txt o L{base}3.txt
DIR_ESTADISTICA = r"static\estadistica"  # NUEVO: estadística de similitudes

DEFAULT_STALL_TIMEOUT = 25
DEFAULT_TIMEOUT_TOTAL = 1200

_word_rx = re.compile(r"\w+", flags=re.UNICODE)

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


def _bases_descarga():
    """Devuelve lista de nombres base (sin extensión) de static\\descarga\\*.tif"""
    files = sorted(glob.glob(os.path.join(DIR_DESCARGA, "*.tif")))
    return [os.path.splitext(os.path.basename(f))[0] for f in files]


def _descargas_textarea_content():
    files = sorted(glob.glob(os.path.join(DIR_DESCARGA, "*.tif")))
    return "\n".join(os.path.basename(f) for f in files) if files else "(sin archivos)"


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


def _copy_descargas_to_uploads_if_missing():
    try:
        os.makedirs(DIR_UPLOADS, exist_ok=True)
        for src in glob.glob(os.path.join(DIR_DESCARGA, "*.tif")):
            dst = os.path.join(DIR_UPLOADS, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
    except Exception:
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

# ---------- Listado para combo 'arch' ----------

def _listar_descargas_display():
    """
    Devuelve la lista para poblar el combo 'arch':
      - nombre base (sin extensión)
      - si existe static\\imagespe\\{base}3.txt o static\\imagespe\\L{base}3.txt -> añade '+'
      - si existen archivos en static\\imagesp\\L{base}_??.gt.* -> añade '#'
    """
    bases = _bases_descarga()
    out = []
    for base in bases:
        label = base

        # ¿Existe texto base alternativo en imagespe?
        alt1 = os.path.join(DIR_IMAGESPE, f"{base}3.txt")
        alt2 = os.path.join(DIR_IMAGESPE, f"L{base}3.txt")
        if os.path.isfile(alt1) or os.path.isfile(alt2):
            label += "+"

        # ¿Existen GT en imagesp?
        patron_gt = os.path.join(DIR_IMAGESP, f"L{base}_??.gt.*")
        if glob.glob(patron_gt):
            label += "#"

        out.append(label)
    return out

# ---------- Estado inicial ----------

def estado_inicial(mensaje="", reset=False, show_descargas_box=False):
    _ensure_previews_for_descargas()
    return {
        "mensaje": mensaje,
        "procesado": False,
        "modelos": _listar_modelos(),
        "entrenas": _listar_traineddata(),
        "archivos_descarga": _listar_descargas_display(),
        "seleccion_actual": "",
        "frame3_img_rel": None,
        "frame4_img_rel": None,
        "frame5_txt": "",
        "frame6_txt": "",
        "frame7_txt": "",
        "frame8_txt": "",
        "modelo_actual": "",
        "entrena_actual": "",
        "show_descargas_box": show_descargas_box,
        "descargas_text": _descargas_textarea_content()
    }

# ---------- Borrado de archivos ----------

def _delete_all_files_in_dir(dir_path):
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
    num_calc_raw = (pg1_i * 2 - 1) + 10000
    start_seq = int(str(num_calc_raw)[-4:])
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
    _ensure_previews_for_descargas()
    _copy_descargas_to_uploads_if_missing()

# ---------- Núcleo de procesamiento por imagen ----------

def _procesar_uno(modelo, entrena, arch, ppr, pcl, qplb_int):
    ruta_arch = os.path.join(DIR_DESCARGA, arch)
    base = os.path.splitext(os.path.basename(arch))[0]
    _save_preview_png(ruta_arch, f"temp/{base}_orig.png")
    salida_modelo_tif = _aplicar_modelo(modelo or "modelo_identidad", ruta_arch, base)
    _save_preview_png(salida_modelo_tif, f"temp/{base}1.png")
    _ocr_con_traineddata(entrena, base)
    if ppr:
        try:
            _ppr_generar_txt2(base)
        except FileNotFoundError:
            pass
    if pcl:
        try:
            _pcl_generar_txt3(base, qplb_int)
        except FileNotFoundError:
            pass

# ---------- Normalización de selección y flujo principal ----------

def _normalize_selected_arch(arch_value: str) -> str:
    """
    Convierte el valor del combo (p.ej. 'MiPagina#', 'MiPagina+', 'MiPagina+#', 'MiPagina.tif')
    al nombre de archivo en descarga con extensión .tif (p.ej. 'MiPagina.tif').
    """
    if not arch_value:
        return ""
    s = arch_value.strip()
    # Eliminar marcadores '+' y '#'
    s = s.replace("#", "").replace("+", "")
    low = s.lower()
    if low.endswith(".tif") or low.endswith(".tiff"):
        return os.path.basename(s)
    return f"{s}.tif"


def flujo_procesar(modelo, entrena, arch, ppr, pcl, qplb):
    """
    Procesa:
      - Una imagen seleccionada en 'arch' (valor del combo, puede terminar en '+', '#', '+#')
      - O todas las imágenes si arch == '__ALL__', '*', 'ALL', '__all__'

    Devuelve siempre un dict 'ctx' para render_template("lote.html", **ctx).
    """
    ctx = estado_inicial()

    try:
        qplb_int = int(qplb or "3")
    except Exception:
        qplb_int = 3

    # ---- Procesar todos ----
    if arch in ("__ALL__", "*", "ALL", "__all__"):
        bases = _bases_descarga()
        total = 0
        for b in bases:
            try:
                _procesar_uno(modelo, entrena, f"{b}.tif", ppr, pcl, qplb_int)
                total += 1
            except Exception:
                continue

        ctx = estado_inicial(
            mensaje=f"Procesar todos: {total} archivo(s) procesado(s).",
            show_descargas_box=True
        )
        ctx["procesado"]      = True
        ctx["modelo_actual"]  = modelo or ""
        ctx["entrena_actual"] = entrena or ""
        return ctx

    # ---- Sin selección ----
    if not arch:
        ctx["mensaje"] = "Seleccione una imagen en 'Seleccione imagen'."
        return ctx

    arch_norm = _normalize_selected_arch(arch)
    if not arch_norm or not os.path.exists(os.path.join(DIR_DESCARGA, arch_norm)):
        ctx["mensaje"] = f"No existe el archivo: {arch_norm}"
        return ctx

    # ---- Procesar una sola imagen ----
    _procesar_uno(modelo, entrena, arch_norm, ppr, pcl, qplb_int)

    base = os.path.splitext(os.path.basename(arch_norm))[0]
    frame3_rel = f"temp/{base}_orig.png"
    frame4_rel = f"temp/{base}1.png"

    # cad2: primero texto base en imagespe, luego GT concatenado si no existe
    cad2 = _cad2_from_imagespe_or_gt(base)

    ctx.update({
        "procesado": True,
        "mensaje": "Procesamiento completado.",
        "modelos": _listar_modelos(),
        "entrenas": _listar_traineddata(),
        "archivos_descarga": _listar_descargas_display(),
        "seleccion_actual": arch,
        "frame3_img_rel": frame3_rel,
        "frame4_img_rel": frame4_rel,
        "show_descargas_box": True,
        "descargas_text": _descargas_textarea_content(),
        "frame5_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}1.txt")),
        "frame6_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}2.txt")),
        "frame7_txt": _leer_texto(os.path.join(DIR_TEMP, f"{base}3.txt")),
        "frame8_txt": cad2 or "",
        "modelo_actual": modelo or "",
        "entrena_actual": entrena or "",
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

    try:
        fn(ruta_entrada_tif, salida_tif)
        if os.path.exists(salida_tif) and os.path.getsize(salida_tif) > 0:
            return salida_tif
    except TypeError:
        pass
    try:
        arr_bgr = cv2.imread(ruta_entrada_tif, cv2.IMREAD_UNCHANGED)
        if arr_bgr is None:
            arr_bgr = np.array(Image.open(ruta_entrada_tif).convert("L"))
        res = fn(arr_bgr)
        if _save_result_to_tif(res, salida_tif):
            return salida_tif
    except Exception:
        pass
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

# ---------- Texto base (GT / imagespe) ----------

def _concat_imagesp_gt(base: str) -> str:
    """Concatena el contenido de static\\imagesp\\L{base}_??.gt.txt en una sola cadena."""
    patron_gt = os.path.join(DIR_IMAGESP, f"L{base}_??.gt.txt")
    gt_files = sorted(glob.glob(patron_gt))
    if not gt_files:
        return ""
    return "\n".join(_leer_texto(p) for p in gt_files)


def _cad2_from_imagespe_or_gt(base: str) -> str:
    """
    Si existe static\\imagespe\\{base}3.txt o static\\imagespe\\L{base}3.txt,
    devuelve ese contenido como cad2.
    En caso contrario, concatena GT desde static\\imagesp\\L{base}_??.gt.txt.
    """
    alt1 = os.path.join(DIR_IMAGESPE, f"{base}3.txt")
    alt2 = os.path.join(DIR_IMAGESPE, f"L{base}3.txt")
    if os.path.isfile(alt1):
        return _leer_texto(alt1)
    if os.path.isfile(alt2):
        return _leer_texto(alt2)
    return _concat_imagesp_gt(base)


def _write_temp_gt_for_sim(base: str, cad2: str) -> str:
    """
    Escribe la cadena 'cad2' en un .txt temporal para poder usar similitud.calcular_similitud
    con usar_txt=True. Devuelve la ruta del archivo .txt creado.
    """
    os.makedirs(DIR_TEMP, exist_ok=True)
    out_path = os.path.join(DIR_TEMP, f"__gt_imagesp__{base}.txt")
    _escribir_texto(out_path, cad2)
    return out_path

# ---------- Estadística en result2 ----------

def _append_stats_result2(modelo: str, entrena: str, imagen: str,
                          s1_c: int, s1_r: int, s2_c: int,
                          p1_c: int, p2_c: int) -> None:
    """
    Graba/añade una línea en static\\estadistica\\result2 con columnas:
      modelo  trained imagen  s1_c  s1_r  s2_c  p1_c  p2_c
    """
    try:
        os.makedirs(DIR_ESTADISTICA, exist_ok=True)
        path = os.path.join(DIR_ESTADISTICA, "result2")
        nuevo = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            if nuevo:
                f.write("modelo\ttrained\timagen\ts1_c\ts1_r\ts2_c\tp1_c\tp2_c\n")
            # valores (si vienen None, los forzamos a 0 o cadena vacía)
            modelo  = modelo or ""
            entrena = entrena or ""
            imagen  = imagen or ""
            s1_c = int(s1_c) if s1_c is not None else 0
            s1_r = int(s1_r) if s1_r is not None else 0
            s2_c = int(s2_c) if s2_c is not None else 0
            p1_c = int(p1_c) if p1_c is not None else 0
            p2_c = int(p2_c) if p2_c is not None else 0
            f.write(f"{modelo}\t{entrena}\t{imagen}\t{s1_c}\t{s1_r}\t{s2_c}\t{p1_c}\t{p2_c}\n")
    except Exception:
        # No hacer fallar el flujo por error de escritura
        pass

# ---------- Similitud (AJAX JSON) ----------

def calc_simil_json(arch_value: str,
                    ppr: bool = False,
                    modelo: str = "",
                    entrena: str = "") -> Dict:
    """
    Calcula similitud entre:
      - cad1: static\\temp\\{base}1.txt
      - cad3: static\\temp\\{base}2.txt (solo si ppr=True y existe)
      - cad2: static\\imagespe\\{base}3.txt o static\\imagespe\\L{base}3.txt si existe,
              en caso contrario concatenación de static\\imagesp\\L{base}_??.gt.txt.

    Además, graba en static\\estadistica\\result2 los valores:
      modelo, trained, imagen, s1_c, s1_r, s2_c, p1_c, p2_c.
    """
    if not arch_value:
        return {"ok": False, "error": "No se recibió selección."}

    # Ahora aceptamos que termine en '#' o en '+'
    last = arch_value[-1]
    if last not in ("#", "+"):
        return {
            "ok": False,
            "error": "La selección no contiene '+' ni '#'. No hay texto base para comparar."
        }

    # arch_value puede ser 'base#', 'base+', 'base+#'
    base = arch_value[:-1].strip()   # quitamos el último carácter ('#' o '+')
    # Por si quedara algún marcador interno, los eliminamos
    base = base.replace("+", "").replace("#", "")
    if not base:
        return {"ok": False, "error": "Selección inválida."}

    # cad2: primero imagespe, luego GT concatenado
    cad2 = _cad2_from_imagespe_or_gt(base)
    if not cad2:
        return {"ok": False, "error": f"No se encontró texto base ni en imagespe ni GT para: {base}"}

    gt_temp_path = _write_temp_gt_for_sim(base, cad2)

    # --- Similitud OCR vs cad2 (cad1) ---
    ruta_cad1 = os.path.join(DIR_TEMP, f"{base}1.txt")
    if not os.path.isfile(ruta_cad1):
        return {"ok": False, "error": f"No existe texto OCR: {ruta_cad1}. Procese la imagen antes de calcular similitud."}

    # 1) Bolsa de palabras (similitud.py)
    res1 = similitud.calcular_similitud(
        ruta_test1=ruta_cad1,
        ruta_test2=gt_temp_path,
        usar_txt=True
    )
    cant2 = int(res1.get("cant2", 0))     # referencia
    cant1 = int(res1.get("cant1", 0))     # coincidentes
    psim  = float(res1.get("psim", 0.0))  # %

    # 2) WER (similitud2.py)
    res2 = similitud2.calcular_similitud2(
        ruta_test1=ruta_cad1,
        ruta_test2=gt_temp_path,
        usar_txt=True,
        fuzzy_threshold=0.85
    )
    coinc_w = int(res2.get("coincidentes", 0))
    n_ref   = int(res2.get("n_ref", 0))
    psim_w  = float(res2.get("sim_por_wer", 0.0))
    wer_val = float(res2.get("wer", 0.0))
    expr_c  = res2.get("expr_coincidentes", "")
    expr_r  = res2.get("expr_referencia", "")

    out: Dict = {
        "ok": True,
        "base": base,
        "cant1": cant1,
        "cant2": cant2,
        "psim": psim,
        "wer": wer_val,
        "coinc_w": coinc_w,
        "n_ref": n_ref,
        "psim_w": psim_w,
        "expr_coincidentes": expr_c,
        "expr_referencia": expr_r,
    }

    # --- Similitud post-proceso (cad3 vs cad2), si ppr ---
    cant3_for_stats = None
    coinc_w2_for_stats = None

    if ppr:
        ruta_cad3 = os.path.join(DIR_TEMP, f"{base}2.txt")
        if os.path.isfile(ruta_cad3):
            res3 = similitud.calcular_similitud(
                ruta_test1=ruta_cad3,
                ruta_test2=gt_temp_path,
                usar_txt=True
            )
            res4 = similitud2.calcular_similitud2(
                ruta_test1=ruta_cad3,
                ruta_test2=gt_temp_path,
                usar_txt=True,
                fuzzy_threshold=0.85
            )
            cant3 = int(res3.get("cant1", 0))
            psim2 = float(res3.get("psim", 0.0))
            coinc_w2 = int(res4.get("coincidentes", 0))
            n_ref2   = int(res4.get("n_ref", 0))
            psim_w2  = float(res4.get("sim_por_wer", 0.0))
            wer2     = float(res4.get("wer", 0.0))

            out.update({
                "cant3": cant3,
                "psim2": psim2,
                "coinc_w2": coinc_w2,
                "n_ref2": n_ref2,
                "psim_w2": psim_w2,
                "wer2": wer2,
                "expr_coincidentes2": res4.get("expr_coincidentes", ""),
                "expr_referencia2": res4.get("expr_referencia", ""),
            })

            cant3_for_stats = cant3
            coinc_w2_for_stats = coinc_w2
        else:
            out.update({
                "cant3": None,
                "psim2": None,
                "coinc_w2": None,
                "n_ref2": None,
                "psim_w2": None,
                "wer2": None,
                "warn": f"No existe post-proceso: {ruta_cad3}"
            })

    # --- Grabación en result2 ---
    try:
        _append_stats_result2(
            modelo=modelo,
            entrena=entrena,
            imagen=arch_value,    # valor crudo del combo (con +/#)
            s1_c=cant1,
            s1_r=cant2,
            s2_c=coinc_w,
            p1_c=cant3_for_stats,
            p2_c=coinc_w2_for_stats
        )
    except Exception:
        # No romper si algo falla
        pass

    return out
