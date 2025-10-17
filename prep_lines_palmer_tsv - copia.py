# prep_lines_palmer_tsv.py
# -*- coding: utf-8 -*-
"""
Herramientas para:
- Subir imagen y convertir a .tif (uploads/)
- Ejecutar modelo utils.<nombre> y guardar resultado (imagesp/)
- Dividir líneas con Tesseract TSV (output imagest/)
- Editor de .gt.txt y traslado de tríos a images/
- Reprocesado desde ÚLTIMA imagesp/*.tif

Convención de nombres de línea:
  L{Nombre_imagen}_{nn}.box
  L{Nombre_imagen}_{nn}.gt.txt
  L{Nombre_imagen}_{nn}.tif

Para compatibilidad con app.py (que cuenta L{base}_????.tif),
por defecto usamos 4 dígitos. Cambia LINE_NUM_WIDTH=2 si quieres nn exacto.
"""

import os
import csv
import re
import io
import shutil
import subprocess
import importlib
from pathlib import Path
from typing import List, Tuple, Union, Dict, Any

import numpy as np
from PIL import Image
import cv2
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage

# === Configuración de formato de índice de línea ===
LINE_NUM_WIDTH = 2  # usa 4 para compatibilidad con app.py; cambia a 2 si quieres "??" exacto

def format_line_idx(i: int) -> str:
    """Devuelve el índice de línea con ceros a la izquierda según LINE_NUM_WIDTH."""
    return f"{i:0{LINE_NUM_WIDTH}d}"

ALLOWED_EXT = {".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
LAST_EDITED_MARK = ".last_edited_gt.txt"


# ---------------- Utils I/O ----------------
def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT

def read_image_with_dpi(path: str):
    im = Image.open(path)
    dpi = im.info.get("dpi", None)
    return im, dpi

def save_tiff_300dpi(pil_img: Image.Image, out_path: str):
    pil_img.save(out_path, format="TIFF", dpi=(300, 300), compression="tiff_deflate")

def scale_line_if_needed(line_img: Image.Image, min_height_px: int = 80) -> Image.Image:
    h = line_img.size[1]
    if h >= min_height_px:
        return line_img
    factor = max(1.0, float(min_height_px) / float(h))
    new_w = int(round(line_img.size[0] * factor))
    new_h = int(round(line_img.size[1] * factor))
    return line_img.resize((new_w, new_h), Image.BICUBIC)

def preprocess_gray(cv_bgr: np.ndarray) -> np.ndarray:
    if len(cv_bgr.shape) == 3:
        gray = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_bgr.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


# ---------------- Tesseract TSV (level=4=líneas) ----------------
def tesseract_exists() -> bool:
    return shutil.which("tesseract") is not None

def gen_tsv(infile: str, lang: str, psm: int, logbuf: List[str]) -> str:
    out_noext = str(Path(infile).with_suffix(""))
    tsv_path = out_noext + ".tsv"
    cmd = ["tesseract", infile, out_noext, "--psm", str(psm), "-l", lang, "tsv"]
    logbuf.append("[INFO] Ejecutando: " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    if not os.path.exists(tsv_path):
        raise RuntimeError("No se generó el TSV (revisa Tesseract/PSM/idioma).")
    return tsv_path

def parse_line_boxes_from_tsv(tsv_path: str, img_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
    H, W = img_shape
    boxes: List[Tuple[int, int, int, int]] = []
    with open(tsv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if row.get('level') == '4':
                try:
                    x = int(row['left']); y = int(row['top'])
                    w = int(row['width']); h = int(row['height'])
                except Exception:
                    continue
                if h < 10 or w < 30:
                    continue
                x1 = max(0, x - 2); y1 = max(0, y - 2)
                x2 = min(W, x + w + 2); y2 = min(H, y + h + 2)
                boxes.append((x1, y1, x2, y2))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


# ---------------- Nombres base ----------------
_UUID_SUFFIX_RE = re.compile(r"^(.*)_[0-9a-fA-F]{32}$")

def base_from_infile(infile: str) -> str:
    """
    Devuelve el stem SIN sufijos UUID. Ej:
      pagina_27f0...a21.tif -> pagina
      pagina.tif -> pagina
    """
    stem = Path(infile).stem
    m = _UUID_SUFFIX_RE.match(stem)
    return m.group(1) if m else stem


# ---------------- Pipeline de división de líneas ----------------
def process_page(infile: str, out_dir: str, lang: str, psm: int, min_line_px: int, logbuf: List[str]):
    """
    Lee la imagen de página y exporta, para cada línea detectada (TSV nivel 4), los archivos:
      L{base}_{nn}.tif
      L{base}_{nn}.gt.txt
      L{base}_{nn}.box
    """
    if not tesseract_exists():
        raise RuntimeError("Tesseract no está en PATH. Instálalo o agrega su carpeta al PATH.")
    ensure_dir(out_dir)

    pil_img, dpi = read_image_with_dpi(infile)
    logbuf.append(f"[INFO] Archivo: {infile}")
    logbuf.append(f"[INFO] DPI: {dpi if dpi else 'no especificado'}")

    cv_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray2 = preprocess_gray(cv_bgr)

    tsv_path = gen_tsv(infile, lang=lang, psm=psm, logbuf=logbuf)
    H, W = gray2.shape[:2]
    boxes = parse_line_boxes_from_tsv(tsv_path, img_shape=(H, W))
    logbuf.append(f"[INFO] Líneas detectadas (TSV level=4): {len(boxes)}")

    # Nombre base de la página (sin UUID)
    page_name = base_from_infile(infile)
    base_prefix = f"L{page_name}_"  # prefijo estándar

    for i, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        crop = gray2[y1:y2, x1:x2]
        pil_line = Image.fromarray(crop)
        pil_line = scale_line_if_needed(pil_line, min_height_px=min_line_px)

        idx = format_line_idx(i)  # "0001" (o "01" si LINE_NUM_WIDTH=2)
        stem = f"{base_prefix}{idx}"

        out_img = Path(out_dir) / f"{stem}.tif"
        out_gt  = Path(out_dir) / f"{stem}.gt.txt"
        out_box = Path(out_dir) / f"{stem}.box"

        # .tif (300 DPI)
        save_tiff_300dpi(pil_line, str(out_img))

        # .gt.txt (creado o preservado si ya existía)
        if out_gt.exists():
            full_text = out_gt.read_text(encoding="utf-8").strip()
        else:
            full_text = ""
            out_gt.write_text("", encoding="utf-8")

        # .box sintético alineado al tamaño de la línea (una caja cubriendo todo)
        w, h = pil_line.size
        with open(str(out_box), "w", encoding="utf-8") as f:
            f.write(f"{full_text}  0 0 {w} {h} 0\n")

    logbuf.append(f"[OK] Exportado en: {out_dir}")


# ---------------- Editor y archivos por base ----------------
def _marker_path(dir_path: str) -> Path:
    return Path(dir_path) / LAST_EDITED_MARK

def list_gt_files_for_base(dir_path: str, base_name: str) -> List[str]:
    out: List[str] = []
    p = Path(dir_path)
    if not p.exists():
        return out
    for pat in (f"L{base_name}_*.gt.txt", f"L{base_name}*.gt.txt"):
        out.extend([f.name for f in p.glob(pat) if f.is_file()])
    return sorted(set(out))

def get_last_edited(dir_path: str) -> str:
    mp = _marker_path(dir_path)
    if mp.exists():
        try:
            return mp.read_text(encoding="utf-8").strip()
        except Exception:
            return ""
    return ""

def set_last_edited(dir_path: str, basename: str):
    try:
        _marker_path(dir_path).write_text(basename, encoding="utf-8")
    except Exception:
        pass

def read_gt_text(dir_path: str, basename: str) -> str:
    path = Path(dir_path) / basename
    if path.is_file() and basename.endswith(".gt.txt"):
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return ""
    return ""

def editar_texto(dir_path: str, basename: str, new_text: str):
    path = Path(dir_path) / basename
    if not (path.is_file() and basename.endswith(".gt.txt")):
        raise ValueError("Archivo inválido.")
    path.write_text(new_text, encoding="utf-8")
    set_last_edited(dir_path, basename)

def clear_work_for_base(work_dir: str, base_name: str):
    p = Path(work_dir)
    if not p.exists():
        return
    for pat in (f"L{base_name}_*.*", f"L{base_name}*.*"):
        for f in p.glob(pat):
            try:
                f.unlink()
            except Exception:
                pass

def copy_matching_to_work(base_name: str, src_dir: str, work_dir: str):
    ensure_dir(work_dir)
    for pat in (f"L{base_name}_*.*", f"L{base_name}*.*"):
        for f in Path(src_dir).glob(pat):
            if f.is_file():
                shutil.copy2(str(f), str(Path(work_dir) / f.name))

def move_all_gt_for_base(work_dir: str, dst_dir: str, base_name: str) -> List[str]:
    ensure_dir(dst_dir)
    moved: List[str] = []
    for pat in (f"L{base_name}_*.gt.txt", f"L{base_name}*.gt.txt"):
        for f in Path(work_dir).glob(pat):
            if f.is_file():
                dst = Path(dst_dir) / f.name
                shutil.move(str(f), str(dst))
                moved.append(f.name)
    moved.sort()
    return moved

def default_selected_gt_for_base(work_dir: str, base_name: str):
    files = list_gt_files_for_base(work_dir, base_name)
    if not files:
        return "", []
    last = get_last_edited(work_dir)
    if last and last in files:
        return last, files
    return files[0], files

def exists_lines_for_base(images_dir: str, base_name: str) -> bool:
    return any(Path(images_dir).glob(f"L{base_name}_*.*")) or any(Path(images_dir).glob(f"L{base_name}*.*"))

def clear_dir(dir_path: str):
    p = Path(dir_path)
    if not p.exists():
        return
    for f in p.iterdir():
        try:
            if f.is_file():
                f.unlink()
        except Exception:
            pass

# ---- Verificar si hay algún trío L{base}_{nn} en images/ ----
def exists_line_triplets_for_base(images_dir: str, base_name: str) -> bool:
    """
    Devuelve True si existe AL MENOS un trío completo para alguna línea:
      L{base}_{nn}.gt.txt + L{base}_{nn}.box + L{base}_{nn}.tif (o .tiff)
    """
    if not base_name:
        return False
    p = Path(images_dir)
    for gt in p.glob(f"L{base_name}_*.gt.txt"):
        stem = gt.name[:-7]  # quitar ".gt.txt"
        box_ok = (p / (stem + ".box")).exists()
        tif_ok = any((p / (stem + ext)).exists() for ext in (".tif", ".tiff", ".TIF", ".TIFF"))
        if box_ok and tif_ok:
            return True
    return False


# ---------------- Modelos ----------------
def list_models_from_dir(models_dir: str = "mejor") -> List[str]:
    p = Path(models_dir)
    if not p.exists():
        return []
    names: List[str] = []
    for f in p.iterdir():
        if f.is_file() and not f.name.startswith("."):
            names.append(f.stem)
    names = sorted(list(dict.fromkeys(names)))
    return names

def default_selected_model(models_dir: str) -> str:
    opts = list_models_from_dir(models_dir)
    return opts[0] if opts else "Ninguno"


# ---------------- Subida y conversión a .tif ----------------
def save_upload_as_tif_no_uuid(file: FileStorage, upload_dir: str) -> str:
    """
    Guarda el archivo subido como {stem}.tif en upload_dir (sobrescribe si existe).
    Devuelve solo el nombre final (e.g., 'pagina.tif').
    """
    ensure_dir(upload_dir)
    original_name = secure_filename(file.filename)
    stem = Path(original_name).stem
    tmp_path = Path(upload_dir) / original_name
    file.save(str(tmp_path))

    if tmp_path.suffix.lower() == ".tif":
        final_path = Path(upload_dir) / f"{stem}.tif"
        if tmp_path.name != final_path.name:
            if final_path.exists():
                final_path.unlink()
            tmp_path.rename(final_path)
        return final_path.name

    with Image.open(str(tmp_path)) as im:
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGB")
        final_path = Path(upload_dir) / f"{stem}.tif"
        if final_path.exists():
            final_path.unlink()
        im.save(str(final_path), format="TIFF", compression="tiff_deflate", dpi=(300, 300))
    try:
        tmp_path.unlink(missing_ok=True)
    except Exception:
        pass
    return final_path.name


# ---------------- Mostrar TIFF como PNG ----------------
def tif_to_png_bytes(root_dir: str, fname: str) -> io.BytesIO:
    path = Path(root_dir) / fname
    if not path.exists():
        alt_map = {
            ".tif": [".tiff", ".TIF", ".TIFF"],
            ".tiff": [".tif", ".TIF", ".TIFF"],
            ".TIF": [".TIFF", ".tif", ".tiff"],
            ".TIFF": [".TIF", ".tif", ".tiff"],
        }
        ext = path.suffix
        for alt in alt_map.get(ext, []):
            test = path.with_suffix(alt)
            if test.exists():
                path = test
                break
    if not path.exists():
        raise FileNotFoundError(str(path))

    with Image.open(str(path)) as im:
        buf = io.BytesIO()
        try:
            im.seek(0)
        except Exception:
            pass
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGB")
        im.save(buf, format="PNG")
        buf.seek(0)
        return buf


# ---------------- Resolver imagen de línea de un .gt.txt ----------------
def line_image_name_for_gt(work_dir: str, gt_basename: str) -> str:
    if not gt_basename or not gt_basename.endswith(".gt.txt"):
        return ""
    stem = gt_basename[:-7]
    candidates = [stem + ext for ext in (".tif", ".tiff", ".TIF", ".TIFF")]
    p = Path(work_dir)
    for c in candidates:
        if (p / c).exists():
            return c
    return stem + ".tif"

def triplet_exists_for_gt(work_dir: str, gt_basename: str) -> bool:
    if not gt_basename or not gt_basename.endswith(".gt.txt"):
        return False
    p = Path(work_dir)
    gt_path = p / gt_basename
    if not gt_path.exists():
        return False
    stem = gt_basename[:-7]
    box_ok = (p / (stem + ".box")).exists()
    tif_ok = any((p / (stem + ext)).exists() for ext in (".tif", ".tiff", ".TIF", ".TIFF"))
    return box_ok and tif_ok


# ---------------- Mover tríos de imagest/ -> images/ ----------------
def move_all_triplets_for_base(work_dir: str, dst_dir: str, base_name: str) -> List[str]:
    ensure_dir(dst_dir)
    moved: List[str] = []
    p = Path(work_dir)
    for gt in sorted(p.glob(f"L{base_name}_*.gt.txt")):
        stem = gt.name[:-7]
        partners = [gt.name, stem + ".box", stem + ".tif", stem + ".tiff", stem + ".TIF", stem + ".TIFF"]
        for name in partners:
            src = p / name
            if src.exists() and src.is_file():
                dst = Path(dst_dir) / src.name
                shutil.copy2(str(src), str(dst))
                try:
                    src.unlink()
                except Exception:
                    pass
                moved.append(dst.name)
    return moved


# ---------------- Ejecutar modelo y guardar en {dir}/{stem}.tif ----------------
# --- NUEVO: resolver un "modelo" en forma de callable ---
def _resolve_model_callable(model_name: str):
    """
    Acepta:
      - "nombre_simple"   -> buscar en utils.<nombre_simple>
      - "mod.func"        -> importar "mod" y tomar "func"
      - alias cortos:
          prp1 -> prep_gvfc_balloon_1
          prp2 -> prep_gvfc_balloon_2
          prp4 -> prep_chan_vese_s_1
    """
    import importlib

    alias = {
        "prp1": "prep_gvfc_balloon_1",
        "prp2": "prep_gvfc_balloon_2",
        "prp4": "prep_chan_vese_s_1",
        "utils": "utils",
    }

    # Caso 1: viene como "mod.func"
    if "." in model_name:
        mod_part, func_part = model_name.split(".", 1)
        mod_name = alias.get(mod_part, mod_part)  # expandir alias si aplica
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            raise RuntimeError(f"No se pudo importar el módulo '{mod_name}' para '{model_name}': {e}")
        if not hasattr(mod, func_part):
            raise AttributeError(f"El módulo '{mod_name}' no contiene la función '{func_part}'.")
        return getattr(mod, func_part)

    # Caso 2: nombre simple -> primero utils.<nombre_simple>
    try:
        utils_mod = importlib.import_module("utils")
        if hasattr(utils_mod, model_name):
            return getattr(utils_mod, model_name)
    except Exception:
        pass

    # Caso 3: probar alias conocidos como módulo con el mismo nombre de función
    for short, full in alias.items():
        try:
            mod = importlib.import_module(full)
            if hasattr(mod, model_name):
                return getattr(mod, model_name)
        except Exception:
            continue

    raise AttributeError(f"No se encontró el procedimiento '{model_name}' en utils ni en módulos conocidos.")

# ---------------- Ejecutar modelo y guardar en {dir}/{stem}.tif ----------------
def run_model_and_save_to_images(model_name: str, input_tif_path: Union[str, Path],
                                 images_dir: str, out_stem: str) -> str:
    if not model_name:
        raise ValueError("Modelo no especificado.")

    # Resolver el callable (soporta 'prp2.preproc2', 'prep_gvfc_balloon_2.preproc2', 'preproc2', etc.)
    fn = _resolve_model_callable(model_name)

    input_tif_path = Path(input_tif_path)
    with Image.open(str(input_tif_path)) as im_in:
        im_rgb = im_in.convert("RGB")
        np_rgb = np.array(im_rgb)
        np_bgr = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)

    # Intento 1: pasar ndarray (BGR). Si la función espera gris, que lo convierta internamente.
    try:
        result = fn(np_bgr)
    except Exception as first_err:
        # Intento 2: pasar ruta
        try:
            result = fn(str(input_tif_path))
        except Exception as second_err:
            raise RuntimeError(
                f"Error ejecutando el modelo '{model_name}' con ndarray y con ruta. "
                f"Último detalle: {second_err}"
            ) from first_err

    # Normalizar salida a PIL para grabar TIFF 300dpi
    if isinstance(result, Image.Image):
        out_im = result
    elif isinstance(result, np.ndarray):
        if result.ndim == 2:
            out_im = Image.fromarray(result)
        elif result.ndim == 3:
            # Convertir a RGB si viene BGR
            try:
                rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                out_im = Image.fromarray(rgb)
            except Exception:
                out_im = Image.fromarray(result[:, :, :3])
        else:
            raise ValueError("El modelo devolvió un ndarray con dimensiones no soportadas.")
    elif isinstance(result, (str, Path)):
        with Image.open(str(result)) as im_res:
            out_im = im_res.convert("RGB")
    else:
        raise ValueError("El modelo devolvió un tipo no soportado (esperado PIL/ndarray/ruta).")

    if out_im.mode not in ("RGB", "RGBA"):
        out_im = out_im.convert("RGB")

    ensure_dir(images_dir)
    out_path = Path(images_dir) / f"{out_stem}.tif"
    save_tiff_300dpi(out_im, str(out_path))
    return out_path.name


# ==================== HANDLERS para app.py ====================
def prepare_models(models_dir: str) -> Dict[str, Any]:
    opts = list_models_from_dir(models_dir)
    selected = opts[0] if opts else "Ninguno"
    return {"model_options": opts, "selected_model": selected}

def handle_check_action(
    file: FileStorage,
    selected_model: str,
    model_options: List[str],
    uploads_dir: str,
    images_dir: str,
    imagesp_dir: str,
    work_dir: str,
) -> Dict[str, Any]:
    """
    - Limpia imagest/
    - Guarda uploads/{stem}.tif
    - Si hay modelo y no es 'Ninguno' => utils.<modelo> -> imagesp/{stem}.tif
    - Si 'Ninguno' o falla => guarda original en imagesp/{stem}.tif
    - Si hay líneas de esa base en images/, las copia a imagest/ y pasa a editor
    """
    state = {
        "message": "",
        "logs": "",
        "show_psm_stage": False,
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
        "orig_name": "",
        "page_base": "",
    }

    if not file or file.filename.strip() == "":
        state["message"] = "Debes seleccionar una imagen (.tif/.tiff/.jpg/.jpeg/.bmp)."
        return state
    if not allowed_file(file.filename):
        state["message"] = "Formato no permitido. Usa .tif/.tiff/.jpg/.jpeg/.bmp)."
        return state

    clear_dir(work_dir)

    orig_name = save_upload_as_tif_no_uuid(file, uploads_dir)
    original_base = Path(secure_filename(file.filename)).stem
    state["orig_name"] = orig_name
    state["page_base"] = original_base

    ran_model = False
    if model_options and selected_model and selected_model != "Ninguno":
        try:
            out_name = run_model_and_save_to_images(
                model_name=selected_model,
                input_tif_path=str(Path(uploads_dir) / orig_name),
                images_dir=imagesp_dir,   # resultados siempre a imagesp/
                out_stem=original_base
            )
            state["message"] = f"Modelo '{selected_model}' ejecutado. Resultado guardado en imagesp/{out_name}."
            ran_model = True
        except Exception as e:
            state["message"] = f"[ERROR] Al ejecutar el modelo '{selected_model}': {e}"

    if not ran_model:
        src = Path(uploads_dir) / orig_name
        with Image.open(str(src)) as im:
            im2 = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
            save_tiff_300dpi(im2, str(Path(imagesp_dir) / f"{original_base}.tif"))
        if not state["message"]:
            state["message"] = f"Se usó la imagen original. Guardada en imagesp/{original_base}.tif."

    if exists_lines_for_base(images_dir, original_base):
        clear_work_for_base(work_dir, original_base)
        copy_matching_to_work(original_base, images_dir, work_dir)
        msg2 = f" Se encontraron líneas previas para '{original_base}'. Copiadas a carpeta de trabajo."
        state["message"] = (state["message"] + msg2) if state["message"] else msg2
        selected_gt, gt_files = default_selected_gt_for_base(work_dir, original_base)
        state["selected_gt"] = selected_gt
        state["gt_files"] = gt_files
        state["gt_text"] = read_gt_text(work_dir, selected_gt) if selected_gt else ""
        state["selected_img"] = line_image_name_for_gt(work_dir, selected_gt) if selected_gt else ""
        state["show_line_img"] = triplet_exists_for_gt(work_dir, selected_gt) if selected_gt else False
        state["show_editor"] = len(gt_files) > 0
        state["show_psm_stage"] = False
    else:
        state["show_psm_stage"] = True

    return state

def handle_split_action(
    page_base: str,
    psm: int,
    images_dir: str,
    imagesp_dir: str,
    work_dir: str
) -> Dict[str, Any]:
    """
    Divide usando imagesp/{page_base}.tif (si existe), si no images/{page_base}.tif
    """
    state = {
        "message": "",
        "logs": "",
        "show_psm_stage": False,
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
    }

    candidate = Path(imagesp_dir) / f"{page_base}.tif"
    if not candidate.exists():
        candidate = Path(images_dir) / f"{page_base}.tif"

    if not page_base or not candidate.exists():
        state["message"] = "[ERROR] No se encontró la imagen a dividir (ni en imagesp/ ni en images/)."
        return state

    try:
        logbuf: List[str] = []
        process_page(
            infile=str(candidate),
            out_dir=work_dir,
            lang="spa",
            psm=psm,
            min_line_px=80,
            logbuf=logbuf
        )
        state["message"] = "Fin division lineas"
        state["logs"] = "\n".join(logbuf)
    except Exception as e:
        state["message"] = f"[ERROR] {str(e)}"

    selected_gt, gt_files = default_selected_gt_for_base(work_dir, page_base)
    state["selected_gt"] = selected_gt
    state["gt_files"] = gt_files
    state["gt_text"] = read_gt_text(work_dir, selected_gt) if selected_gt else ""
    state["selected_img"] = line_image_name_for_gt(work_dir, selected_gt) if selected_gt else ""
    state["show_line_img"] = triplet_exists_for_gt(work_dir, selected_gt) if selected_gt else False
    state["show_editor"] = len(gt_files) > 0
    state["show_psm_stage"] = False

    return state

def handle_change_gt_action(
    page_base: str,
    prev_gt: str,
    new_gt: str,
    prev_text: str,
    work_dir: str
) -> Dict[str, Any]:
    state = {
        "message": "",
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
    }

    gt_files = list_gt_files_for_base(work_dir, page_base)
    state["gt_files"] = gt_files

    if prev_gt and prev_gt in gt_files:
        if len(prev_text) > 80:
            state["message"] = f"[ERROR] El texto excede 80 caracteres ({len(prev_text)}). No se cambió de archivo."
            state["selected_gt"] = prev_gt
            state["gt_text"] = prev_text[:80]
        else:
            try:
                editar_texto(work_dir, prev_gt, prev_text)
                if new_gt and new_gt in gt_files:
                    state["selected_gt"] = new_gt
                    state["gt_text"] = read_gt_text(work_dir, new_gt)
                else:
                    state["selected_gt"] = prev_gt
                    state["gt_text"] = read_gt_text(work_dir, prev_gt)
            except Exception as e:
                state["message"] = f"[ERROR] {str(e)}"
                state["selected_gt"] = prev_gt
                state["gt_text"] = read_gt_text(work_dir, prev_gt)
    else:
        if new_gt and new_gt in gt_files:
            state["selected_gt"] = new_gt
            state["gt_text"] = read_gt_text(work_dir, new_gt)
        else:
            state["message"] = "[ERROR] Archivo seleccionado inválido."
            state["selected_gt"] = ""
            state["gt_text"] = ""

    sel = state["selected_gt"]
    state["selected_img"] = line_image_name_for_gt(work_dir, sel) if sel else ""
    state["show_line_img"] = triplet_exists_for_gt(work_dir, sel) if sel else False
    state["show_editor"] = len(gt_files) > 0

    return state

def handle_finish_edit_action(
    page_base: str,
    selected_gt: str,
    raw_text: str,
    work_dir: str,
    images_dir: str
) -> Dict[str, Any]:
    state = {
        "message": "",
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
    }

    gt_files = list_gt_files_for_base(work_dir, page_base)

    if len(raw_text) > 80:
        state["message"] = f"[ERROR] El texto excede 80 caracteres ({len(raw_text)})."
        state["gt_text"] = raw_text[:80]
        state["show_editor"] = len(gt_files) > 0
        return state

    if not selected_gt or selected_gt not in gt_files:
        state["message"] = "[ERROR] Archivo seleccionado inválido."
        state["gt_text"] = read_gt_text(work_dir, selected_gt) if selected_gt else ""
        state["show_editor"] = len(gt_files) > 0
        return state

    try:
        editar_texto(work_dir, selected_gt, raw_text)
        moved_names = move_all_triplets_for_base(work_dir, images_dir, page_base)
        clear_dir(work_dir)
        state["message"] = "Fin_edicion" if moved_names else "No se encontraron archivos para mover."
        # limpiar estado del editor
        state["gt_files"] = []
        state["show_editor"] = False
        state["selected_gt"] = ""
        state["gt_text"] = ""
        state["selected_img"] = ""
        state["show_line_img"] = False
    except Exception as e:
        state["message"] = f"[ERROR] {str(e)}"
        state["gt_text"] = read_gt_text(work_dir, selected_gt) if selected_gt else ""
        state["show_editor"] = len(gt_files) > 0

    return state

# ---- ÚLTIMA imagen .tif en imagesp/ por fecha de modificación ----
def _latest_tif_in_dir(imagesp_dir: str) -> Union[Path, None]:
    p = Path(imagesp_dir)
    candidates = list(p.glob("*.tif")) + list(p.glob("*.tiff")) + list(p.glob("*.TIF")) + list(p.glob("*.TIFF"))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]

def handle_reprocess_action(
    psm: int,
    imagesp_dir: str,
    work_dir: str
) -> Dict[str, Any]:
    """
    Reprocesa SIEMPRE usando la ÚLTIMA imagen en imagesp/*.tif.
    Limpia imagest/ antes de dividir. Devuelve además 'derived_page_base'.
    """
    state = {
        "message": "",
        "logs": "",
        "show_psm_stage": False,
        "show_editor": False,
        "gt_files": [],
        "selected_gt": "",
        "gt_text": "",
        "selected_img": "",
        "show_line_img": False,
        "derived_page_base": "",
    }

    candidate = _latest_tif_in_dir(imagesp_dir)
    if candidate is None or (not candidate.exists()):
        state["message"] = "[ERROR] No se encontró ninguna .tif en imagesp/ para reprocesar."
        return state

    derived_base = base_from_infile(str(candidate))
    state["derived_page_base"] = derived_base

    try:
        clear_dir(work_dir)  # vaciar carpeta de trabajo
        logbuf: List[str] = []
        process_page(
            infile=str(candidate),
            out_dir=work_dir,
            lang="spa",
            psm=psm,
            min_line_px=80,
            logbuf=logbuf
        )
        state["message"] = "Fin division lineas (reprocesado)"
        state["logs"] = "\n".join(logbuf)
    except Exception as e:
        state["message"] = f"[ERROR] {str(e)}"
        return state

    selected_gt, gt_files = default_selected_gt_for_base(work_dir, derived_base)
    state["selected_gt"] = selected_gt
    state["gt_files"] = gt_files
    state["gt_text"] = read_gt_text(work_dir, selected_gt) if selected_gt else ""
    state["selected_img"] = line_image_name_for_gt(work_dir, selected_gt) if selected_gt else ""
    state["show_line_img"] = triplet_exists_for_gt(work_dir, selected_gt) if selected_gt else False
    state["show_editor"] = len(gt_files) > 0

    return state
