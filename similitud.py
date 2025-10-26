import os
import re
import glob
import difflib
from typing import Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "static", "images")

_word_rx = re.compile(r"\w+", flags=re.UNICODE)

def _leer_txt(ruta: str) -> str:
    if not ruta or not os.path.isfile(ruta):
        raise FileNotFoundError(f"No existe el archivo: {ruta}")
    with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _tokenizar(texto: str) -> List[str]:
    return [w.lower() for w in _word_rx.findall(texto or "")]

def _concat_gt_por_patron(nom_arch_base: str) -> str:
    base = os.path.splitext(os.path.basename(nom_arch_base))[0]
    patron = os.path.join(IMAGES_DIR, f"L{base}_??.gt.txt")
    files = sorted(glob.glob(patron))
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos con patrón: {patron}")
    return "\n".join(_leer_txt(p) for p in files)

def _contar_coincidencias_aproximadas(tokens1: List[str], tokens2: List[str], cutoff: float = 0.85) -> int:
    from collections import Counter
    c2 = Counter(tokens2)
    vocab2 = list(c2.keys())
    cant = 0
    for w in tokens1:
        if c2.get(w, 0) > 0:
            c2[w] -= 1
            cant += 1
            continue
        if not vocab2:
            continue
        cand = difflib.get_close_matches(w, vocab2, n=1, cutoff=cutoff)
        if cand:
            cw = cand[0]
            if c2.get(cw, 0) > 0:
                c2[cw] -= 1
                cant += 1
    return cant

def calcular_similitud(ruta_test1: str, ruta_test2: str, usar_txt: bool) -> Dict:
    if not ruta_test1 or not os.path.isfile(ruta_test1):
        raise FileNotFoundError("Debes seleccionar un archivo válido en static\\temp (test1).")
    if not ruta_test2 or not os.path.isfile(ruta_test2):
        raise FileNotFoundError("No se recibió archivo válido para test2.")

    cad1 = _leer_txt(ruta_test1)

    ext2 = os.path.splitext(ruta_test2)[1].lower()
    if usar_txt:
        # Para usar contenido literal, test2 debe ser .txt
        if ext2 not in (".txt",):
            raise ValueError("Con txt=Verdadero, test2 debe ser un archivo .txt.")
        cad2 = _leer_txt(ruta_test2)
    else:
        # Con txt=Falso, se usa el nombre base (de .txt o .tif) para buscar L{base}_??.gt.txt
        cad2 = _concat_gt_por_patron(os.path.basename(ruta_test2))

    tok1 = _tokenizar(cad1)
    tok2 = _tokenizar(cad2)

    cant2 = len(tok2)
    if cant2 == 0:
        cant1 = 0
        psim = 0.0
    else:
        cant1 = _contar_coincidencias_aproximadas(tok1, tok2, cutoff=0.85)
        psim = (cant1 / float(cant2)) * 100.0

    return {
        "cad1_len": len(cad1),
        "cad2_len": len(cad2),
        "cant1": int(cant1),
        "cant2": int(cant2),
        "psim": psim,
        "usar_txt": usar_txt
    }
