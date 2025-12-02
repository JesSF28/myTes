# similitud2.py
import os
import re
import difflib
from typing import Dict, List

import similitud  # usamos sus funciones para leer y concatenar

_word_rx = re.compile(r"\w+", flags=re.UNICODE)

def _tokenizar(texto: str):
    return [w.lower() for w in _word_rx.findall(texto or "")]

def _similarity_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()

def calcular_similitud2(ruta_test1: str,
                        ruta_test2: str,
                        usar_txt: bool,
                        fuzzy_threshold: float = 0.85) -> Dict:
    """
    Evaluación OCR vs GT con alineación tipo WER.
    Aquí asumimos:
    - test1 (static/temp)  -> OCR (hipótesis)
    - test2 (o su concatenación L{base}_??.gt.txt) -> GT (referencia)
    Por tanto, la referencia será SIEMPRE lo que venga de test2.
    """
    if not os.path.isfile(ruta_test1):
        raise FileNotFoundError("No existe test1 (OCR).")
    if not os.path.isfile(ruta_test2):
        raise FileNotFoundError("No existe test2 / base de GT.")

    # hipótesis: texto reconocido por OCR
    cad_ocr = similitud._leer_txt(ruta_test1)

    # referencia: GT
    if usar_txt:
        cad_ref = similitud._leer_txt(ruta_test2)
    else:
        # concatenar static/images/L{base_test2}_??.gt.txt
        cad_ref = similitud._concat_gt_por_patron(os.path.basename(ruta_test2))

    ref = _tokenizar(cad_ref)   # referencia (lo correcto)
    hyp = _tokenizar(cad_ocr)   # lo que reconoció el OCR

    n_ref = len(ref)
    n_hyp = len(hyp)

    if n_ref == 0:
        return {
            "wer": 0.0,
            "sim_por_wer": 0.0,
            "subs": 0,
            "dels": 0,
            "ins": 0,
            "n_ref": 0,
            "coincidentes": 0,
            "expr_coincidentes": "0",
            "expr_referencia": "0",
            "usar_txt": usar_txt,
        }

    # DP
    dp = [[0] * (n_hyp + 1) for _ in range(n_ref + 1)]
    for i in range(1, n_ref + 1):
        dp[i][0] = i
    for j in range(1, n_hyp + 1):
        dp[0][j] = j

    for i in range(1, n_ref + 1):
        for j in range(1, n_hyp + 1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                sim = _similarity_ratio(ref[i-1], hyp[j-1])
                sub_cost = 1
                if sim >= fuzzy_threshold:
                    sub_cost = 1  # podrías bajar a 0.5 si quieres
                dp[i][j] = min(
                    dp[i-1][j] + 1,          # delete
                    dp[i][j-1] + 1,          # insert
                    dp[i-1][j-1] + sub_cost  # substitute
                )

    # reconstrucción para contar operaciones
    i, j = n_ref, n_hyp
    subs = dels = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            i -= 1
            j -= 1
        else:
            cand = []
            if i > 0:
                cand.append((dp[i-1][j], 'D'))
            if j > 0:
                cand.append((dp[i][j-1], 'I'))
            if i > 0 and j > 0:
                cand.append((dp[i-1][j-1], 'S'))
            prev_cost, op = min(cand, key=lambda x: x[0])
            if op == 'D':
                dels += 1
                i -= 1
            elif op == 'I':
                ins += 1
                j -= 1
            else:
                subs += 1
                i -= 1
                j -= 1

    wer = (subs + dels + ins) / float(n_ref)
    sim_por_wer = (1.0 - wer) * 100.0
    if sim_por_wer < 0:
        sim_por_wer = 0.0

    # palabras coincidentes (las del GT que sí salieron)
    coincidentes = n_ref - (subs + dels)
    if coincidentes < 0:
        coincidentes = 0

    return {
        "wer": wer,
        "sim_por_wer": sim_por_wer,
        "subs": subs,
        "dels": dels,
        "ins": ins,
        "n_ref": n_ref,
        "coincidentes": coincidentes,
        "expr_coincidentes": f"{n_ref} - ({subs} + {dels})",
        "expr_referencia": f"len(GT_concatenado) = {n_ref}",
        "usar_txt": usar_txt,
    }
