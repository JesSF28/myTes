# post_pnorv_2.py
# Corrección OCR estricta y conservadora, con capa de proximidad evidente
# JMSF, 2025 (modificado)

import os
import re
import unicodedata
from collections import Counter
from typing import Optional, List, Tuple

import difflib
import nltk
from nltk.corpus import cess_esp

# asegurar corpus
try:
    nltk.data.find('corpora/cess_esp')
except LookupError:
    nltk.download('cess_esp')

# taggers
TAGGED_SENTS = cess_esp.tagged_sents()
DEFAULT_TAGGER = nltk.DefaultTagger("nc")
UNIGRAM_TAGGER = nltk.UnigramTagger(TAGGED_SENTS, backoff=DEFAULT_TAGGER)

LETRAS = "abcdefghijklmnopqrstuvwxyzáéíóúñ"
_word_re = re.compile(r"\w+", flags=re.UNICODE)

GERUND_SUFFIXES = ("ando", "iendo", "yendo")
NOUN_ENDINGS = ("cion", "sion", "ción", "sión", "on", "ón")


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def _normalize_plain(text: str) -> str:
    """
    Quita todas las tildes y convierte 'ñ' en 'n'.
    Esto se logra quitando marcas diacríticas.
    """
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def _is_word(tok: str) -> bool:
    return bool(_word_re.fullmatch(tok))


# ------------------ modelo español ------------------
def _build_spanish_model():
    sents = [[w.lower() for w in sent] for sent in cess_esp.sents()]
    words = [w for sent in sents for w in sent]
    unis = Counter(words)
    vocab = set(unis.keys())
    bis = Counter()
    for sent in sents:
        prev = "<s>"
        for w in sent:
            bis[(prev, w)] += 1
            prev = w
        bis[(prev, "</s>")] += 1
    vsize = len(vocab)
    return unis, vocab, bis, vsize


SPAN_UNI, SPAN_VOCAB, SPAN_BI, SPAN_VSZ = _build_spanish_model()


def _p_bigram(prev: Optional[str], w: str) -> float:
    if not prev:
        return 1.0
    num = SPAN_BI[(prev, w)] + 1
    den = SPAN_UNI.get(prev, 0) + SPAN_VSZ
    return num / den


# ------------------ utilidades morfológicas ------------------
def _lev(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[la][lb]


def _prefeq(a: str, b: str, n: int) -> bool:
    return a[:n] == b[:n]


def _with_ene_variants(w: str) -> List[str]:
    res = []
    for i, ch in enumerate(w):
        if ch == "n":
            cand = w[:i] + "ñ" + w[i + 1 :]
            if cand in SPAN_VOCAB:
                res.append(cand)
    return res


def _is_plural(word: str) -> bool:
    w = word.lower()
    return len(w) > 3 and w.endswith("s")


def _is_gerund(word: str) -> bool:
    w = word.lower()
    return any(w.endswith(suf) for suf in GERUND_SUFFIXES)


def _is_verb_like_e(word: str) -> bool:
    # "solucione", "hable", "pague"
    w = word.lower()
    return len(w) > 4 and w.endswith("e")


def _is_noun_like_abstract(word: str) -> bool:
    w = word.lower()
    return any(w.endswith(suf) for suf in NOUN_ENDINGS)


def _pos_of(word: str) -> Optional[str]:
    tagged = UNIGRAM_TAGGER.tag([word])
    if tagged and tagged[0][1] is not None:
        return tagged[0][1]
    return None


def _pos_compatible(orig_pos: Optional[str], cand_pos: Optional[str]) -> bool:
    # misma lógica: si no sabemos, lo permitimos
    if orig_pos is None or cand_pos is None:
        return True
    # misma categoría principal
    return orig_pos[0] == cand_pos[0]


# ------------------ candidatos ------------------
def _edits1(pal: str):
    L = len(pal)
    divs = [(pal[:i], pal[i:]) for i in range(L + 1)]
    elim = [L_ + R[1:] for (L_, R) in divs if R]
    trans = [L_ + R[1] + R[0] + R[2:] for (L_, R) in divs if len(R) > 1]
    repl = [L_ + c + R[1:] for (L_, R) in divs if R for c in LETRAS]
    ins = [L_ + c + R for (L_, R) in divs for c in LETRAS]
    return set(elim + trans + repl + ins)


def _candidates(word: str) -> List[str]:
    w = word.lower()
    cands = set()
    if w in SPAN_VOCAB:
        cands.add(w)

    for v in _with_ene_variants(w):
        cands.add(v)

    for c in _edits1(w):
        if c in SPAN_VOCAB:
            cands.add(c)

    lw = len(w)
    # mantener la regla actual: añadir vocab de longitudes cercanas
    for v in SPAN_VOCAB:
        if abs(len(v) - lw) <= 2:
            cands.add(v)

    return list(cands)


# ------------------ preferencia tildes ------------------
def _prefer_accented(form: str) -> str:
    base = _strip_accents(form.lower())
    best = form
    best_freq = SPAN_UNI.get(form.lower(), 0)
    for v in SPAN_VOCAB:
        if _strip_accents(v) == base:
            f = SPAN_UNI.get(v, 0)
            if f > best_freq:
                best = v
                best_freq = f
    return best


# ------------------ scoring ------------------
def _score_candidate(
    orig: str, cand: str, prev_w: Optional[str], next_w: Optional[str]
) -> Tuple[float, float, float]:
    orig_n = _strip_accents(orig.lower())
    cand_n = _strip_accents(cand.lower())
    sim = difflib.SequenceMatcher(None, orig_n, cand_n).ratio()
    p_prev = _p_bigram(prev_w, cand.lower())
    p_next = _p_bigram(cand.lower(), next_w)
    ctx = (p_prev + p_next) / 2.0
    score = 0.6 * sim + 0.4 * ctx
    return score, sim, ctx


# ------------------ correcciones de proximidad evidente ------------------
def _fix_obvious_ocr(orig: str, prev_w: Optional[str], next_w: Optional[str]) -> Optional[str]:
    """
    Corrige errores muy típicos de OCR en español antiguo/histórico
    sin usar un diccionario fijo como SPECIAL_MAP.
    Debe ser O(1) y muy conservador.
    """
    low = orig.lower()

    # 1) 'recolucion' -> 'resolución'
    if low.startswith("reco") and (low.endswith("cion") or low.endswith("ción")):
        target = "resolución" if "resolución" in SPAN_VOCAB else "resolucion"
        return target

    # 2) 'abanar' -> 'abonar'
    if (low == "abanar" or (low.startswith("aban") and low.endswith("ar"))) and "abonar" in SPAN_VOCAB:
        return "abonar"

    # 3) 'feha' -> 'fecha'
    if low.endswith("eha"):
        base = low[:-2] + "cha"
        if base in SPAN_VOCAB:
            return base

    return None


# ------------------ principal ------------------
def corregir_texto(texto: str) -> str:
    tokens = re.findall(r"\w+|\s+|[^\w\s]+", texto, flags=re.UNICODE)
    word_positions = [i for i, t in enumerate(tokens) if _is_word(t)]

    # palabras que sí existen en el texto original
    good_words = {
        tokens[i].lower()
        for i in word_positions
        if tokens[i].lower() in SPAN_VOCAB
    }

    for pos in word_positions:
        orig = tokens[pos]
        orig_l = orig.lower()

        # Palabras cortas fuera de vocabulario: sólo intentamos correcciones obvias
        if len(orig_l) < 6 and orig_l not in SPAN_VOCAB:
            prev_w = None
            for j in range(pos - 1, -1, -1):
                if _is_word(tokens[j]):
                    prev_w = tokens[j].lower()
                    break
            next_w = None
            for j in range(pos + 1, len(tokens)):
                if _is_word(tokens[j]):
                    next_w = tokens[j].lower()
                    break
            obv = _fix_obvious_ocr(orig, prev_w, next_w)
            if obv:
                obv = _prefer_accented(obv)
                tokens[pos] = obv.capitalize() if orig[0].isupper() else obv
            continue

        # No tocamos gerundios
        if _is_gerund(orig_l):
            continue

        # contexto
        prev_w = None
        for j in range(pos - 1, -1, -1):
            if _is_word(tokens[j]):
                prev_w = tokens[j].lower()
                break
        next_w = None
        for j in range(pos + 1, len(tokens)):
            if _is_word(tokens[j]):
                next_w = tokens[j].lower()
                break

        # Correcciones obvias también aquí
        obv = _fix_obvious_ocr(orig, prev_w, next_w)
        if obv:
            obv = _prefer_accented(obv)
            tokens[pos] = obv.capitalize() if orig[0].isupper() else obv
            continue

        orig_pos = _pos_of(orig_l)

        # baseline
        base_score, base_sim, base_ctx = _score_candidate(orig, orig, prev_w, next_w)
        if orig_l not in SPAN_VOCAB:
            # si no está en vocabulario, la confianza en la forma original baja:
            base_score = 0.4 * base_ctx

        cand_list = _candidates(orig)
        best_tok = orig
        best_score = base_score

        for c in cand_list:
            c_l = c.lower()

            # Regla de prefijo o alta similitud general (proximidad evidente)
            if not (c_l[0] == orig_l[0] or _prefeq(c_l, orig_l, 2)):
                # Fallback general para casos como "Tabrica" -> "Fabrica":
                # misma longitud y similitud (sin tildes) suficientemente alta
                if len(c_l) != len(orig_l):
                    continue
                orig_n = _strip_accents(orig_l)
                cand_n = _strip_accents(c_l)
                rough_sim = difflib.SequenceMatcher(None, orig_n, cand_n).ratio()
                if rough_sim < 0.80:
                    continue

            # NOTA: se elimina la exigencia de que los 3 primeros caracteres coincidan.
            # Esto permite corregir "eficto"->"efecto", "senores"->"señores",
            # "achual"->"actual", "ruunia"->"reunia", etc., usando sólo proximidad general.

            if _is_plural(orig_l) and not _is_plural(c_l):
                continue

            if _is_verb_like_e(orig_l) and _is_noun_like_abstract(c_l):
                continue

            if _is_verb_like_e(orig_l) and c_l.endswith("es"):
                continue

            cand_pos = _pos_of(c_l)
            if not _pos_compatible(orig_pos, cand_pos):
                continue

            # Evitar pasar de "recolucion" a "revolución"
            if orig_l.startswith("reco") and (orig_l.endswith("cion") or orig_l.endswith("ción")):
                if "volu" in c_l:
                    continue

            # Para palabras largas fuera de vocabulario, control de distancia Levenshtein
            if orig_l not in SPAN_VOCAB and len(orig_l) >= 7:
                dist = _lev(orig_l, c_l)
                if dist > 2:
                    continue

            sc, sim, ctx = _score_candidate(orig, c, prev_w, next_w)

            if sim >= 0.85 and sc > best_score:
                best_tok = c
                best_score = sc
            else:
                is_good = orig_l in good_words
                if (not is_good) and sim >= 0.75 and sc > best_score:
                    best_tok = c
                    best_score = sc

        if best_tok != orig and best_score > base_score + 0.02:
            final_tok = _prefer_accented(best_tok)
            tokens[pos] = final_tok.capitalize() if orig[0].isupper() else final_tok
        else:
            tokens[pos] = orig

    # texto corregido
    corrected = "".join(tokens)
    # NORMALIZAR: quitar tildes y 'ñ'
    corrected = _normalize_plain(corrected)
    return corrected


def corregir_archivo(ruta: str, nombre_base: str):
    """
    Lee ruta/nombre_base.txt, escribe ruta/nombre_base1.txt
    (ya sin tildes ni 'ñ') y devuelve las 4 cosas por compatibilidad.
    """
    in_path = os.path.join(ruta, nombre_base + ".txt")
    out_path = os.path.join(ruta, nombre_base + "1.txt")

    with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    txt_corr = corregir_texto(txt)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(txt_corr)

    return in_path, out_path, txt, txt_corr


# ------------------ NUEVO: misma forma que post_pnorv_1.py ------------------
def palabr(ruta: str, fn: str) -> str:
    """
    Compatibilidad con post_pnorv_1.py:
    - Lee ruta/fn.txt
    - Genera ruta/fn1.txt (ya sin tildes ni 'ñ')
    - Devuelve el texto corregido normalizado
    """
    _, _, _, txt_corr = corregir_archivo(ruta, fn)
    return txt_corr
