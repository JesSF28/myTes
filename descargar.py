# -*- coding: utf-8 -*-
# descargar.py — usa curl si está disponible; si curl falla (ej. código 22), cae a requests.

from pathlib import Path
import subprocess
import sys
import requests
from requests.adapters import HTTPAdapter, Retry
from pypdf import PdfReader, PdfWriter

DEST_DIR = Path("static") / "descarga"
DEST_DIR.mkdir(parents=True, exist_ok=True)

def _is_pdf_header(buf: bytes) -> bool:
    return buf.startswith(b"%PDF")

def _slice_pdf(src_pdf: Path, dst_pdf: Path, start_page: int, end_page: int):
    reader = PdfReader(str(src_pdf))
    n = len(reader.pages)
    if n == 0:
        raise RuntimeError("El PDF descargado no tiene páginas.")
    sp = max(1, start_page)
    ep = min(n, end_page)
    if ep < sp:
        sp, ep = ep, sp
    writer = PdfWriter()
    for i in range(sp - 1, ep):
        writer.add_page(reader.pages[i])
    with open(dst_pdf, "wb") as f:
        writer.write(f)

def _have_curl() -> bool:
    try:
        subprocess.run(["curl", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def _curl_download(url: str, out_path: Path, timeout_total: int) -> int:
    """
    Devuelve el returncode de curl. No lanza excepción.
    Si falla, dejaremos que el caller haga fallback y limpie temporales.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-L",                      # seguir redirecciones
        "--fail-with-body",        # error si 4xx/5xx (returncode 22)
        "--retry", "6",
        "--retry-all-errors",
        "--retry-delay", "2",
        "--connect-timeout", "10",
        "--max-time", str(int(timeout_total)),
        "-H", "Accept: application/pdf",
        "-H", "Referer: https://www.memoriademadrid.es/",
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "-C", "-",                 # reanudar si hay parcial
        "-o", str(out_path),
        url
    ]
    creationflags = 0x08000000 if sys.platform.startswith("win") else 0  # no window extra en Windows
    try:
        proc = subprocess.run(cmd, creationflags=creationflags)
        return proc.returncode
    except Exception:
        return 1

def _requests_download(url: str, out_path: Path, read_timeout: int):
    """
    Fallback sin curl: descarga directa (sin stream) con timeouts y validación %PDF.
    """
    s = requests.Session()
    retries = Retry(
        total=3, connect=2, read=2,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    s.mount("https://", HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
    s.mount("http://",  HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/pdf,*/*;q=0.9",
        "Accept-Encoding": "identity",
        "Referer": "https://www.memoriademadrid.es/",
        "Connection": "close",
    }
    # Prefetch corto para validar PDF
    r = s.get(url, headers={"Range": "bytes=0-1023", **headers}, timeout=(10, read_timeout), stream=False, allow_redirects=True)
    r.raise_for_status()
    if not r.content or not _is_pdf_header(r.content):
        r2 = s.get(url, headers=headers, timeout=(10, read_timeout), stream=False, allow_redirects=True)
        r2.raise_for_status()
        if not _is_pdf_header(r2.content[:1024]):
            raise RuntimeError("La URL no devuelve un PDF válido (%PDF faltante).")
    # Descarga completa (sin stream para evitar cuelgues)
    r3 = s.get(url, headers=headers, timeout=(10, read_timeout), stream=False, allow_redirects=True)
    r3.raise_for_status()
    content = r3.content
    if not _is_pdf_header(content[:5]):
        raise RuntimeError("El contenido descargado no es un PDF válido.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(content)

def descargar(nombre_descarga: str,
              url_pdf: str,
              inicio: int,
              fin: int,
              *,
              timeout_total: int = 1800,
              **kwargs) -> Path:
    """
    Descarga robusta con fallback:
      - Primero intenta con curl (rápido, reintentos, max-time).
      - Si curl devuelve error (p.ej. 22 por 4xx/5xx), hace fallback a requests.
      - Valida %PDF y recorta [inicio..fin] a static\\descarga\\{nombre}.pdf
    kwargs:
      - stall_timeout: aceptado por compatibilidad (usado como read_timeout en fallback). Default 25.
    """
    read_timeout = max(10, int(kwargs.get("stall_timeout", 25)))

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    tmp_part = DEST_DIR / f"__tmp_{nombre_descarga}.pdf.part"
    full_pdf = DEST_DIR / f"__full_{nombre_descarga}.pdf"
    out_pdf  = DEST_DIR / f"{nombre_descarga}.pdf"

    # Limpieza previa
    for p in (full_pdf, out_pdf):
        try: p.unlink()
        except Exception: pass

    try:
        used_curl = False
        if _have_curl():
            rc = _curl_download(url_pdf, tmp_part, timeout_total=timeout_total)
            used_curl = True
            if rc != 0:
                # Limpia cualquier .part de curl antes del fallback
                try:
                    if tmp_part.exists():
                        tmp_part.unlink()
                except Exception:
                    pass
                # Fallback a requests
                _requests_download(url_pdf, tmp_part, read_timeout=read_timeout)
        else:
            _requests_download(url_pdf, tmp_part, read_timeout=read_timeout)

        # Validación final
        head = tmp_part.read_bytes()[:5]
        if not _is_pdf_header(head):
            raise RuntimeError("El contenido final no es un PDF válido.")

        if full_pdf.exists():
            full_pdf.unlink()
        tmp_part.rename(full_pdf)

        _slice_pdf(full_pdf, out_pdf, inicio, fin)

    except KeyboardInterrupt:
        try: tmp_part.unlink()
        except Exception: pass
        try: full_pdf.unlink()
        except Exception: pass
        raise
    except Exception:
        try: tmp_part.unlink()
        except Exception: pass
        try: full_pdf.unlink()
        except Exception: pass
        raise

    try: full_pdf.unlink()
    except Exception: pass

    print(f"PDF creado: {out_pdf}")
    return out_pdf

# if __name__ == "__main__":
#     descargar("palm", "https://www.memoriademadrid.es/file/952453/content", 1, 2, timeout_total=900, stall_timeout=20)




