#!/usr/bin/env python3
from pathlib import Path
import re
import uuid
import sys

DIR = Path("static/images__")
PAT = re.compile(r"^Lpalm_(\d+?)_(\d+?)$")  # stem: Lpalm_pp_nnnn

def build_dest(stem: str, ext: str) -> tuple[str, str] | None:
    """
    stem: 'Lpalm_pp_nnnn' (sin extensión)
    ext: '.tif', '.box', etc. (con punto)
    return: (dest_name, reason) or None si no matchea patrón
    """
    m = PAT.match(stem)
    if not m:
        return None
    pp, nnnn = m.group(1), m.group(2)
    # qqqq = "00"+pp (tomando los últimos 4 para asegurar formato)
    qqqq = ("00" + pp)[-4:]
    # rr = últimos 2 de nnnn
    rr = nnnn[-2:]
    return f"Lpalm_{qqqq}_{rr}{ext}", ""

def main(dry_run: bool = False):
    if not DIR.is_dir():
        print(f"[ERROR] Carpeta no encontrada: {DIR}", file=sys.stderr)
        sys.exit(1)

    files = [p for p in DIR.iterdir() if p.is_file() and PAT.match(p.stem)]
    if not files:
        print("[INFO] No se encontraron archivos que coincidan con Lpalm_pp_nnnn.*")
        return

    # 1) Crear mapeo (src -> tmp -> dst)
    plan = []
    seen_dst = {}
    for src in files:
        dest = build_dest(src.stem, src.suffix)
        if dest is None:
            continue
        dst_name, _ = dest
        dst_path = src.with_name(dst_name)
        tmp_name = f"__TMP__{uuid.uuid4().hex}__{src.name}"
        tmp_path = src.with_name(tmp_name)
        plan.append((src, tmp_path, dst_path))
        seen_dst.setdefault(dst_path.name, []).append(src.name)

    # 2) Detectar colisiones lógicas (dos o más orígenes con el mismo destino)
    logical_collisions = {k: v for k, v in seen_dst.items() if len(v) > 1}
    if logical_collisions:
        print("[ADVERTENCIA] Colisiones lógicas detectadas (mismo destino para distintos orígenes):")
        for dst, origins in logical_collisions.items():
            print(f"  -> {dst}  <= {origins}")

    # 3) Renombrar a temporales para evitar choques transitorios
    for src, tmp, _ in plan:
        if dry_run:
            print(f"[DRYRUN] REN '{src.name}' -> '{tmp.name}'")
        else:
            try:
                src.rename(tmp)
            except Exception as e:
                print(f"[ERROR] Al mover a temporal: {src.name} -> {tmp.name}: {e}")

    # 4) Renombrar temporales a destino final (si existe conflicto, restaurar original)
    for src, tmp, dst in plan:
        orig = src  # ruta original
        if dry_run:
            print(f"[DRYRUN] REN '{tmp.name}' -> '{dst.name}' (o restaurar '{orig.name}')")
            continue

        try:
            # Si ya existe el destino (colisión real o previo), restaurar al nombre original.
            if dst.exists() or dst.name in logical_collisions:
                # Restaurar al nombre original si está libre, si no, usar RESTORE-<original>
                restore_path = tmp.with_name(orig.name)
                if restore_path.exists():
                    restore_path = tmp.with_name(f"RESTORE-{orig.name}")
                tmp.rename(restore_path)
                print(f"[COLISION] {orig.name} -> {dst.name}  (restaurado como '{restore_path.name}')")
            else:
                tmp.rename(dst)
                print(f"[OK] {orig.name} -> {dst.name}")
        except Exception as e:
            # Último recurso: intentar restaurar con prefijo RESTORE-
            try:
                fallback = tmp.with_name(f"RESTORE-{orig.name}")
                tmp.rename(fallback)
                print(f"[ERROR] {orig.name}: {e}  (archivado como '{fallback.name}')")
            except Exception as e2:
                print(f"[ERROR GRAVE] No se pudo mover '{tmp.name}': {e2}")

if __name__ == "__main__":
    # Uso:
    #   python renombra_palm.py           -> ejecuta renombrado
    #   python renombra_palm.py --dry-run -> solo muestra lo que haría
    dry = ("--dry-run" in sys.argv)
    main(dry_run=dry)
