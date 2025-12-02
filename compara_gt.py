# compara_gt.py
# Recorre archivos .box y compara con sus .gt.txt
# Agrupa por los primeros 10 caracteres del nombre base

import os
import glob


def compara_gt(nom_arch=None, images_dir="static/images"):
    """
    nom_arch:
        - Si es None o cadena vacía: procesa todos los .box de images_dir
        - Si es, por ejemplo, 'palm_0122.tif', debe leer:
          static/images/Lpalm_0122_*.box
    images_dir:
        Carpeta donde están los .box y .gt.txt
    """

    # 1) Construir lista_a
    if nom_arch and nom_arch.strip():
        # nom_arch puede venir como "palm_0122.tif" o "static/uploads/palm_0122.tif"
        base = os.path.splitext(os.path.basename(nom_arch))[0]  # "palm_0122"
        # Debe leer static\images\Lpalm_0122_??.box
        patron = os.path.join(images_dir, f"L{base}_*.box")
    else:
        # Si NO se selecciona archivo: todos los .box
        patron = os.path.join(images_dir, "*.box")

    lista_a_paths = sorted(glob.glob(patron))

    grupos = {}  # group_key -> {"rows": [...], "acg": int, "dif": int}
    total_acg = 0
    total_dif = 0

    for box_path in lista_a_paths:
        if not os.path.exists(box_path):
            continue

        base_name = os.path.splitext(os.path.basename(box_path))[0]
        group_key = base_name[:10]  # lista_a[n].split('.')[0][:10]

        gt_path = os.path.join(images_dir, base_name + ".gt.txt")

        # Cantidad de caracteres del .gt.txt (Car_gt)
        if os.path.exists(gt_path):
            with open(gt_path, "r", encoding="utf-8", errors="ignore") as f_gt:
                contenido = f_gt.read()
            ac0 = len(contenido)
        else:
            ac0 = 0

        # Cantidad de filas del .box (Fil_box)
        ac1 = 0
        with open(box_path, "r", encoding="utf-8", errors="ignore") as f_box:
            for _ in f_box:
                ac1 += 1

        mismatch = (ac0 != ac1)

        fila_info = {
            "nom_arch": base_name,   # lista_a[n].split('.')[0]
            "car_gt": ac0,           # ac0[n]
            "fil_box": ac1,          # ac1[n]
            "mismatch": mismatch,    # True si ac1 != ac0
            "group": group_key       # lista_a[n].split('.')[0][:10]
        }

        if group_key not in grupos:
            grupos[group_key] = {
                "rows": [],
                "acg": 0,   # cantidad de archivos .box en el grupo
                "dif": 0    # cantidad de archivos con diferencia
            }

        grupos[group_key]["rows"].append(fila_info)
        grupos[group_key]["acg"] += 1
        if mismatch:
            grupos[group_key]["dif"] += 1

    # Totales
    for g in grupos.values():
        total_acg += g["acg"]
        total_dif += g["dif"]

    return {
        "grupos": grupos,
        "total_acg": total_acg,
        "total_dif": total_dif
    }
