# genera_box.py
import os


def _validar_lineas_box(box_lines):
    """
    Valida cada línea del .box, soportando:
      - Formato estándar: <char> <x1> <y1> <x2> <y2> <page>
      - Formato reducido: <char> <x1> <y1> <x2> <y2>   (asume page=0)

    Retorna:
      errores_lineas: lista de mensajes de error por fila
      coords_por_fila: lista de tuplas (char, x1, y1, x2, y2, page)
                       o None si la fila es inválida
    """
    errores = []
    coords_por_fila = []

    for idx, linea in enumerate(box_lines):
        num_fila = idx + 1  # numeración 1..N

        # Aquí la línea ya viene sin \r\n, conservando espacios iniciales
        if linea == "":
            errores.append(f"Fila {num_fila}: línea vacía.")
            coords_por_fila.append(None)
            continue

        # Primer carácter de la línea (puede ser ' ')
        ch = linea[0]

        # El resto deben ser los valores numéricos
        resto = linea[1:].strip()
        partes_rest = resto.split()

        # Aceptamos 4 o 5 valores numéricos (page opcional)
        if len(partes_rest) not in (4, 5):
            errores.append(
                f"Fila {num_fila}: se esperaban 4 o 5 valores numéricos después del carácter, "
                f"se encontraron {len(partes_rest)}."
            )
            coords_por_fila.append(None)
            continue

        try:
            x1 = int(partes_rest[0])
            y1 = int(partes_rest[1])
            x2 = int(partes_rest[2])
            y2 = int(partes_rest[3])
            if len(partes_rest) == 5:
                page = int(partes_rest[4])
            else:
                page = 0
        except ValueError:
            errores.append(
                f"Fila {num_fila}: coordenadas o página no son enteros válidos."
            )
            coords_por_fila.append(None)
            continue

        if x1 >= x2:
            errores.append(
                f"Fila {num_fila}: x_min >= x_max ({x1} >= {x2})."
            )
        if y1 >= y2:
            errores.append(
                f"Fila {num_fila}: y_min >= y_max ({y1} >= {y2})."
            )

        coords_por_fila.append((ch, x1, y1, x2, y2, page))

    return errores, coords_por_fila


def procesar_box(nom_gt: str, images_dir: str) -> dict:
    """
    Procesa static/images/{nom_gt} (.gt.txt) y static/images/{nom_a}.box

    Retorna diccionario con:
      - nom_gt, nom_a
      - cant_c, car_c
      - cant_f
      - est, est1
      - msg
      - gt_content, box_content
      - errores_lineas
    """
    resultado = {
        "nom_gt": nom_gt,
        "nom_a": "",
        "cant_c": 0,
        "car_c": "",
        "cant_f": 0,
        "est": None,
        "est1": None,
        "msg": "",
        "gt_content": "",
        "box_content": "",
        "errores_lineas": [],
    }

    # 1) Leer .gt.txt
    ruta_gt = os.path.join(images_dir, nom_gt)
    if not os.path.isfile(ruta_gt):
        resultado["msg"] = f"No existe archivo GT: {ruta_gt}"
        return resultado

    with open(ruta_gt, "r", encoding="utf-8", errors="ignore") as f:
        gt_text = f.read()

    car_c = gt_text.replace("\r", "").replace("\n", "")
    cant_c = len(car_c)

    resultado["gt_content"] = gt_text
    resultado["car_c"] = car_c
    resultado["cant_c"] = cant_c

    nom_a = nom_gt.split(".", 1)[0]
    resultado["nom_a"] = nom_a

    ruta_box = os.path.join(images_dir, f"{nom_a}.box")

    # 3) Si no existe .box
    if not os.path.exists(ruta_box):
        resultado["msg"] = "Crear box..."
        return resultado

    # Leer contenido del .box
    with open(ruta_box, "r", encoding="utf-8", errors="ignore") as f:
        box_lines_raw = f.readlines()

    # IMPORTANTE: conservar espacios iniciales (para carácter ' ')
    box_lines = [ln.rstrip("\r\n") for ln in box_lines_raw if ln.strip() != ""]
    cant_f = len(box_lines)
    resultado["cant_f"] = cant_f
    resultado["box_content"] = "".join(box_lines_raw)

    # Validación general (columnas, enteros, x<y, etc.)
    errores_lineas, coords_por_fila = _validar_lineas_box(box_lines)
    resultado["errores_lineas"] = errores_lineas

    # 2.b) Si cant_f == 0
    if cant_f == 0:
        resultado["msg"] = "Generar 1er linea box"
        return resultado

    msg_partes = []

    # 2.c) Si cant_f == 1 -> validar primera línea especial y generar filas
    est = None
    if cant_f == 1:
        linea0 = box_lines[0]
        est = 0

        if linea0 != "":
            ch0 = linea0[0]
            resto = linea0[1:].strip()
            partes_rest = resto.split()
            if len(partes_rest) in (4, 5):
                try:
                    x1 = int(partes_rest[0])
                    y1 = int(partes_rest[1])
                    x2 = int(partes_rest[2])
                    y2 = int(partes_rest[3])
                    if len(partes_rest) == 5:
                        page = int(partes_rest[4])
                    else:
                        page = 0
                    est = 1
                except ValueError:
                    est = 0

        resultado["est"] = est

        if est != 1:
            msg_partes.append("Primer linea incorrecta")
            if errores_lineas:
                msg_partes.append("Errores en líneas .box:")
                msg_partes.extend(errores_lineas)
            resultado["msg"] = "\n".join(msg_partes)
            return resultado

        # est == 1 -> generar filas para cada caracter a partir del segundo
        if cant_c > 1:
            with open(ruta_box, "r+", encoding="utf-8", errors="ignore") as fb:
                contenido_actual = fb.read()
                if not contenido_actual.endswith("\n"):
                    fb.write("\n")
                for ch in car_c[1:]:
                    fb.write(f"{ch} {x1} {y1} {x2} {y2} {page}\n")

            # Recargar
            with open(ruta_box, "r", encoding="utf-8", errors="ignore") as fb:
                box_lines_raw = fb.readlines()

            box_lines = [ln.rstrip("\r\n") for ln in box_lines_raw if ln.strip() != ""]
            cant_f = len(box_lines)
            resultado["cant_f"] = cant_f
            resultado["box_content"] = "".join(box_lines_raw)

            # Revalidar TODAS las filas
            errores_lineas, coords_por_fila = _validar_lineas_box(box_lines)
            resultado["errores_lineas"] = errores_lineas

        msg_partes.append("Filas generadas a partir de la primera línea")

    # 2.d) Verificación est1: cant_f == cant_c, caracteres + coordenadas iguales
    est1 = None
    if cant_f == cant_c and cant_c > 0:
        # Usamos coords_por_fila, NO split()
        if coords_por_fila[0] is None:
            est1 = 0
            errores_lineas.append("Fila 1 inválida; no se puede usar como referencia para est1.")
        else:
            ch0, x10, y10, x20, y20, page0 = coords_por_fila[0]
            ref_coords = (x10, y10, x20, y20, page0)
            est1 = 1
            for idx, ch_ref in enumerate(car_c):
                fila_coords = coords_por_fila[idx] if idx < len(coords_por_fila) else None
                if fila_coords is None:
                    est1 = 0
                    errores_lineas.append(
                        f"Fila {idx+1}: inválida o sin coordenadas; no coincide con GT."
                    )
                    break
                ch, x1, y1, x2, y2, page = fila_coords
                if ch != ch_ref:
                    est1 = 0
                    errores_lineas.append(
                        f"Fila {idx+1}: carácter '{ch}' distinto de GT '{ch_ref}'."
                    )
                    break
                if (x1, y1, x2, y2, page) != ref_coords:
                    est1 = 0
                    errores_lineas.append(
                        f"Fila {idx+1}: coordenadas/page difieren de la primera fila."
                    )
                    break

        resultado["est1"] = est1
        if est1 == 1:
            msg_partes.append("Box Correcto (coinciden caracteres y coordenadas con la primera fila).")
        else:
            msg_partes.append("Box Incorrecto (no coinciden caracteres o coordenadas).")

    elif cant_f != 0 and cant_c != 0 and cant_f != cant_c:
        msg_partes.append(
            f"cant_f ({cant_f}) distinto de cant_c ({cant_c})."
        )

    # Mensajes explicativos sobre est (estado de la 1ª línea / generación)
    if resultado["est"] is None:
        if cant_f != 1:
            msg_partes.append(
                "Estado est: no evaluado (el .box tiene más de una fila; "
                "est solo aplica cuando el .box tiene exactamente 1 fila inicial para generar las demás)."
            )
        else:
            msg_partes.append(
                "Estado est: no evaluado (no se pudo interpretar correctamente la primera fila)."
            )

    # Mensajes explicativos sobre est1 (coincidencia completa GT vs BOX)
    if resultado["est1"] is None:
        if cant_f == 0 or cant_c == 0:
            msg_partes.append(
                "Estado est1: no evaluado (no hay filas en el .box o no hay caracteres en el .gt.txt)."
            )
        elif cant_f != cant_c:
            msg_partes.append(
                "Estado est1: no evaluado (la cantidad de filas del .box es distinta a la "
                "cantidad de caracteres del .gt.txt; no se puede verificar coincidencia completa)."
            )
        else:
            # Caso raro: cant_f == cant_c pero algún flujo impidió la evaluación
            msg_partes.append(
                "Estado est1: no evaluado por condición no prevista; revisar errores de filas."
            )

    # Añadir errores de filas al mensaje si existen
    if errores_lineas:
        msg_partes.append("Errores detectados en filas del .box:")
        msg_partes.extend(errores_lineas)

    if not msg_partes:
        msg_partes.append("Procesamiento finalizado.")

    resultado["msg"] = "\n".join(msg_partes)
    return resultado
