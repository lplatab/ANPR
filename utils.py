"""
Funciones auxiliares para el pipeline de deteccion de placas (ANPR).

Aqui viven las utilidades "puras" (sin estado global ni configuracion):
lectura/escritura de etiquetas YOLO, lectura de clases, el pipeline de
augmentation y el dibujo de cajas para verificacion visual.
"""

from pathlib import Path

import cv2
import yaml
import albumentations as A


# ----------------------------------------------------------------------------
# CLASES
# ----------------------------------------------------------------------------

def leer_clases(ruta_yaml):
    """Lee la lista de nombres de clase desde un data.yaml de Roboflow."""
    with open(ruta_yaml) as f:
        return yaml.safe_load(f).get("names")


# ----------------------------------------------------------------------------
# ETIQUETAS (formato YOLO)
# ----------------------------------------------------------------------------

def leer_labels(ruta_txt):
    """Devuelve (bboxes, clases) en formato YOLO [x_c, y_c, w, h].

    Acepta tanto lineas de deteccion (5 tokens: clase x y w h) como lineas
    de segmentacion / OBB (poligonos: clase x1 y1 x2 y2 ...), convirtiendo
    estas ultimas a su caja envolvente. Si no hay archivo o esta vacio,
    devuelve listas vacias.
    """
    bboxes, clases = [], []
    if not ruta_txt.exists():
        return bboxes, clases

    for linea in ruta_txt.read_text().strip().splitlines():
        partes = linea.split()
        if not partes:
            continue

        # int(float(...)) tolera clases escritas como "0" o como "0.0"
        c = int(float(partes[0]))
        vals = list(map(float, partes[1:]))

        if len(vals) == 4:                              # deteccion: x y w h
            x, y, w, h = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:     # poligono: x1 y1 x2 y2 ...
            xs, ys = vals[0::2], vals[1::2]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
            x = (x_min + x_max) / 2
            y = (y_min + y_max) / 2
            w = x_max - x_min
            h = y_max - y_min
        else:
            continue                                    # formato inesperado: omitir

        # albumentations exige que las cajas esten en el rango [0, 1]
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)

        clases.append(c)
        bboxes.append([x, y, w, h])
    return bboxes, clases


def escribir_labels(ruta_txt, bboxes, clases):
    """Escribe etiquetas en formato YOLO de deteccion (5 campos por linea).

    La clase se fuerza a entero con int(c) porque albumentations puede
    devolverla como flotante (0.0) y YOLO espera un indice entero.
    """
    lineas = [
        f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
        for c, (x, y, w, h) in zip(clases, bboxes)
    ]
    ruta_txt.write_text("\n".join(lineas))


# ----------------------------------------------------------------------------
# AUGMENTATION
# ----------------------------------------------------------------------------

def construir_transform():
    """Pipeline de augmentation pensado para placas.

    Importante: SIN flips horizontales/verticales, porque espejarian el
    texto de la placa y generarian etiquetas no realistas.
    """
    return A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.4),
            A.RandomGamma(p=0.3),
            A.OneOf([
                A.MotionBlur(blur_limit=5),
                A.GaussianBlur(blur_limit=5),
                A.MedianBlur(blur_limit=5),
            ], p=0.3),
            A.GaussNoise(p=0.3),
            A.Rotate(limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(0.0, 0.06), shear=(-5, 5), p=0.4),
            A.Perspective(scale=(0.02, 0.06), p=0.3),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
        ),
    )


# ----------------------------------------------------------------------------
# VERIFICACION VISUAL
# ----------------------------------------------------------------------------

def dibujar_cajas(img, bboxes, color=(0, 0, 255), grosor=3):
    """Dibuja cajas YOLO normalizadas sobre una imagen (BGR de OpenCV)."""
    H, W = img.shape[:2]
    for x, y, w, h in bboxes:
        x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H)
        x2, y2 = int((x + w / 2) * W), int((y + h / 2) * H)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, grosor)
    return img
