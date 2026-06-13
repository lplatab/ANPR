"""
Pipeline ANPR de produccion: deteccion de placa (YOLO11s) + lectura OCR (PaddleOCR).

Procesa una imagen suelta o todas las imagenes de una carpeta, guarda las
imagenes anotadas y un CSV con el texto de placa detectado.

Uso:
    python ANPR_Produccion.py

Ajusta las rutas y parametros en la seccion CONFIGURACION.
"""
import csv
import re
from pathlib import Path

import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ----------------------------------------------------------------------------
# CONFIGURACION
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODELO = BASE_DIR / "models" / "best_unido.pt"   # mejor modelo (dataset unido)
INPUT = BASE_DIR / "entradas"                     # imagen suelta O carpeta de imagenes
OUTPUT = BASE_DIR / "resultados"                  # aqui se guardan las salidas

CONF_MIN = 0.7          # confianza minima para aceptar una deteccion
PADDING = 25            # margen (px) alrededor de la placa al recortar
CLASE_PLACA = 0         # indice de la clase "placa"

WHITELIST = re.compile(r"^[A-Z0-9]+$")
PLACA_PATTERN = re.compile(r"[A-Z]{3}[0-9]{3}")   # placa de carro colombiana
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ----------------------------------------------------------------------------
# CARGA DE MODELOS (una sola vez, no dentro del bucle)
# ----------------------------------------------------------------------------
print("Cargando modelos...")
model = YOLO(str(MODELO))
ocr = PaddleOCR(use_angle_cls=True, lang="en")


def _altura(box):
    """Altura (px) de una caja de texto del OCR (soporta cajas de 2 o 4 puntos)."""
    ys = list(box[1::2])
    return max(ys) - min(ys)


def leer_placa(plate_image):
    """OCR del recorte: descarta la ciudad (texto pequeno) y extrae el formato de placa.

    Devuelve (texto, valida); 'valida' indica si cumple el formato
    de placa colombiana (3 letras + 3 numeros).
    """
    try:
        result_ocr = ocr.predict(cv2.cvtColor(plate_image, cv2.COLOR_BGR2RGB))
        boxes = list(result_ocr[0]["rec_boxes"])
        texts = list(result_ocr[0]["rec_texts"])
    except (IndexError, KeyError, TypeError):
        return "", False
    if not texts:
        return "", False

    fragmentos = list(zip(boxes, texts))
    # 1) quedarnos solo con el texto GRANDE (el numero) y descartar la
    #    ciudad/departamento, que va impresa en letra mas pequena
    altura_max = max(_altura(b) for b, _ in fragmentos)
    grandes = [(b, t) for b, t in fragmentos if _altura(b) >= 0.6 * altura_max]

    # 2) ordenar de izquierda a derecha y limpiar a solo A-Z0-9
    grandes.sort(key=lambda b: min(b[0][::2]))
    crudo = "".join(t for _, t in grandes).upper()
    limpio = "".join(c for c in crudo if WHITELIST.fullmatch(c))

    # 3) extraer el formato de placa colombiana (3 letras + 3 numeros)
    m = PLACA_PATTERN.search(limpio)
    if m:
        return m.group(), True       # placa valida, ciudad descartada
    return limpio, False             # no cumple el formato -> revisar manualmente


def procesar_imagen(img_path, out_dir):
    """Detecta placas en una imagen, las lee y guarda la imagen anotada."""
    image = cv2.imread(str(img_path))
    if image is None:
        print(f"  [omitida] no se pudo leer {img_path.name}")
        return []

    h, w = image.shape[:2]
    detecciones = []
    results = model(image, verbose=False)

    for result in results:
        idx_placas = (result.boxes.cls == CLASE_PLACA).nonzero(as_tuple=True)[0]
        for idx in idx_placas:
            conf = result.boxes.conf[idx].item()
            if conf < CONF_MIN:
                continue

            xyxy = result.boxes.xyxy[idx].squeeze().tolist()
            x1, y1, x2, y2 = (int(v) for v in xyxy)

            # recorte con padding LIMITADO a los bordes de la imagen
            rx1, ry1 = max(0, x1 - PADDING), max(0, y1 - PADDING)
            rx2, ry2 = min(w, x2 + PADDING), min(h, y2 + PADDING)
            plate_image = image[ry1:ry2, rx1:rx2]
            if plate_image.size == 0:
                continue

            texto, valida = leer_placa(plate_image)
            detecciones.append({
                "imagen": img_path.name,
                "placa": texto,
                "valida": valida,
                "conf": round(conf, 3),
            })

            # dibujar el resultado sobre la imagen ("?" si la lectura es dudosa)
            etiqueta = texto if valida else f"{texto}?"
            color = (0, 255, 0) if valida else (0, 165, 255)   # verde / naranja
            cv2.rectangle(image, (x1, max(0, y1 - 50)), (x2, y1), color, -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, etiqueta, (x1 + 2, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
            estado = "OK" if valida else "REVISAR"
            print(f"  {img_path.name}: '{texto}' [{estado}] (conf {conf:.2f})")

    cv2.imwrite(str(out_dir / img_path.name), image)
    return detecciones


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # reunir imagenes: acepta una sola imagen o una carpeta completa
    if INPUT.is_file():
        imagenes = [INPUT]
    elif INPUT.is_dir():
        imagenes = sorted(f for f in INPUT.iterdir()
                          if f.is_file() and f.suffix.lower() in EXTENSIONES)
    else:
        print(f"La ruta de entrada no existe: {INPUT}")
        return

    if not imagenes:
        print(f"No se encontraron imagenes en {INPUT}")
        return

    print(f"Procesando {len(imagenes)} imagen(es)...")
    todas = []
    for img_path in imagenes:
        todas.extend(procesar_imagen(img_path, OUTPUT))

    # guardar CSV con todos los resultados
    csv_path = OUTPUT / "placas_detectadas.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["imagen", "placa", "valida", "conf"])
        writer.writeheader()
        writer.writerows(todas)

    validas = sum(1 for d in todas if d["valida"])
    print(f"\nListo. {len(todas)} placa(s) detectada(s); {validas} con formato valido.")
    print(f"Imagenes anotadas y CSV en: {OUTPUT}")


if __name__ == "__main__":
    main()