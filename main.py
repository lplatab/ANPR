"""
Pipeline de deteccion de placas vehiculares (YOLOv11) - ANPR.

Etapas:
    1. DESCARGA    - baja dos datasets de Roboflow.
    2. UNION       - los fusiona respetando los splits train / valid / test.
    3. NORMALIZAR  - convierte etiquetas de poligono/OBB a formato caja (bbox).
    4. AUMENTAR    - data augmentation OFFLINE (solo sobre el split train).

Uso:
    1. Copia .env.example a .env y define ROBOFLOW_API_KEY
       (o exporta la variable en tu terminal:  export ROBOFLOW_API_KEY="...").
    2. Activa/desactiva etapas con los flags de la seccion CONFIGURACION.
    3. Ejecuta:  python main.py
"""

import os
import random
import shutil
from pathlib import Path
import hashlib
from collections import defaultdict

import cv2
from dotenv import load_dotenv
from roboflow import Roboflow

from utils import (
    construir_transform,
    dibujar_cajas,
    escribir_labels,
    leer_clases,
    leer_labels,
)

import yaml

# ----------------------------------------------------------------------------
# CONFIGURACION
# ----------------------------------------------------------------------------

load_dotenv()  # carga las variables de un archivo .env si existe

# Pasar la API key
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "TU_API_KEY")

BASE_DIR = Path(__file__).resolve().parent      # carpeta de main.py
DOWNLOAD_DIR = BASE_DIR / "datasets"            # aqui se descargan los crudos
MERGED_DIR = BASE_DIR / "dataset_unido"         # salida del merge + augmentation

SPLITS = ["train", "valid", "test"]
N_AUG = 2                                        # copias aumentadas por imagen de train
SEMILLA = 42

# Flags para re-ejecutar etapas de forma independiente.
# Tras la primera ejecución exitosa puedes poner en False las que ya terminaron.
DESCARGAR = False
UNIR = False
NORMALIZAR = False
AUMENTAR = False

# Definicion de los dos datasets de Roboflow.
DATASETS = [
    {
        "prefijo": "ds1",
        "workspace": "placas-colombia",
        "project": "proyecto-placas-8arfj",
        "version": 2,
        "location": DOWNLOAD_DIR / "proyecto_placas",
    },
    {
        "prefijo": "ds2",
        "workspace": "usco-thj9e",
        "project": "placas-colombia-ixdpr",
        "version": 6,
        "location": DOWNLOAD_DIR / "placas_colombia",
    },
]

random.seed(SEMILLA)


# ----------------------------------------------------------------------------
# 1. DESCARGA
# ----------------------------------------------------------------------------

def descargar_datasets():
    """Descarga cada dataset de Roboflow. Si ya existe, lo omite."""
    print("\n=== 1. DESCARGA ===")
    if API_KEY == "TU_API_KEY":
        raise ValueError(
            "Define tu API key: copia .env.example a .env y completa "
            "ROBOFLOW_API_KEY, o exporta la variable en tu terminal."
        )

    rf = Roboflow(api_key=API_KEY)
    for ds in DATASETS:
        loc = Path(ds["location"])
        if (loc / "data.yaml").exists():
            print(f"  [skip] {ds['prefijo']} ya existe en {loc}")
            continue
        print(f"  Descargando {ds['prefijo']} -> {loc}")
        (rf.workspace(ds["workspace"])
           .project(ds["project"])
           .version(ds["version"])
           .download("yolov11", location=str(loc)))


# ----------------------------------------------------------------------------
# 2. UNION
# ----------------------------------------------------------------------------

def verificar_clases():
    """Confirma que ambos datasets tengan las mismas clases en el mismo orden."""
    clases = [leer_clases(Path(ds["location"]) / "data.yaml") for ds in DATASETS]
    print(f"  Clases ds1: {clases[0]}")
    print(f"  Clases ds2: {clases[1]}")
    if clases[0] != clases[1]:
        raise ValueError(
            "Las clases NO coinciden. Hay que remapear los indices antes de unir."
        )
    print("  Clases coinciden: OK")
    return clases[0]


def unir_datasets(clases):
    """Copia imagenes y labels de ambos datasets al dataset unido, con prefijo."""
    print("\n=== 2. UNION ===")

    # Crear estructura destino
    for s in SPLITS:
        (MERGED_DIR / s / "images").mkdir(parents=True, exist_ok=True)
        (MERGED_DIR / s / "labels").mkdir(parents=True, exist_ok=True)

    total = 0
    for ds in DATASETS:
        origen = Path(ds["location"])
        pref = ds["prefijo"]
        for s in SPLITS:
            for sub in ["images", "labels"]:
                src = origen / s / sub
                if not src.exists():
                    print(f"  [aviso] no existe {src}, se omite")
                    continue
                for f in src.iterdir():
                    if f.is_file():
                        shutil.copy2(f, MERGED_DIR / s / sub / f"{pref}_{f.name}")
                        if sub == "images":
                            total += 1
    print(f"  Imagenes copiadas: {total}")

    # data.yaml combinado
    data_yaml = {
        "train": str(MERGED_DIR / "train" / "images"),
        "val": str(MERGED_DIR / "valid" / "images"),
        "test": str(MERGED_DIR / "test" / "images"),
        "nc": len(clases),
        "names": clases,
    }
    with open(MERGED_DIR / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"  data.yaml creado en {MERGED_DIR / 'data.yaml'}")


# ----------------------------------------------------------------------------
# 3. NORMALIZACION DE ETIQUETAS A CAJAS
# ----------------------------------------------------------------------------

def normalizar_labels_a_cajas():
    """Reescribe TODAS las etiquetas del dataset unido a formato caja YOLO.

    Si alguno de los datasets venia en segmentacion (poligonos) u OBB, esta
    etapa lo convierte a su caja envolvente para dejar un dataset de
    deteccion 100% consistente (5 campos por linea).
    """
    print("\n=== 3. NORMALIZACION DE ETIQUETAS A CAJAS ===")
    convertidas = 0
    for s in SPLITS:
        lbl_dir = MERGED_DIR / s / "labels"
        if not lbl_dir.exists():
            continue
        for txt in lbl_dir.glob("*.txt"):
            lineas = [l for l in txt.read_text().strip().splitlines() if l.strip()]
            # Si todas las lineas ya tienen 5 campos, no hay nada que convertir.
            if all(len(l.split()) == 5 for l in lineas):
                continue
            bboxes, clases = leer_labels(txt)   # ya convierte poligono -> caja
            escribir_labels(txt, bboxes, clases)
            convertidas += 1
    print(f"  Archivos de etiquetas normalizados: {convertidas}")


# ----------------------------------------------------------------------------
# 4. AUGMENTATION OFFLINE (solo train)
# ----------------------------------------------------------------------------

def aumentar_offline():
    """Genera N_AUG copias aumentadas por cada imagen original de train."""
    print("\n=== 4. AUGMENTATION OFFLINE (solo train) ===")
    transform = construir_transform()

    img_dir = MERGED_DIR / "train" / "images"
    lbl_dir = MERGED_DIR / "train" / "labels"

    originales = [f for f in img_dir.iterdir()
                  if f.is_file() and "_aug" not in f.stem]

    generadas, fallidas = 0, 0
    for img_path in originales:
        img = cv2.imread(str(img_path))
        if img is None:
            fallidas += 1
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # HSV/color correcto

        bboxes, clases = leer_labels(lbl_dir / (img_path.stem + ".txt"))

        for i in range(N_AUG):
            try:
                out = transform(image=img, bboxes=bboxes, class_labels=clases)
            except Exception:
                fallidas += 1
                continue

            stem = f"{img_path.stem}_aug{i}"
            out_img = cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_dir / f"{stem}{img_path.suffix}"), out_img)
            escribir_labels(lbl_dir / f"{stem}.txt", out["bboxes"], out["class_labels"])
            generadas += 1

    print(f"  Originales procesadas: {len(originales)}")
    print(f"  Aumentadas generadas:  {generadas}")
    print(f"  Fallidas/omitidas:     {fallidas}")


def guardar_muestras_check(n=3):
    """Dibuja las cajas sobre algunas muestras aumentadas para verificar alineacion."""
    img_dir = MERGED_DIR / "train" / "images"
    lbl_dir = MERGED_DIR / "train" / "labels"
    out_dir = MERGED_DIR / "_check_aug"
    out_dir.mkdir(exist_ok=True)

    muestras = [f for f in img_dir.iterdir() if "_aug" in f.stem][:n]
    for img_path in muestras:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        bboxes, _ = leer_labels(lbl_dir / (img_path.stem + ".txt"))
        img = dibujar_cajas(img, bboxes)
        cv2.imwrite(str(out_dir / img_path.name), img)
    print(f"  Muestras de verificacion en: {out_dir}")


# ----------------------------------------------------------------------------
# VERIFICACION FINAL
# ----------------------------------------------------------------------------

def verificar_conteos():
    print("\n=== CONTEOS FINALES ===")
    for s in SPLITS:
        imgs = len(list((MERGED_DIR / s / "images").glob("*")))
        lbls = len(list((MERGED_DIR / s / "labels").glob("*.txt")))
        print(f"  {s}: {imgs} imagenes, {lbls} etiquetas")

def verificar_fugas():
    """Busca imagenes identicas (byte a byte) que aparezcan en mas de un split.
    Si una misma imagen esta en train y en valid/test, hay fuga de datos."""
    print("\n=== VERIFICACION DE FUGAS ENTRE SPLITS ===")

    def hash_img(p):
        return hashlib.md5(p.read_bytes()).hexdigest()

    hashes = defaultdict(list)
    for s in SPLITS:
        img_dir = MERGED_DIR / s / "images"
        if not img_dir.exists():
            continue
        for f in img_dir.iterdir():
            if f.is_file():
                hashes[hash_img(f)].append(f"{s}/{f.name}")

    fugas = 0
    for h, paths in hashes.items():
        splits = {p.split("/")[0] for p in paths}
        if len(splits) > 1:                 # misma imagen en mas de un split
            print(f"  FUGA: {paths}")
            fugas += 1
    print(f"  Imagenes duplicadas entre splits: {fugas}")
    if fugas == 0:
        print("  OK: no hay fugas entre splits.")

# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------

def main():
    if DESCARGAR:
        descargar_datasets()

    if UNIR:
        clases = verificar_clases()
        unir_datasets(clases)

    if NORMALIZAR:
        normalizar_labels_a_cajas()

    if AUMENTAR:
        aumentar_offline()
        guardar_muestras_check()

    verificar_conteos()
    verificar_fugas()     
    print("\nListo. Dataset final en:", MERGED_DIR)


if __name__ == "__main__":
    main()
