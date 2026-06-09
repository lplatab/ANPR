# ANPR — Detección de Placas Vehiculares (YOLOv11)

Pipeline para construir un dataset de detección de placas vehiculares a partir
de dos datasets de [Roboflow](https://roboflow.com), unificándolos, normalizando
sus etiquetas a formato caja (bounding box) y aplicando *data augmentation*
offline sobre el conjunto de entrenamiento.

El resultado es un dataset limpio y consistente en formato YOLOv11, listo para
entrenar un modelo de detección.

---

## Estructura del proyecto

```
ANPR/
├── main.py            # Orquesta el pipeline (descarga, union, normalizacion, augmentation)
├── utils.py           # Funciones auxiliares (lectura/escritura de labels, transforms, dibujo)
├── requirements.txt   # Dependencias de Python
├── .env.example       # Plantilla de variables de entorno
├── .gitignore         # Archivos y carpetas que git debe ignorar
├── README.md          # Este archivo
├── workflows.md       # Detalle de cada etapa del pipeline y como re-ejecutarlas
├── database.md        # Descripcion del dataset: clases, splits, formato y conteos
│
├── datasets/          # (generado) datasets crudos descargados de Roboflow
└── dataset_unido/     # (generado) dataset final unificado + aumentado
    ├── train/         #   images/ + labels/  (incluye copias _aug)
    ├── valid/         #   images/ + labels/
    ├── test/          #   images/ + labels/
    ├── data.yaml      #   configuracion para el entrenamiento YOLO
    └── _check_aug/    #   muestras con cajas dibujadas para verificacion visual
```

Las carpetas `datasets/` y `dataset_unido/` no se versionan en git porque son
pesadas y se regeneran ejecutando `main.py`.

---

## Requisitos previos

- Python 3.9 o superior.
- Una cuenta de Roboflow con acceso a los dos datasets configurados.
- Tu API key de Roboflow (la obtienes en https://app.roboflow.com/settings/api).

---

## Instalación

1. Clona el repositorio y entra en la carpeta del proyecto.

2. Crea y activa un entorno virtual:

   ```bash
   python -m venv venv
   source venv/bin/activate        # en Windows: venv\Scripts\activate
   ```

3. Instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

4. Configura tu API key. Copia la plantilla y edita el archivo `.env`:

   ```bash
   cp .env.example .env
   ```

   Luego abre `.env` y reemplaza el valor por tu key real:

   ```
   ROBOFLOW_API_KEY=tu_api_key_real
   ```

   > Como alternativa, puedes exportar la variable en tu terminal:
   > `export ROBOFLOW_API_KEY="tu_api_key_real"`. El script intenta cargar
   > primero el `.env` y, si no existe, usa la variable de entorno.

---

## Uso

Ejecuta el pipeline completo:

```bash
python main.py
```

El script realiza cuatro etapas, controladas por *flags* al inicio de `main.py`
(`DESCARGAR`, `UNIR`, `NORMALIZAR`, `AUMENTAR`). En la primera corrida conviene
dejarlas todas en `True`. Para más detalle sobre cada etapa y cómo re-ejecutar
solo una parte, consulta [`workflows.md`](workflows.md).

Al terminar, revisa la carpeta `dataset_unido/_check_aug/` para confirmar
visualmente que las cajas quedaron bien alineadas sobre las placas.

---

## Documentación adicional

- [`workflows.md`](workflows.md) — Qué hace cada etapa del pipeline y cómo re-ejecutarlas de forma independiente.
- [`database.md`](database.md) — Descripción del dataset resultante: clases, splits, formato de etiquetas y conteos.

---

## Próximos pasos

Con el dataset ya construido en `dataset_unido/`, el siguiente paso es el
entrenamiento del modelo YOLOv11 usando el archivo `dataset_unido/data.yaml`.
La dependencia `ultralytics` (comentada en `requirements.txt`) se activará en
esa fase.
