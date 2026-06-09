# Workflows del pipeline

Este documento describe en detalle cada etapa de `main.py`, qué produce y cómo
re-ejecutar solo una parte sin repetir el trabajo ya hecho.

El pipeline tiene cuatro etapas, cada una controlada por un *flag* booleano en
la sección **CONFIGURACIÓN** de `main.py`:

```python
DESCARGAR  = True
UNIR       = True
NORMALIZAR = True
AUMENTAR   = True
```

Poner un flag en `False` salta esa etapa. Esto es útil porque las etapas
escriben sus resultados en disco, así que una vez completada una, no hace falta
repetirla en las siguientes corridas.

---

## Etapa 1 — DESCARGA (`descargar_datasets`)

Descarga los dos datasets de Roboflow definidos en la lista `DATASETS`, cada uno
en formato YOLOv11, dentro de la carpeta `datasets/`.

- Si un dataset ya existe (detecta su `data.yaml`), lo **omite** para no
  volver a descargarlo.
- Si la API key no está configurada, lanza un error claro antes de intentar
  conectarse.

**Salida:** `datasets/proyecto_placas/` y `datasets/placas_colombia/`, cada uno
con sus splits `train/`, `valid/`, `test/`.

---

## Etapa 2 — UNIÓN (`verificar_clases` + `unir_datasets`)

Primero verifica que ambos datasets tengan **las mismas clases en el mismo
orden** (si no coinciden, se detiene, porque habría que remapear los índices).
Luego copia todas las imágenes y etiquetas al dataset unificado, anteponiendo un
prefijo (`ds1_`, `ds2_`) a cada archivo para evitar colisiones de nombres.

Finalmente genera el `data.yaml` combinado que apunta a las rutas de cada split
y declara el número de clases (`nc`) y sus nombres (`names`).

**Salida:** `dataset_unido/` con la estructura `train|valid|test / images|labels`
y el archivo `dataset_unido/data.yaml`.

---

## Etapa 3 — NORMALIZACIÓN (`normalizar_labels_a_cajas`)

Recorre **todas** las etiquetas del dataset unido y convierte cualquier línea
que no esté en formato caja (5 campos: `clase x y w h`) a su caja envolvente.

Esto es necesario porque uno de los datasets de origen venía exportado como
**segmentación (polígonos)**, con líneas de muchos más valores
(`clase x1 y1 x2 y2 ...`). La función toma el mínimo y máximo de las coordenadas
del polígono para calcular el rectángulo que lo contiene, dejando todas las
etiquetas en formato de detección consistente.

- Las líneas que ya tienen 5 campos se dejan intactas.
- La clase se normaliza a entero, evitando valores como `0.0`.

**Salida:** los mismos archivos `.txt` del dataset unido, reescritos en formato
caja donde haga falta.

> Esta etapa debe ejecutarse **antes** de la augmentation, para que las copias
> aumentadas se generen a partir de etiquetas ya consistentes.

---

## Etapa 4 — AUGMENTATION OFFLINE (`aumentar_offline` + `guardar_muestras_check`)

Aplica *data augmentation* **solo sobre el split `train`**. Por cada imagen
original genera `N_AUG` copias transformadas (por defecto 2), con sufijo `_augN`
en el nombre.

Las transformaciones (definidas en `utils.construir_transform`) incluyen cambios
de brillo/contraste, color, desenfoques, ruido, rotaciones leves, afinidades y
perspectiva. **No** se usan *flips*, porque espejarían el texto de la placa.

Las cajas se transforman junto con la imagen usando albumentations en formato
YOLO, y las copias que pierden demasiado de la placa (visibilidad < 0.3) se
descartan automáticamente.

`guardar_muestras_check` dibuja las cajas sobre unas pocas muestras aumentadas
y las guarda en `dataset_unido/_check_aug/` para verificación visual.

**Salida:** imágenes y etiquetas `_aug` añadidas a `dataset_unido/train/`, más la
carpeta `_check_aug/` con las muestras de control.

> La augmentation **nunca** se aplica a `valid` ni `test`, para no contaminar la
> evaluación del modelo.

---

## Re-ejecución selectiva

Tras una primera ejecución exitosa, el caso más común es querer **repetir solo la
augmentation** (por ejemplo, para probar otros parámetros). Como descarga, unión
y normalización ya quedaron en disco:

```python
DESCARGAR  = False
UNIR       = False
NORMALIZAR = False
AUMENTAR   = True
```

La augmentation filtra los archivos que ya contienen `_aug` en el nombre, así que
re-ejecutarla sobrescribe las copias existentes sin duplicarlas.

Si quisieras reconstruir todo desde cero, borra las carpetas `datasets/` y
`dataset_unido/` y vuelve a poner los cuatro flags en `True`.

---

## Verificación final (`verificar_conteos`)

Siempre se ejecuta al final e imprime, por cada split, cuántas imágenes y
cuántas etiquetas hay. Un dataset sano tiene el **mismo número** de imágenes y
etiquetas en cada split.
