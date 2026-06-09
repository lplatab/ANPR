# Dataset (database.md)

Descripción del dataset de detección de placas resultante del pipeline.

---

## Origen de los datos

El dataset final combina dos proyectos de Roboflow:

| Prefijo | Workspace          | Proyecto                 | Versión | Formato original    |
|---------|--------------------|--------------------------|---------|---------------------|
| `ds1`   | `placas-colombia`  | `proyecto-placas-8arfj`  | 2       | Detección (cajas)   |
| `ds2`   | `usco-thj9e`       | `placas-colombia-ixdpr`  | 6       | Segmentación (polígonos) |

Cada archivo del dataset unido conserva su prefijo de origen (`ds1_...`,
`ds2_...`) para poder rastrear de qué dataset proviene.

---

## Clases

El dataset tiene **una sola clase**:

| Índice | Nombre  |
|--------|---------|
| 0      | `placa` |

Ambos datasets de origen declaran la misma clase en el mismo orden, por lo que
no fue necesario remapear índices al unirlos.

---

## Splits y conteos actuales

Tras ejecutar el pipeline completo (incluyendo la augmentation offline sobre
`train`), los conteos fueron:

| Split   | Imágenes | Etiquetas | Notas                                        |
|---------|----------|-----------|----------------------------------------------|
| `train` | 12 082   | 12 082    | 4 128 originales + 7 954 aumentadas          |
| `valid` | 162      | 162       | sin augmentation                             |
| `test`  | 125      | 125       | sin augmentation                             |

En todos los splits el número de imágenes coincide con el de etiquetas, lo que
confirma que cada imagen tiene su archivo de anotación correspondiente.

> **Nota sobre el balance:** los conjuntos de validación (162) y prueba (125) son
> pequeños frente a `train`. Conviene tenerlo en cuenta al interpretar las
> métricas, ya que con pocas imágenes de validación los resultados pueden
> fluctuar entre épocas. Este reparto proviene de cómo estaban divididos los
> datasets originales en Roboflow.

---

## Formato de las etiquetas

Las anotaciones siguen el formato **YOLO de detección**: un archivo `.txt` por
imagen, con el mismo nombre base. Cada línea representa un objeto:

```
<clase> <x_centro> <y_centro> <ancho> <alto>
```

- `clase` es un índice entero (aquí siempre `0`).
- Las cuatro coordenadas están **normalizadas** al rango `[0, 1]` respecto al
  ancho y alto de la imagen.
- `x_centro`, `y_centro` son el centro de la caja; `ancho`, `alto` su tamaño.

Ejemplo:

```
0 0.512300 0.487600 0.184500 0.092300
```

Las etiquetas del dataset `ds2`, que originalmente eran polígonos de
segmentación, fueron convertidas a este formato tomando la caja envolvente de
cada polígono (ver etapa de normalización en [`workflows.md`](workflows.md)).

---

## Estructura en disco

```
dataset_unido/
├── data.yaml
├── train/
│   ├── images/   (imagenes originales + copias _aug)
│   └── labels/   (un .txt por imagen)
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── _check_aug/   (muestras con cajas dibujadas, solo verificacion)
```

---

## data.yaml

El archivo `dataset_unido/data.yaml` es el que consume el entrenamiento de YOLO.
Su contenido tiene esta forma:

```yaml
train: <ruta>/dataset_unido/train/images
val:   <ruta>/dataset_unido/valid/images
test:  <ruta>/dataset_unido/test/images
nc: 1
names:
  - placa
```

- `train`, `val`, `test` apuntan a las carpetas de imágenes de cada split.
- `nc` es el número de clases.
- `names` es la lista de nombres de clase, en orden de índice.
