# Filters

Es un proyecto de realidad aumentada que genera un portal interactivo en el video de la cámara utilizando el seguimiento de manos en tiempo real. A través de un gesto natural, el usuario puede alternar entre 8 filtros visuales distintos que se renderizan en vivo dentro del portal.

---

## Características

- Seguimiento de manos en tiempo real mediante MediaPipe Hands.
- Portal en perspectiva construido dinámicamente a partir de las puntas de índice y pulgar de ambas manos.
- Ocho filtros visuales aplicados exclusivamente dentro del área del portal.
- Cambio de filtro mediante gesto: acercar las manos activa la transición al siguiente filtro de la secuencia.
- Sistema de histéresis para evitar cambios accidentales por temblores o imprecisión del tracking.

## Filtros incluidos

| Filtro | Descripción |
|--------|-------------|
| `filtro_grid` | Superposición de cuadrícula sobre la imagen original |
| `filtro_1` | Duotono segmentado por umbrales de luminosidad |
| `filtro_2` | Trama de puntos (halftone) en blanco y negro |
| `filtro_3` | Aberración cromática con separación de canales RGB |
| `filtro_5` | Simulación de cámara térmica mediante colormap |
| `filtro_6` | Estilo vintage sepia con viñeteado y grano |
| `filtro_blanco` | Efecto de vidrio esmerilado sobre la imagen |
| `filtro_rosa` | Halftone en duotono rosa-magenta |

## Instalación

Clonar el repositorio:

```bash
git clone https://github.com/mishu006/Filters.git
cd Filters
```

Crear un entorno virtual:

```bash
python -m venv venv
```

Activarlo:

```bash
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS / Linux
```

Instalar las dependencias (versiones exactas probadas):

```bash
pip install -r requirements.lock
```

Con [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip sync requirements.lock
```

`requirements.txt` contiene solo los rangos mínimos; si alguna versión de `requirements.lock` deja de estar disponible, se puede instalar desde `requirements.txt` y regenerar el lock con `uv pip compile requirements.txt --universal -o requirements.lock`.

La primera ejecución descarga automáticamente el modelo de manos de MediaPipe (`models/hand_landmarker.task`, ~8 MB).

## Uso

```bash
python main.py
```

Con la cámara activa, levanta ambas manos con el índice y el pulgar extendidos: el portal se genera automáticamente entre ellas. Acércalas para "cerrarlas" y avanzar al siguiente filtro de la lista. Para finalizar, presiona **`q`** con la ventana activa, cierra la ventana con el botón de cerrar o usa **Alt + F4**.

## Estructura del proyecto

```
Filters/
├── portal_filters/          Paquete con el código fuente
│   ├── __init__.py
│   ├── __main__.py          Permite ejecutar con `python -m portal_filters`
│   ├── app.py               Bucle de captura, ventana y ciclo de filtros
│   ├── hand_tracking.py     Modelo de manos (MediaPipe) y detección de dedos extendidos
│   ├── geometry.py          Geometría del portal y detección del gesto de cierre
│   └── filters.py           Definición de los ocho filtros disponibles
├── models/                  Modelo de MediaPipe (se descarga solo, ignorado por git)
├── main.py                  Punto de entrada: `python main.py`
├── requirements.txt         Dependencias con versiones mínimas
├── requirements.lock        Versiones exactas probadas (generado con uv)
└── README.md
```

## Extender el proyecto

Para agregar un nuevo filtro, basta con definir una función en `portal_filters/filters.py` que reciba un recorte en formato BGR (`numpy.ndarray`) y devuelva un recorte del mismo tamaño:

```python
def filtro_nuevo(roi: np.ndarray) -> np.ndarray:
    return roi
```

Después, incorpórala a la lista `FILTROS` al final del archivo. El ciclo de filtros se ajusta automáticamente a la cantidad de elementos que contenga esa lista.

## Stack técnico

- Python 3.14 (versión con la que se generó `requirements.lock`; con otras versiones, instalar desde `requirements.txt`)
- OpenCV
- MediaPipe (API de tareas `HandLandmarker`)
- NumPy

## Licencia

Este proyecto se distribuye bajo licencia MIT.
