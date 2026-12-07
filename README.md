# Red neuronal para leer captchas

Plantilla para entrenar una red neuronal que lee **un tipo de captcha**: tú pones las imágenes,
las etiquetas a mano, las limpias, entrenas y pruebas. Todo en Python, con scripts numerados
que se corren en orden.

> **Un repositorio = un captcha.** Este proyecto es de un solo uso: si quieres entrenar otro
> captcha (otro sitio), haz una **copia nueva del repositorio** y empieza desde cero.

> **¿No conoces las librerías o algún término?** Lee **[`docs/GLOSARIO.md`](docs/GLOSARIO.md)**.
> Explica cada concepto y dónde aparece en el código, las librerías, el recorrido de una imagen
> con sus tamaños reales, y los modismos de Python y numpy (`axis=-1`, `np.stack`, `[..., None]`...).

---

## ¿Cómo funciona?

Una red neuronal aprende **viendo ejemplos con su respuesta**. Por eso el trabajo es:
conseguir captchas, decirle a la computadora qué dice cada uno, y dejar que la red aprenda de ellos.

1. **Tú pones los captchas** descargados en la carpeta `datos/01_originales`.
2. **Escribes lo que dice cada uno** con `01_etiquetar.py`. El script guarda una copia de cada
   imagen con la respuesta en el nombre (`0001 aB3x9.png`) en `datos/02_etiquetadas`.
3. **Revisas qué tienes** con `02_analizar.py`: qué letras y números usa el captcha, cuántos
   caracteres tiene, y si te faltan ejemplos de algún carácter.
4. **Limpias las imágenes** con `03_limpiar.py`: quita líneas, puntos y fondo para que solo quede
   el texto en negro sobre blanco (guarda en `datos/03_limpias`). Como cada captcha es distinto,
   esta limpieza se ajusta con ayuda de una IA usando los textos de la carpeta `prompts/`.
5. **Entrenas la red** con `04_entrenar.py`. Las imágenes limpias se reparten así:
   - **70%** para que la red aprenda,
   - **15%** para ir revisando si mejora y decidir cuándo parar,
   - **15%** que se guardan sin usar, para la prueba final.

   La red entrenada queda en `modelo/captcha.keras`.
6. **Pruebas la red** con `05_predecir.py`: lee el 15% que nunca vio y te dice qué porcentaje
   acertó. Esa es la calificación real. El mismo script lee captchas nuevos.

| Paso | Script | Qué hace | Lee de | Guarda en |
|---|---|---|---|---|
| 1 | `01_etiquetar.py` | Ventana para escribir lo que dice cada captcha; cuenta los caracteres usados | `datos/01_originales` | `datos/02_etiquetadas` |
| 2 | `02_analizar.py` | Reporte de caracteres, largos, tamaños y avisos | `datos/02_etiquetadas` | `resultados/02_analisis.txt` |
| 3 | `03_limpiar.py` | Deja el texto negro sobre blanco | `datos/02_etiquetadas` | `datos/03_limpias` |
| 4 | `04_entrenar.py` | Entrena la red (70% aprende, 15% ajusta) | `datos/03_limpias` | `modelo/` |
| 5 | `05_predecir.py` | Prueba final con el 15% restante, o lee captchas nuevos | `modelo/` | `resultados/` |
| 6 | `06_demostracion.py` | Ventana para la demostración en vivo: captcha por captcha, original, limpia y lo que leyó | `modelo/` | (nada) |

`comun.py` no se ejecuta: tiene las carpetas y funciones que comparten todos los scripts.

### ¿Puedo detenerlo y seguir después?

Sí, en todos los pasos:Ñ

| Paso | Si lo detienes | Al volver a correrlo |
|---|---|---|
| 1 Etiquetar | Lo etiquetado ya está guardado (cada imagen se guarda al dar Enter) | Te muestra solo las que faltan y sigue la numeración |
| 2 Analizar | No guarda nada a medias | Vuelve a analizar todo (tarda segundos) |
| 3 Limpiar | Puede quedar a medias | Vuelve a limpiar **todas** desde cero (tarda poco) |
| 4 Entrenar | Con **Ctrl+C**: guarda el avance hasta la última época terminada | **Sigue desde esa época**, con el mismo ritmo de aprendizaje. Para empezar de nuevo: `--desde-cero` |
| 5 Predecir | No guarda nada a medias | Vuelve a leer todo |

En el paso 4 la **mejor red hasta el momento** siempre está guardada en `modelo/captcha.keras`.
Puedes probarla con `05_predecir.py` aunque el entrenamiento no haya terminado.

---

## 0. Instalación (una sola vez por máquina)

**Requisitos:** Python **3.10 a 3.13** (probado con 3.12) y git. No hace falta tarjeta de video:
todo corre en CPU.

```bash
# 1. Clonar (o copiar) el repositorio con el nombre de TU captcha
git clone <url-de-este-repo> captcha-misitio
cd captcha-misitio

# 2. Crear el entorno virtual (una carpeta .venv con su propio Python y librerías)
python -m venv .venv
```

**3. Activar el entorno virtual** (cada vez que abras una terminal nueva):

| Sistema | Comando |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

Sabes que está activo porque la terminal muestra `(.venv)` al inicio.

```bash
# 4. Instalar las librerías
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Se instalan Keras 3 con PyTorch (versión CPU), numpy, Pillow, OpenCV y matplotlib.
Pesa unos cientos de MB y tarda algunos minutos la primera vez.

> **Problemas comunes al instalar**
> - **PowerShell no deja activar** ("la ejecución de scripts está deshabilitada"):
>   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a intentar.
> - **Error de "Long Path" en Windows** al instalar torch: la carpeta del proyecto está en una
>   ruta muy larga. Muévela a algo corto (ej. `C:\proyectos\captcha-misitio`) o
>   [habilita las rutas largas](https://pip.pypa.io/warnings/enable-long-paths).
> - **Linux: `No module named tkinter`** al etiquetar: `sudo apt install python3-tk`.
> - **`python` no existe** (Linux/macOS): usa `python3` para crear el venv; ya activado, `python` funciona.

---

## 1. Poner los captchas originales

Copia los captchas descargados en **`datos/01_originales/`** (ahí hay un archivo
`AQUI_PON_LOS_ARCHIVOS_ORIGINALES.txt` que lo recuerda).

- **El nombre no importa** y no tienen que estar enumerados: `captcha_1.png`, `645hgdfhdfgyg5`,
  `hbgfy456g.jpg`... Funcionan incluso **sin extensión**: el script revisa el contenido para saber
  si es una imagen. Los numera él mismo (0001, 0002...) al etiquetarlos.
- Cualquier formato de imagen: png, jpg, gif, bmp, webp, tif.
- Mientras más, mejor: descarga **miles** si puedes, aunque solo etiquetes una parte.
- Puedes agregar más originales en cualquier momento, incluso a mitad del etiquetado.
- Las imágenes **nunca se suben a GitHub** (están en `.gitignore`).

## 2. Etiquetar — `python 01_etiquetar.py`

Abre una ventana con cada captcha; escribes lo que dice y **Enter**. Se guarda una copia en
`datos/02_etiquetadas/` con el nombre `0001 VALOR.png`: **el nombre del archivo es la etiqueta**.

- Abajo verás un tablero con **cuántas veces has usado cada carácter** de `0-9`, `A-Z` y `a-z`
  (en rojo los que aún no salen). Así descubres qué caracteres usa el captcha.
- **Saltar** las ilegibles; **Ctrl+Z** deshace la última. Puedes cerrar y seguir otro día.
- Arriba del script puedes configurar `LARGO_ESPERADO` (avisa si escribes otro largo) y
  `CONVERTIR` (si el captcha no distingue mayúsculas/minúsculas, convierte todo a una).
- ¿Cuántas? **Mínimo 300**, ideal **500 o más**. Más etiquetas = mejor red.
- Si tus originales **ya traen la respuesta en el nombre** (ej. `aB3x9.png`):
  `python 01_etiquetar.py --importar-nombres` y no tienes que escribir nada.
- **Corregir una etiqueta**: renombra el archivo en `datos/02_etiquetadas` (conserva el número).

## 3. Analizar — `python 02_analizar.py`

Revisa lo etiquetado y guarda el reporte en `resultados/02_analisis.txt`:

- Caracteres que se usan (y cuáles **nunca** salen: suelen ser los que el sitio evita, como `0`/`O`, `1`/`l`).
- Si usa mayúsculas **y** minúsculas.
- Largo de los captchas (fijo o variable: la red soporta ambos).
- Tamaño de las imágenes y el tamaño de entrada que usará la red.
- **Avisos** de caracteres con pocos ejemplos: etiqueta más captchas hasta que no haya avisos graves.

Córrelo varias veces mientras etiquetas.

## 4. Limpiar — `python 03_limpiar.py`

Deja el texto **negro sobre fondo blanco** sin líneas ni ruido. La red aprende mucho mejor y con
menos ejemplos si solo ve el texto.

El script trae una **limpieza base genérica** (umbral automático, filtro de mediana, apertura,
cierre y borrado de manchas chicas, todo configurable en `PARAMETROS`). Cada captcha es distinto,
así que lo normal es **adaptarla con una IA**:

1. `python 03_limpiar.py --muestra` → genera `resultados/03_muestra_limpieza.png` (original | limpia).
2. Usa el prompt de **[`prompts/01_prompt_inicio_limpieza.md`](prompts/01_prompt_inicio_limpieza.md)**
   con Claude Code (o el chat que prefieras) para que adapte la función `limpiar()`.
3. Revisa la hoja de muestra, describe lo que falla y pide la corrección. Ejemplos de cómo
   pedirlo en **[`prompts/02_tips_para_corregir.md`](prompts/02_tips_para_corregir.md)**.
4. Repite 2-3 hasta que se vea bien en la mayoría.
5. `python 03_limpiar.py` (sin `--muestra`) → limpia **todas** en `datos/03_limpias/` y dice qué %
   quedó con tantas manchas como caracteres (`resultados/03_limpieza.txt`).

> Si el captcha ya viene limpio, pon `LIMPIAR = False` en `03_limpiar.py` (solo pasa a grises).
> La misma función `limpiar()` la usa `05_predecir.py` con los captchas nuevos, así que en
> producción se limpian exactamente igual que en el entrenamiento.

## 5. Entrenar — `python 04_entrenar.py`

Entrena **una sola red, directa** (sin etapas previas) con todas las imágenes limpias.

```bash
python 04_entrenar.py --epocas 5   # prueba rápida: confirma que todo funciona (no aprenderá aún)
python 04_entrenar.py              # entrenamiento completo (o sigue donde se quedó)
python 04_entrenar.py --desde-cero # ignora el avance guardado y empieza de nuevo
python 04_entrenar.py --tabla-keras # al inicio muestra la tabla técnica de Keras en vez de la explicada
```

> Si haces la prueba rápida con `--epocas 5`, después corre el completo con `--desde-cero`.
> Si no, seguirá a partir de esas 5 épocas.

**División de los datos** (al azar, siempre igual gracias a `SEMILLA`):

| Parte | % | Para qué |
|---|---|---|
| Entrenamiento | 70% | La red aprende con ellas (ajusta sus pesos). |
| Validación (ajuste) | 15% | No aprende de ellas; deciden **cuándo parar**, cuándo bajar el ritmo de aprendizaje y cuál es la **mejor versión** de la red. |
| Prueba | 15% | **No se usan aquí.** Se guardan en `resultados/04_division.json` y se evalúan en el paso 5: es la medida honesta de qué tan bien lee captchas nuevos. |

**Qué verás:** primero una tabla de la red paso por paso; luego una línea por época:

```
época  12/300 | error al estudiar  14.210 | error en práctica  13.987  * mejor | 14 s
```

- **error al estudiar** (`loss`): error con las imágenes de entrenamiento.
- **error en práctica** (`val_loss`): error con las de validación, que no estudia. Más bajo = mejor.
- **\* mejor**: el error en práctica más bajo hasta ahora; esa red se guarda en `modelo/captcha.keras`.
- Cada 5 épocas imprime el % de captchas completos acertados en validación.

> Las primeras épocas suele leer **nada** (`''`) y el error casi no baja: es normal. De pronto
> "despega" (suele ser entre la época 10 y 40) y el porcentaje sube rápido.

- Con pocos datos, la pérdida puede quedarse **casi igual muchas épocas** y de repente bajar:
  es normal (el CTC "engancha"). Por eso la paciencia es de 40 épocas.
- Se detiene solo (**paro anticipado**) cuando la validación deja de mejorar, y se queda con los
  mejores pesos.
- **Puedes detenerlo con Ctrl+C** cuando quieras. Al volver a correr `python 04_entrenar.py`
  sigue desde la última época terminada. Si mientras tanto agregaste o quitaste imágenes, te pedirá
  empezar con `--desde-cero`, porque la división 70/15/15 ya no sería la misma.
- Tiempo aproximado en CPU (unos 0.06 s por imagen de entrenamiento en cada época):
  600 imágenes ≈ 25 s por época (unos 45 min en total); 3,000 imágenes ≈ 2 min por época
  (de 2 a 4 horas). Depende de la máquina.

**Resultados:**

| Archivo | Contenido |
|---|---|
| `modelo/captcha.keras` | La red entrenada |
| `modelo/captcha.json` | Caracteres que conoce, tamaño de entrada, si usa limpieza |
| `resultados/04_curvas.png` | Gráfica de la pérdida por época (entrenamiento vs validación) |
| `resultados/04_historial.csv` | Los números de cada época |
| `resultados/04_entrenamiento.txt` | Acierto final y errores en validación |
| `resultados/04_division.json` | Qué imagen quedó en cada parte |

### Configuración del entrenamiento: ¿quién la define?

**Lo que depende de tu captcha se calcula solo** a partir de tus imágenes, así que no hay que
tocarlo:

| Se calcula solo | De dónde sale |
|---|---|
| Caracteres que conoce la red | De todas las etiquetas (ej. `2346789abcdef...`) |
| Largo máximo del texto | Del captcha etiquetado más largo |
| Ancho de entrada | De la proporción de tus imágenes (alto fijo de 64 px) |
| Qué imagen va a cada parte | Al azar con `SEMILLA`, siempre igual mientras no cambien las imágenes |

**Lo demás son valores por defecto**, que están arriba de `04_entrenar.py`. Son los que funcionaron
en proyectos anteriores de captchas (de 300 a 5,000 imágenes, de 4 a 6 caracteres) y sirven para
la mayoría. Déjalos así y cámbialos solo si ves alguno de estos problemas:

| Variable | Valor | Qué es | Cuándo cambiarla |
|---|---|---|---|
| `EPOCAS` | 300 | Máximo de pasadas por los datos | Casi nunca: la paciencia lo detiene antes |
| `PACIENCIA` | 40 | Épocas sin mejorar antes de detenerse | Súbela (60) si se detiene antes de que la pérdida empiece a bajar |
| `PACIENCIA_RITMO` | 12 | Épocas sin mejorar antes de bajar el ritmo a la mitad | Rara vez |
| `RITMO` | 0.001 | Qué tan grande es cada ajuste de la red | Bájalo (0.0005) si la pérdida sube y baja mucho, o sale `nan` |
| `BATCH` | 16 | Imágenes por ajuste | 8 si tienes muy pocas (<300); 32 si tienes muchas (>3,000) y quieres más velocidad |
| `AUMENTO_DATOS` | True | Variantes de cada imagen en cada época | Déjalo en True: evita que memorice |
| `ALTO` | 64 | Alto de entrada en px | 96 o 128 si las letras son muy pequeñas o detalladas |
| `ANCHO` | None (auto) | Ancho de entrada en px | Solo si las imágenes tienen tamaños muy distintos entre sí |
| `PORCENTAJE_VALIDACION` / `_PRUEBA` | 0.15 / 0.15 | La división 70/15/15 | Mantenla así para comparar resultados |
| `CARPETA_IMAGENES` | `03_limpias` | Con qué imágenes entrena | `comun.DIR_ETIQUETADAS` para entrenar sin limpieza |

Si cambias algo, entrena con `--desde-cero`.

### La arquitectura

```
imagen (64 x ancho) ─► CNN: 4 bloques Conv2D ─► LSTM bidireccional ─► Dense ─► CTC ─► texto
                         (rasgos visuales)       (contexto izq./der.)   (prob. por
                                                                        columna)
```

- **CNN** (red convolucional): detecta bordes, curvas y trazos.
- **LSTM bidireccional**: recorre la imagen de izquierda a derecha y al revés, para que cada
  columna "sepa" qué hay a sus lados.
- **CTC**: aprende el **texto completo sin recortar letra por letra** y acepta largos variables.
- **Aumento de datos**: en cada época cada imagen llega un poco movida, girada, con zoom y ruido;
  así la red aprende la forma de los caracteres en vez de memorizar píxeles.
- **Dropout**: apaga neuronas al azar al entrenar para que no memorice (sobreajuste).
- **Época**: una pasada completa por todas las imágenes de entrenamiento.

## 6. Probar y usar — `python 05_predecir.py`

**Prueba final** (sin argumentos): lee el 15% de prueba que la red **nunca vio** y muestra:

```
PRUEBA FINAL: 75 imágenes que la red nunca vio
  BIEN 0012 aB3x9.png   leyó 'aB3x9'   real 'aB3x9'   confianza 99%
  MAL  0040 Kp72z.png   leyó 'Kp7Zz'   real 'Kp72z'   confianza 61%  <- dudosa
...
Captchas completos acertados: 72 de 75 (96.0%)
Caracteres acertados en su posición: 99.2%
Caracteres confundidos (real -> leído: veces): 2->Z: 1 ...
```

- `resultados/05_prueba.png`: hoja visual con cada imagen y lo que leyó (rojo = error).
- `resultados/05_prueba.csv`: todas las lecturas.

**Captchas nuevos** (sin etiqueta): ponlos en `datos/04_nuevas/` y

```bash
python 05_predecir.py datos/04_nuevas
python 05_predecir.py un_captcha.png otro.jpg
```

Se limpian solos igual que en el entrenamiento. Resultado en `resultados/05_predicciones.csv`.

**Confianza**: qué tan segura está la red del carácter menos seguro. Si es menor a
`UMBRAL_DUDA` (90%) se marca como dudosa; en producción conviene pedir otro captcha en vez de
mandar una respuesta dudosa.

**Desde otro programa Python:**

```python
import importlib
predecir = importlib.import_module("05_predecir")
texto, confianza = predecir.leer_captcha("captcha.png")
```

Para llevarla a otro proyecto necesitas `modelo/captcha.keras`, `modelo/captcha.json`, la
función `limpiar()` de `03_limpiar.py` y `preparar_imagen()` / `decodificar()` de `comun.py`.

---

## 7. Demostración en vivo — `python 06_demostracion.py`

Abre una ventana (como la del paso 1) con los captchas de **prueba** (los que la red nunca vio)
y los va leyendo **en ese momento**, uno por uno:

- la **imagen original** y la **limpia** (lo que realmente ve la red),
- lo que **leyó**, carácter por carácter (verde = bien, rojo = mal), junto al **valor real**,
- **ACERTÓ / FALLÓ**, la confianza (y si es dudosa) y un marcador de aciertos.

Botones **Siguiente** (Enter, Espacio o →), **Anterior** (←) y **Salir** (Esc).

```bash
python 06_demostracion.py            # en el orden de la prueba
python 06_demostracion.py --azar     # en orden al azar
python 06_demostracion.py --errores  # solo los que falla o en los que duda
```

La velocidad de la animación se cambia con `PAUSA_LEYENDO` y `PAUSA_CARACTER` al inicio del script.

---

## ¿Salió mal? Qué revisar

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| La pérdida no baja después de 60+ épocas | Pocas imágenes o limpieza mala | Etiqueta más; revisa la hoja de muestra de limpieza |
| Entrenamiento ~100% pero prueba baja | Sobreajuste (memoriza) | Más imágenes etiquetadas; deja `AUMENTO_DATOS = True` |
| Confunde siempre los mismos (`0/O`, `1/l`, `5/S`) | Se parecen o hay etiquetas mal escritas | Revisa esas imágenes; corrige nombres en `02_etiquetadas` |
| Falla con confianza alta en una imagen | Probablemente **la etiqueta está mal** | Ábrela y corrige el nombre |
| Lee de más o de menos caracteres | Ruido que parece letra, o letras borradas | Ajusta la limpieza (prompts) |
| Un carácter nunca lo lee | No hay ejemplos en entrenamiento | `02_analizar.py` y etiqueta más con ese carácter |

Después de cualquier corrección: `03_limpiar.py` (si cambió la limpieza) → `04_entrenar.py` → `05_predecir.py`.

---

## Estructura del proyecto

```
├── 01_etiquetar.py          paso 1: escribir el valor de cada captcha
├── 02_analizar.py           paso 2: caracteres, largos, tamaños
├── 03_limpiar.py            paso 3: limpieza (se adapta con IA)
├── 04_entrenar.py           paso 4: entrenar la red (70/15/15)
├── 05_predecir.py           paso 5: prueba final y lectura de captchas nuevos
├── 06_demostracion.py       paso 6: demostración en vivo, captcha por captcha
├── comun.py                 rutas y funciones compartidas
├── requirements.txt         librerías (instalar dentro del .venv)
├── docs/
│   └── GLOSARIO.md          conceptos, librerías y código explicados
├── prompts/
│   ├── 01_prompt_inicio_limpieza.md
│   └── 02_tips_para_corregir.md
├── datos/                   (las imágenes NO se suben a git)
│   ├── 01_originales/       ◄── AQUÍ PON LOS ARCHIVOS ORIGINALES
│   ├── 02_etiquetadas/      "0001 VALOR.png" (las crea el paso 1)
│   ├── 03_limpias/          negro sobre blanco (las crea el paso 3)
│   ├── 04_nuevas/           captchas nuevos para leer con el paso 5
│   └── etiquetado.csv       qué original se etiquetó con qué valor
├── modelo/                  la red entrenada (no se sube a git)
└── resultados/              reportes y gráficas de cada paso (no se sube a git)
```

## Qué se sube a GitHub

Solo el **código, los prompts y los avisos de carpetas**. El `.gitignore` excluye el `.venv`,
todas las imágenes, `datos/etiquetado.csv`, el modelo y los resultados. Si quieres versionar el
modelo de tu captcha, borra las líneas de `modelo/` en `.gitignore`.
