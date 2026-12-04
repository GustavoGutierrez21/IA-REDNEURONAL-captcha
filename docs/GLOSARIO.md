# Glosario: conceptos, librerías y código

Este glosario acompaña al código del proyecto. Los **conceptos** (qué es una red neuronal, un
peso, una época, el error...) se explican primero en la presentación general *«IA para todos»*;
aquí se dice **dónde aparece cada uno en el código** y se explican las **librerías** y los
**modismos de Python y numpy** que se usan en el proyecto.

Cómo leerlo:

- **Parte 1 – Conceptos:** el término, cómo se dijo en la presentación (con su diapositiva) y dónde está en el código.
- **Parte 2 – Una imagen de principio a fin:** el recorrido completo de un captcha con los tamaños reales.
- **Parte 3 – Procesamiento de imágenes:** los términos de la limpieza (`03_limpiar.py`).
- **Parte 4 – Librerías:** qué hace cada una y por qué se eligió.
- **Parte 5 – Python y numpy en el código:** lo que puede confundir al leer el código, aunque ya sepas programar.

---

## Parte 1 · Conceptos de redes neuronales, en el código

### Aprender con ejemplos

| Término | Lo que vimos en la presentación | En el código |
|---|---|---|
| **Aprendizaje supervisado** | Estudia con las respuestas (diap. 5). | Cada imagen trae su respuesta en el nombre: `0001 aB3x9.png`. La crea `01_etiquetar.py`; la lee `comun.leer_etiquetadas()`. |
| **Etiqueta** | La respuesta correcta de cada ejemplo. | El texto después del espacio en el nombre del archivo. Se saca con la expresión regular `comun.PATRON_ETIQUETADA`. |
| **Muestra representativa** | Si solo entrenas con pluma azul, falla con negra (diap. 19). | `02_analizar.py` avisa qué caracteres tienen pocos ejemplos (`MIN_APARICIONES`). |
| **Entrenar / Ajustar / Examen (70/15/15)** | Estudiar, examen de práctica y examen final (diap. 19). | `04_entrenar.py → dividir()`. Se guarda qué imagen tocó en cada grupo en `resultados/04_division.json`. El examen (prueba) solo lo usa `05_predecir.py`. |
| **Semilla** | — | `SEMILLA = 42`. Hace que «al azar» salga siempre igual: misma división y resultados repetibles. `np.random.RandomState(SEMILLA)` y `keras.utils.set_random_seed(SEMILLA)`. |

### La red por dentro

| Término | Lo que vimos en la presentación | En el código |
|---|---|---|
| **Tensor** | Una pila de tablas de números (diap. 9). | Todo lo que entra y sale de la red. Una imagen preparada es un tensor de forma `(64, 196, 1)`; un lote de 16 es `(16, 64, 196, 1)`. |
| **Neurona, peso, sesgo** | Suma pistas, cada una por su peso, más un número extra (diap. 11). | No se escriben a mano: cada capa (`Conv2D`, `LSTM`, `Dense`) crea los suyos. `modelo.summary()` muestra cuántos hay: **~1.07 millones** en esta red. |
| **Capa** | Muchas neuronas calculadas de un jalón (diap. 12). | Cada `layers.Algo(...)` en `04_entrenar.py → construir_modelo()`. |
| **Activación** | Interruptor que deja pasar o apaga la señal (diap. 27). | `layers.ReLU()`: deja pasar los positivos y convierte los negativos en 0. |
| **Red convolucional (CNN)** | Primeras capas: líneas y bordes; siguientes: combinan pistas (diap. 6). | Los 4 bloques `Conv2D → BatchNormalization → ReLU → MaxPooling2D`. Un `Conv2D` desliza filtros de 3×3 píxeles sobre la imagen; cada filtro aprende a detectar un patrón. |
| **Pooling** | — | `MaxPooling2D`: reduce la imagen quedándose con el valor más alto de cada zona. `(2, 2)` = mitad de alto y de ancho; `(2, 1)` = mitad de alto, mismo ancho. |
| **Normalización por lotes** | — | `BatchNormalization`: mantiene los números en una escala estable para que el entrenamiento no se descontrole. |
| **LSTM bidireccional** | — | `Bidirectional(LSTM(...))`: lee las columnas de la imagen como una frase, de izquierda a derecha y al revés, para que cada columna «sepa» qué hay a sus lados. Ayuda con letras pegadas. |
| **Capa densa** | — | `Dense(clases)`: la última capa. Da un puntaje por carácter posible en cada columna. |
| **Logits** | Los «puntajes» antes de volverlos porcentajes (diap. 17). | Lo que sale de `modelo.predict()`, sin softmax. |
| **Softmax / probabilidad** | Reparte el 100% entre las opciones (diap. 17). | `comun.decodificar()`: `np.exp(...)` y dividir entre la suma. |

### Entrenamiento

| Término | Lo que vimos en la presentación | En el código |
|---|---|---|
| **Error (pérdida, *loss*)** | Un número que dice qué tan mal le fue (diap. 14). | `PerdidaCTC` en `04_entrenar.py`. En pantalla: `loss` (entrenamiento) y `val_loss` (validación). |
| **CTC** | — | *Connectionist Temporal Classification*. Una forma de calcular el error cuando la respuesta es una secuencia (texto) y no se sabe en qué columna está cada letra. Permite leer el captcha completo sin recortar letra por letra, y con largo variable. `ops.ctc_loss(...)`. |
| **Blanco (CTC)** | — | Un carácter extra que significa «aquí no hay letra». Ocupa el índice 0; por eso los caracteres reales empiezan en 1 (`a_indice = {c: i + 1 ...}`) y hay `len(caracteres) + 1` clases. |
| **Gradiente y retropropagación** | La pendiente de la montaña; el error se reparte hacia atrás (diap. 15). | No se programan: los hace `modelo_entrenamiento.fit()` (por dentro, PyTorch). |
| **Optimizador (Adam)** | Quien da los pasos para bajar la montaña. | `keras.optimizers.Adam(RITMO)`. Es una versión mejorada del descenso por gradiente que ajusta solo el tamaño del paso de cada peso. |
| **Tasa de aprendizaje** | El tamaño de cada paso (diap. 27). | `RITMO = 1e-3` (0.001). Se baja a la mitad cuando se estanca: `PACIENCIA_RITMO` en `ControlEntrenamiento`. |
| **Época** | Un repaso completo de todos los ejemplos (diap. 7). | `EPOCAS = 300` es el máximo; casi nunca se llega. Una línea en pantalla por época. |
| **Lote (*batch*)** | — | `BATCH = 16`: la red ve 16 imágenes, calcula el error promedio y ajusta los pesos. Con 2,100 imágenes son 132 ajustes por época (`132/132` en pantalla). |
| **Sobreajuste** | Una curva baja y la otra sube: memoriza (diap. 16). | `resultados/04_curvas.png`. Se combate con `Dropout`, aumento de datos y paro anticipado. |
| **Mejor época** | Se guarda la de menos error en lo que no estudia (diap. 16). | `ControlEntrenamiento`: si `val_loss` mejora, guarda `modelo/captcha.keras`. |
| **Paro anticipado** | — | Si pasan `PACIENCIA = 40` épocas sin mejorar, se detiene: `self.model.stop_training = True`. |
| **Dropout** | — | `layers.Dropout(0.25)`: al entrenar, apaga al azar el 25% de los valores. Obliga a la red a no depender de unas pocas pistas. Al predecir no hace nada. |
| **Aumento de datos** | Cada vez la ve un poco cambiada (notebook de firmas, punto 4). | Capas `RandomTranslation`, `RandomZoom`, `RandomRotation`, `GaussianNoise`. Solo están en `modelo_entrenamiento`, no en el modelo que se guarda. |
| **Punto de control** | — | `modelo/punto_de_control.keras` y `.json`: lo necesario para detener con Ctrl+C y seguir después. |

### Resultado

| Término | Lo que vimos en la presentación | En el código |
|---|---|---|
| **Decodificar** | — | `comun.decodificar()`: de los puntajes por columna al texto. Toma lo más probable en cada columna, junta repetidos y quita blancos: `_ a a _ b _ b` → `abb`. |
| **Confianza** | 85% no es «acierta 85 de 100»; es su seguridad (diap. 17). | La probabilidad del carácter **menos** seguro del captcha. |
| **Umbral** | Desde qué porcentaje se dice «sí» (diap. 18). | `UMBRAL_DUDA = 0.90` en `05_predecir.py`: debajo de 90% se marca como dudosa. |
| **Exactitud** | Acertó 95 de 100 (diap. 18). | «Captchas completos acertados» en `05_predecir.py`. También se da por carácter: «caracteres acertados en su posición». |
| **Matriz de confusión** | La tabla de aciertos y errores (diap. 18). | Para texto se resume como «caracteres confundidos (real → leído)». |

---

## Parte 2 · Una imagen de principio a fin

Ejemplo real con los captchas de adeudos (160×52 píxeles, 4 caracteres, 26 caracteres posibles):

| Paso | Dónde | Qué es | Forma (tamaño) |
|---|---|---|---|
| Original | `datos/01_originales/645hgdfhdfgyg5` | Imagen a color con líneas y fondo | 160 × 52 px, 3 canales (RGB) |
| Etiquetada | `datos/02_etiquetadas/0001 hhdm.png` | La misma, con su respuesta en el nombre | igual |
| Limpia | `datos/03_limpias/0001 hhdm.png` | Negro sobre blanco | 160 × 52 px, 1 canal |
| Preparada | `comun.preparar_imagen()` | Tabla de números de 0 (fondo) a 1 (texto) | `(64, 196, 1)` |
| Lote | `np.stack(...)` en `cargar()` | Todas las imágenes juntas | `(N, 64, 196, 1)` |
| CNN bloque 1 | `Conv2D(32)` + `MaxPooling2D((2,2))` | 32 «mapas» de rasgos | `(32, 98, 32)` |
| CNN bloque 2 | `Conv2D(64)` + `(2,2)` | | `(16, 49, 64)` |
| CNN bloque 3 | `Conv2D(128)` + `(2,1)` | Solo baja el alto | `(8, 49, 128)` |
| CNN bloque 4 | `Conv2D(128)` + `(2,1)` | | `(4, 49, 128)` |
| A secuencia | `Permute` + `Reshape` | 49 columnas con 4×128 = 512 rasgos cada una | `(49, 512)` |
| BiLSTM 1 | `Bidirectional(LSTM(128))` | 128 en cada sentido | `(49, 256)` |
| BiLSTM 2 | `Bidirectional(LSTM(64))` | | `(49, 128)` |
| Salida | `Dense(27)` | Puntaje de 26 caracteres + blanco en cada columna | `(49, 27)` |
| Texto | `comun.decodificar()` | `"hhdm"`, confianza 98% | — |

Las 49 columnas son suficientes para 4 letras: CTC necesita al menos ~2 por letra.
`None` o `N` en las formas = «cualquier cantidad de imágenes».

**Pesos de esta red:** ~1.07 millones (la de firmas de la presentación tiene 11.7 millones).

---

## Parte 3 · Procesamiento de imágenes (`03_limpiar.py`)

| Término | Qué es | En el código |
|---|---|---|
| **Píxel** | Un puntito de la imagen. En grises es un número de 0 (negro) a 255 (blanco); en color son 3 (rojo, verde, azul). | — |
| **Canal** | Cada una de las «tablas» de una imagen: RGB tiene 3; grises tiene 1. | La forma `(alto, ancho, 1)`. |
| **Modo (Pillow)** | Cómo guarda Pillow la imagen: `RGB` color, `L` grises, `RGBA` con transparencia, `P` con paleta de colores. | `imagen.convert("L")`. |
| **Transparencia (alpha)** | Un cuarto canal que dice qué tan visible es cada píxel. | `comun.abrir_sobre_blanco()` pone lo transparente sobre blanco para que no se vuelva negro. |
| **Escala de grises** | Quedarse solo con el brillo. | `rgb.convert("L")`. |
| **Binarizar / umbral** | Decidir para cada píxel: ¿texto (1) o fondo (0)? | `cv2.threshold(...)`. |
| **Otsu** | Método que elige solo el mejor umbral para cada imagen, mirando cuántos píxeles hay de cada brillo. | `cv2.THRESH_OTSU`. |
| **Umbral adaptativo** | Un umbral distinto por zona; sirve con fondos en degradado. | `cv2.adaptiveThreshold(...)`, parámetro `ADAPTATIVO`. |
| **Filtro de mediana** | Cada píxel toma el valor del medio de sus vecinos; borra puntitos sueltos. | `cv2.medianBlur(gris, 3)`. |
| **Núcleo (kernel)** | El cuadrito (ej. 3×3) con el que se recorre la imagen en las operaciones morfológicas. | `np.ones((3, 3), np.uint8)`. |
| **Erosión / dilatación** | Adelgazar / engordar lo que es tinta. | Dentro de `cv2.morphologyEx`. |
| **Apertura** | Erosionar y luego dilatar: borra lo más delgado que el núcleo (líneas, puntos). | `cv2.MORPH_OPEN`, parámetro `APERTURA`. |
| **Cierre** | Dilatar y luego erosionar: rellena huecos y cortes pequeños. | `cv2.MORPH_CLOSE`, parámetro `CIERRE`. |
| **Componentes conectados (manchas)** | Grupos de píxeles de tinta que se tocan. Sirve para borrar los chicos (ruido) o contar letras. | `cv2.connectedComponentsWithStats(...)`, parámetro `AREA_MIN`. |
| **Redimensionar** | Cambiar el tamaño. `LANCZOS` suaviza (para la red); `NEAREST` conserva los píxeles tal cual (para verlos ampliados). | `imagen.resize(...)`. |

---

## Parte 4 · Librerías

| Librería | Qué hace | Dónde se usa | Por qué esta |
|---|---|---|---|
| **Python** | El lenguaje. | Todo. | Es el estándar en IA; casi todas las librerías de redes neuronales son de Python. |
| **venv** | Crea una carpeta (`.venv`) con un Python y librerías propias del proyecto. | Instalación (README). | Evita choques de versiones con otros proyectos de la máquina. |
| **pip / requirements.txt** | Instalador de librerías / lista de lo que hay que instalar. | Instalación. | `pip install -r requirements.txt` deja todo listo en cualquier máquina. |
| **numpy** | Cálculo con tablas de números (matrices y tensores) de forma muy rápida. | Todo lo que convierte imágenes en números y viceversa. | Es la base de casi todas las librerías científicas. |
| **Pillow (PIL)** | Abrir, convertir, redimensionar y guardar imágenes. | Abrir imágenes, `preparar_imagen()`, hoja de muestra. | Sencilla y soporta todos los formatos. |
| **OpenCV (cv2)** | Procesamiento de imágenes: umbrales, morfología, manchas. | `03_limpiar.py`. | Tiene ya hechas (y rápidas) todas las operaciones de limpieza. Se instala `opencv-python-headless`, la versión sin ventanas, que funciona hasta en servidores. |
| **Keras** | Librería para armar y entrenar redes neuronales con pocas líneas. | `04_entrenar.py`, `05_predecir.py`. | Es la más legible para enseñar: cada capa es una línea. Keras 3 puede usar varios motores por debajo. |
| **PyTorch (torch)** | El «motor» que hace las cuentas (multiplicar matrices, gradientes). | Por debajo de Keras (`KERAS_BACKEND = "torch"`). | Se instala fácil en Windows, Linux y macOS. TensorFlow, el motor clásico de Keras, da más problemas de instalación en Windows. Se usa la versión CPU: no hace falta tarjeta de video. |
| **matplotlib** | Gráficas. | `04_curvas.png`, `05_prueba.png`. | La librería de gráficas más común en Python. |
| **tkinter** | Ventanas sencillas. | `01_etiquetar.py`. | Viene incluida con Python: no hay que instalar nada (en Linux, `python3-tk`). |

**De la biblioteca estándar** (vienen con Python, no se instalan):

| Módulo | Para qué | Ejemplo en el código |
|---|---|---|
| `pathlib.Path` | Rutas de archivos que funcionan igual en Windows y Linux. El `/` une partes de la ruta. | `RAIZ / "datos" / "01_originales"` |
| `re` | Expresiones regulares: revisar si un texto tiene cierta forma. | `PATRON_ETIQUETADA = re.compile(r"^(\d+) (\S+)$")` |
| `csv` / `json` | Leer y escribir archivos `.csv` (tablas, se abren en Excel) y `.json` (configuración). | `etiquetado.csv`, `captcha.json` |
| `collections.Counter` | Cuenta cuántas veces aparece cada cosa. | `Counter("hhdm")` → `{'h': 2, 'd': 1, 'm': 1}` |
| `argparse` | Opciones de la línea de comandos. | `--epocas 5`, `--desde-cero` |
| `shutil` | Copiar archivos. | `shutil.copy2(original, destino)` |
| `importlib` | Cargar un archivo de Python por su ruta (necesario porque `03_limpiar.py` empieza con número). | `cargar_limpieza()` en `05_predecir.py` |
| `random` | Números al azar. | Elegir imágenes para la hoja de muestra. |

---

## Parte 5 · Python y numpy en el código

Lo que puede confundir al leer el código, aunque ya programes en otro lenguaje.

### numpy: formas y ejes

| Código | Qué hace | Ejemplo |
|---|---|---|
| `x.shape` | La forma (tamaño de cada dimensión). | `(16, 64, 196, 1)` = 16 imágenes de 64×196 con 1 canal. |
| `axis=-1` | «Sobre la última dimensión». `-1` = la última, `-2` = la penúltima. | En `logits` de forma `(imágenes, columnas, caracteres)`, `argmax(axis=-1)` elige el mejor **carácter** de cada columna. |
| `keepdims=True` | Conserva la dimensión aunque quede de tamaño 1, para poder restar o dividir después. | `logits - logits.max(axis=-1, keepdims=True)`: a cada columna le resta su propio máximo. |
| `np.stack(lista)` | Junta muchas tablas del mismo tamaño en una sola con una dimensión nueva al frente. | 100 imágenes `(64, 196, 1)` → una `(100, 64, 196, 1)`. |
| `x[..., None]` | Agrega una dimensión de tamaño 1 al final (`...` = «todas las demás»). | `(64, 196)` → `(64, 196, 1)`: el canal que espera la red. |
| `argmax` | La **posición** del valor más alto (no el valor). | `[0.1, 0.7, 0.2].argmax()` → `1`. |
| `np.where(condición, a, b)` | Elige `a` donde se cumple y `b` donde no, píxel por píxel. | `np.where(tinta > 0, 0, 255)`: tinta → negro, lo demás → blanco. |
| `.astype(np.uint8)` / `"float32"` | Cambia el tipo de número. `uint8` = enteros 0–255 (imágenes); `float32` = decimales (red). | `np.asarray(img, dtype="float32") / 255.0` |
| `x[a:b]` | Rebanada: de la posición `a` hasta antes de `b`. | `orden[:n_prueba]` = los primeros `n_prueba`. |
| `tinta[etiquetas == mancha] = 0` | Indexado con condición: cambia solo donde se cumple. | Borra los píxeles de una mancha. |
| `np.random.RandomState(42).permutation(n)` | Los números 0..n-1 revueltos, siempre igual con la misma semilla. | La división 70/15/15. |

### Python

| Código | Qué hace | Ejemplo |
|---|---|---|
| `[f(x) for x in lista if cond]` | Comprensión de lista: crea una lista en una línea. | `[ruta for ruta in carpeta.iterdir() if es_imagen(ruta)]` |
| `{c for ...}` / `{c: i for ...}` | Lo mismo para conjuntos (sin repetidos) y diccionarios. | `{c: i + 1 for i, c in enumerate(caracteres)}` → `{'a': 1, 'b': 2, ...}` |
| `enumerate(lista)` | Recorre dando posición y valor. | `for i, c in enumerate("abc")` → `(0,'a'), (1,'b')...` |
| `zip(a, b)` | Recorre dos listas en paralelo. | `zip(leidos, textos)` → `(leído, real)` de cada imagen. |
| `sorted(lista, key=...)` | Ordena según lo que devuelva `key`. | `key=lambda c: vistos[c]` = por veces vistas. |
| `lambda x: ...` | Función de una línea sin nombre. | `lambda ruta: ruta.name.lower()` |
| `f"{x:04d}"` | Número entero con 4 dígitos y ceros. | `7` → `0007` |
| `f"{x:.1%}"` | Número como porcentaje con 1 decimal. | `0.911` → `91.1%` |
| `f"{x!r}"` | Lo muestra entre comillas (se nota si está vacío). | `''` en vez de nada |
| `with open(...) as f:` | Abre un archivo y lo cierra solo al terminar el bloque. | Leer el registro CSV. |
| `def f(x: str) -> int \| None:` | Anotaciones de tipo: solo documentan qué recibe y devuelve. Python no las obliga. | `str \| None` = texto o nada. |
| `**diccionario` | Mete las claves de un diccionario dentro de otro. | `{"epoca": 3, **self.datos_estado}` |
| `x or y` | Si `x` está vacío o es `None`, usa `y`. | `ANCHO or calcular_ancho(...)` = el fijo o el automático. |
| `if __name__ == "__main__":` | Lo de adentro solo corre si ejecutas ese archivo, no si otro lo importa. | Permite que `05_predecir.py` use `limpiar()` de `03_limpiar.py` sin limpiar todo. |
| `global _lector` | Permite modificar una variable definida fuera de la función. | Cargar la red una sola vez en `leer_captcha()`. |
| `try: ... except KeyboardInterrupt:` | Atrapa el Ctrl+C en vez de mostrar un error. | Guardar el avance al detener el entrenamiento. |

### Keras

| Código | Qué hace |
|---|---|
| `os.environ.setdefault("KERAS_BACKEND", "torch")` | Elige el motor. Debe ir **antes** de `import keras`. |
| `keras.Input((64, 196, 1))` | Declara la forma de lo que entra (sin contar el lote). |
| `x = layers.Conv2D(...)(x)` | Crea una capa y la aplica a `x`. Así se encadenan las capas una tras otra. |
| `keras.Model(entrada, salida)` | Convierte la cadena de capas en un modelo que se puede entrenar, guardar y usar. |
| `modelo.compile(optimizer, loss)` | Indica con qué optimizador y qué error se va a entrenar. |
| `modelo.fit(x, y, epochs, batch_size, validation_data, callbacks)` | Entrena: repite los 4 pasos (mira, responde, compara, ajusta) por lotes y épocas. |
| *callback* | Código que Keras llama en ciertos momentos (ej. al final de cada época). `ControlEntrenamiento` es uno. |
| `modelo.predict(x)` | Usa la red sin entrenar: solo responde. |
| `modelo.save(...)` / `keras.models.load_model(...)` | Guarda / carga la red en un archivo `.keras`. `compile=False` = solo para predecir. |
| `modelo.summary()` | Tabla con capas, formas y cantidad de pesos. |
| `ops.cast`, `ops.sum`, `ops.shape` | Lo mismo que en numpy, pero sobre tensores del motor (funcionan dentro de la red). |
