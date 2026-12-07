"""
PASO 4 · Entrenar la red neuronal que lee el captcha completo.

QUÉ ES ENTRENAR
Es aprendizaje SUPERVISADO: la red estudia con ejemplos que ya traen su respuesta (la etiqueta en
el nombre del archivo). Nadie le programa cómo es una "a" o un "7"; lo descubre sola ajustando sus
PESOS (los números que dicen qué tanto importa cada pista) con los ejemplos. En cada lote de imágenes
repite los 4 pasos:
  1. MIRA:        la imagen se convierte en una tabla de números (tensor).
  2. RESPONDE:    multiplica esos números por sus pesos, capa por capa, y da un puntaje por carácter.
  3. SE COMPARA:  calcula el ERROR (pérdida): qué tan lejos quedó del texto correcto.
  4. SE AJUSTA:   mueve un poquito cada peso hacia donde el error baja (gradiente / retropropagación).
Una ÉPOCA es un repaso completo de todas las imágenes de entrenamiento; se hacen muchas.

LA RED: CNN + LSTM bidireccional + CTC
  - CNN (red convolucional): las primeras capas ven líneas y bordes; las siguientes, formas de letras.
  - LSTM bidireccional: lee las columnas de la imagen de izquierda a derecha y al revés (contexto).
  - Dense: da, para cada columna, un puntaje por cada carácter posible.
  - CTC: forma de medir el error que permite aprender el TEXTO COMPLETO sin decirle dónde está cada
    letra (no hay que recortar letra por letra) y acepta captchas de largo variable.

ESTUDIAR, PRACTICAR Y EXAMEN (70 / 15 / 15), al azar pero siempre igual por la SEMILLA
  - 70% ENTRENAMIENTO: con lo que estudia (ajusta sus pesos).
  - 15% VALIDACIÓN:    examen de práctica. No aprende de ellas; sirven para saber si está aprendiendo
                       o memorizando, elegir la mejor época y decidir cuándo parar.
  - 15% PRUEBA:        examen final, una sola vez y al final. No se usa aquí: la evalúa 05_predecir.py.

Se puede detener con Ctrl+C y seguir después: al final de cada época se guarda un punto de control.

Uso:
    python 04_entrenar.py               entrena (o sigue donde se quedó)
    python 04_entrenar.py --epocas 5    prueba rápida
    python 04_entrenar.py --desde-cero  ignora el avance guardado

Resultados:
    modelo/captcha.keras · modelo/captcha.json (los usa 05)
    resultados/04_division.json · 04_historial.csv · 04_curvas.png · 04_entrenamiento.txt

Con pocos datos es normal que el error no baje durante varias épocas y luego baje de golpe
(el CTC "engancha"): por eso la paciencia es grande.
"""
import argparse
import csv
import json
import os
import time
from collections import Counter

# Keras usa PyTorch como motor (quien hace las multiplicaciones y los gradientes). Debe indicarse ANTES de importar keras
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402  (noqa: evita el aviso del linter por importar después de la línea anterior)
import numpy as np  # noqa: E402
from keras import layers, ops  # noqa: E402  (ops = operaciones tipo numpy sobre tensores de la red)
from PIL import Image  # noqa: E402

import comun  # noqa: E402

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# Lo que depende de tu captcha (caracteres, largo, ancho) se calcula solo de tus imágenes.
# Esto son valores por defecto que funcionaron en otros captchas; ver la tabla del README antes de cambiarlos.
# ═════════════════════════════════════════════════════════════════════════════
CARPETA_IMAGENES = comun.DIR_LIMPIAS  # con qué imágenes estudia. comun.DIR_ETIQUETADAS = sin limpieza
PORCENTAJE_VALIDACION = 0.15  # examen de práctica
PORCENTAJE_PRUEBA = 0.15  # examen final (el resto, 70%, es para estudiar)
SEMILLA = 42  # fija el "azar": misma división y mismos resultados cada vez que se corre

# Época = un repaso completo de todas las imágenes de entrenamiento. Este es el MÁXIMO:
# casi nunca se llega porque la PACIENCIA lo detiene cuando ya no mejora.
EPOCAS = 300
# Lote (batch) = cuántas imágenes ve antes de cada ajuste de pesos. Calcula el error promedio de las
# 16 y con eso ajusta. Más chico = más ajustes por época; más grande = más rápido por época.
BATCH = 16
# Tasa de aprendizaje = el tamaño de cada paso al bajar la "montaña" del error.
# Muy grande: se pasa de largo y el error brinca. Muy chico: tarda muchísimo. 0.001 es el estándar.
RITMO = 1e-3
RITMO_MINIMO = 1e-5  # el paso nunca se hace más chico que esto
# Paro anticipado: si en PACIENCIA épocas seguidas no mejora el examen de práctica, se detiene.
# Seguir entrenando solo haría que MEMORICE (sobreajuste) en vez de aprender.
PACIENCIA = 40
# Si en PACIENCIA_RITMO épocas no mejora, el paso se hace a la mitad (ajustes más finos, ya cerca del fondo)
PACIENCIA_RITMO = 12
MEDIR_CADA = 5  # cada cuántas épocas imprime el % de captchas acertados en validación

ALTO = 64  # alto de entrada (múltiplo de 16: la CNN lo divide 4 veces entre 2)
ANCHO = None  # ancho de entrada (múltiplo de 4). None = automático con la proporción de tus imágenes
# Aumento de datos: cada época la red ve cada imagen un poco cambiada (movida, girada, con zoom y ruido).
# Así aprende la FORMA de los caracteres y no memoriza píxeles exactos. Es como tener más ejemplos.
AUMENTO_DATOS = True
# ─────────────────────────────────────────────────────────────────────────────

PUNTO_CONTROL = comun.DIR_MODELO / "punto_de_control.keras"  # red + optimizador, para seguir después
ESTADO_CONTROL = comun.DIR_MODELO / "punto_de_control.json"  # época, mejor error, contadores
HISTORIAL = comun.DIR_RESULTADOS / "04_historial.csv"


# ═════════════════════════════════════════════════════════════════════════════
# DATOS: dividir y convertir a números
# ═════════════════════════════════════════════════════════════════════════════

def calcular_ancho(pares, largo_max: int) -> int:
    """Ancho con la proporción típica de las imágenes. Ej. 160x52 -> 64 * 3.08 = 197 -> 196 (múltiplo de 4)."""
    proporciones = []
    for ruta, _ in pares[:300]:  # [:300] = las primeras 300 bastan
        with Image.open(ruta) as imagen:
            proporciones.append(imagen.width / imagen.height)
    ancho = round(ALTO * float(np.median(proporciones)) / 4) * 4  # mediana = la proporción típica; se redondea a múltiplo de 4
    # La red lee ancho/4 columnas y CTC necesita ~2 columnas por carácter: se asegura un mínimo
    minimo = (2 * largo_max + 2) * 4
    return max(ancho, minimo, 64)  # el mayor de los tres: nunca menos del mínimo ni de 64


def dividir(pares) -> dict[str, list]:
    """
    Reparte en estudiar (70%), examen de práctica (15%) y examen final (15%).
    Se revuelve primero para que cada grupo sea una muestra representativa (de todo un poco).
    """
    orden = np.random.RandomState(SEMILLA).permutation(len(pares))  # posiciones 0..N-1 revueltas, siempre igual
    n_prueba = max(1, round(len(pares) * PORCENTAJE_PRUEBA))  # 15% (al menos 1)
    n_validacion = max(1, round(len(pares) * PORCENTAJE_VALIDACION))  # 15% (al menos 1)
    # Se toman en orden de la lista revuelta: primero las de prueba, luego validación y el resto entrenamiento
    return {
        "prueba": [pares[i] for i in orden[:n_prueba]],
        "validacion": [pares[i] for i in orden[n_prueba:n_prueba + n_validacion]],
        "entrenamiento": [pares[i] for i in orden[n_prueba + n_validacion:]],
    }


def cargar(pares, caracteres: str, largo_max: int, ancho: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Paso 1 "MIRA": la red solo entiende números, así que imágenes y textos se convierten en tensores.
      x: (N, ALTO, ancho, 1) imágenes de 0 a 1          (N imágenes, alto, ancho, 1 canal de gris)
      y: (N, largo_max) cada carácter como su índice; 0 = relleno.  Con "abc": "cab" -> [3, 1, 2]
    """
    a_indice = {c: i + 1 for i, c in enumerate(caracteres)}  # {"a": 1, "b": 2...}; el 0 es el blanco de CTC
    x = np.stack([comun.preparar_imagen(Image.open(ruta), ALTO, ancho) for ruta, _ in pares])  # junta N imágenes en un tensor
    y = np.zeros((len(pares), largo_max), dtype="int32")  # tabla de ceros: una fila por imagen
    for fila, (_, texto) in enumerate(pares):  # recorre cada texto; fila = su posición
        y[fila, :len(texto)] = [a_indice[c] for c in texto]  # el resto de la fila queda en 0
    return x, y


# ═════════════════════════════════════════════════════════════════════════════
# RED NEURONAL
# ═════════════════════════════════════════════════════════════════════════════

class PerdidaCTC(keras.losses.Loss):
    """
    Paso 3 "SE COMPARA": el ERROR (pérdida). Un solo número que dice qué tan mal le fue; más bajo = mejor.
    Es lo que la red intenta bajar al entrenar.
    CTC lo calcula considerando todas las formas de acomodar el texto en las columnas de la imagen,
    por eso no hace falta decirle en qué columna está cada letra.
    """

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, "int32")
        largo_texto = ops.sum(ops.cast(y_true > 0, "int32"), axis=-1)  # largo real = valores distintos de 0
        columnas = ops.shape(y_pred)[1] * ops.ones_like(largo_texto)  # todas tienen las mismas columnas
        return ops.ctc_loss(y_true, y_pred, largo_texto, columnas)


def construir_modelo(clases: int, ancho: int) -> tuple[keras.Model, keras.Model]:
    """
    Paso 2 "RESPONDE": arma la red. Cada capa es un grupo de neuronas; cada neurona suma sus entradas
    multiplicadas por sus PESOS (más un sesgo). Al inicio los pesos son al azar; entrenar = acomodarlos.

    Devuelve (modelo, modelo_entrenamiento), que comparten los mismos pesos:
      modelo               -> lee captchas; es el que se guarda y usa 05
      modelo_entrenamiento -> aumento de datos + modelo; solo para entrenar
    clases = caracteres distintos + 1 (el "blanco" de CTC = aquí no hay letra).
    Formas de cada capa con un ejemplo real: docs/GLOSARIO.md, parte 2.
    """
    # Estilo "funcional" de Keras: x = Capa(...)(x) aplica una capa tras otra
    entrada = keras.Input((ALTO, ancho, 1), name="imagen")  # forma de UNA imagen (sin contar el lote)
    x = entrada

    # ── CNN: 4 bloques que van de pistas simples a pistas complejas ──
    #   Conv2D: desliza filtros de 3x3 sobre la imagen; cada filtro APRENDE a detectar un patrón
    #           (bordes, curvas, cruces). Más filtros por bloque = más patrones: 32 -> 64 -> 128 -> 128.
    #   BatchNormalization: mantiene los números en una escala estable; entrena más rápido y estable.
    #   ReLU: la ACTIVACIÓN, un interruptor: deja pasar los valores positivos y apaga (pone en 0) los
    #         negativos. Sin activaciones, muchas capas juntas equivaldrían a una sola suma con pesos.
    #   MaxPooling: resume cada zona con su valor más alto (reduce el tamaño, se queda con lo importante).
    #         (2,2) = mitad de alto y de ancho;  (2,1) = solo mitad de alto, para conservar columnas.
    # Resultado: (ALTO/16, ancho/4, 128)
    for filtros, reduccion in [(32, (2, 2)), (64, (2, 2)), (128, (2, 1)), (128, (2, 1))]:  # recorre los 4 bloques
        x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)  # sin sesgo: BatchNorm ya lo incluye
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(reduccion)(x)

    # ── De imagen a secuencia de columnas (para leer de izquierda a derecha) ──
    # Permute pone las columnas primero; Reshape junta lo de cada columna en un vector
    # (4, 49, 128) -> (49, 4, 128) -> (49, 512)
    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((ancho // 4, (ALTO // 16) * 128))(x)
    # Dropout: al entrenar apaga al azar el 25% de los valores. Obliga a no depender de unas pocas
    # pistas y evita memorizar (sobreajuste). Al predecir no hace nada.
    x = layers.Dropout(0.25)(x)

    # ── LSTM bidireccional: lee las columnas como una frase, en ambos sentidos ──
    # Cada columna "recuerda" lo que vio antes y después: ayuda con letras pegadas o anchas.
    # 128 y 64 = tamaño de su memoria. return_sequences: un resultado por columna (CTC lo necesita)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)

    # ── Salida: capa densa (cada neurona conectada a todo lo anterior) ──
    # Un puntaje (logit) por carácter + blanco en cada columna. Sin softmax: los porcentajes los
    # calculan la pérdida CTC y comun.decodificar()
    salida = layers.Dense(clases, name="caracteres")(x)
    modelo = keras.Model(entrada, salida, name="lector_captcha")

    # ── Aumento de datos (solo al entrenar): cada época la imagen llega un poco distinta ──
    capas_aumento = []  # vacía = sin aumento
    if AUMENTO_DATOS:  # si está activado, se agregan las 4 transformaciones al azar
        capas_aumento = [
            layers.RandomTranslation(0.08, 0.05, fill_mode="constant", fill_value=0.0),  # mover hasta 8% / 5%
            layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),  # zoom hasta 10%
            layers.RandomRotation(0.02, fill_mode="constant", fill_value=0.0),  # girar hasta ~7°
            layers.GaussianNoise(0.05),  # ruido suave
        ]
    entrada_entrenamiento = keras.Input((ALTO, ancho, 1))
    if capas_aumento:  # si hay aumento: imagen -> transformaciones -> red
        aumentada = keras.Sequential(capas_aumento, name="aumento")(entrada_entrenamiento)
    else:  # si no: la imagen entra directo a la red
        aumentada = entrada_entrenamiento
    modelo_entrenamiento = keras.Model(entrada_entrenamiento, modelo(aumentada))  # el modelo se usa como una capa más
    return modelo, modelo_entrenamiento


def explicar_red(modelo) -> None:
    """
    Imprime la red paso por paso en español: qué hace cada parte, qué tamaño sale y cuántos pesos aprende.
    Es la misma información que modelo.summary() de Keras (correr con --tabla-keras), pero legible:
    junta Conv2D + BatchNorm + ReLU + MaxPool en un solo "bloque" y omite capas que solo reacomodan.
    """
    # Qué hace cada bloque de la CNN (de pistas simples a complejas)
    que_ve = ["bordes y trazos sueltos", "curvas y esquinas", "partes de letras", "letras completas"]

    def tamano(capa) -> str:
        # capa.output.shape = (None, alto, ancho, datos); None = cuántas imágenes van juntas (el lote), se omite
        return " x ".join(str(n) for n in capa.output.shape[1:])  # [1:] = todo menos el primero

    renglones = []  # (paso, tamaño que sale, pesos)
    pesos_bloque = 0  # pesos acumulados del bloque CNN en curso
    bloque = 0  # cuántos bloques CNN van
    memoria = 0  # cuántas capas LSTM van
    for capa in modelo.layers:  # recorre las capas en orden, de la imagen a la salida
        nombre = type(capa).__name__  # tipo de capa: "Conv2D", "ReLU", "LSTM"...
        pesos_bloque += capa.count_params()  # count_params = cuántos números ajustables tiene la capa
        if nombre == "InputLayer":  # la entrada: la imagen limpia, sin pesos
            renglones.append(("Entrada: la imagen limpia (alto x ancho x 1 gris)", tamano(capa), 0))
            pesos_bloque = 0
        elif nombre == "MaxPooling2D":  # el MaxPool cierra un bloque CNN: se imprime el bloque completo
            renglones.append((f"Bloque {bloque + 1}: busca {que_ve[bloque]}", tamano(capa), pesos_bloque))
            bloque += 1
            pesos_bloque = 0
        elif nombre == "Reshape":  # la imagen se corta en columnas para leer de izquierda a derecha
            renglones.append(("Corta en columnas (cada una = una rebanada vertical)", tamano(capa), pesos_bloque))
            pesos_bloque = 0
        elif nombre == "Bidirectional":  # LSTM: lee las columnas como frase, en ambos sentidos
            memoria += 1
            renglones.append((f"Memoria {memoria}: lee columnas en ambos sentidos", tamano(capa), pesos_bloque))
            pesos_bloque = 0
        elif nombre == "Dense":  # salida: un puntaje por carácter (+ blanco) en cada columna
            renglones.append(("Salida: puntaje de cada carácter por columna", tamano(capa), pesos_bloque))
            pesos_bloque = 0
        # Las demás (Conv2D, BatchNorm, ReLU, Permute, Dropout) se suman al siguiente renglón que se imprime

    print("\nLa red, paso por paso (una imagen entra arriba y sale el texto abajo):")
    print(f"  {'Paso':<54}{'Tamaño que sale':<18}{'Pesos':>10}")
    for paso, forma, pesos in renglones:  # recorre cada renglón y lo imprime alineado
        print(f"  {paso:<54}{forma:<18}{pesos:>10,}")  # :, = separador de miles
    columnas, clases = modelo.output.shape[1:]
    print(f"  Total de pesos que se ajustan al entrenar: {modelo.count_params():,}")
    print(f"  Se lee así: {columnas} columnas x {clases} opciones (los caracteres + 1 'blanco' = aquí no hay letra).")
    print("  (Tabla técnica de Keras: python 04_entrenar.py --tabla-keras)")


def medir(modelo, x, textos, caracteres) -> tuple[float, float, list]:
    """
    Exactitud: pone a leer a la red y compara con las etiquetas.
    Devuelve (% captchas completos, % caracteres en su posición, [(posición, leído, real) de los errores]).
    """
    leidos = [texto for texto, _ in comun.decodificar(modelo.predict(x, verbose=0), caracteres)]
    completos = np.mean([leido == real for leido, real in zip(leidos, textos)])  # mean de True/False = % de True
    # ljust rellena con espacios si leyó de menos, para comparar posición por posición
    posiciones = [a == b for leido, real in zip(leidos, textos) for a, b in zip(leido.ljust(len(real)), real)]
    errores = [(i, leido, real) for i, (leido, real) in enumerate(zip(leidos, textos)) if leido != real]
    return float(completos), float(np.mean(posiciones)), errores


# ═════════════════════════════════════════════════════════════════════════════
# CONTROL DEL ENTRENAMIENTO: ¿aprendió o memorizó?
# ═════════════════════════════════════════════════════════════════════════════

class ControlEntrenamiento(keras.callbacks.Callback):
    """
    Keras llama a on_epoch_end() al terminar cada época. Se mira el error en VALIDACIÓN (lo que no
    estudia): si baja, está aprendiendo; si el de entrenamiento baja pero este no, está memorizando.
      1. Si mejoró val_loss -> guarda esta red como la MEJOR ÉPOCA y reinicia la paciencia.
      2. Si no -> cuenta; baja la tasa de aprendizaje a la mitad o detiene (paro anticipado).
      3. Cada MEDIR_CADA épocas imprime el % acertado en validación.
      4. Guarda el punto de control.
    (Equivale a EarlyStopping + ReduceLROnPlateau + ModelCheckpoint de Keras, pero guardando su estado para poder reanudar.)
    """

    def __init__(self, modelo, x_val, textos_val, caracteres, datos_estado: dict, estado_previo: dict | None):
        super().__init__()
        self.modelo = modelo  # el de lectura (sin aumento): el que se guarda
        self.x_val, self.textos_val, self.caracteres = x_val, textos_val, caracteres
        self.datos_estado = datos_estado  # para revisar al reanudar que las imágenes no cambiaron
        previo = estado_previo or {}  # si no hay estado previo, diccionario vacío -> valores iniciales
        self.mejor = previo.get("mejor", float("inf"))  # inf: cualquier error será mejor
        self.mejor_epoca = previo.get("mejor_epoca", 0)
        self.espera = previo.get("espera", 0)  # épocas seguidas sin mejorar (paro)
        self.espera_ritmo = previo.get("espera_ritmo", 0)  # épocas seguidas sin mejorar (tasa de aprendizaje)
        self.inicio = time.time()

    def ritmo_actual(self) -> float:
        return float(ops.convert_to_numpy(self.model.optimizer.learning_rate))  # self.model = el que se está entrenando

    def on_epoch_begin(self, epoca, logs=None):
        self.inicio_epoca = time.time()  # para medir cuánto tarda cada época

    def on_epoch_end(self, epoca, logs=None):
        perdida = logs["val_loss"]  # error en validación de esta época
        ritmo = self.ritmo_actual()
        logs["learning_rate"] = ritmo  # para que quede en el historial CSV
        mejoro = perdida < self.mejor  # ¿bajó el error en lo que no estudia?

        # Una línea por época (en lugar del avance en inglés de Keras):
        #   error al estudiar = loss (imágenes de entrenamiento) | error en práctica = val_loss (validación)
        #   Lo bueno es que los dos bajen. "* mejor" = el error en práctica es el más bajo hasta ahora.
        segundos = time.time() - self.inicio_epoca
        print(f"época {epoca + 1:>3}/{self.params['epochs']} | error al estudiar {logs['loss']:7.3f} | "
              f"error en práctica {perdida:7.3f}{'  * mejor' if mejoro else ''} | {segundos:.0f} s", flush=True)

        # 1-2. ¿Mejoró en lo que no estudia?
        if mejoro:
            self.mejor, self.mejor_epoca = perdida, epoca + 1  # epoca empieza en 0
            self.espera = self.espera_ritmo = 0
            self.modelo.save(comun.ARCHIVO_MODELO)  # la mejor red hasta ahora
        else:
            self.espera += 1
            self.espera_ritmo += 1
            if self.espera_ritmo >= PACIENCIA_RITMO and ritmo > RITMO_MINIMO:
                nuevo = max(ritmo * 0.5, RITMO_MINIMO)  # pasos más cortos para afinar
                self.model.optimizer.learning_rate.assign(nuevo)  # assign: cambia el valor dentro del optimizador
                self.espera_ritmo = 0
                print(f"   >> {PACIENCIA_RITMO} épocas sin mejorar: ritmo de aprendizaje {ritmo:.1e} -> {nuevo:.1e}")
            if self.espera >= PACIENCIA:
                self.model.stop_training = True  # paro anticipado: Keras termina al acabar esta época
                print(f"   >> {PACIENCIA} épocas sin mejorar: se detiene. Mejor época: {self.mejor_epoca}")

        # 3. Avance legible
        if (epoca + 1) % MEDIR_CADA == 0:  # cada MEDIR_CADA épocas (residuo 0 = múltiplo)
            completos, _, _ = medir(self.modelo, self.x_val, self.textos_val, self.caracteres)
            minutos = (time.time() - self.inicio) / 60
            print(f"   >> época {epoca + 1}: captchas completos en validación {completos:.1%} | "
                  f"mejor época {self.mejor_epoca} | {minutos:.1f} min", flush=True)  # flush: imprime al instante

        # 4. Punto de control: red de entrenamiento (incluye el optimizador) + estado
        self.model.save(PUNTO_CONTROL)
        ESTADO_CONTROL.write_text(json.dumps({
            "epoca": epoca + 1,  # épocas terminadas
            "mejor": self.mejor, "mejor_epoca": self.mejor_epoca,
            "espera": self.espera, "espera_ritmo": self.espera_ritmo,
            "ritmo": self.ritmo_actual(),
            **self.datos_estado,  # ** mete aquí las claves de datos_estado (caracteres, ancho, división)
        }, ensure_ascii=False), encoding="utf-8")


def borrar_punto_de_control() -> None:
    for archivo in (PUNTO_CONTROL, ESTADO_CONTROL):  # recorre los dos archivos del punto de control
        if archivo.exists():  # si existe, se borra
            archivo.unlink()


def graficar() -> None:
    """
    Curvas del entrenamiento (desde el CSV, incluye épocas antes de reanudar).
    Las dos curvas bajan = aprende. Entrenamiento baja y validación sube = memoriza (sobreajuste).
    """
    import matplotlib

    matplotlib.use("Agg")  # dibuja a archivo, sin abrir ventana
    import matplotlib.pyplot as plt

    with HISTORIAL.open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    epocas = [int(f["epoch"]) + 1 for f in filas]  # número de época de cada fila (Keras cuenta desde 0)

    figura, (ejes1, ejes2) = plt.subplots(1, 2, figsize=(12, 4.5))  # dos gráficas lado a lado
    ejes1.plot(epocas, [float(f["loss"]) for f in filas], label="entrenamiento")
    ejes1.plot(epocas, [float(f["val_loss"]) for f in filas], label="validación")
    ejes1.set(title="Pérdida CTC (más bajo = mejor)", xlabel="época", yscale="log")  # log: se ve el inicio y el final
    ejes1.legend()
    ejes1.grid(alpha=0.3)
    ejes2.plot(epocas, [float(f["learning_rate"]) for f in filas], color="tab:green")
    ejes2.set(title="Ritmo de aprendizaje", xlabel="época", yscale="log")
    ejes2.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(comun.DIR_RESULTADOS / "04_curvas.png", dpi=110)
    plt.close(figura)


# ═════════════════════════════════════════════════════════════════════════════
# PROGRAMA
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    comun.consola_utf8()
    parser = argparse.ArgumentParser(description="Entrenar la red que lee el captcha")
    parser.add_argument("--epocas", type=int, default=EPOCAS, help=f"máximo de épocas (por defecto {EPOCAS})")
    parser.add_argument("--desde-cero", action="store_true", help="ignora el avance guardado y empieza de nuevo")
    parser.add_argument("--tabla-keras", action="store_true", help="muestra la tabla técnica de Keras (model.summary)")
    argumentos = parser.parse_args()
    keras.utils.set_random_seed(SEMILLA)  # fija todo el azar (pesos iniciales, aumento de datos...)

    # ── 1. Lee las imágenes y calcula lo que depende del captcha ─────────────
    pares, _ = comun.leer_etiquetadas(CARPETA_IMAGENES)  # [(ruta, "aB3x9"), ...]
    if len(pares) < 20:  # si hay muy pocas: avisa y termina
        print(f"Hay {len(pares)} imágenes en {CARPETA_IMAGENES}; se necesitan al menos 20 (mejor 300+).\n"
              f"¿Ya corriste 01_etiquetar.py y 03_limpiar.py?")
        return

    caracteres = "".join(sorted({c for _, texto in pares for c in texto}))  # alfabeto: los que aparecen, ordenados
    largo_max = max(len(texto) for _, texto in pares)  # el texto más largo
    ancho = ANCHO or calcular_ancho(pares, largo_max)  # el fijo, o el automático si es None
    partes = dividir(pares)  # {"prueba": [...], "validacion": [...], "entrenamiento": [...]}
    division = {nombre: [ruta.name for ruta, _ in lista] for nombre, lista in partes.items()}  # solo nombres, para guardar

    print(f"{len(pares)} imágenes de {CARPETA_IMAGENES.relative_to(comun.RAIZ)} | "
          f"{len(caracteres)} caracteres: {caracteres}")
    print(f"largo de {min(len(t) for _, t in pares)} a {largo_max} | entrada de la red: {ALTO}x{ancho} (alto x ancho)")
    print("división -> " + " | ".join(f"{nombre}: {len(lista)}" for nombre, lista in partes.items()))

    # Un carácter que no sale en entrenamiento no se puede aprender (aprende solo de ejemplos)
    vistos = Counter(c for _, texto in partes["entrenamiento"] for c in texto)  # veces de cada carácter al estudiar
    nunca_vistos = [c for c in caracteres if vistos[c] == 0]
    if nunca_vistos:  # si alguno no sale en entrenamiento: aviso
        print(f"AVISO: estos caracteres no salen en entrenamiento y la red no los podrá leer: {' '.join(nunca_vistos)}")
    menos_vistos = sorted(caracteres, key=lambda c: vistos[c])[:8]  # los 8 con menos ejemplos
    print("caracteres menos vistos en entrenamiento: " + "  ".join(f"{c}:{vistos[c]}" for c in menos_vistos))

    # ── 2. ¿Empezar de cero o seguir? ────────────────────────────────────────
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)
    comun.DIR_MODELO.mkdir(exist_ok=True)
    datos_estado = {"caracteres": caracteres, "ancho": ancho, "division": division}  # lo que no debe cambiar al reanudar
    if argumentos.desde_cero:  # si se pidió --desde-cero: se borra el avance guardado
        borrar_punto_de_control()
    estado_previo = None  # None = empezar de cero
    if PUNTO_CONTROL.exists() and ESTADO_CONTROL.exists():  # si hay un entrenamiento a medias: se lee su estado
        estado_previo = json.loads(ESTADO_CONTROL.read_text(encoding="utf-8"))
        # Solo se sigue si las imágenes y caracteres son exactamente los mismos
        # any = ¿alguno es distinto? Recorre caracteres, ancho y división comparando lo guardado con lo actual
        if any(estado_previo.get(clave) != valor for clave, valor in datos_estado.items()):
            print("\nHay un entrenamiento a medias, pero las imágenes cambiaron desde entonces "
                  "(se agregaron, quitaron o renombraron).\nCorre: python 04_entrenar.py --desde-cero")
            return
        print(f"\n>> Se sigue el entrenamiento interrumpido: ya iban {estado_previo['epoca']} épocas terminadas "
              f"(para empezar de nuevo: --desde-cero)")

    # Guarda la división (05 usa la prueba) y la configuración de la red (05 la necesita para leer)
    comun.ARCHIVO_DIVISION.write_text(json.dumps({
        "carpeta": CARPETA_IMAGENES.relative_to(comun.RAIZ).as_posix(),  # as_posix: con "/" aunque sea Windows
        "semilla": SEMILLA,
        **division,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    comun.ARCHIVO_CONFIG_MODELO.write_text(json.dumps({
        "caracteres": caracteres,  # el orden importa: índice 1 = caracteres[0]
        "alto": ALTO,
        "ancho": ancho,
        "largo_min": min(len(t) for _, t in pares),
        "largo_max": largo_max,
        "limpiar": CARPETA_IMAGENES == comun.DIR_LIMPIAS,  # True -> 05 limpia los captchas nuevos igual que aquí
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Imágenes y textos a tensores (la prueba no se carga aquí: es el examen final)
    x_ent, y_ent = cargar(partes["entrenamiento"], caracteres, largo_max, ancho)
    x_val, y_val = cargar(partes["validacion"], caracteres, largo_max, ancho)
    textos_ent = [texto for _, texto in partes["entrenamiento"]]
    textos_val = [texto for _, texto in partes["validacion"]]

    # ── 3. Crea la red, o la carga del punto de control ──────────────────────
    if estado_previo:  # si se sigue un entrenamiento: se carga tal como quedó (pesos + optimizador)
        modelo_entrenamiento = keras.models.load_model(PUNTO_CONTROL, custom_objects={"PerdidaCTC": PerdidaCTC})
        modelo_entrenamiento.optimizer.learning_rate.assign(estado_previo["ritmo"])
        modelo = modelo_entrenamiento.get_layer("lector_captcha")  # la red de lectura va dentro
        epoca_inicial = estado_previo["epoca"]  # sigue desde la época donde se quedó
    else:  # si es nuevo: se crea la red con pesos al azar
        modelo, modelo_entrenamiento = construir_modelo(len(caracteres) + 1, ancho)
        # compile: qué error bajar (CTC) y quién da los pasos (optimizador Adam = descenso por gradiente
        # que ajusta solo el tamaño del paso de cada peso). Paso 4 "SE AJUSTA".
        modelo_entrenamiento.compile(optimizer=keras.optimizers.Adam(RITMO), loss=PerdidaCTC())
        epoca_inicial = 0
        if HISTORIAL.exists():  # si quedó un historial de un entrenamiento anterior, se borra
            HISTORIAL.unlink()  # historial de un entrenamiento anterior
    if argumentos.tabla_keras:  # si se pidió --tabla-keras: la tabla técnica original de Keras (en inglés)
        modelo.summary()
    else:  # si no: la misma información, explicada en español
        explicar_red(modelo)

    # ── 4. Entrena: los 4 pasos (mira, responde, compara, ajusta) por cada lote, época tras época ──
    callbacks = [
        ControlEntrenamiento(modelo, x_val, textos_val, caracteres, datos_estado, estado_previo),
        keras.callbacks.CSVLogger(str(HISTORIAL), append=epoca_inicial > 0),  # una fila por época; append al reanudar
    ]
    inicio = time.time()
    print(f"\nEntrenando (máximo {argumentos.epocas} épocas). Puedes detenerlo con Ctrl+C y seguir después.\n")
    try:
        # fit hace todo el ciclo. El gradiente y la retropropagación (repartir la culpa del error a
        # cada peso) los calcula PyTorch por dentro; no se programan.
        modelo_entrenamiento.fit(
            x_ent, y_ent,  # con lo que estudia
            validation_data=(x_val, y_val),  # examen de práctica al final de cada época -> val_loss
            initial_epoch=epoca_inicial,  # 0, o donde se quedó
            epochs=argumentos.epocas,
            batch_size=BATCH,
            callbacks=callbacks,
            verbose=0,  # sin el avance en inglés de Keras: ControlEntrenamiento imprime una línea en español por época
        )
    except KeyboardInterrupt:  # Ctrl+C
        print("\n\nDetenido. El avance quedó guardado hasta la última época terminada.\n"
              "Para seguir: python 04_entrenar.py   |   La mejor red hasta ahora ya está en modelo/captcha.keras")
        return
    minutos = (time.time() - inicio) / 60

    # Terminó: ya no hace falta el punto de control. Se evalúa la MEJOR época guardada (no la última)
    borrar_punto_de_control()
    modelo = keras.models.load_model(comun.ARCHIVO_MODELO, compile=False)  # compile=False: solo para predecir
    graficar()

    # ── 5. Resultado (sin aumento de datos) ──────────────────────────────────
    with HISTORIAL.open(encoding="utf-8") as archivo:
        epocas_totales = len(list(csv.DictReader(archivo)))  # una fila por época, incluidas las de antes de reanudar
    lineas = [f"Entrenamiento: {epocas_totales} épocas ({minutos:.1f} min en esta corrida)",
              f"Caracteres ({len(caracteres)}): {caracteres} | entrada {ALTO}x{ancho}", ""]
    # Recorre los dos grupos (entrenamiento y validación) y mide la exactitud de cada uno
    for nombre, x, textos in [("ENTRENAMIENTO (las vio al aprender: cifra optimista)", x_ent, textos_ent),
                              ("VALIDACIÓN (no aprendió de ellas, pero se usaron para ajustar)", x_val, textos_val)]:
        completos, posiciones, errores = medir(modelo, x, textos, caracteres)
        lineas.append(f"{nombre} - {len(textos)} imágenes")
        lineas.append(f"  captchas completos: {completos:.1%} | caracteres en su posición: {posiciones:.1%}")
    # `errores` quedó con los de validación (última vuelta del for)
    lineas += ["", "Errores en validación (archivo: leyó -> real):"]
    lineas += [f"  {partes['validacion'][i][0].name}: {leido!r} -> {real!r}" for i, leido, real in errores] or ["  ninguno"]
    lineas += ["", "La cifra REAL (imágenes nunca vistas) la da: python 05_predecir.py"]

    # En consola se recorta la lista de errores; el archivo la guarda completa
    texto = "\n".join(lineas)
    # Si son más de 45 líneas: las primeras 40, un aviso y las 2 últimas
    corto = lineas if len(lineas) <= 45 else lineas[:40] + ["  ... (lista completa en resultados/04_entrenamiento.txt)"] + lineas[-2:]
    print("\n" + "\n".join(corto))
    (comun.DIR_RESULTADOS / "04_entrenamiento.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nModelo: {comun.ARCHIVO_MODELO.relative_to(comun.RAIZ)} | gráfica: resultados/04_curvas.png")


if __name__ == "__main__":
    main()
