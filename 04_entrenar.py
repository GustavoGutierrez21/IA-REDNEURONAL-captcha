"""
PASO 4 · Entrenar: aquí la red aprende a leer los captchas.

La red ve una imagen, responde qué dice, revisa la respuesta correcta y se corrige.
Lo repite muchas veces hasta que lee bien.

Palabras que vas a ver:
  Red neuronal    programa que aprende con ejemplos
  Pesos           números internos de la red; aprender es ir ajustándolos
  Error           qué tan mal respondió; más bajo es mejor
  Época           un repaso completo de todas las imágenes de estudio
  Entrenamiento   70% de las imágenes, con estas estudia
  Validación      15%, examen de práctica al final de cada época; no estudia con ellas
  Prueba          15%, examen final; se usa hasta 05_predecir.py

Cómo se usa:
    python 04_entrenar.py               entrena, o sigue donde se quedó
    python 04_entrenar.py --epocas 5    prueba rápida
    python 04_entrenar.py --desde-cero  borra el avance y empieza de nuevo
Puedes pararlo con Ctrl+C y seguir después.

Resultados:
    modelo/captcha.keras              la red entrenada
    modelo/captcha.json               letras que conoce y tamaño de imagen
    resultados/04_curvas.png          gráfica del error
    resultados/04_entrenamiento.txt   cuántas acertó y en cuáles falló
    resultados/04_historial.csv       el error de cada época
    resultados/04_division.json       qué imagen es para estudiar y cuál para examen

Es normal que al principio casi no mejore durante varias épocas.
"""
import argparse                                     # herramienta para leer opciones como --epocas 5
import csv                                          # herramienta para leer tablas .csv
import json                                         # herramienta para guardar datos en .json
import os                                           # herramienta para configurar Keras
import time                                         # herramienta para medir el tiempo
from collections import Counter                     # herramienta para contar cuántas veces sale algo

os.environ.setdefault("KERAS_BACKEND", "torch")     # le dice a Keras que use PyTorch; va antes de importar keras

import keras                                        # noqa: E402 · herramienta para armar y entrenar la red
import numpy as np                                  # noqa: E402 · herramienta para trabajar con tablas de números
from keras import layers, ops                       # noqa: E402 · piezas para armar la red y hacer cálculos
from PIL import Image                               # noqa: E402 · herramienta para abrir imágenes

import comun                                        # noqa: E402 · carpetas y funciones del proyecto

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN: puedes dejarla así; el README dice cuándo conviene cambiar algo
# ═════════════════════════════════════════════════════════════════════════════
CARPETA_IMAGENES = comun.DIR_LIMPIAS                # carpeta de las imágenes con las que estudia
PORCENTAJE_VALIDACION = 0.15                        # 15% de las imágenes para el examen de práctica
PORCENTAJE_PRUEBA = 0.15                            # 15% de las imágenes para el examen final
SEMILLA = 42                                        # hace que el reparto al azar salga siempre igual

EPOCAS = 300                                        # máximo de repasos a todas las imágenes; se detiene antes si ya no mejora
BATCH = 16                                          # cuántas imágenes ve antes de corregirse
RITMO = 1e-3                                        # qué tanto se corrige cada vez (0.001). Muy alto falla, muy bajo tarda mucho
RITMO_MINIMO = 1e-5                                 # lo mínimo que se puede corregir
PACIENCIA = 40                                      # cuántas épocas espera sin mejorar antes de detenerse, para que no memorice
PACIENCIA_RITMO = 12                                # cuántas épocas espera sin mejorar antes de corregirse a la mitad, para afinar
MEDIR_CADA = 5                                      # cada cuántas épocas muestra el porcentaje de aciertos

ALTO = 64                                           # alto de la imagen en píxeles; debe ser múltiplo de 16
ANCHO = None                                        # ancho de la imagen; None = lo calcula solo
AUMENTO_DATOS = True                                # cambia un poco las imágenes en cada época, para que no las memorice
# ─────────────────────────────────────────────────────────────────────────────

PUNTO_CONTROL = comun.DIR_MODELO / "punto_de_control.keras"  # archivo con la red a medias, para poder seguir después
ESTADO_CONTROL = comun.DIR_MODELO / "punto_de_control.json"  # archivo que guarda en qué época iba
HISTORIAL = comun.DIR_RESULTADOS / "04_historial.csv"        # archivo con el error de cada época


# ═════════════════════════════════════════════════════════════════════════════
# DATOS: repartir las imágenes y convertirlas en números
# ═════════════════════════════════════════════════════════════════════════════

def calcular_ancho(pares, largo_max: int) -> int:
    """Calcula el ancho de las imágenes para que no se deformen."""
    proporciones = []                                             # lista vacía para guardar las proporciones
    for ruta, _ in pares[:300]:                                   # revisa las primeras 300 imágenes
        with Image.open(ruta) as imagen:                          # abre la imagen
            proporciones.append(imagen.width / imagen.height)     # calcula cuántas veces es más ancha que alta
    ancho = round(ALTO * float(np.median(proporciones)) / 4) * 4  # calcula el ancho con la proporción más común
    minimo = (2 * largo_max + 2) * 4                              # calcula el ancho mínimo para que quepan todas las letras
    return max(ancho, minimo, 64)                                 # regresa el más grande de los tres


def dividir(pares) -> dict[str, list]:
    """
    Reparte las imágenes al azar en tres grupos: 70% estudiar, 15% examen de práctica
    y 15% examen final.
    """
    orden = np.random.RandomState(SEMILLA).permutation(len(pares))    # revuelve el orden de las imágenes
    n_prueba = max(1, round(len(pares) * PORCENTAJE_PRUEBA))          # calcula cuántas son para el examen final
    n_validacion = max(1, round(len(pares) * PORCENTAJE_VALIDACION))  # calcula cuántas son para el examen de práctica
    return {                                                          # regresa los tres grupos
        "prueba": [pares[i] for i in orden[:n_prueba]],               # las primeras, para el examen final
        "validacion": [pares[i] for i in orden[n_prueba:n_prueba + n_validacion]],  # las siguientes, para el examen de práctica
        "entrenamiento": [pares[i] for i in orden[n_prueba + n_validacion:]],  # el resto, para estudiar
    }


def cargar(pares, caracteres: str, largo_max: int, ancho: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte las imágenes y las respuestas en números, porque la red solo entiende números.
      x = las imágenes, con valores de 0 (fondo) a 1 (texto)
      y = las respuestas, con un número por letra: si a=1, b=2 y c=3, "cab" es [3, 1, 2]
    """
    a_indice = {c: i + 1 for i, c in enumerate(caracteres)}  # le pone un número a cada letra
    x = np.stack([comun.preparar_imagen(Image.open(ruta), ALTO, ancho) for ruta, _ in pares])  # convierte cada imagen en números y las junta
    y = np.zeros((len(pares), largo_max), dtype="int32")     # crea una tabla de ceros para las respuestas
    for fila, (_, texto) in enumerate(pares):                # recorre cada respuesta
        y[fila, :len(texto)] = [a_indice[c] for c in texto]  # escribe los números de sus letras
    return x, y                                              # regresa las imágenes y las respuestas


# ═════════════════════════════════════════════════════════════════════════════
# RED NEURONAL: aquí se arma
# ═════════════════════════════════════════════════════════════════════════════

class PerdidaCTC(keras.losses.Loss):
    """
    Calcula el error: qué tan lejos quedó la respuesta de la red de la correcta. Más bajo es mejor.
    Usa CTC, un método que solo necesita el texto completo; no hay que marcar dónde está cada letra.
    """

    def call(self, y_true, y_pred):                                    # recibe la respuesta correcta y la de la red
        y_true = ops.cast(y_true, "int32")                             # pasa la respuesta correcta a números enteros
        largo_texto = ops.sum(ops.cast(y_true > 0, "int32"), axis=-1)  # cuenta cuántas letras tiene
        columnas = ops.shape(y_pred)[1] * ops.ones_like(largo_texto)   # cuenta en cuántas columnas leyó la red
        return ops.ctc_loss(y_true, y_pred, largo_texto, columnas)     # calcula el error y lo regresa


def construir_modelo(clases: int, ancho: int) -> tuple[keras.Model, keras.Model]:
    """
    Arma la red capa por capa. Cada capa recibe el resultado de la anterior y lo procesa.
    Regresa dos versiones con los mismos pesos:
      modelo                 la que lee captchas; esta se guarda
      modelo_entrenamiento   la que estudia; cambia un poco las imágenes antes de verlas
    """
    entrada = keras.Input((ALTO, ancho, 1), name="imagen")  # define el tamaño de la imagen que entra
    x = entrada                                             # x guarda el resultado de cada capa

    # ── Buscar formas en la imagen (CNN) ──
    for filtros, reduccion in [(32, (2, 2)), (64, (2, 2)), (128, (2, 1)), (128, (2, 1))]:  # repite 4 veces; 32, 64 y 128 son cuántas formas busca
        x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)  # busca formas (bordes, curvas, letras) en cuadros de 3 x 3
        x = layers.BatchNormalization()(x)                                # ajusta los valores para que aprenda más rápido
        x = layers.ReLU()(x)                                              # deja los valores positivos y pone en 0 los negativos
        x = layers.MaxPooling2D(reduccion)(x)                             # reduce la imagen y deja lo más importante

    # ── Dividir la imagen en columnas ──
    x = layers.Permute((2, 1, 3))(x)                         # pone primero las columnas, para leer de izquierda a derecha
    x = layers.Reshape((ancho // 4, (ALTO // 16) * 128))(x)  # junta los datos de cada columna
    x = layers.Dropout(0.25)(x)                              # apaga 25% de los datos al azar al estudiar, para que no memorice

    # ── Leer las columnas en orden (LSTM) ──
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)  # lee las columnas de ida y de regreso, y recuerda lo anterior
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)  # las lee otra vez, para entender mejor las letras pegadas

    # ── Dar la respuesta ──
    salida = layers.Dense(clases, name="caracteres")(x)           # da un puntaje a cada letra en cada columna
    modelo = keras.Model(entrada, salida, name="lector_captcha")  # junta todas las capas en una red

    # ── Cambiar un poco las imágenes (solo al estudiar) ──
    capas_aumento = []                                     # lista vacía: sin cambios
    if AUMENTO_DATOS:                                      # si está encendido
        capas_aumento = [                                  # lista de cambios que se hacen al azar
            layers.RandomTranslation(0.08, 0.05, fill_mode="constant", fill_value=0.0),  # mueve la imagen un poco
            layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),  # la acerca o la aleja un poco
            layers.RandomRotation(0.02, fill_mode="constant", fill_value=0.0),  # la gira un poco
            layers.GaussianNoise(0.05),                    # le agrega un poco de ruido
        ]
    entrada_entrenamiento = keras.Input((ALTO, ancho, 1))  # define la imagen que entra al estudiar
    if capas_aumento:                                      # si hay cambios
        aumentada = keras.Sequential(capas_aumento, name="aumento")(entrada_entrenamiento)  # se los aplica a la imagen
    else:                                                  # si no hay cambios
        aumentada = entrada_entrenamiento                  # usa la imagen tal cual
    modelo_entrenamiento = keras.Model(entrada_entrenamiento, modelo(aumentada))  # conecta la imagen cambiada con la red
    return modelo, modelo_entrenamiento                    # regresa las dos versiones


def explicar_red(modelo) -> None:
    """
    Muestra en pantalla cómo está armada la red: qué hace cada parte, qué tamaño entrega
    y cuántos pesos tiene.
    """
    que_ve = ["bordes y trazos sueltos", "curvas y esquinas", "partes de letras", "letras completas"]  # qué busca cada uno de los 4 bloques

    def tamano(capa) -> str:                                      # función para escribir el tamaño
        return " x ".join(str(n) for n in capa.output.shape[1:])  # lo escribe así: "64 x 196 x 1"

    renglones = []                                  # lista vacía para los renglones
    pesos_bloque = 0                                # contador de pesos
    bloque = 0                                      # contador de bloques
    memoria = 0                                     # contador de capas que leen en orden
    for capa in modelo.layers:                      # recorre cada capa de la red
        nombre = type(capa).__name__                # lee qué tipo de capa es
        pesos_bloque += capa.count_params()         # suma sus pesos
        if nombre == "InputLayer":                  # si es la entrada
            renglones.append(("Entrada: la imagen limpia (alto x ancho x 1 gris)", tamano(capa), 0))  # agrega su renglón
            pesos_bloque = 0                        # reinicia el contador de pesos
        elif nombre == "MaxPooling2D":              # si es el final de un bloque que busca formas
            renglones.append((f"Bloque {bloque + 1}: busca {que_ve[bloque]}", tamano(capa), pesos_bloque))  # agrega su renglón
            bloque += 1                             # suma un bloque
            pesos_bloque = 0                        # reinicia el contador de pesos
        elif nombre == "Reshape":                   # si es la que divide en columnas
            renglones.append(("Corta en columnas (cada una = una rebanada vertical)", tamano(capa), pesos_bloque))  # agrega su renglón
            pesos_bloque = 0                        # reinicia el contador de pesos
        elif nombre == "Bidirectional":             # si es la que lee en orden
            memoria += 1                            # suma una
            renglones.append((f"Memoria {memoria}: lee columnas en ambos sentidos", tamano(capa), pesos_bloque))  # agrega su renglón
            pesos_bloque = 0                        # reinicia el contador de pesos
        elif nombre == "Dense":                     # si es la que da la respuesta
            renglones.append(("Salida: puntaje de cada carácter por columna", tamano(capa), pesos_bloque))  # agrega su renglón
            pesos_bloque = 0                        # reinicia el contador de pesos

    print("\nLa red, paso por paso (una imagen entra arriba y sale el texto abajo):")  # muestra el título
    print(f"  {'Paso':<54}{'Tamaño que sale':<18}{'Pesos':>10}")  # muestra los encabezados de la tabla
    for paso, forma, pesos in renglones:                          # recorre los renglones
        print(f"  {paso:<54}{forma:<18}{pesos:>10,}")             # muestra cada uno alineado
    columnas, clases = modelo.output.shape[1:]                    # lee cuántas columnas y letras posibles hay
    print(f"  Total de pesos que se ajustan al entrenar: {modelo.count_params():,}")  # muestra el total de pesos
    print(f"  Se lee así: {columnas} columnas x {clases} opciones (los caracteres + 1 'blanco' = aquí no hay letra).")  # explica qué significa el tamaño final
    print("  (Tabla técnica de Keras: python 04_entrenar.py --tabla-keras)")  # dice cómo ver la tabla técnica


def medir(modelo, x, textos, caracteres) -> tuple[float, float, list]:
    """
    Pone a la red a leer imágenes y revisa cuántas acierta.
    Regresa el % de captchas completos, el % de letras correctas y la lista de errores.
    """
    leidos = [texto for texto, _ in comun.decodificar(modelo.predict(x, verbose=0), caracteres)]  # la red lee todas las imágenes
    completos = np.mean([leido == real for leido, real in zip(leidos, textos)])  # calcula el % de captchas leídos completos y bien
    posiciones = [a == b for leido, real in zip(leidos, textos) for a, b in zip(leido.ljust(len(real)), real)]  # compara letra por letra
    errores = [(i, leido, real) for i, (leido, real) in enumerate(zip(leidos, textos)) if leido != real]  # junta los que leyó mal
    return float(completos), float(np.mean(posiciones)), errores  # regresa los resultados


# ═════════════════════════════════════════════════════════════════════════════
# CONTROL DEL ENTRENAMIENTO: qué hacer al terminar cada época
# ═════════════════════════════════════════════════════════════════════════════

class ControlEntrenamiento(keras.callbacks.Callback):
    """
    Revisa cómo le fue a la red al terminar cada época. Se fija en el examen de práctica:
    si ahí mejora, está aprendiendo; si solo mejora con las de estudio, está memorizando.
      1. Si mejoró, guarda la red.
      2. Si no mejora, reduce la corrección o detiene el entrenamiento.
      3. Cada cierto número de épocas (MEDIR_CADA) muestra el porcentaje de aciertos.
      4. Guarda el avance, para poder seguir después.
    """

    def __init__(self, modelo, x_val, textos_val, caracteres, datos_estado: dict, estado_previo: dict | None):  # recibe la red, el examen de práctica y el avance
        super().__init__()                                 # inicia lo que Keras necesita
        self.modelo = modelo                               # guarda la red que lee captchas
        self.x_val, self.textos_val, self.caracteres = x_val, textos_val, caracteres  # guarda el examen de práctica
        self.datos_estado = datos_estado                   # guarda los datos para revisar que las imágenes no cambien
        previo = estado_previo or {}                       # usa el avance guardado, si hay
        self.mejor = previo.get("mejor", float("inf"))     # guarda el error más bajo que ha logrado
        self.mejor_epoca = previo.get("mejor_epoca", 0)    # guarda en qué época lo logró
        self.espera = previo.get("espera", 0)              # cuenta épocas sin mejorar, para saber cuándo parar
        self.espera_ritmo = previo.get("espera_ritmo", 0)  # cuenta épocas sin mejorar, para saber cuándo corregir menos
        self.inicio = time.time()                          # guarda la hora de inicio

    def ritmo_actual(self) -> float:                # dice qué tanto se está corrigiendo ahora
        return float(ops.convert_to_numpy(self.model.optimizer.learning_rate))  # lee ese valor y lo regresa

    def on_epoch_begin(self, epoca, logs=None):     # se ejecuta sola al empezar cada época
        self.inicio_epoca = time.time()             # guarda la hora, para medir cuánto tarda

    def on_epoch_end(self, epoca, logs=None):       # se ejecuta sola al terminar cada época
        perdida = logs["val_loss"]                  # lee el error del examen de práctica
        ritmo = self.ritmo_actual()                 # lee qué tanto se está corrigiendo
        logs["learning_rate"] = ritmo               # lo agrega al historial
        mejoro = perdida < self.mejor               # revisa si es el error más bajo hasta ahora

        segundos = time.time() - self.inicio_epoca  # calcula cuántos segundos tardó la época
        print(f"época {epoca + 1:>3}/{self.params['epochs']} | error al estudiar {logs['loss']:7.3f} | "  # muestra la época y el error con las imágenes de estudio
              f"error en práctica {perdida:7.3f}{'  * mejor' if mejoro else ''} | {segundos:.0f} s", flush=True)  # muestra el error en el examen de práctica

        # 1 y 2. Revisa si mejoró
        if mejoro:                                                # si mejoró
            self.mejor, self.mejor_epoca = perdida, epoca + 1     # guarda el nuevo error más bajo y la época
            self.espera = self.espera_ritmo = 0                   # reinicia los contadores
            self.modelo.save(comun.ARCHIVO_MODELO)                # guarda la red
        else:                                                     # si no mejoró
            self.espera += 1                                      # suma una época sin mejorar
            self.espera_ritmo += 1                                # suma una también en el otro contador
            if self.espera_ritmo >= PACIENCIA_RITMO and ritmo > RITMO_MINIMO:  # si lleva varias sin mejorar
                nuevo = max(ritmo * 0.5, RITMO_MINIMO)            # calcula la mitad de la corrección
                self.model.optimizer.learning_rate.assign(nuevo)  # aplica el valor nuevo
                self.espera_ritmo = 0                             # reinicia ese contador
                print(f"   >> {PACIENCIA_RITMO} épocas sin mejorar: ritmo de aprendizaje {ritmo:.1e} -> {nuevo:.1e}")  # muestra el cambio
            if self.espera >= PACIENCIA:                          # si lleva demasiadas sin mejorar
                self.model.stop_training = True                   # detiene el entrenamiento
                print(f"   >> {PACIENCIA} épocas sin mejorar: se detiene. Mejor época: {self.mejor_epoca}")  # avisa que se detuvo

        # 3. Muestra el porcentaje de aciertos
        if (epoca + 1) % MEDIR_CADA == 0:               # si ya toca medir, según MEDIR_CADA
            completos, _, _ = medir(self.modelo, self.x_val, self.textos_val, self.caracteres)  # revisa cuántos captchas acierta
            minutos = (time.time() - self.inicio) / 60  # calcula los minutos que lleva
            print(f"   >> época {epoca + 1}: captchas completos en validación {completos:.1%} | "  # muestra el porcentaje de aciertos
                  f"mejor época {self.mejor_epoca} | {minutos:.1f} min", flush=True)  # muestra la mejor época y el tiempo

        # 4. Guarda el avance
        self.model.save(PUNTO_CONTROL)                                 # guarda la red a medias
        ESTADO_CONTROL.write_text(json.dumps({                         # guarda los datos del avance
            "epoca": epoca + 1,                                        # épocas terminadas
            "mejor": self.mejor, "mejor_epoca": self.mejor_epoca,      # mejor error y en qué época fue
            "espera": self.espera, "espera_ritmo": self.espera_ritmo,  # contadores de épocas sin mejorar
            "ritmo": self.ritmo_actual(),                              # qué tanto se está corrigiendo
            **self.datos_estado,                                       # letras, ancho y reparto de las imágenes
        }, ensure_ascii=False), encoding="utf-8")


def borrar_punto_de_control() -> None:
    for archivo in (PUNTO_CONTROL, ESTADO_CONTROL):  # recorre los dos archivos del avance
        if archivo.exists():                         # si existe
            archivo.unlink()                         # lo borra


def graficar() -> None:
    """
    Dibuja la gráfica del error.
    Si las dos líneas bajan, está aprendiendo. Si solo baja la de entrenamiento, está memorizando.
    """
    import matplotlib                               # herramienta para hacer gráficas

    matplotlib.use("Agg")                           # hace que la guarde en archivo, sin abrir ventana
    import matplotlib.pyplot as plt                 # parte de matplotlib que dibuja

    with HISTORIAL.open(encoding="utf-8") as archivo:  # abre el historial
        filas = list(csv.DictReader(archivo))          # lee todos los renglones
    epocas = [int(f["epoch"]) + 1 for f in filas]      # saca el número de cada época

    figura, (ejes1, ejes2) = plt.subplots(1, 2, figsize=(12, 4.5))   # crea dos gráficas, una junto a otra
    ejes1.plot(epocas, [float(f["loss"]) for f in filas], label="entrenamiento")  # dibuja el error al estudiar
    ejes1.plot(epocas, [float(f["val_loss"]) for f in filas], label="validación")  # dibuja el error en el examen de práctica
    ejes1.set(title="Pérdida CTC (más bajo = mejor)", xlabel="época", yscale="log")  # pone el título y los nombres
    ejes1.legend()                                                   # muestra qué línea es cada una
    ejes1.grid(alpha=0.3)                                            # agrega la cuadrícula
    ejes2.plot(epocas, [float(f["learning_rate"]) for f in filas], color="tab:green")  # dibuja qué tanto se corrigió en cada época
    ejes2.set(title="Ritmo de aprendizaje", xlabel="época", yscale="log")  # pone el título y los nombres
    ejes2.grid(alpha=0.3)                                            # agrega la cuadrícula
    figura.tight_layout()                                            # acomoda todo para que no se encime
    figura.savefig(comun.DIR_RESULTADOS / "04_curvas.png", dpi=110)  # guarda la gráfica
    plt.close(figura)                                                # la cierra para liberar memoria


# ═════════════════════════════════════════════════════════════════════════════
# PROGRAMA: aquí se hace todo en orden
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    comun.consola_utf8()                            # activa los acentos en la consola
    parser = argparse.ArgumentParser(description="Entrenar la red que lee el captcha")  # prepara las opciones del comando
    parser.add_argument("--epocas", type=int, default=EPOCAS, help=f"máximo de épocas (por defecto {EPOCAS})")  # opción para cambiar el máximo de épocas
    parser.add_argument("--desde-cero", action="store_true", help="ignora el avance guardado y empieza de nuevo")  # opción para empezar de nuevo
    parser.add_argument("--tabla-keras", action="store_true", help="muestra la tabla técnica de Keras (model.summary)")  # opción para ver la tabla técnica
    argumentos = parser.parse_args()                # lee las opciones que escribiste
    keras.utils.set_random_seed(SEMILLA)            # fija el azar, para que el resultado se pueda repetir

    # ── 1. Lee las imágenes y las reparte ────────────────────────────────────
    pares, _ = comun.leer_etiquetadas(CARPETA_IMAGENES)          # lee las imágenes y sus respuestas
    if len(pares) < 20:                                          # si hay menos de 20
        print(f"Hay {len(pares)} imágenes en {CARPETA_IMAGENES}; se necesitan al menos 20 (mejor 300+).\n"  # avisa que faltan imágenes
              f"¿Ya corriste 01_etiquetar.py y 03_limpiar.py?")  # recuerda los pasos anteriores
        return                                                   # termina el programa

    caracteres = "".join(sorted({c for _, texto in pares for c in texto}))  # junta todas las letras distintas que salen
    largo_max = max(len(texto) for _, texto in pares)  # busca cuántas letras tiene el captcha más largo
    ancho = ANCHO or calcular_ancho(pares, largo_max)  # usa el ancho que pusiste, o lo calcula
    partes = dividir(pares)                            # reparte las imágenes en los tres grupos
    division = {nombre: [ruta.name for ruta, _ in lista] for nombre, lista in partes.items()}  # guarda los nombres de cada grupo

    print(f"{len(pares)} imágenes de {CARPETA_IMAGENES.relative_to(comun.RAIZ)} | "  # muestra cuántas imágenes hay
          f"{len(caracteres)} caracteres: {caracteres}")  # muestra qué letras hay
    print(f"largo de {min(len(t) for _, t in pares)} a {largo_max} | entrada de la red: {ALTO}x{ancho} (alto x ancho)")  # muestra el largo y el tamaño de imagen
    print("división -> " + " | ".join(f"{nombre}: {len(lista)}" for nombre, lista in partes.items()))  # muestra cuántas tocaron en cada grupo

    vistos = Counter(c for _, texto in partes["entrenamiento"] for c in texto)  # cuenta cuántas veces sale cada letra al estudiar
    nunca_vistos = [c for c in caracteres if vistos[c] == 0]        # busca las que no salen nunca
    if nunca_vistos:                                                # si hay alguna
        print(f"AVISO: estos caracteres no salen en entrenamiento y la red no los podrá leer: {' '.join(nunca_vistos)}")  # avisa que la red no la podrá leer
    menos_vistos = sorted(caracteres, key=lambda c: vistos[c])[:8]  # busca las 8 que salen menos
    print("caracteres menos vistos en entrenamiento: " + "  ".join(f"{c}:{vistos[c]}" for c in menos_vistos))  # las muestra

    # ── 2. Empieza de cero o sigue donde se quedó ────────────────────────────
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)               # crea la carpeta de resultados si no existe
    comun.DIR_MODELO.mkdir(exist_ok=True)                   # crea la carpeta del modelo si no existe
    datos_estado = {"caracteres": caracteres, "ancho": ancho, "division": division}  # junta lo que debe ser igual para poder seguir
    if argumentos.desde_cero:                               # si escribiste --desde-cero
        borrar_punto_de_control()                           # borra el avance guardado
    estado_previo = None                                    # None = no hay avance
    if PUNTO_CONTROL.exists() and ESTADO_CONTROL.exists():  # si hay un avance guardado
        estado_previo = json.loads(ESTADO_CONTROL.read_text(encoding="utf-8"))  # lo lee
        if any(estado_previo.get(clave) != valor for clave, valor in datos_estado.items()):  # si las imágenes cambiaron
            print("\nHay un entrenamiento a medias, pero las imágenes cambiaron desde entonces "  # avisa que ya no se puede seguir
                  "(se agregaron, quitaron o renombraron).\nCorre: python 04_entrenar.py --desde-cero")  # explica por qué y qué comando usar
            return                                          # termina el programa
        print(f"\n>> Se sigue el entrenamiento interrumpido: ya iban {estado_previo['epoca']} épocas terminadas "  # muestra desde qué época sigue
              f"(para empezar de nuevo: --desde-cero)")     # recuerda cómo empezar de nuevo

    comun.ARCHIVO_DIVISION.write_text(json.dumps({                       # guarda cómo se repartieron las imágenes
        "carpeta": CARPETA_IMAGENES.relative_to(comun.RAIZ).as_posix(),  # carpeta de las imágenes
        "semilla": SEMILLA,                                              # número que fija el azar
        **division,                                                      # nombres de cada grupo
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    comun.ARCHIVO_CONFIG_MODELO.write_text(json.dumps({                  # guarda los datos que necesita 05_predecir.py
        "caracteres": caracteres,                                        # letras que conoce la red
        "alto": ALTO,                                                    # alto de la imagen
        "ancho": ancho,                                                  # ancho de la imagen
        "largo_min": min(len(t) for _, t in pares),                      # largo del captcha más corto
        "largo_max": largo_max,                                          # largo del captcha más largo
        "limpiar": CARPETA_IMAGENES == comun.DIR_LIMPIAS,                # dice si hay que limpiar los captchas nuevos
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    x_ent, y_ent = cargar(partes["entrenamiento"], caracteres, largo_max, ancho)  # convierte en números las de estudio
    x_val, y_val = cargar(partes["validacion"], caracteres, largo_max, ancho)  # convierte en números las del examen de práctica
    textos_ent = [texto for _, texto in partes["entrenamiento"]]  # guarda las respuestas de estudio como texto
    textos_val = [texto for _, texto in partes["validacion"]]     # guarda las del examen de práctica como texto

    # ── 3. Prepara la red ────────────────────────────────────────────────────
    if estado_previo:                                              # si hay un avance guardado
        modelo_entrenamiento = keras.models.load_model(PUNTO_CONTROL, custom_objects={"PerdidaCTC": PerdidaCTC})  # carga la red como se quedó
        modelo_entrenamiento.optimizer.learning_rate.assign(estado_previo["ritmo"])  # sigue corrigiendo igual que antes
        modelo = modelo_entrenamiento.get_layer("lector_captcha")  # toma la parte que lee captchas
        epoca_inicial = estado_previo["epoca"]                     # sigue desde la época donde se quedó
    else:                                                          # si es un entrenamiento nuevo
        modelo, modelo_entrenamiento = construir_modelo(len(caracteres) + 1, ancho)  # crea la red; el +1 es para "aquí no hay letra"
        modelo_entrenamiento.compile(optimizer=keras.optimizers.Adam(RITMO), loss=PerdidaCTC())  # define cómo se corrige (Adam) y cómo mide el error (CTC)
        epoca_inicial = 0                                          # empieza en la época 0
        if HISTORIAL.exists():                                     # si hay un historial anterior
            HISTORIAL.unlink()                                     # lo borra
    if argumentos.tabla_keras:                                     # si escribiste --tabla-keras
        modelo.summary()                                           # muestra la tabla técnica
    else:                                                          # si no
        explicar_red(modelo)                                       # muestra la explicación en español

    # ── 4. Entrena ───────────────────────────────────────────────────────────
    callbacks = [                                   # lo que se hace al terminar cada época
        ControlEntrenamiento(modelo, x_val, textos_val, caracteres, datos_estado, estado_previo),  # revisa si mejoró y guarda la red
        keras.callbacks.CSVLogger(str(HISTORIAL), append=epoca_inicial > 0),  # guarda el error en el historial
    ]
    inicio = time.time()                            # guarda la hora de inicio
    print(f"\nEntrenando (máximo {argumentos.epocas} épocas). Puedes detenerlo con Ctrl+C y seguir después.\n")  # avisa que ya empezó
    try:                                            # intenta entrenar
        modelo_entrenamiento.fit(                   # "fit" significa entrenar: aquí la red estudia
            x_ent, y_ent,                           # imágenes de estudio y sus respuestas
            validation_data=(x_val, y_val),         # examen de práctica al final de cada época
            initial_epoch=epoca_inicial,            # época donde empieza
            epochs=argumentos.epocas,               # máximo de épocas
            batch_size=BATCH,                       # cuántas imágenes ve antes de corregirse
            callbacks=callbacks,                    # lo que hace al terminar cada época
            verbose=0,                              # no muestra los mensajes en inglés
        )
    except KeyboardInterrupt:                       # si presionas Ctrl+C
        print("\n\nDetenido. El avance quedó guardado hasta la última época terminada.\n"  # avisa que el avance quedó guardado
              "Para seguir: python 04_entrenar.py   |   La mejor red hasta ahora ya está en modelo/captcha.keras")  # dice cómo seguir después
        return                                      # termina el programa
    minutos = (time.time() - inicio) / 60           # calcula cuántos minutos tardó

    borrar_punto_de_control()                       # borra el avance, porque ya terminó
    modelo = keras.models.load_model(comun.ARCHIVO_MODELO, compile=False)  # carga la mejor red que guardó
    graficar()                                      # dibuja la gráfica

    # ── 5. Muestra los resultados ────────────────────────────────────────────
    with HISTORIAL.open(encoding="utf-8") as archivo:                 # abre el historial
        epocas_totales = len(list(csv.DictReader(archivo)))           # cuenta cuántas épocas hizo
    lineas = [f"Entrenamiento: {epocas_totales} épocas ({minutos:.1f} min en esta corrida)",  # empieza el reporte con las épocas y el tiempo
              f"Caracteres ({len(caracteres)}): {caracteres} | entrada {ALTO}x{ancho}", ""]  # agrega las letras y el tamaño de imagen
    for nombre, x, textos in [("ENTRENAMIENTO (las vio al aprender: cifra optimista)", x_ent, textos_ent),  # revisa las imágenes de estudio
                              ("VALIDACIÓN (no aprendió de ellas, pero se usaron para ajustar)", x_val, textos_val)]:  # y también las del examen de práctica
        completos, posiciones, errores = medir(modelo, x, textos, caracteres)  # cuenta cuántas acierta
        lineas.append(f"{nombre} - {len(textos)} imágenes")           # agrega el nombre del grupo
        lineas.append(f"  captchas completos: {completos:.1%} | caracteres en su posición: {posiciones:.1%}")  # agrega sus porcentajes
    lineas += ["", "Errores en validación (archivo: leyó -> real):"]  # agrega el título de los errores
    # Agrega cada error: qué leyó y qué decía
    lineas += [f"  {partes['validacion'][i][0].name}: {leido!r} -> {real!r}" for i, leido, real in errores] or ["  ninguno"]
    lineas += ["", "La cifra REAL (imágenes nunca vistas) la da: python 05_predecir.py"]  # recuerda que falta el examen final

    texto = "\n".join(lineas)                       # junta todos los renglones
    # Si son más de 45, recorta la lista para la pantalla
    corto = lineas if len(lineas) <= 45 else lineas[:40] + ["  ... (lista completa en resultados/04_entrenamiento.txt)"] + lineas[-2:]
    print("\n" + "\n".join(corto))                  # muestra el reporte
    (comun.DIR_RESULTADOS / "04_entrenamiento.txt").write_text(texto + "\n", encoding="utf-8")  # guarda el reporte completo
    print(f"\nModelo: {comun.ARCHIVO_MODELO.relative_to(comun.RAIZ)} | gráfica: resultados/04_curvas.png")  # dice dónde quedaron la red y la gráfica


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
