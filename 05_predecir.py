"""
PASO 5 · Probar y usar la red ya entrenada.

1) Examen final: lee el 15% de imágenes que nunca vio. Sirve para saber cuánto acierta de verdad.
       python 05_predecir.py
   Guarda resultados/05_prueba.csv y resultados/05_prueba.png (en rojo, los errores)

2) Captchas nuevos: lee las imágenes o carpetas que le digas. Primero las limpia.
       python 05_predecir.py datos/04_nuevas
   Guarda resultados/05_predicciones.csv

Qué significa cada resultado:
  Exactitud   cuántos captchas acertó
  Confianza   qué tan segura está la red; puede estar segura y equivocarse
  Dudosa      tiene poca confianza; conviene pedir otro captcha o revisarla

Para usarla desde otro programa: leer_captcha(), al final del archivo.
"""
import csv                                          # herramienta para guardar tablas .csv
import importlib.util                               # herramienta para usar funciones de 03_limpiar.py
import json                                         # herramienta para leer archivos .json
import os                                           # herramienta para configurar Keras
import sys                                          # herramienta para leer lo que escribes en el comando
from collections import Counter                     # herramienta para contar cuántas veces sale algo
from pathlib import Path                            # herramienta para manejar rutas de archivos

os.environ.setdefault("KERAS_BACKEND", "torch")     # le dice a Keras que use PyTorch; va antes de importar keras

import keras                                        # noqa: E402 · herramienta para cargar la red
import numpy as np                                  # noqa: E402 · herramienta para trabajar con tablas de números
from PIL import Image                               # noqa: E402 · herramienta para abrir imágenes

import comun                                        # noqa: E402 · carpetas y funciones del proyecto

# ── Configuración ────────────────────────────────────────────────────────────
UMBRAL_DUDA = 0.90                                  # si la confianza es menor a esto (0.90 = 90%), la marca como dudosa
MAX_EN_HOJA = 60                                    # máximo de imágenes en la hoja de resultados
# ─────────────────────────────────────────────────────────────────────────────


def cargar_limpieza():
    """Trae la función limpiar() de 03_limpiar.py. Se hace así porque el archivo empieza con número."""
    especificacion = importlib.util.spec_from_file_location("limpieza", comun.RAIZ / "03_limpiar.py")  # busca el archivo
    modulo = importlib.util.module_from_spec(especificacion)  # prepara el archivo para cargarlo
    especificacion.loader.exec_module(modulo)                 # lo carga
    return modulo.limpiar                                     # regresa la función limpiar()


class Lector:
    """Carga la red una sola vez y sirve para leer captchas."""

    def __init__(self):
        if not comun.ARCHIVO_MODELO.exists():       # si no hay una red entrenada
            sys.exit(f"No existe {comun.ARCHIVO_MODELO.relative_to(comun.RAIZ)}. Entrena primero: python 04_entrenar.py")  # avisa y termina el programa
        self.config = json.loads(comun.ARCHIVO_CONFIG_MODELO.read_text(encoding="utf-8"))  # lee las letras que conoce la red y el tamaño de imagen
        self.modelo = keras.models.load_model(comun.ARCHIVO_MODELO, compile=False)  # carga la red solo para leer
        self.limpiar = cargar_limpieza() if self.config.get("limpiar") else None  # si estudió con imágenes limpias, trae la función para limpiar

    def leer(self, imagenes: list[Image.Image], ya_limpias: bool = False) -> list[tuple[str, float]]:
        """Lee varias imágenes y regresa su texto y su confianza. Con ya_limpias=True no las limpia otra vez."""
        resultados = []                                           # lista vacía para los resultados
        for inicio in range(0, len(imagenes), 128):               # avanza de 128 en 128, para no llenar la memoria
            lote = imagenes[inicio:inicio + 128]                  # toma las siguientes 128
            if self.limpiar and not ya_limpias:                   # si hace falta limpiarlas
                lote = [self.limpiar(imagen) for imagen in lote]  # las limpia
            x = np.stack([comun.preparar_imagen(imagen, self.config["alto"], self.config["ancho"]) for imagen in lote])  # convierte las imágenes en números
            salida = self.modelo.predict(x, verbose=0)            # la red las lee
            resultados += comun.decodificar(salida, self.config["caracteres"])  # convierte la respuesta en texto y la guarda
        return resultados                                         # regresa todos los resultados


def etiqueta_de(ruta: Path) -> str | None:
    """Saca la respuesta del nombre "0001 aB3x9.png". Si no la trae, regresa None."""
    coincide = comun.PATRON_ETIQUETADA.match(ruta.stem)  # revisa si el nombre tiene esa forma
    return coincide.group(2) if coincide else None       # cuántas épocas espera sin mejorar antes de corregirse a la mitad, para afinar


def hoja_de_resultados(filas, destino: Path) -> None:
    """Crea una imagen con los captchas y lo que leyó la red: verde si acertó, rojo si falló."""
    import matplotlib                               # herramienta para hacer gráficas

    matplotlib.use("Agg")                           # hace que la guarde en archivo, sin abrir ventana
    import matplotlib.pyplot as plt                 # parte de matplotlib que dibuja

    filas = sorted(filas, key=lambda f: f["leido"] == f["real"])[:MAX_EN_HOJA]  # pone primero los errores y limita la cantidad
    columnas = 5                                            # 5 imágenes por renglón
    renglones = (len(filas) + columnas - 1) // columnas     # calcula cuántos renglones necesita
    figura, ejes = plt.subplots(renglones, columnas, figsize=(columnas * 3.2, renglones * 1.5), squeeze=False)  # crea la cuadrícula
    for eje in ejes.flat:                                   # recorre cada espacio
        eje.axis("off")                                     # le quita los números de los ejes
    for eje, fila in zip(ejes.flat, filas):                 # recorre los espacios junto con las imágenes
        eje.imshow(comun.abrir_sobre_blanco(fila["ruta"]))  # dibuja la imagen
        bien = fila["leido"] == fila["real"]                # revisa si acertó
        # Escribe lo que leyó; si falló, también lo correcto
        texto = f"{fila['leido']}  ({fila['confianza']:.0%})" if bien else f"leyó {fila['leido']} / real {fila['real']}"
        eje.set_title(texto, fontsize=9, color="green" if bien else "red")  # pone el texto en verde o rojo
    figura.suptitle("Prueba con imágenes que la red nunca vio (rojo = error)", fontsize=11)  # pone el título
    figura.tight_layout()                                   # acomoda todo para que no se encime
    figura.savefig(destino, dpi=100)                        # guarda la hoja
    plt.close(figura)                                       # la cierra para liberar memoria


def prueba_final(lector: Lector) -> None:
    """Examen final: la red lee las imágenes que nunca vio y se cuenta cuántas acierta."""
    if not comun.ARCHIVO_DIVISION.exists():         # si todavía no has entrenado
        sys.exit("No existe resultados/04_division.json. Entrena primero: python 04_entrenar.py")  # avisa y termina el programa
    division = json.loads(comun.ARCHIVO_DIVISION.read_text(encoding="utf-8"))  # lee cómo se repartieron las imágenes
    carpeta = comun.RAIZ / division["carpeta"]      # ubica la carpeta de las imágenes
    rutas = [carpeta / nombre for nombre in division["prueba"] if (carpeta / nombre).exists()]  # junta las del examen final que sí existen
    if not rutas:                                   # si no encontró ninguna
        sys.exit(f"No se encontraron las imágenes de prueba en {carpeta}")  # avisa y termina el programa

    leidas = lector.leer([Image.open(ruta) for ruta in rutas], ya_limpias=True)  # la red las lee; ya están limpias
    filas = [{"ruta": ruta, "real": etiqueta_de(ruta), "leido": texto, "confianza": confianza}  # guarda lo que leyó junto con la respuesta correcta
             for ruta, (texto, confianza) in zip(rutas, leidas)]  # lo hace con cada imagen

    print(f"PRUEBA FINAL: {len(filas)} imágenes que la red nunca vio\n")  # muestra cuántas imágenes son
    # Si son más de 60, deja solo los errores y las dudosas
    mostrar = filas if len(filas) <= 60 else [f for f in filas if f["leido"] != f["real"] or f["confianza"] < UMBRAL_DUDA]
    if len(mostrar) < len(filas):                                         # si no se muestran todas
        print(f"  (se muestran solo errores y dudosas: {len(mostrar)}; todas en resultados/05_prueba.csv)")  # avisa dónde están todas
    for fila in mostrar:                                                  # recorre las que va a mostrar
        marca = "BIEN" if fila["leido"] == fila["real"] else "MAL "       # pone BIEN o MAL
        duda = "  <- dudosa" if fila["confianza"] < UMBRAL_DUDA else ""   # marca las dudosas
        print(f"  {marca} {fila['ruta'].name:<28} leyó {fila['leido']!r:<12} real {fila['real']!r:<12} "  # muestra el nombre, lo que leyó y lo correcto
              f"confianza {fila['confianza']:.0%}{duda}")                 # muestra la confianza

    aciertos = sum(f["leido"] == f["real"] for f in filas)                # cuenta cuántos captchas acertó completos
    posiciones = [a == b for f in filas for a, b in zip(f["leido"].ljust(len(f["real"])), f["real"])]  # compara letra por letra
    seguras = [f for f in filas if f["confianza"] >= UMBRAL_DUDA]         # junta las que no son dudosas
    print(f"\nCaptchas completos acertados: {aciertos} de {len(filas)} ({aciertos / len(filas):.1%})")  # muestra el % de captchas acertados
    print(f"Caracteres acertados en su posición: {np.mean(posiciones):.1%}")  # muestra el % de letras acertadas
    if seguras:                                                           # si hay seguras
        aciertos_seguras = sum(f["leido"] == f["real"] for f in seguras)  # cuenta cuántas de esas acertó
        print(f"Solo las seguras (confianza >= {UMBRAL_DUDA:.0%}): {len(seguras)} de {len(filas)}, "  # muestra cuántas son
              f"acierta {aciertos_seguras / len(seguras):.1%}")           # muestra su % de aciertos

    confusiones = Counter((real_c, leido_c) for f in filas       # cuenta qué letras confunde con otras
                          if f["leido"] != f["real"] and len(f["leido"]) == len(f["real"])  # solo revisa los errores del mismo largo
                          for leido_c, real_c in zip(f["leido"], f["real"]) if leido_c != real_c)  # compara cada letra leída con la correcta
    if confusiones:                                              # si confundió alguna
        print("Caracteres confundidos (real -> leído: veces): "  # muestra el título
              + "  ".join(f"{r}->{l}: {n}" for (r, l), n in confusiones.most_common(15)))  # muestra las 15 confusiones más comunes
    largo_distinto = sum(len(f["leido"]) != len(f["real"]) for f in filas)  # cuenta cuándo leyó letras de más o de menos
    if largo_distinto:                                           # si pasó alguna vez
        print(f"Lecturas con distinto número de caracteres: {largo_distinto}")  # muestra cuántas veces

    guardar_csv(filas, comun.DIR_RESULTADOS / "05_prueba.csv")         # guarda la tabla de resultados
    hoja_de_resultados(filas, comun.DIR_RESULTADOS / "05_prueba.png")  # guarda la hoja con las imágenes
    print("\nDetalle: resultados/05_prueba.csv | hoja visual: resultados/05_prueba.png")  # dice dónde quedaron


def predecir_rutas(lector: Lector, argumentos: list[str]) -> None:
    """Lee los captchas nuevos que le digas: imágenes sueltas o carpetas."""
    rutas = []                                                          # lista vacía para las imágenes
    for argumento in argumentos:                                        # recorre lo que escribiste en el comando
        ruta = Path(argumento)                                          # lo convierte en ruta
        rutas += comun.listar_imagenes(ruta) if ruta.is_dir() else [ruta]  # si es carpeta agrega todas sus imágenes; si no, solo ese archivo
    rutas = [ruta for ruta in rutas if ruta.exists()]                   # quita los archivos que no existen
    if not rutas:                                                       # si no quedó ninguno
        sys.exit("No se encontraron imágenes en las rutas indicadas.")  # avisa y termina el programa

    leidas = lector.leer([Image.open(ruta) for ruta in rutas])   # la red los limpia y los lee
    filas, aciertos, con_etiqueta = [], 0, 0                     # lista de resultados y contadores
    for ruta, (texto, confianza) in zip(rutas, leidas):          # recorre cada resultado
        real = etiqueta_de(ruta)                                 # saca la respuesta del nombre, si la trae
        comparacion = ""                                         # texto vacío por si no hay con qué comparar
        if real is not None:                                     # si el nombre trae la respuesta
            con_etiqueta += 1                                    # suma uno a los que se pueden comparar
            aciertos += texto == real                            # suma uno si acertó
            comparacion = "  BIEN" if texto == real else f"  MAL (real {real!r})"  # pone BIEN o MAL
        duda = "  <- dudosa" if confianza < UMBRAL_DUDA else ""  # marca las dudosas
        print(f"{ruta.name}: {texto!r}  confianza {confianza:.0%}{comparacion}{duda}")  # muestra el resultado
        filas.append({"ruta": ruta, "real": real or "", "leido": texto, "confianza": confianza})  # lo guarda en la lista

    if con_etiqueta:                                                  # si se pudo comparar alguno
        print(f"\nCon etiqueta en el nombre: {aciertos} de {con_etiqueta} acertados ({aciertos / con_etiqueta:.1%})")  # muestra el % de aciertos
    guardar_csv(filas, comun.DIR_RESULTADOS / "05_predicciones.csv")  # guarda la tabla de resultados
    print("Detalle: resultados/05_predicciones.csv")                  # dice dónde quedó


def guardar_csv(filas, destino: Path) -> None:
    """Guarda los resultados en una tabla. En "acierto": 1 = bien, 0 = mal, vacío = no se sabe."""
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)                         # crea la carpeta si no existe
    with destino.open("w", encoding="utf-8", newline="") as archivo:  # crea el archivo
        escritor = csv.writer(archivo)                                # prepara la tabla
        escritor.writerow(["archivo", "leido", "real", "acierto", "confianza"])  # escribe los títulos
        for f in filas:                                               # recorre los resultados
            acierto = "" if not f["real"] else int(f["leido"] == f["real"])  # calcula el acierto; vacío si no hay respuesta
            escritor.writerow([f["ruta"].name, f["leido"], f["real"], acierto, f"{f['confianza']:.4f}"])  # escribe el renglón


# ── Para usar desde otro programa ───────────────────────────────────────────
_lector = None                                      # aquí se guarda la red ya cargada


def leer_captcha(ruta_o_imagen) -> tuple[str, float]:
    """
    Lee un captcha y regresa su texto y su confianza. Sirve para usarla desde otro programa:
        import importlib
        predecir = importlib.import_module("05_predecir")
        texto, confianza = predecir.leer_captcha("captcha.png")
    """
    global _lector                                  # usa la variable de arriba
    if _lector is None:                             # si la red no se ha cargado
        _lector = Lector()                          # la carga
    imagen = ruta_o_imagen if isinstance(ruta_o_imagen, Image.Image) else Image.open(ruta_o_imagen)  # si ya está abierta la usa; si es una ruta, la abre
    return _lector.leer([imagen])[0]                # la lee y regresa el resultado


def main() -> None:
    comun.consola_utf8()                            # activa los acentos en la consola
    lector = Lector()                               # carga la red
    if len(sys.argv) > 1:                           # si escribiste rutas en el comando
        predecir_rutas(lector, sys.argv[1:])        # lee esas imágenes
    else:                                           # si no escribiste nada
        prueba_final(lector)                        # hace el examen final


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
