"""
PASO 5 · Usar la red entrenada.

1) Sin argumentos -> PRUEBA FINAL con el 15% que la red nunca vio:
       python 05_predecir.py
   % de captchas y caracteres acertados (la cifra real), cada lectura con su confianza y qué confunde.
   Guarda resultados/05_prueba.csv y resultados/05_prueba.png (rojo = error).

2) Con rutas -> lee captchas nuevos (imágenes o carpetas):
       python 05_predecir.py datos/04_nuevas
   Se limpian igual que en el entrenamiento (limpiar() de 03_limpiar.py).
   Si el nombre trae etiqueta ("0001 aB3x9.png") también compara. Guarda resultados/05_predicciones.csv

CONCEPTOS
  - Examen final: la PRUEBA (15%) se usa una sola vez, al final, con imágenes que la red nunca vio
    ni para estudiar ni para ajustar. Es la única forma de saber cuánto acierta de verdad.
  - Exactitud: % de captchas leídos completos y bien (y % de caracteres bien en su posición).
  - Confianza: qué tan segura está la red (la del carácter menos seguro). NO es "acierta X de 100":
    puede estar muy segura y equivocarse.
  - Umbral: desde qué confianza se acepta la respuesta (UMBRAL_DUDA). Debajo, es mejor pedir otro
    captcha o que revise una persona: la IA puede equivocarse y hay que tener un plan para la duda.

Desde otro programa: leer_captcha(), al final del archivo.
"""
import csv  # escribir resultados .csv (se abren en Excel)
import importlib.util  # para cargar 03_limpiar.py por su ruta
import json  # leer captcha.json y 04_division.json
import os  # variable de entorno del motor de Keras
import sys  # argumentos de la línea de comandos y salir con mensaje
from collections import Counter  # contar confusiones
from pathlib import Path  # rutas de archivos

os.environ.setdefault("KERAS_BACKEND", "torch")  # antes de importar keras

import keras  # noqa: E402  (cargar la red)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import comun  # noqa: E402

# ── Configuración ────────────────────────────────────────────────────────────
UMBRAL_DUDA = 0.90  # confianza menor = dudosa
MAX_EN_HOJA = 60  # imágenes en resultados/05_prueba.png
# ─────────────────────────────────────────────────────────────────────────────


def cargar_limpieza():
    """Trae limpiar() de 03_limpiar.py. `import 03_limpiar` no es válido (empieza con número), así que se carga por ruta."""
    especificacion = importlib.util.spec_from_file_location("limpieza", comun.RAIZ / "03_limpiar.py")
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)  # ejecuta el archivo; su main() no corre gracias al if __name__
    return modulo.limpiar  # devuelve la función (sin ejecutarla)


class Lector:
    """Carga la red una vez y lee las imágenes que se le den."""

    def __init__(self):
        if not comun.ARCHIVO_MODELO.exists():  # si no se ha entrenado: termina con mensaje
            sys.exit(f"No existe {comun.ARCHIVO_MODELO.relative_to(comun.RAIZ)}. Entrena primero: python 04_entrenar.py")
        self.config = json.loads(comun.ARCHIVO_CONFIG_MODELO.read_text(encoding="utf-8"))  # caracteres, alto, ancho, limpiar
        self.modelo = keras.models.load_model(comun.ARCHIVO_MODELO, compile=False)  # compile=False: solo predecir
        # Si la red se entrenó con imágenes limpias, se carga la limpieza; si no, None
        self.limpiar = cargar_limpieza() if self.config.get("limpiar") else None

    def leer(self, imagenes: list[Image.Image], ya_limpias: bool = False) -> list[tuple[str, float]]:
        """[(texto, confianza)] en el mismo orden. ya_limpias=True para las de 03_limpias."""
        resultados = []
        for inicio in range(0, len(imagenes), 128):  # recorre las imágenes de 128 en 128 para no llenar la memoria
            lote = imagenes[inicio:inicio + 128]  # las 128 de esta vuelta
            if self.limpiar and not ya_limpias:  # si hay que limpiar y aún no están limpias: se limpian igual que al entrenar
                lote = [self.limpiar(imagen) for imagen in lote]
            # Cada imagen a tensor (alto, ancho, 1) y todas juntas en uno solo: (n, alto, ancho, 1)
            x = np.stack([comun.preparar_imagen(imagen, self.config["alto"], self.config["ancho"]) for imagen in lote])
            salida = self.modelo.predict(x, verbose=0)  # la red responde: (imágenes, columnas, caracteres + 1)
            resultados += comun.decodificar(salida, self.config["caracteres"])  # puntajes -> texto y confianza
        return resultados


def etiqueta_de(ruta: Path) -> str | None:
    """Valor real si el nombre es "0001 VALOR.png"; None si no trae etiqueta."""
    coincide = comun.PATRON_ETIQUETADA.match(ruta.stem)
    return coincide.group(2) if coincide else None  # si tiene la forma, el valor; si no, None


def hoja_de_resultados(filas, destino: Path) -> None:
    """Cuadrícula con cada imagen y lo leído: verde = acierto, rojo = error."""
    import matplotlib  # gráficas (solo se usa aquí)

    matplotlib.use("Agg")  # a archivo, sin ventana
    import matplotlib.pyplot as plt

    filas = sorted(filas, key=lambda f: f["leido"] == f["real"])[:MAX_EN_HOJA]  # False antes que True: errores primero
    columnas = 5
    renglones = (len(filas) + columnas - 1) // columnas  # división redondeando hacia arriba
    figura, ejes = plt.subplots(renglones, columnas, figsize=(columnas * 3.2, renglones * 1.5), squeeze=False)
    for eje in ejes.flat:  # recorre cada casilla de la cuadrícula (.flat = como una sola lista)
        eje.axis("off")  # sin ejes ni números
    for eje, fila in zip(ejes.flat, filas):  # recorre casilla e imagen a la vez
        eje.imshow(comun.abrir_sobre_blanco(fila["ruta"]))  # dibuja la imagen
        bien = fila["leido"] == fila["real"]
        # Si acertó: lo leído y su confianza; si no: lo leído y lo real
        texto = f"{fila['leido']}  ({fila['confianza']:.0%})" if bien else f"leyó {fila['leido']} / real {fila['real']}"
        eje.set_title(texto, fontsize=9, color="green" if bien else "red")
    figura.suptitle("Prueba con imágenes que la red nunca vio (rojo = error)", fontsize=11)
    figura.tight_layout()
    figura.savefig(destino, dpi=100)
    plt.close(figura)


def prueba_final(lector: Lector) -> None:
    """Examen final: evalúa el 15% de prueba anotado en resultados/04_division.json."""
    if not comun.ARCHIVO_DIVISION.exists():  # si no se ha entrenado, no hay división
        sys.exit("No existe resultados/04_division.json. Entrena primero: python 04_entrenar.py")
    division = json.loads(comun.ARCHIVO_DIVISION.read_text(encoding="utf-8"))
    carpeta = comun.RAIZ / division["carpeta"]  # la carpeta con la que se entrenó (03_limpias)
    # Ruta de cada imagen de prueba (solo las que siguen existiendo)
    rutas = [carpeta / nombre for nombre in division["prueba"] if (carpeta / nombre).exists()]
    if not rutas:  # si no se encontró ninguna
        sys.exit(f"No se encontraron las imágenes de prueba en {carpeta}")

    # Lee (ya vienen limpias: son de la carpeta con la que se entrenó) y arma una fila por imagen
    leidas = lector.leer([Image.open(ruta) for ruta in rutas], ya_limpias=True)
    filas = [{"ruta": ruta, "real": etiqueta_de(ruta), "leido": texto, "confianza": confianza}
             for ruta, (texto, confianza) in zip(rutas, leidas)]

    # Lista en pantalla (si son muchas, solo errores y dudosas; el CSV trae todas)
    print(f"PRUEBA FINAL: {len(filas)} imágenes que la red nunca vio\n")
    mostrar = filas if len(filas) <= 60 else [f for f in filas if f["leido"] != f["real"] or f["confianza"] < UMBRAL_DUDA]
    if len(mostrar) < len(filas):  # si se filtraron, se avisa
        print(f"  (se muestran solo errores y dudosas: {len(mostrar)}; todas en resultados/05_prueba.csv)")
    for fila in mostrar:  # recorre cada imagen a mostrar
        marca = "BIEN" if fila["leido"] == fila["real"] else "MAL "  # BIEN si leyó igual que la etiqueta
        duda = "  <- dudosa" if fila["confianza"] < UMBRAL_DUDA else ""  # marca si está debajo del umbral
        # :<28 = alinea a la izquierda en 28 espacios;  !r = entre comillas (se nota si está vacío)
        print(f"  {marca} {fila['ruta'].name:<28} leyó {fila['leido']!r:<12} real {fila['real']!r:<12} "
              f"confianza {fila['confianza']:.0%}{duda}")

    # Resumen: exactitud por captcha y por carácter
    aciertos = sum(f["leido"] == f["real"] for f in filas)  # suma los True (cada True cuenta como 1)
    # Compara letra por letra en su posición (ljust rellena con espacios si leyó de menos)
    posiciones = [a == b for f in filas for a, b in zip(f["leido"].ljust(len(f["real"])), f["real"])]
    seguras = [f for f in filas if f["confianza"] >= UMBRAL_DUDA]  # las que pasan el umbral
    print(f"\nCaptchas completos acertados: {aciertos} de {len(filas)} ({aciertos / len(filas):.1%})")
    print(f"Caracteres acertados en su posición: {np.mean(posiciones):.1%}")
    if seguras:  # si hay seguras: qué tan confiable es cuando dice estar segura (lo que importa en producción)
        aciertos_seguras = sum(f["leido"] == f["real"] for f in seguras)
        print(f"Solo las seguras (confianza >= {UMBRAL_DUDA:.0%}): {len(seguras)} de {len(filas)}, "
              f"acierta {aciertos_seguras / len(seguras):.1%}")

    # Confusiones: recorre los errores del mismo largo y cuenta cada par (real, leído) distinto
    confusiones = Counter((real_c, leido_c) for f in filas
                          if f["leido"] != f["real"] and len(f["leido"]) == len(f["real"])
                          for leido_c, real_c in zip(f["leido"], f["real"]) if leido_c != real_c)
    if confusiones:  # si hubo, muestra las 15 más comunes
        print("Caracteres confundidos (real -> leído: veces): "
              + "  ".join(f"{r}->{l}: {n}" for (r, l), n in confusiones.most_common(15)))
    largo_distinto = sum(len(f["leido"]) != len(f["real"]) for f in filas)  # leyó de más o de menos
    if largo_distinto:
        print(f"Lecturas con distinto número de caracteres: {largo_distinto}")

    guardar_csv(filas, comun.DIR_RESULTADOS / "05_prueba.csv")
    hoja_de_resultados(filas, comun.DIR_RESULTADOS / "05_prueba.png")
    print("\nDetalle: resultados/05_prueba.csv | hoja visual: resultados/05_prueba.png")


def predecir_rutas(lector: Lector, argumentos: list[str]) -> None:
    """Lee las imágenes o carpetas indicadas (se limpian si el modelo lo pide)."""
    rutas = []
    for argumento in argumentos:  # recorre cada ruta escrita en la línea de comandos
        ruta = Path(argumento)
        rutas += comun.listar_imagenes(ruta) if ruta.is_dir() else [ruta]  # si es carpeta: todas sus imágenes; si no, ese archivo
    rutas = [ruta for ruta in rutas if ruta.exists()]  # se quitan las que no existen
    if not rutas:  # si no quedó ninguna
        sys.exit("No se encontraron imágenes en las rutas indicadas.")

    leidas = lector.leer([Image.open(ruta) for ruta in rutas])  # aquí sí se limpian (son originales)
    filas, aciertos, con_etiqueta = [], 0, 0
    for ruta, (texto, confianza) in zip(rutas, leidas):  # recorre cada imagen con su lectura
        real = etiqueta_de(ruta)  # None si el nombre no trae etiqueta
        comparacion = ""
        if real is not None:  # si trae etiqueta: se compara
            con_etiqueta += 1
            aciertos += texto == real  # suma 1 si acertó
            comparacion = "  BIEN" if texto == real else f"  MAL (real {real!r})"
        duda = "  <- dudosa" if confianza < UMBRAL_DUDA else ""
        print(f"{ruta.name}: {texto!r}  confianza {confianza:.0%}{comparacion}{duda}")
        filas.append({"ruta": ruta, "real": real or "", "leido": texto, "confianza": confianza})

    if con_etiqueta:  # si alguna traía etiqueta, se da el % de aciertos
        print(f"\nCon etiqueta en el nombre: {aciertos} de {con_etiqueta} acertados ({aciertos / con_etiqueta:.1%})")
    guardar_csv(filas, comun.DIR_RESULTADOS / "05_predicciones.csv")
    print("Detalle: resultados/05_predicciones.csv")


def guardar_csv(filas, destino: Path) -> None:
    """Una fila por imagen: archivo, leído, real, acierto (1/0, vacío sin etiqueta), confianza."""
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["archivo", "leido", "real", "acierto", "confianza"])  # encabezado
        for f in filas:  # recorre cada imagen y escribe su renglón
            acierto = "" if not f["real"] else int(f["leido"] == f["real"])  # vacío si no hay etiqueta; 1 o 0 si sí
            escritor.writerow([f["ruta"].name, f["leido"], f["real"], acierto, f"{f['confianza']:.4f}"])


# ── Para usar desde otro programa ───────────────────────────────────────────
_lector = None  # se carga la primera vez y se reutiliza


def leer_captcha(ruta_o_imagen) -> tuple[str, float]:
    """
    Lee UN captcha original (ruta o imagen de Pillow) -> (texto, confianza).
        import importlib
        predecir = importlib.import_module("05_predecir")
        texto, confianza = predecir.leer_captcha("captcha.png")
    """
    global _lector  # para modificar la variable de fuera de la función
    if _lector is None:  # si es la primera llamada, carga la red
        _lector = Lector()
    # Si ya es una imagen abierta se usa tal cual; si es ruta, se abre
    imagen = ruta_o_imagen if isinstance(ruta_o_imagen, Image.Image) else Image.open(ruta_o_imagen)
    return _lector.leer([imagen])[0]  # se lee como lista de 1 y se toma el primer resultado


def main() -> None:
    comun.consola_utf8()
    lector = Lector()
    if len(sys.argv) > 1:  # si se pasaron rutas (sys.argv[0] es el nombre del script): leer esas imágenes
        predecir_rutas(lector, sys.argv[1:])
    else:  # si no: examen final con el 15% apartado
        prueba_final(lector)


if __name__ == "__main__":  # solo corre al ejecutar este archivo, no al importarlo
    main()
