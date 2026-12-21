"""
Funciones y carpetas que usan todos los demás scripts. Este archivo no se corre solo.

Sirve para no repetir el mismo código en cada script: si cambias algo aquí, cambia en todos.
Si no conoces alguna palabra, búscala en docs/GLOSARIO.md
"""
import re                                           # herramienta para revisar cómo está escrito un texto
import sys                                          # herramienta para usar la consola
from pathlib import Path                            # herramienta para manejar rutas de archivos y carpetas

import numpy as np                                  # herramienta para trabajar con tablas de números
from PIL import Image, UnidentifiedImageError       # herramienta para abrir y convertir imágenes

# ── Carpetas ─────────────────────────────────────────────────────────────────
RAIZ = Path(__file__).resolve().parent              # ubica la carpeta del proyecto

DIR_DATOS = RAIZ / "datos"                          # carpeta donde están todas las imágenes
DIR_ORIGINALES = DIR_DATOS / "01_originales"        # aquí pones los captchas que descargaste
DIR_ETIQUETADAS = DIR_DATOS / "02_etiquetadas"      # aquí se guardan las copias con su respuesta en el nombre
DIR_LIMPIAS = DIR_DATOS / "03_limpias"              # aquí se guardan las imágenes ya limpias
DIR_NUEVAS = DIR_DATOS / "04_nuevas"                # aquí pones captchas nuevos para que la red los lea
DIR_MODELO = RAIZ / "modelo"                        # aquí se guarda la red entrenada
DIR_RESULTADOS = RAIZ / "resultados"                # aquí se guardan los reportes y las gráficas

ARCHIVO_REGISTRO = DIR_DATOS / "etiquetado.csv"         # tabla con lo que ya etiquetaste
ARCHIVO_MODELO = DIR_MODELO / "captcha.keras"           # archivo de la red entrenada
ARCHIVO_CONFIG_MODELO = DIR_MODELO / "captcha.json"     # archivo con las letras que conoce la red y el tamaño de imagen
ARCHIVO_DIVISION = DIR_RESULTADOS / "04_division.json"  # archivo que dice qué imagen es para estudiar y cuál para examen
# ─────────────────────────────────────────────────────────────────────────────

EXTENSIONES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}  # terminaciones que sí son de imagen

PATRON_ETIQUETADA = re.compile(r"^(\d+) (\S+)$")    # revisa que el nombre sea "0001 aB3x9": número, espacio y respuesta


def consola_utf8() -> None:
    """Hace que la consola de Windows muestre bien los acentos."""
    for flujo in (sys.stdout, sys.stderr):          # lo hace con los mensajes normales y con los de error
        try:                                        # lo intenta
            flujo.reconfigure(encoding="utf-8")     # pone la consola en UTF-8, que sí acepta acentos
        except (AttributeError, ValueError):        # si la consola no lo permite
            pass                                    # no hace nada y sigue


# ── Archivos de imagen ───────────────────────────────────────────────────────

def formato_real(ruta: Path) -> str | None:
    """Dice qué tipo de imagen es ("PNG", "JPEG"...). Si no es imagen, regresa None."""
    try:                                            # lo intenta
        with Image.open(ruta) as imagen:            # abre el archivo y lo cierra al terminar
            return imagen.format                    # regresa el tipo de imagen
    except (UnidentifiedImageError, OSError):       # si no se pudo abrir
        return None                                 # regresa None, porque no es imagen


def es_imagen(ruta: Path) -> bool:
    """Dice si un archivo es imagen, aunque no termine en .png o .jpg."""
    if not ruta.is_file():                          # si no es un archivo
        return False                                # responde que no
    if ruta.suffix.lower() in EXTENSIONES:          # si termina en .png, .jpg u otra de la lista
        return True                                 # responde que sí
    return formato_real(ruta) is not None           # si no, lo abre para ver si es imagen


def extension_de(ruta: Path) -> str:
    """Dice con qué terminación se guarda la copia (.png, .jpg...)."""
    if ruta.suffix.lower() in EXTENSIONES:                 # si ya trae una terminación válida
        return ruta.suffix.lower()                         # usa esa, en minúsculas
    formato = (formato_real(ruta) or "png").lower()        # si no, revisa qué tipo es; si no se sabe, usa png
    return ".jpg" if formato == "jpeg" else f".{formato}"  # regresa la terminación; a JPEG le pone .jpg


def listar_imagenes(carpeta: Path) -> list[Path]:
    """Regresa las imágenes que hay en una carpeta, en orden alfabético."""
    if not carpeta.is_dir():                                            # si la carpeta no existe
        return []                                                       # regresa una lista vacía
    imagenes = [ruta for ruta in carpeta.iterdir() if es_imagen(ruta)]  # revisa cada archivo y guarda solo los que son imagen
    return sorted(imagenes, key=lambda ruta: ruta.name.lower())         # las ordena por nombre y las regresa


def leer_etiquetadas(carpeta: Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    """
    Lee las imágenes que ya tienen la respuesta en el nombre ("0001 aB3x9.png").
    Regresa dos listas: las que tienen bien el nombre, con su respuesta, y las que lo tienen mal.
    """
    pares, sin_formato = [], []                        # crea dos listas vacías: las buenas y las malas
    for ruta in listar_imagenes(carpeta):              # revisa imagen por imagen
        coincide = PATRON_ETIQUETADA.match(ruta.stem)  # compara el nombre con la forma "0001 aB3x9"
        if coincide:                                   # si el nombre está bien
            pares.append((ruta, coincide.group(2)))    # guarda la imagen y su respuesta
        else:                                          # si el nombre está mal
            sin_formato.append(ruta)                   # la guarda aparte, para avisar después
    pares.sort(key=lambda par: int(PATRON_ETIQUETADA.match(par[0].stem).group(1)))  # las ordena por su número
    return pares, sin_formato                          # regresa las dos listas


def abrir_sobre_blanco(ruta_o_imagen) -> Image.Image:
    """Abre una imagen a color y pone blanco donde es transparente."""
    imagen = ruta_o_imagen if isinstance(ruta_o_imagen, Image.Image) else Image.open(ruta_o_imagen)  # si ya está abierta la usa; si es una ruta, la abre
    imagen.load()                                                 # carga la imagen completa
    if imagen.mode in ("RGBA", "LA", "P"):                        # si puede tener partes transparentes
        rgba = imagen.convert("RGBA")                             # la convierte a color con transparencia
        fondo = Image.new("RGBA", rgba.size, "white")             # crea un fondo blanco del mismo tamaño
        return Image.alpha_composite(fondo, rgba).convert("RGB")  # pone la imagen sobre el fondo blanco
    return imagen.convert("RGB")                                  # si no tiene, solo la pasa a color


# ── Preparar la imagen para la red y leer su respuesta ───────────────────────

def preparar_imagen(imagen: Image.Image, alto: int, ancho: int) -> np.ndarray:
    """
    Convierte la imagen en números, porque la red solo entiende números: 1 es texto y 0 es fondo.
    Se usa igual al entrenar y al leer captchas nuevos; si se hiciera distinto, la red fallaría.
    """
    gris = abrir_sobre_blanco(imagen).convert("L")  # la pasa a grises: 0 es negro y 255 es blanco

    escala = min(ancho / gris.width, alto / gris.height)  # calcula cuánto agrandarla o achicarla para que quepa
    nuevo = (max(1, round(gris.width * escala)), max(1, round(gris.height * escala)))  # calcula el ancho y el alto nuevos
    gris = gris.resize(nuevo, Image.LANCZOS)              # le cambia el tamaño sin deformarla

    lienzo = Image.new("L", (ancho, alto), 255)     # crea una hoja blanca del tamaño que pide la red
    lienzo.paste(gris, ((ancho - nuevo[0]) // 2, (alto - nuevo[1]) // 2))  # pega la imagen en el centro de la hoja

    matriz = np.asarray(lienzo, dtype="float32") / 255.0  # la pasa a números de 0 a 1, para que la red aprenda mejor
    return (1.0 - matriz)[..., None]                      # invierte los valores (texto = 1) y le da la forma que pide la red


def decodificar(logits: np.ndarray, caracteres: str) -> list[tuple[str, float]]:
    """
    Convierte la respuesta de la red en texto. Regresa el texto y la confianza de cada imagen.

    La red divide la imagen en columnas y en cada una dice qué letra ve, o "nada" ( _ ).
    Aquí se quitan las letras repetidas seguidas y los "nada":  _ a a _ b _ b  ->  abb
    La confianza es qué tan segura está de su letra más dudosa. Puede ser alta y aun así fallar.
    """
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))  # prepara los puntajes para pasarlos a porcentaje
    probabilidades = exp / exp.sum(axis=-1, keepdims=True)     # los pasa a porcentaje: en cada columna suman 100%
    mejores = probabilidades.argmax(axis=-1)                   # en cada columna escoge la letra con más porcentaje

    resultados = []                                              # lista vacía para guardar lo que lee
    for prob, secuencia in zip(probabilidades, mejores):         # revisa imagen por imagen
        texto, seguridad, anterior = [], [], 0                   # guarda las letras, su seguridad y lo que vio en la columna anterior
        for columna, indice in enumerate(secuencia):             # recorre las columnas de izquierda a derecha
            if indice != 0 and indice != anterior:               # si hay letra y es distinta a la de la columna anterior
                texto.append(caracteres[indice - 1])             # agrega la letra al texto
                seguridad.append(prob[columna, indice])          # guarda qué tan segura está de esa letra
            elif indice != 0:                                    # si es la misma letra de la columna anterior
                seguridad[-1] = max(seguridad[-1], prob[columna, indice])  # no la repite; solo guarda el porcentaje más alto
            anterior = indice                                    # guarda esta columna para compararla con la siguiente
        confianza = float(min(seguridad)) if seguridad else 0.0  # toma la confianza de la letra más dudosa; 0 si no leyó nada
        resultados.append(("".join(texto), confianza))           # junta las letras y guarda el resultado
    return resultados                                            # regresa lo que leyó de todas las imágenes
