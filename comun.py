"""
Código compartido por los scripts 01 a 06 (no se ejecuta solo; se usa con `import comun`).

Aquí está lo que debe ser IGUAL en todos los scripts:
  - las carpetas del proyecto,
  - qué archivo cuenta como imagen,
  - cómo se lee la etiqueta desde el nombre ("0001 aB3x9.png" -> "aB3x9"),
  - cómo se prepara una imagen para la red y cómo se lee su respuesta.

No importa Keras para que 01, 02 y 03 arranquen rápido.
Términos y librerías: docs/GLOSARIO.md
"""
import re  # expresiones regulares: revisar la forma de un nombre
import sys  # acceso a la consola
from pathlib import Path  # rutas que funcionan igual en Windows, Linux y macOS

import numpy as np  # tablas de números (matrices y tensores)
from PIL import Image, UnidentifiedImageError  # Pillow: abrir y convertir imágenes

# ── Carpetas ─────────────────────────────────────────────────────────────────
RAIZ = Path(__file__).resolve().parent  # carpeta del proyecto (donde está este archivo)

DIR_DATOS = RAIZ / "datos"  # con Path, "/" une partes de la ruta
DIR_ORIGINALES = DIR_DATOS / "01_originales"  # los pones tú
DIR_ETIQUETADAS = DIR_DATOS / "02_etiquetadas"  # las crea 01_etiquetar.py
DIR_LIMPIAS = DIR_DATOS / "03_limpias"  # las crea 03_limpiar.py
DIR_NUEVAS = DIR_DATOS / "04_nuevas"  # captchas nuevos para 05_predecir.py
DIR_MODELO = RAIZ / "modelo"  # la red entrenada
DIR_RESULTADOS = RAIZ / "resultados"  # reportes y gráficas

ARCHIVO_REGISTRO = DIR_DATOS / "etiquetado.csv"  # qué original se etiquetó y con qué valor
ARCHIVO_MODELO = DIR_MODELO / "captcha.keras"  # la mejor red
ARCHIVO_CONFIG_MODELO = DIR_MODELO / "captcha.json"  # caracteres y tamaño de entrada de la red
ARCHIVO_DIVISION = DIR_RESULTADOS / "04_division.json"  # qué imagen quedó en entrenamiento/validación/prueba
# ─────────────────────────────────────────────────────────────────────────────

# Extensiones que se aceptan como imagen sin tener que abrir el archivo
EXTENSIONES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}

# "0001 aB3x9" -> grupo 1 "0001", grupo 2 "aB3x9".  \d+ = dígitos, \S+ = sin espacios, ^...$ = nombre completo
PATRON_ETIQUETADA = re.compile(r"^(\d+) (\S+)$")


def consola_utf8() -> None:
    """Permite imprimir acentos en la consola de Windows (si no, print("época") puede fallar)."""
    for flujo in (sys.stdout, sys.stderr):  # salida normal y salida de errores
        try:
            flujo.reconfigure(encoding="utf-8")  # cambia la codificación a UTF-8
        except (AttributeError, ValueError):  # si la consola no lo permite, se ignora
            pass


# ── Archivos de imagen ───────────────────────────────────────────────────────

def formato_real(ruta: Path) -> str | None:
    """Tipo real de la imagen ("PNG", "JPEG"...) leyendo su contenido; None si no es imagen."""
    try:
        with Image.open(ruta) as imagen:  # solo lee el encabezado: es rápido; `with` lo cierra al terminar
            return imagen.format  # "PNG", "JPEG", "GIF"...
    except (UnidentifiedImageError, OSError):  # si Pillow no lo reconoce, no es imagen
        return None


def es_imagen(ruta: Path) -> bool:
    """Por extensión, o abriéndolo si no tiene (ej. "645hgdfhdfgyg5")."""
    if not ruta.is_file():  # si es carpeta o no existe: no
        return False
    if ruta.suffix.lower() in EXTENSIONES:  # si tiene extensión de imagen: sí (sin abrirlo)
        return True
    return formato_real(ruta) is not None  # si no, se abre para ver si en realidad es imagen


def extension_de(ruta: Path) -> str:
    """Extensión correcta para guardar la copia: "a.JPG" -> ".jpg"; sin extensión pero PNG -> ".png"."""
    if ruta.suffix.lower() in EXTENSIONES:  # si ya tiene una extensión válida, se usa (en minúsculas)
        return ruta.suffix.lower()
    formato = (formato_real(ruta) or "png").lower()  # si no, el formato real; `x or y`: si x es None usa y
    return ".jpg" if formato == "jpeg" else f".{formato}"  # JPEG se guarda como .jpg


def listar_imagenes(carpeta: Path) -> list[Path]:
    """Imágenes de la carpeta (sin subcarpetas), en orden alfabético. Ignora .txt y demás."""
    if not carpeta.is_dir():  # si la carpeta no existe: lista vacía
        return []
    # Recorre todos los archivos de la carpeta y se queda solo con las imágenes (comprensión de lista)
    imagenes = [ruta for ruta in carpeta.iterdir() if es_imagen(ruta)]
    return sorted(imagenes, key=lambda ruta: ruta.name.lower())  # ordena por nombre, sin importar mayúsculas


def leer_etiquetadas(carpeta: Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    """
    Lee las imágenes con nombre "0001 aB3x9.png".
    Devuelve (pares, sin_formato): pares = [(ruta, "aB3x9"), ...] ordenados por número;
    sin_formato = las que no siguen el formato (se ignoran, pero sirven para avisar).
    """
    pares, sin_formato = [], []
    for ruta in listar_imagenes(carpeta):  # recorre cada imagen de la carpeta
        coincide = PATRON_ETIQUETADA.match(ruta.stem)  # stem = nombre sin extensión; None si no tiene la forma
        if coincide:  # si el nombre es "número espacio valor": se guarda la ruta con su valor
            pares.append((ruta, coincide.group(2)))
        else:  # si no: se anota para avisar
            sin_formato.append(ruta)
    # Ordena por el número como número: "10" va después de "9" (como texto iría después de "1")
    pares.sort(key=lambda par: int(PATRON_ETIQUETADA.match(par[0].stem).group(1)))
    return pares, sin_formato


def abrir_sobre_blanco(ruta_o_imagen) -> Image.Image:
    """Abre la imagen en RGB. Lo transparente se pone sobre blanco (si no, quedaría negro y parecería tinta)."""
    # Si ya es una imagen abierta se usa tal cual; si es una ruta, se abre
    imagen = ruta_o_imagen if isinstance(ruta_o_imagen, Image.Image) else Image.open(ruta_o_imagen)
    imagen.load()  # la lee completa en memoria
    if imagen.mode in ("RGBA", "LA", "P"):  # si el modo puede traer transparencia:
        rgba = imagen.convert("RGBA")  # se pasa a RGBA (color + transparencia)
        fondo = Image.new("RGBA", rgba.size, "white")  # lienzo blanco del mismo tamaño
        return Image.alpha_composite(fondo, rgba).convert("RGB")  # la imagen encima del blanco, sin transparencia
    return imagen.convert("RGB")  # si no, solo se asegura que sea RGB


# ── Red: preparar la entrada y leer la salida (04 y 05 deben hacerlo igual) ──

def preparar_imagen(imagen: Image.Image, alto: int, ancho: int) -> np.ndarray:
    """
    Paso 1 de la red, "MIRA": para la computadora una imagen es una tabla de números (matriz);
    con el canal se vuelve un tensor (alto, ancho, 1) con valores de 0 a 1.
    Gris, se ajusta al tamaño sin deformar (relleno blanco) y se invierte: texto = 1, fondo = 0.
    Todas deben medir lo mismo porque la red tiene un número fijo de entradas (y de pesos).
    Se usa igual al entrenar (04) y al predecir (05): si se preparan distinto, la red falla.
    """
    gris = abrir_sobre_blanco(imagen).convert("L")  # "L" = escala de grises 0 (negro) a 255 (blanco)

    # Cuánto agrandar o achicar para que quepa completa en alto x ancho sin deformarse
    escala = min(ancho / gris.width, alto / gris.height)
    nuevo = (max(1, round(gris.width * escala)), max(1, round(gris.height * escala)))  # nuevo (ancho, alto), mínimo 1 px
    gris = gris.resize(nuevo, Image.LANCZOS)  # LANCZOS = redimensionado suave, buena calidad

    # Lienzo blanco del tamaño exacto que espera la red, con la imagen pegada al centro
    lienzo = Image.new("L", (ancho, alto), 255)
    lienzo.paste(gris, ((ancho - nuevo[0]) // 2, (alto - nuevo[1]) // 2))  # // = división entera

    matriz = np.asarray(lienzo, dtype="float32") / 255.0  # imagen -> tabla de números, de 0-255 a 0-1
    return (1.0 - matriz)[..., None]  # invierte (texto=1, fondo=0) y agrega el canal: (alto, ancho) -> (alto, ancho, 1)


def decodificar(logits: np.ndarray, caracteres: str) -> list[tuple[str, float]]:
    """
    Salida de la red -> [(texto, confianza), ...], uno por imagen.

    `logits` tiene forma (imágenes, columnas, caracteres + 1): un puntaje por carácter en cada
    columna de la imagen; el índice 0 es el "blanco" (sin letra).
    Lectura CTC: lo más probable en cada columna, se juntan repetidos y se quitan blancos
        _ a a _ b _ b   ->   "abb"      (el blanco entre las dos "b" permite letras dobles)
    Confianza: la probabilidad del carácter MENOS seguro (basta una letra dudosa para dudar del captcha).
    OJO: la respuesta es una probabilidad, no una certeza. 95% de confianza NO es "acierta 95 de 100";
    puede estar muy segura y equivocarse. Cuánto acierta de verdad se mide en 05 con la prueba.
    """
    # Softmax: reparte el 100% entre los caracteres. Puntajes -> probabilidades que suman 1 en cada columna.
    # axis=-1 = sobre la última dimensión (los caracteres); keepdims deja la forma lista para restar/dividir.
    # Restar el máximo evita números gigantes en exp() sin cambiar el resultado.
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilidades = exp / exp.sum(axis=-1, keepdims=True)
    mejores = probabilidades.argmax(axis=-1)  # en cada columna, la POSICIÓN del carácter más probable

    resultados = []
    for prob, secuencia in zip(probabilidades, mejores):  # recorre cada imagen (sus probabilidades y su mejor por columna)
        texto, seguridad, anterior = [], [], 0  # letras leídas, su probabilidad, y lo que había en la columna anterior
        for columna, indice in enumerate(secuencia):  # recorre cada columna de izquierda a derecha
            if indice != 0 and indice != anterior:  # si no es blanco y es distinto al anterior: empieza un carácter nuevo
                texto.append(caracteres[indice - 1])  # -1 porque el 0 es el blanco
                seguridad.append(prob[columna, indice])  # su probabilidad en esta columna
            elif indice != 0:  # si es el mismo carácter que sigue: se queda con su mejor probabilidad
                seguridad[-1] = max(seguridad[-1], prob[columna, indice])  # [-1] = el último de la lista
            anterior = indice  # recuerda esta columna para comparar con la siguiente
        confianza = float(min(seguridad)) if seguridad else 0.0  # la del menos seguro; 0 si no leyó nada
        resultados.append(("".join(texto), confianza))  # "".join une las letras en un texto
    return resultados
