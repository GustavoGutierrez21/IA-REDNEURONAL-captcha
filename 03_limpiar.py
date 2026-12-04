"""
PASO 3 · Limpiar: dejar el texto NEGRO sobre fondo BLANCO, sin líneas ni puntos.

Lee datos/02_etiquetadas y guarda cada imagen limpia en datos/03_limpias (mismo nombre, en .png).

POR QUÉ LIMPIAR
La red aprende de lo que ve. Si ve líneas, puntos y fondos de colores, gasta ejemplos y épocas en
aprender a ignorarlos, y puede confundir una línea con una "l" o un "1". Si solo ve el texto:
  - aprende con MENOS ejemplos y en menos épocas,
  - se equivoca menos con captchas nuevos (el ruido cambia en cada captcha; la forma de las letras no).
Es el mismo principio de "ejemplos malos = aprende mal": la limpieza mejora la calidad de los ejemplos.
IMPORTANTE: en producción el captcha nuevo debe limpiarse IGUAL que en el entrenamiento
(por eso 05_predecir.py usa esta misma función).

ES UNA BASE GENÉRICA: lo normal es adaptar `limpiar()` a tu captcha con ayuda de una IA usando
prompts/ (ver README). Regla: recibe la imagen original y devuelve una en grises con texto negro
(0) y fondo blanco (255).

Pasos (cada uno se ajusta en PARAMETROS):
  1. Recortar bordes   2. Grises   3. Mediana (puntitos)   4. Umbral (texto vs fondo)
  5. Apertura (borra lo delgado)   6. Cierre (rellena huecos)   7. Borrar manchas chicas

Uso:
    python 03_limpiar.py            limpia TODAS (desde cero) y genera la hoja de muestra
    python 03_limpiar.py --muestra  solo la hoja de muestra (rápido, para ir probando)

Resultados:
    datos/03_limpias/                     imágenes limpias (con estas entrena 04)
    resultados/03_muestra_limpieza.png    original | limpia de varias imágenes: revísala SIEMPRE
    resultados/03_limpieza.txt            las que no quedaron con tantas manchas como caracteres
"""
import argparse  # opciones de la línea de comandos (--muestra)
import random  # elegir imágenes al azar para la hoja de muestra

import cv2  # OpenCV: procesamiento de imágenes
import numpy as np  # la imagen se trabaja como tabla de números
from PIL import Image, ImageDraw  # ImageDraw: escribir texto en la hoja de muestra

import comun  # carpetas y funciones compartidas

# ── Configuración ────────────────────────────────────────────────────────────
LIMPIAR = True  # False = no limpiar, solo pasar a grises (si el captcha ya viene limpio)
MUESTRAS = 16  # imágenes en la hoja de muestra
SEMILLA_MUESTRA = 7  # cámbiala para ver OTRAS imágenes en la hoja
# ─────────────────────────────────────────────────────────────────────────────

# ── Parámetros de la limpieza (los que se van afinando) ─────────────────────
PARAMETROS = {
    "RECORTE": None,  # px a quitar de cada borde: (izquierda, arriba, derecha, abajo). None = no
    "MEDIANA": 3,  # filtro contra puntitos (impar: 3, 5...). Más grande borra más pero redondea letras. 0 = no
    "UMBRAL": None,  # 0-255: más oscuro que esto es texto. None = automático (Otsu)
    "ADAPTATIVO": 0,  # umbral por zonas de N px (impar, ej. 31): para fondos en degradado. 0 = no
    "ADAPTATIVO_C": 20,  # con ADAPTATIVO: más alto = menos ruido, pero puede perder letras claras
    "TEXTO_CLARO": False,  # True si el texto es más claro que el fondo
    "APERTURA": 0,  # borra trazos más delgados que N px (líneas finas, puntos). 0 = no. Prueba 2 o 3
    "CIERRE": 0,  # rellena huecos menores a N px dentro de las letras. 0 = no. Muy grande pega letras
    "AREA_MIN": 15,  # borra manchas con menos píxeles que esto. 0 = no. Muy alto borra el punto de la i
}
# ─────────────────────────────────────────────────────────────────────────────

HOJA_MUESTRA = comun.DIR_RESULTADOS / "03_muestra_limpieza.png"
REPORTE = comun.DIR_RESULTADOS / "03_limpieza.txt"


def limpiar(imagen: Image.Image, p: dict = PARAMETROS) -> Image.Image:
    """Imagen original -> imagen en grises con texto negro (0) y fondo blanco (255). Mantén esta firma."""
    rgb = comun.abrir_sobre_blanco(imagen)  # RGB y sin transparencia

    # 1. Recortar bordes fijos (crop recibe la caja que se CONSERVA: x0, y0, x1, y1)
    if p["RECORTE"]:  # si se configuró un recorte
        izquierda, arriba, derecha, abajo = p["RECORTE"]  # separa la tupla en 4 variables
        rgb = rgb.crop((izquierda, arriba, rgb.width - derecha, rgb.height - abajo))

    # 2. Grises: tabla alto x ancho con valores 0 (negro) a 255 (blanco). uint8 = enteros 0-255
    gris = np.asarray(rgb.convert("L"), dtype=np.uint8)
    if not LIMPIAR:  # si la limpieza está apagada, se devuelve solo en grises
        return Image.fromarray(gris)

    # 3. Mediana: cada píxel toma el valor del medio de sus vecinos -> desaparecen los puntitos sueltos
    if p["MEDIANA"]:  # si no es 0
        gris = cv2.medianBlur(gris, p["MEDIANA"])

    # 4. Umbral: `tinta` = 1 donde hay texto, 0 en el fondo
    #    BINARY_INV = lo OSCURO se vuelve 1 (texto oscuro); BINARY = lo CLARO se vuelve 1 (texto claro)
    tipo = cv2.THRESH_BINARY if p["TEXTO_CLARO"] else cv2.THRESH_BINARY_INV
    if p["ADAPTATIVO"]:  # si se pidió umbral por zonas:
        # compara cada píxel con el promedio de su zona; funciona aunque el fondo cambie de brillo
        tinta = cv2.adaptiveThreshold(gris, 1, cv2.ADAPTIVE_THRESH_MEAN_C, tipo, p["ADAPTATIVO"], p["ADAPTATIVO_C"])
    elif p["UMBRAL"] is None:  # si no hay umbral fijo: Otsu lo elige solo para cada imagen (el 0 se ignora)
        _, tinta = cv2.threshold(gris, 0, 1, tipo + cv2.THRESH_OTSU)
    else:  # si hay umbral fijo: se usa ese valor
        _, tinta = cv2.threshold(gris, p["UMBRAL"], 1, tipo)

    # 5. Apertura (erosionar y luego dilatar): lo más delgado que el cuadrado desaparece; las letras vuelven a su grosor
    if p["APERTURA"]:  # si no es 0
        nucleo = np.ones((p["APERTURA"], p["APERTURA"]), np.uint8)  # cuadrado de N x N lleno de unos
        tinta = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, nucleo)

    # 6. Cierre (dilatar y luego erosionar): tapa huecos y cortes pequeños dentro de las letras
    if p["CIERRE"]:  # si no es 0
        nucleo = np.ones((p["CIERRE"], p["CIERRE"]), np.uint8)
        tinta = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, nucleo)

    # 7. Manchas chicas: numera cada grupo de píxeles que se tocan (8 vecinos, con diagonales) y borra los pequeños
    if p["AREA_MIN"]:  # si no es 0
        # cantidad = número de manchas (+ el fondo); etiquetas = número de mancha de cada píxel; estadisticas = datos de cada una
        cantidad, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
        for mancha in range(1, cantidad):  # recorre cada mancha (se empieza en 1 porque la 0 es el fondo)
            if estadisticas[mancha, cv2.CC_STAT_AREA] < p["AREA_MIN"]:  # si tiene menos píxeles que el mínimo:
                tinta[etiquetas == mancha] = 0  # apaga solo los píxeles de esa mancha

    # Tinta -> negro (0), lo demás -> blanco (255). np.where elige píxel por píxel
    return Image.fromarray(np.where(tinta > 0, 0, 255).astype(np.uint8))


def contar_manchas(limpia: Image.Image) -> int:
    """Grupos de tinta separados. Ideal: uno por carácter (letras pegadas cuentan 1; la "i" cuenta 2)."""
    tinta = (np.asarray(limpia) < 128).astype(np.uint8)  # 1 donde es oscuro, 0 donde es claro
    cantidad, _ = cv2.connectedComponents(tinta, connectivity=8)
    return cantidad - 1  # sin contar el fondo


def hoja_de_muestra(pares, cantidad: int) -> None:
    """Imagen con renglones "nombre / original | limpia" para revisar a ojo (y enseñársela a la IA)."""
    # random.Random(semilla): al azar pero siempre las mismas -> se compara el antes y después de un cambio
    elegidas = random.Random(SEMILLA_MUESTRA).sample(pares, min(cantidad, len(pares)))
    filas = []  # (original, limpia, texto) de cada elegida
    for ruta, valor in elegidas:  # recorre cada imagen elegida
        original = comun.abrir_sobre_blanco(ruta)
        limpia = limpiar(original)
        texto = f"{ruta.name}  ({contar_manchas(limpia)} manchas, {len(valor)} caracteres)"
        limpia = limpia.convert("RGB")  # a color para pegarla junto a la original
        escala = 2 if original.width < 300 else 1  # si es chica, se amplía al doble para verla mejor
        original = original.resize((original.width * escala, original.height * escala), Image.NEAREST)
        limpia = limpia.resize((limpia.width * escala, limpia.height * escala), Image.NEAREST)
        filas.append((original, limpia, texto))

    # Tamaño de la hoja: lo que ocupen todas las filas, más márgenes
    margen, alto_texto = 8, 16
    ancho = max(o.width + l.width for o, l, _ in filas) + 3 * margen  # la fila más ancha
    alto = sum(max(o.height, l.height) + alto_texto + margen for o, l, _ in filas) + margen  # suma de todas las filas
    hoja = Image.new("RGB", (ancho, alto), (235, 235, 235))  # fondo gris claro
    dibujo = ImageDraw.Draw(hoja)  # permite escribir sobre la hoja
    y = margen  # altura donde va la siguiente fila
    for original, limpia, texto in filas:  # recorre cada fila y la dibuja
        dibujo.text((margen, y), texto, fill=(0, 0, 0))  # nombre y manchas
        y += alto_texto
        hoja.paste(original, (margen, y))  # original a la izquierda
        hoja.paste(limpia, (2 * margen + original.width, y))  # limpia a la derecha
        y += max(original.height, limpia.height) + margen  # baja para la siguiente fila
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)
    hoja.save(HOJA_MUESTRA)
    print(f"Hoja de muestra (original | limpia): {HOJA_MUESTRA.relative_to(comun.RAIZ)}")


def main() -> None:
    comun.consola_utf8()
    parser = argparse.ArgumentParser(description="Limpiar captchas etiquetados")
    parser.add_argument("--muestra", action="store_true", help="solo genera la hoja de muestra")
    argumentos = parser.parse_args()

    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # [(ruta, valor), ...]
    if not pares:  # si no hay etiquetadas: avisa y termina
        print(f"No hay imágenes etiquetadas en {comun.DIR_ETIQUETADAS}\nCorre primero: python 01_etiquetar.py")
        return

    hoja_de_muestra(pares, MUESTRAS)
    if argumentos.muestra:  # si se pidió solo la muestra, termina aquí
        return

    # Borra las limpias anteriores: si cambió la limpieza, no deben quedar mezcladas versiones viejas
    comun.DIR_LIMPIAS.mkdir(parents=True, exist_ok=True)
    for vieja in comun.listar_imagenes(comun.DIR_LIMPIAS):  # recorre cada limpia anterior
        vieja.unlink()  # y la borra

    # Limpia y guarda cada una; anota las que no quedaron con una mancha por carácter
    dudosas = []
    for numero, (ruta, valor) in enumerate(pares, start=1):  # recorre cada etiquetada; numero cuenta desde 1
        limpia = limpiar(Image.open(ruta))
        limpia.save(comun.DIR_LIMPIAS / f"{ruta.stem}.png")  # mismo nombre, siempre .png
        manchas = contar_manchas(limpia)
        if manchas != len(valor):  # si no hay una mancha por carácter: se anota como dudosa
            dudosas.append(f"{ruta.name}: {manchas} manchas para {len(valor)} caracteres")
        if numero % 200 == 0:  # % = residuo: cada 200 imágenes avisa el avance
            print(f"  {numero} de {len(pares)}...")

    # El % sirve para comparar versiones de la limpieza (más alto suele ser mejor), no es exacto
    resumen = (f"Limpiadas: {len(pares)} -> {comun.DIR_LIMPIAS.relative_to(comun.RAIZ)}\n"
               f"Con tantas manchas como caracteres: {len(pares) - len(dudosas)} de {len(pares)} "
               f"({(len(pares) - len(dudosas)) / len(pares):.1%})")
    print(resumen)
    REPORTE.write_text(resumen + "\n\nCon distinto número de manchas que de caracteres:\n  "
                       + "\n  ".join(dudosas) + "\n", encoding="utf-8")
    print(f"Detalle en {REPORTE.relative_to(comun.RAIZ)}")


if __name__ == "__main__":  # no corre cuando 05_predecir.py carga limpiar()
    main()
