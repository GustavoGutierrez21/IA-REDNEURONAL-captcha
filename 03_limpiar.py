"""
PASO 3 · Limpiar: quitar rayas, puntos y fondo para dejar solo el texto, negro sobre blanco.

Sirve para que la red aprenda más rápido y no confunda una raya con una letra.
Un captcha nuevo se limpia igual que los de estudio: 05_predecir.py usa esta misma función.

Cada captcha es distinto, así que ajusta PARAMETROS o pide ayuda a una IA (carpeta prompts/).

Pasos: 1. corta orillas  2. quita el color  3. quita puntitos  4. separa texto y fondo
       5. borra rayas delgadas  6. rellena huecos  7. borra manchas chicas

Cómo se usa:
    python 03_limpiar.py --muestra  prueba con unas cuantas imágenes
    python 03_limpiar.py            limpia todas

Resultados:
    resultados/03_muestra_limpieza.png   el antes y el después; revísala siempre
    datos/03_limpias/                    las imágenes limpias
    resultados/03_limpieza.txt           las que quizá quedaron mal
"""
import argparse                                     # herramienta para leer opciones como --muestra
import random                                       # herramienta para escoger al azar

import cv2                                          # herramienta para limpiar imágenes (OpenCV)
import numpy as np                                  # herramienta para trabajar con tablas de números
from PIL import Image, ImageDraw                    # herramienta para abrir imágenes y escribir en ellas

import comun                                        # carpetas y funciones del proyecto

# ── Configuración ────────────────────────────────────────────────────────────
LIMPIAR = True                                      # True = limpia; False = solo quita el color
MUESTRAS = 16                                       # cuántas imágenes salen en la hoja de muestra
SEMILLA_MUESTRA = 7                                 # cambia el número para ver otras imágenes
# ─────────────────────────────────────────────────────────────────────────────

# ── Ajustes de la limpieza (0, None o False = apagado o automático) ─────────
PARAMETROS = {                                      # aquí cambias cómo se limpia
    "RECORTE": None,                                # corta orillas, en píxeles: (izquierda, arriba, derecha, abajo)
    "MEDIANA": 3,                                   # quita puntitos; usa impares (3, 5...). Muy alto daña las letras
    "UMBRAL": None,                                 # de 0 a 255: lo más oscuro que esto es texto; None = lo escoge solo
    "ADAPTATIVO": 0,                                # úsalo si el fondo cambia de brillo; tamaño de la zona, impar (ej. 31)
    "ADAPTATIVO_C": 20,                             # solo con ADAPTATIVO: más alto quita más, pero borra letras claras
    "TEXTO_CLARO": False,                           # ponlo en True si las letras son más claras que el fondo
    "APERTURA": 0,                                  # borra rayas más delgadas que esto; prueba 2 o 3. Muy alto borra letras
    "CIERRE": 0,                                    # rellena huecos en las letras; muy alto las pega entre sí
    "AREA_MIN": 15,                                 # borra manchas con menos píxeles que esto; muy alto borra el punto de la i
}
# ─────────────────────────────────────────────────────────────────────────────

HOJA_MUESTRA = comun.DIR_RESULTADOS / "03_muestra_limpieza.png"  # archivo de la hoja de muestra
REPORTE = comun.DIR_RESULTADOS / "03_limpieza.txt"               # archivo del reporte


def limpiar(imagen: Image.Image, p: dict = PARAMETROS) -> Image.Image:
    """Recibe un captcha y lo regresa limpio: texto negro y fondo blanco. No le cambies el nombre: la usa 05."""
    rgb = comun.abrir_sobre_blanco(imagen)          # abre la imagen con fondo blanco

    # 1. Corta las orillas
    if p["RECORTE"]:                                      # si pediste cortar
        izquierda, arriba, derecha, abajo = p["RECORTE"]  # lee cuánto cortar de cada lado
        rgb = rgb.crop((izquierda, arriba, rgb.width - derecha, rgb.height - abajo))  # corta y deja lo de adentro

    # 2. Quita el color
    gris = np.asarray(rgb.convert("L"), dtype=np.uint8)  # la pasa a grises: 0 es negro y 255 es blanco
    if not LIMPIAR:                                      # si apagaste la limpieza
        return Image.fromarray(gris)                     # la regresa así, solo en grises

    # 3. Quita los puntitos
    if p["MEDIANA"]:                                # si está encendido
        gris = cv2.medianBlur(gris, p["MEDIANA"])   # cambia cada punto según los de alrededor; los sueltos se borran

    # 4. Separa el texto del fondo (texto = 1, fondo = 0)
    tipo = cv2.THRESH_BINARY if p["TEXTO_CLARO"] else cv2.THRESH_BINARY_INV  # define si el texto es lo claro o lo oscuro
    if p["ADAPTATIVO"]:                                               # si pediste separar por zonas
        # Compara cada punto con su zona, para fondos disparejos
        tinta = cv2.adaptiveThreshold(gris, 1, cv2.ADAPTIVE_THRESH_MEAN_C, tipo, p["ADAPTATIVO"], p["ADAPTATIVO_C"])
    elif p["UMBRAL"] is None:                                         # si no pusiste un UMBRAL
        _, tinta = cv2.threshold(gris, 0, 1, tipo + cv2.THRESH_OTSU)  # calcula solo el mejor valor para esa imagen (Otsu)
    else:                                                             # si pusiste un UMBRAL
        _, tinta = cv2.threshold(gris, p["UMBRAL"], 1, tipo)          # usa el valor que pusiste

    # 5. Borra las rayas delgadas
    if p["APERTURA"]:                                               # si está encendido
        nucleo = np.ones((p["APERTURA"], p["APERTURA"]), np.uint8)  # define qué tan delgado es lo que se borra
        tinta = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, nucleo)     # borra lo delgado y deja las letras de su tamaño

    # 6. Rellena los huecos de las letras
    if p["CIERRE"]:                                               # si está encendido
        nucleo = np.ones((p["CIERRE"], p["CIERRE"]), np.uint8)    # define de qué tamaño son los huecos
        tinta = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, nucleo)  # rellena los huecos y deja las letras de su tamaño

    # 7. Borra las manchas chicas
    if p["AREA_MIN"]:                                                   # si está encendido
        cantidad, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)  # encuentra cada mancha y mide su tamaño
        for mancha in range(1, cantidad):                               # revisa cada mancha; empieza en 1 porque la 0 es el fondo
            if estadisticas[mancha, cv2.CC_STAT_AREA] < p["AREA_MIN"]:  # si es muy chica
                tinta[etiquetas == mancha] = 0                          # la borra

    return Image.fromarray(np.where(tinta > 0, 0, 255).astype(np.uint8))  # pinta el texto de negro y el fondo de blanco


def contar_manchas(limpia: Image.Image) -> int:
    """Cuenta las manchas de texto. Si quedó bien limpia, sale más o menos una por letra."""
    tinta = (np.asarray(limpia) < 128).astype(np.uint8)           # marca con 1 lo oscuro
    cantidad, _ = cv2.connectedComponents(tinta, connectivity=8)  # cuenta los grupos de puntos que se tocan
    return cantidad - 1                                           # resta 1, porque también contó el fondo


def hoja_de_muestra(pares, cantidad: int) -> None:
    """Crea una imagen con el antes y el después de varios captchas, para revisarlos."""
    elegidas = random.Random(SEMILLA_MUESTRA).sample(pares, min(cantidad, len(pares)))  # escoge imágenes al azar, pero siempre las mismas
    filas = []                                      # lista vacía para juntarlas
    for ruta, valor in elegidas:                    # recorre las escogidas
        original = comun.abrir_sobre_blanco(ruta)   # abre la original
        limpia = limpiar(original)                  # la limpia
        texto = f"{ruta.name}  ({contar_manchas(limpia)} manchas, {len(valor)} caracteres)"  # arma el texto con el nombre y las manchas
        limpia = limpia.convert("RGB")              # la pasa a color para ponerla en la hoja
        escala = 2 if original.width < 300 else 1   # si es chica, la muestra al doble
        original = original.resize((original.width * escala, original.height * escala), Image.NEAREST)  # agranda la original
        limpia = limpia.resize((limpia.width * escala, limpia.height * escala), Image.NEAREST)  # agranda la limpia
        filas.append((original, limpia, texto))     # guarda las dos con su texto

    margen, alto_texto = 8, 16                                        # espacio entre imágenes y para el texto
    ancho = max(o.width + l.width for o, l, _ in filas) + 3 * margen  # calcula el ancho de la hoja
    alto = sum(max(o.height, l.height) + alto_texto + margen for o, l, _ in filas) + margen  # calcula el alto de la hoja
    hoja = Image.new("RGB", (ancho, alto), (235, 235, 235))           # crea la hoja gris
    dibujo = ImageDraw.Draw(hoja)                                     # permite escribir en la hoja
    y = margen                                                        # altura donde empieza a dibujar
    for original, limpia, texto in filas:                             # recorre cada par de imágenes
        dibujo.text((margen, y), texto, fill=(0, 0, 0))               # escribe el texto
        y += alto_texto                                               # baja para no tapar el texto
        hoja.paste(original, (margen, y))                             # pega la original a la izquierda
        hoja.paste(limpia, (2 * margen + original.width, y))          # pega la limpia a la derecha
        y += max(original.height, limpia.height) + margen             # baja para el siguiente par
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)                         # crea la carpeta si no existe
    hoja.save(HOJA_MUESTRA)                                           # guarda la hoja
    print(f"Hoja de muestra (original | limpia): {HOJA_MUESTRA.relative_to(comun.RAIZ)}")  # dice dónde quedó


def main() -> None:
    comun.consola_utf8()                            # activa los acentos en la consola
    parser = argparse.ArgumentParser(description="Limpiar captchas etiquetados")  # prepara las opciones del comando
    parser.add_argument("--muestra", action="store_true", help="solo genera la hoja de muestra")  # agrega la opción --muestra
    argumentos = parser.parse_args()                # lee las opciones que escribiste

    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # lee las imágenes y sus respuestas
    if not pares:                                             # si no hay ninguna
        print(f"No hay imágenes etiquetadas en {comun.DIR_ETIQUETADAS}\nCorre primero: python 01_etiquetar.py")  # te avisa que primero etiquetes
        return                                                # termina el programa

    hoja_de_muestra(pares, MUESTRAS)                # crea la hoja de muestra
    if argumentos.muestra:                          # si solo pediste la muestra
        return                                      # termina aquí

    comun.DIR_LIMPIAS.mkdir(parents=True, exist_ok=True)    # crea la carpeta si no existe
    for vieja in comun.listar_imagenes(comun.DIR_LIMPIAS):  # recorre las limpias de la vez anterior
        vieja.unlink()                                      # las borra, para no mezclarlas

    dudosas = []                                             # lista vacía para las que quizá quedaron mal
    for numero, (ruta, valor) in enumerate(pares, start=1):  # recorre todas las imágenes y las va contando
        limpia = limpiar(Image.open(ruta))                   # limpia la imagen
        limpia.save(comun.DIR_LIMPIAS / f"{ruta.stem}.png")  # la guarda con el mismo nombre
        manchas = contar_manchas(limpia)                     # cuenta sus manchas
        if manchas != len(valor):                            # si no hay una mancha por letra
            dudosas.append(f"{ruta.name}: {manchas} manchas para {len(valor)} caracteres")  # la anota para que la revises
        if numero % 200 == 0:                                # cada 200 imágenes
            print(f"  {numero} de {len(pares)}...")          # muestra cuántas lleva

    resumen = (f"Limpiadas: {len(pares)} -> {comun.DIR_LIMPIAS.relative_to(comun.RAIZ)}\n"  # arma el resumen
               f"Con tantas manchas como caracteres: {len(pares) - len(dudosas)} de {len(pares)} "  # cuántas quedaron con una mancha por letra
               f"({(len(pares) - len(dudosas)) / len(pares):.1%})")  # el porcentaje; sirve para comparar ajustes
    print(resumen)                                                   # muestra el resumen
    REPORTE.write_text(resumen + "\n\nCon distinto número de manchas que de caracteres:\n  "  # guarda el reporte
                       + "\n  ".join(dudosas) + "\n", encoding="utf-8")
    print(f"Detalle en {REPORTE.relative_to(comun.RAIZ)}")           # dice dónde quedó


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
