"""
PASO 2 · Analizar lo etiquetado (solo lee, no modifica nada).

POR QUÉ
La red solo aprende lo que ve en los ejemplos. Antes de entrenar conviene saber si la muestra es
REPRESENTATIVA (como en una encuesta: si solo preguntas en una colonia, no conoces la ciudad):
  - si un carácter sale pocas veces, la red lo aprenderá mal;
  - con pocos ejemplos, cada error mueve mucho el resultado (con 50, cada uno vale 2%; con 1,000, 0.1%).

Revisa los nombres de datos/02_etiquetadas y reporta:
  - qué caracteres de 0-9, A-Z y a-z se usan, cuántas veces y cuáles nunca salen,
  - si usa mayúsculas, minúsculas o ambas,
  - largo de los captchas (fijo o variable),
  - tamaño, formato y color de las imágenes y el tamaño de entrada que usará la red,
  - avisos: caracteres con pocos ejemplos, valores repetidos, nombres sin formato,
  - cuántas irán a entrenamiento / validación / prueba (70/15/15).

Uso:  python 02_analizar.py      (córrelo las veces que quieras mientras etiquetas)
Resultado: en pantalla y en resultados/02_analisis.txt (con el detalle de cada captcha).
"""
import string  # listas de caracteres: dígitos, mayúsculas, minúsculas
from collections import Counter  # contar repeticiones

from PIL import Image  # leer tamaño y modo de color de las imágenes

import comun  # carpetas y funciones compartidas

# ── Configuración ────────────────────────────────────────────────────────────
MIN_APARICIONES = 30  # menos ejemplos que esto = aviso de "pocos ejemplos" (solo el 70% irá a entrenamiento)
POR_FILA = 13  # caracteres por renglón al imprimir
# ─────────────────────────────────────────────────────────────────────────────

# Bloques que se revisan: (título, caracteres)
GRUPOS = [
    ("Dígitos 0-9", string.digits),
    ("Mayúsculas A-Z", string.ascii_uppercase),
    ("Minúsculas a-z", string.ascii_lowercase),
]
VALIDOS = "".join(grupo for _, grupo in GRUPOS)  # los tres bloques juntos: "0123...ABC...abc..."
REPORTE = comun.DIR_RESULTADOS / "02_analisis.txt"


def contadores(grupo: str, veces: Counter) -> list[str]:
    """Renglones "  a:  12  b:   3 ..." de un bloque.  :>4 = alinea a la derecha en 4 espacios."""
    celdas = [f"{c}:{veces[c]:>4}" for c in grupo]  # un texto "c:veces" por cada carácter del bloque
    # Los junta de POR_FILA en POR_FILA (range con salto: 0, 13, 26...)
    return ["  " + "  ".join(celdas[i:i + POR_FILA]) for i in range(0, len(celdas), POR_FILA)]


def main() -> None:
    comun.consola_utf8()
    pares, sin_formato = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # [(ruta, "aB3x9"), ...]
    if not pares:  # si no hay etiquetadas: avisa y termina
        print(f'No hay imágenes etiquetadas en {comun.DIR_ETIQUETADAS}\nCorre primero: python 01_etiquetar.py')
        return

    # Conteos base
    valores = [valor for _, valor in pares]  # solo los textos: ["aB3x9", "Kp72z", ...]
    veces = Counter(c for valor in valores for c in valor)  # recorre cada letra de cada valor: veces de cada carácter
    largos = Counter(len(valor) for valor in valores)  # captchas por largo: {5: 157, 6: 143}
    total_caracteres = sum(veces.values())
    lineas = []  # todo lo que se imprime y se guarda en el reporte

    # ── Avance y nombres ─────────────────────────────────────────────────────
    originales = len(comun.listar_imagenes(comun.DIR_ORIGINALES))
    lineas.append(f"Etiquetadas: {len(pares)}  (originales en 01_originales: {originales})")
    if sin_formato:  # si hay imágenes sin el formato "0001 VALOR": se listan (máximo 10)
        lineas.append(f"Ignoradas por no tener nombre '0001 VALOR': {len(sin_formato)} -> "
                      + ", ".join(p.name for p in sin_formato[:10]) + (" ..." if len(sin_formato) > 10 else ""))
    repetidos = sorted(valor for valor, n in Counter(valores).items() if n > 1)  # valores que salen más de una vez
    if repetidos:  # si hay repetidos: se listan (pocos es normal; muchos pueden ser copias)
        lineas.append(f"Valores repetidos (normal si son pocos): {', '.join(repetidos[:20])}")

    # ── Largo ────────────────────────────────────────────────────────────────
    lineas += ["", "Caracteres por captcha:"]
    for largo in sorted(largos):  # recorre cada largo encontrado, de menor a mayor
        lineas.append(f"  {largo} caracteres: {largos[largo]:>6} captchas ({largos[largo] / len(valores):.1%})")  # .1% = porcentaje con 1 decimal
    lineas.append(f"  mínimo {min(largos)}, máximo {max(largos)}, promedio {total_caracteres / len(valores):.2f}"
                  + ("  -> LARGO FIJO" if len(largos) == 1 else "  -> LARGO VARIABLE (la red lo soporta)"))

    # ── Veces de cada carácter, por bloque ───────────────────────────────────
    lineas += ["", f"Veces que sale cada carácter (total {total_caracteres}):"]
    for titulo, grupo in GRUPOS:  # recorre cada bloque (0-9, A-Z, a-z)
        subtotal = sum(veces[c] for c in grupo)  # cuántas veces salen en total los de este bloque
        distintos = sum(1 for c in grupo if veces[c])  # cuántos del bloque salen al menos una vez
        lineas.append(f"{titulo}: {subtotal} ({distintos} de {len(grupo)} distintos)")
        lineas += contadores(grupo, veces)

    usados = "".join(c for c in VALIDOS if veces[c])  # los que salen al menos una vez
    nunca = [c for c in VALIDOS if not veces[c]]  # los que nunca salen (los sitios suelen evitar 0/O, 1/l/I)
    otros = {c: n for c, n in veces.items() if c not in VALIDOS}  # cualquier cosa fuera de 0-9/A-Z/a-z
    lineas += ["", f"Caracteres usados ({len(usados)}): {usados}",
               f"Nunca aparecen ({len(nunca)}): {' '.join(nunca) if nunca else 'ninguno'}"]
    if otros:  # si hay caracteres raros (símbolos, acentos...)
        lineas.append("Fuera de 0-9/A-Z/a-z: " + ", ".join(f"{c!r}: {n}" for c, n in sorted(otros.items())))

    # ── ¿Mayúsculas y minúsculas? ────────────────────────────────────────────
    mayus = any(veces[c] for c in string.ascii_uppercase)  # any = ¿sale al menos una mayúscula?
    minus = any(veces[c] for c in string.ascii_lowercase)  # ¿al menos una minúscula?
    if mayus and minus:  # si usa ambas: la red las tratará como caracteres distintos
        ambas = [c for c in string.ascii_lowercase if veces[c] and veces[c.upper()]]  # letras que salen en las dos formas
        lineas.append(f"Usa mayúsculas Y minúsculas: la red las tratará como caracteres distintos. "
                      f"Letras que salen en ambas formas: {''.join(ambas) or 'ninguna'}")
        lineas.append("  Si el captcha en realidad NO distingue, pon CONVERTIR en 01_etiquetar.py y re-etiqueta.")
    elif mayus or minus:  # si solo usa una de las dos
        lineas.append(f"Solo usa {'MAYÚSCULAS' if mayus else 'minúsculas'} (más dígitos): menos clases, más fácil de aprender.")

    # ── Pocos ejemplos ───────────────────────────────────────────────────────
    raros = sorted((c for c in usados if veces[c] < MIN_APARICIONES), key=lambda c: veces[c])  # de menos a más visto
    if raros:  # si hay caracteres con pocos ejemplos: aviso
        lineas += ["", f"AVISO: caracteres con menos de {MIN_APARICIONES} ejemplos (la red los aprenderá peor; "
                       f"etiqueta más captchas que los tengan):",
                   "  " + "  ".join(f"{c}:{veces[c]}" for c in raros)]

    # ── Imágenes ─────────────────────────────────────────────────────────────
    tamanos, formatos, modos = Counter(), Counter(), Counter()  # contadores vacíos
    for ruta, _ in pares:  # recorre cada imagen etiquetada
        with Image.open(ruta) as imagen:  # solo lee el encabezado
            tamanos[imagen.size] += 1  # cuenta su tamaño (ancho, alto)
            modos[imagen.mode] += 1  # cuenta su modo: RGB, RGBA, P (paleta), L (grises)
        formatos[comun.extension_de(ruta)] += 1  # cuenta su formato
    lineas += ["", "Imágenes:"]
    lineas.append("  Tamaños (ancho x alto): " + ", ".join(f"{w}x{h}: {n}" for (w, h), n in tamanos.most_common(5))
                  + (" ..." if len(tamanos) > 5 else ""))  # most_common(5) = los 5 más frecuentes
    lineas.append("  Formatos: " + ", ".join(f"{ext}: {n}" for ext, n in formatos.most_common()))
    lineas.append("  Modos de color: " + ", ".join(f"{m}: {n}" for m, n in modos.most_common()))

    # Mismo cálculo que 04_entrenar.py: alto 64 y ancho con la misma proporción (múltiplo de 4)
    (ancho, alto), _ = tamanos.most_common(1)[0]  # el tamaño más común
    ancho_red = max(64, round(64 * ancho / alto / 4) * 4)
    lineas.append(f"  La red usará alto 64 y ancho ~{ancho_red} (misma proporción que {ancho}x{alto}); "
                  f"columnas de lectura: {ancho_red // 4} para hasta {max(largos)} caracteres.")

    # ── División 70/15/15 ────────────────────────────────────────────────────
    n = len(pares)
    n_prueba = round(n * 0.15)
    n_validacion = round(n * 0.15)
    lineas += ["", f"Con {n} etiquetadas, 04_entrenar.py usará aprox.: entrenamiento {n - n_prueba - n_validacion}, "
                   f"validación (ajuste) {n_validacion}, prueba {n_prueba}."]
    if n < 300:  # si son pocas: recomendación
        lineas.append("  Recomendado: al menos 300-500 etiquetadas para un buen resultado.")

    print("\n".join(lineas))  # une todas las líneas con saltos de línea

    # El archivo lleva además el detalle de cada captcha (en pantalla serían demasiadas líneas)
    detalle = ["", "Detalle de cada captcha (archivo, valor, largo):"]
    detalle += [f"  {ruta.name}  ->  {valor}  ({len(valor)})" for ruta, valor in pares]  # una línea por captcha
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)
    REPORTE.write_text("\n".join(lineas + detalle) + "\n", encoding="utf-8")
    print(f"\nReporte completo en {REPORTE.relative_to(comun.RAIZ)}")


if __name__ == "__main__":  # solo corre al ejecutar este archivo
    main()
