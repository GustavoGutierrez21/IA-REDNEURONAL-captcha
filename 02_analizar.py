"""
PASO 2 · Analizar: revisar lo que ya etiquetaste, antes de entrenar.

Sirve para saber si faltan ejemplos de alguna letra, porque la red aprende mal las que casi no ve.
Solo lee y cuenta; no modifica nada.

Te dice qué letras salen y cuántas veces, cuántas letras trae cada captcha, de qué tamaño
son las imágenes y cuántas se usarán para estudiar y para los exámenes.

Cómo se usa:   python 02_analizar.py    (puedes correrlo las veces que quieras)
Resultado:     en pantalla y en resultados/02_analisis.txt
"""
import string                                       # trae ya hechas las listas de números y letras
from collections import Counter                     # herramienta para contar cuántas veces sale algo

from PIL import Image                               # herramienta para abrir imágenes

import comun                                        # carpetas y funciones del proyecto

# ── Configuración ────────────────────────────────────────────────────────────
MIN_APARICIONES = 30                                # si una letra sale menos veces que esto, te avisa
POR_FILA = 13                                       # cuántas letras muestra por renglón
# ─────────────────────────────────────────────────────────────────────────────

GRUPOS = [                                          # grupos de letras que revisa
    ("Dígitos 0-9", string.digits),                 # números
    ("Mayúsculas A-Z", string.ascii_uppercase),     # mayúsculas
    ("Minúsculas a-z", string.ascii_lowercase),     # minúsculas
]
VALIDOS = "".join(grupo for _, grupo in GRUPOS)     # junta los tres grupos en un solo texto
REPORTE = comun.DIR_RESULTADOS / "02_analisis.txt"  # archivo donde se guarda el reporte


def contadores(grupo: str, veces: Counter) -> list[str]:
    """Arma los renglones con la cuenta de cada letra."""
    celdas = [f"{c}:{veces[c]:>4}" for c in grupo]  # escribe cada letra con su cuenta: "a:  12"
    return ["  " + "  ".join(celdas[i:i + POR_FILA]) for i in range(0, len(celdas), POR_FILA)]  # las reparte en renglones y los regresa


def main() -> None:
    comun.consola_utf8()                                                # activa los acentos en la consola
    pares, sin_formato = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # lee las imágenes y sus respuestas
    if not pares:                                                       # si no hay ninguna
        print(f'No hay imágenes etiquetadas en {comun.DIR_ETIQUETADAS}\nCorre primero: python 01_etiquetar.py')  # te avisa que primero etiquetes
        return                                                          # termina el programa

    valores = [valor for _, valor in pares]                 # deja solo las respuestas
    veces = Counter(c for valor in valores for c in valor)  # cuenta cuántas veces sale cada letra
    largos = Counter(len(valor) for valor in valores)       # cuenta cuántos captchas hay de cada largo
    total_caracteres = sum(veces.values())                  # suma todas las letras
    lineas = []                                             # lista vacía para ir armando el reporte

    # ── Avance y nombres ─────────────────────────────────────────────────────
    originales = len(comun.listar_imagenes(comun.DIR_ORIGINALES))  # cuenta cuántos originales hay
    lineas.append(f"Etiquetadas: {len(pares)}  (originales en 01_originales: {originales})")  # agrega cuántas llevas etiquetadas
    if sin_formato:                                                # si hay imágenes con el nombre mal escrito
        lineas.append(f"Ignoradas por no tener nombre '0001 VALOR': {len(sin_formato)} -> "  # muestra hasta 10
                      + ", ".join(p.name for p in sin_formato[:10]) + (" ..." if len(sin_formato) > 10 else ""))
    repetidos = sorted(valor for valor, n in Counter(valores).items() if n > 1)  # busca respuestas que salen más de una vez
    if repetidos:                                                  # si hay repetidas
        lineas.append(f"Valores repetidos (normal si son pocos): {', '.join(repetidos[:20])}")  # muestra hasta 20

    # ── Cuántas letras trae cada captcha ─────────────────────────────────────
    lineas += ["", "Caracteres por captcha:"]       # agrega el título
    for largo in sorted(largos):                    # recorre los largos, del más corto al más largo
        # Agrega cuántos captchas hay de ese largo y su porcentaje
        lineas.append(f"  {largo} caracteres: {largos[largo]:>6} captchas ({largos[largo] / len(valores):.1%})")
    lineas.append(f"  mínimo {min(largos)}, máximo {max(largos)}, promedio {total_caracteres / len(valores):.2f}"  # agrega el mínimo, el máximo y el promedio
                  + ("  -> LARGO FIJO" if len(largos) == 1 else "  -> LARGO VARIABLE (la red lo soporta)"))  # dice si todos tienen el mismo largo o cambia

    # ── Cuántas veces sale cada letra ────────────────────────────────────────
    lineas += ["", f"Veces que sale cada carácter (total {total_caracteres}):"]  # agrega el título
    for titulo, grupo in GRUPOS:                       # recorre cada grupo: 0-9, A-Z y a-z
        subtotal = sum(veces[c] for c in grupo)        # suma cuántas veces salen las de este grupo
        distintos = sum(1 for c in grupo if veces[c])  # cuenta cuántas distintas salen
        lineas.append(f"{titulo}: {subtotal} ({distintos} de {len(grupo)} distintos)")  # agrega el resumen del grupo
        lineas += contadores(grupo, veces)             # agrega la cuenta de cada letra

    usados = "".join(c for c in VALIDOS if veces[c])                # junta las que sí salen
    nunca = [c for c in VALIDOS if not veces[c]]                    # junta las que nunca salen
    otros = {c: n for c, n in veces.items() if c not in VALIDOS}    # junta símbolos o acentos que no deberían estar
    lineas += ["", f"Caracteres usados ({len(usados)}): {usados}",  # agrega las que salen
               f"Nunca aparecen ({len(nunca)}): {' '.join(nunca) if nunca else 'ninguno'}"]  # agrega las que nunca salen
    if otros:                                                       # si hay símbolos raros
        lineas.append("Fuera de 0-9/A-Z/a-z: " + ", ".join(f"{c!r}: {n}" for c, n in sorted(otros.items())))  # los agrega al reporte

    # ── ¿Usa mayúsculas y minúsculas? ────────────────────────────────────────
    mayus = any(veces[c] for c in string.ascii_uppercase)  # revisa si sale alguna mayúscula
    minus = any(veces[c] for c in string.ascii_lowercase)  # revisa si sale alguna minúscula
    if mayus and minus:                                    # si usa las dos
        ambas = [c for c in string.ascii_lowercase if veces[c] and veces[c.upper()]]  # busca las letras que salen de las dos formas
        lineas.append(f"Usa mayúsculas Y minúsculas: la red las tratará como caracteres distintos. "  # avisa que la red las aprende por separado
                      f"Letras que salen en ambas formas: {''.join(ambas) or 'ninguna'}")
        lineas.append("  Si el captcha en realidad NO distingue, pon CONVERTIR en 01_etiquetar.py y re-etiqueta.")  # dice qué hacer si a tu captcha le da igual
    elif mayus or minus:                                   # si usa solo una
        lineas.append(f"Solo usa {'MAYÚSCULAS' if mayus else 'minúsculas'} (más dígitos): menos clases, más fácil de aprender.")  # dice cuál usa

    # ── Letras con pocos ejemplos ────────────────────────────────────────────
    raros = sorted((c for c in usados if veces[c] < MIN_APARICIONES), key=lambda c: veces[c])  # junta las que salen poco, de menos a más
    if raros:                                                           # si hay alguna
        lineas += ["", f"AVISO: caracteres con menos de {MIN_APARICIONES} ejemplos (la red los aprenderá peor; "  # te avisa para que etiquetes más
                       f"etiqueta más captchas que los tengan):",
                   "  " + "  ".join(f"{c}:{veces[c]}" for c in raros)]  # muestra cuáles son

    # ── Imágenes ─────────────────────────────────────────────────────────────
    tamanos, formatos, modos = Counter(), Counter(), Counter()  # crea tres contadores vacíos
    for ruta, _ in pares:                                       # revisa imagen por imagen
        with Image.open(ruta) as imagen:                        # la abre y la cierra al terminar
            tamanos[imagen.size] += 1                           # cuenta su tamaño
            modos[imagen.mode] += 1                             # cuenta si es a color o en grises
        formatos[comun.extension_de(ruta)] += 1                 # cuenta su formato (.png, .jpg...)
    lineas += ["", "Imágenes:"]                                 # agrega el título
    lineas.append("  Tamaños (ancho x alto): " + ", ".join(f"{w}x{h}: {n}" for (w, h), n in tamanos.most_common(5))  # agrega los 5 tamaños más comunes
                  + (" ..." if len(tamanos) > 5 else ""))
    lineas.append("  Formatos: " + ", ".join(f"{ext}: {n}" for ext, n in formatos.most_common()))  # agrega los formatos
    lineas.append("  Modos de color: " + ", ".join(f"{m}: {n}" for m, n in modos.most_common()))  # agrega los tipos de color

    (ancho, alto), _ = tamanos.most_common(1)[0]           # toma el tamaño más común
    ancho_red = max(64, round(64 * ancho / alto / 4) * 4)  # calcula el ancho que usará la red
    lineas.append(f"  La red usará alto 64 y ancho ~{ancho_red} (misma proporción que {ancho}x{alto}); "  # lo agrega al reporte
                  f"columnas de lectura: {ancho_red // 4} para hasta {max(largos)} caracteres.")

    # ── Cuántas serán para estudiar y cuántas para los exámenes ──────────────
    n = len(pares)                                  # cuenta las imágenes
    n_prueba = round(n * 0.15)                      # 15% para el examen final
    n_validacion = round(n * 0.15)                  # 15% para el examen de práctica
    lineas += ["", f"Con {n} etiquetadas, 04_entrenar.py usará aprox.: entrenamiento {n - n_prueba - n_validacion}, "  # agrega cuántas tocan en cada grupo
                   f"validación (ajuste) {n_validacion}, prueba {n_prueba}."]
    if n < 300:                                     # si hay menos de 300
        lineas.append("  Recomendado: al menos 300-500 etiquetadas para un buen resultado.")  # recomienda etiquetar más

    print("\n".join(lineas))                        # muestra el reporte en pantalla

    detalle = ["", "Detalle de cada captcha (archivo, valor, largo):"]  # título de la lista de captchas
    detalle += [f"  {ruta.name}  ->  {valor}  ({len(valor)})" for ruta, valor in pares]  # agrega un renglón por captcha
    comun.DIR_RESULTADOS.mkdir(exist_ok=True)                           # crea la carpeta si no existe
    REPORTE.write_text("\n".join(lineas + detalle) + "\n", encoding="utf-8")  # guarda el reporte con la lista completa
    print(f"\nReporte completo en {REPORTE.relative_to(comun.RAIZ)}")   # dice dónde quedó


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
