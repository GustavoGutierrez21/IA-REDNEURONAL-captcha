"""
PASO 6 · Demostración en vivo: ver a la red leer, uno por uno, captchas que NUNCA vio.

Abre una ventana (como la de 01_etiquetar.py) y va mostrando las imágenes del 15% de PRUEBA
(las que la red no usó ni para estudiar ni para ajustar; las mismas que evalúa 05_predecir.py):
  1. la imagen ORIGINAL, tal como venía,
  2. la imagen LIMPIA, que es lo que realmente "ve" la red (se limpia en ese momento con limpiar()),
  3. lo que la red LEYÓ, carácter por carácter (verde = bien, rojo = mal), contra el valor REAL,
  4. su confianza y el marcador de aciertos que se lleva hasta ahora.

La lectura se hace EN VIVO al pasar a cada captcha (no se usa el resultado guardado de 05).

Uso:
    python 06_demostracion.py            en el orden de la prueba
    python 06_demostracion.py --azar     en orden al azar (cada vez distinto)
    python 06_demostracion.py --errores  solo los que falló o dudó (lee todas al inicio para encontrarlos)

Teclas: Enter / Espacio / → siguiente · ← anterior · Esc salir.
"""
import argparse  # opciones de la línea de comandos
import importlib  # cargar 05_predecir.py (su nombre empieza con número)
import json  # leer resultados/04_division.json
import random  # orden al azar
import sys  # salir con mensaje

from PIL import Image  # abrir imágenes

import comun  # carpetas y funciones compartidas

# ── Configuración ────────────────────────────────────────────────────────────
ANCHO_VISTA = 480  # ancho (px) al que se muestran las imágenes
PAUSA_LEYENDO = 600  # milisegundos que se muestra "La red está leyendo..." antes de revelar (0 = sin pausa)
PAUSA_CARACTER = 180  # milisegundos entre cada carácter que aparece (0 = todos de golpe)
# ─────────────────────────────────────────────────────────────────────────────

VERDE, ROJO, AMARILLO, GRIS = "#1e8e3e", "#d93025", "#f9ab00", "#5f6368"


def imagenes_de_prueba() -> list[tuple]:
    """[(ruta_original, ruta_limpia, valor_real)] de las imágenes de PRUEBA guardadas por 04_entrenar.py."""
    if not comun.ARCHIVO_DIVISION.exists():  # sin división no se sabe cuáles son de prueba
        sys.exit("No existe resultados/04_division.json. Entrena primero: python 04_entrenar.py")
    division = json.loads(comun.ARCHIVO_DIVISION.read_text(encoding="utf-8"))
    carpeta = comun.RAIZ / division["carpeta"]  # carpeta con la que se entrenó (03_limpias o 02_etiquetadas)

    # Los originales están en 02_etiquetadas con el mismo nombre pero quizá otra extensión (.jpg, .gif...)
    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)
    originales = {ruta.stem: ruta for ruta, _ in pares}  # "0001 aB3x9" -> ruta del original

    lista = []
    for nombre in division["prueba"]:  # recorre cada imagen de prueba
        limpia = carpeta / nombre
        coincide = comun.PATRON_ETIQUETADA.match(limpia.stem)
        original = originales.get(limpia.stem)  # None si ya no existe
        if coincide and (original or limpia.exists()):  # se necesita la etiqueta y al menos una de las dos imágenes
            lista.append((original or limpia, limpia, coincide.group(2)))
    if not lista:
        sys.exit(f"No se encontraron las imágenes de prueba en {comun.DIR_ETIQUETADAS} ni en {carpeta}")
    return lista


def abrir_ventana(captchas, lector, umbral_duda: float, precalculadas: dict) -> None:
    import tkinter as tk  # ventanas; viene con Python

    from PIL import ImageTk  # convierte una imagen de Pillow para mostrarla en tkinter

    class Demostracion:
        """La ventana: original, limpia, lectura carácter por carácter y marcador."""

        def __init__(self, raiz: tk.Tk):
            self.raiz = raiz
            self.indice = 0  # captcha que se está mostrando
            self.lecturas = dict(precalculadas)  # indice -> (texto, confianza, limpia): no se relee al regresar
            self.vistos = set()  # captchas ya revelados: al regresar a uno se muestra sin animación
            self.fotos = []  # hay que guardar las imágenes mostradas; si no, Python las borra y se ven vacías
            self.animacion = None  # tarea pendiente de raiz.after (para cancelarla si se cambia de captcha)

            raiz.title("Demostración: la red lee captchas que nunca vio")
            raiz.configure(padx=20, pady=10)
            raiz.bind("<Return>", lambda _e: self.siguiente())
            raiz.bind("<space>", lambda _e: self.siguiente())
            raiz.bind("<Right>", lambda _e: self.siguiente())
            raiz.bind("<Left>", lambda _e: self.anterior())
            raiz.bind("<Escape>", lambda _e: raiz.destroy())

            tk.Label(raiz, text="Captchas de PRUEBA: la red nunca los vio al entrenar",
                     font=("Segoe UI", 14, "bold")).pack()
            self.progreso = tk.Label(raiz, fg=GRIS, font=("Segoe UI", 10))
            self.progreso.pack()

            # Imágenes: original y limpia (lo que ve la red)
            tk.Label(raiz, text="Imagen original", font=("Segoe UI", 10, "bold")).pack(pady=(10, 0))
            self.original = tk.Label(raiz, bd=1, relief="solid", bg="white")
            self.original.pack()
            tk.Label(raiz, text="Lo que ve la red (limpia)", font=("Segoe UI", 10, "bold")).pack(pady=(8, 0))
            self.limpia = tk.Label(raiz, bd=1, relief="solid", bg="white")
            self.limpia.pack()

            # Lectura: un recuadro por carácter
            tk.Label(raiz, text="La red leyó", font=("Segoe UI", 10, "bold")).pack(pady=(12, 0))
            self.caja_leido = tk.Frame(raiz, height=60)
            self.caja_leido.pack()
            tk.Label(raiz, text="Valor real (etiqueta)", font=("Segoe UI", 10, "bold")).pack(pady=(6, 0))
            self.real = tk.Label(raiz, font=("Consolas", 26), fg=GRIS)
            self.real.pack()

            self.veredicto = tk.Label(raiz, font=("Segoe UI", 18, "bold"))
            self.veredicto.pack(pady=(6, 0))
            self.detalle = tk.Label(raiz, font=("Segoe UI", 10), fg=GRIS)
            self.detalle.pack()

            botones = tk.Frame(raiz)
            botones.pack(pady=12)
            self.boton_anterior = tk.Button(botones, text="← Anterior", width=12, command=self.anterior)
            self.boton_anterior.pack(side="left", padx=4)
            self.boton_siguiente = tk.Button(botones, text="Siguiente →  (Enter)", width=18,
                                             font=("Segoe UI", 10, "bold"), command=self.siguiente)
            self.boton_siguiente.pack(side="left", padx=4)
            tk.Button(botones, text="Salir (Esc)", width=12, command=raiz.destroy).pack(side="left", padx=4)

            self.marcador = tk.Label(raiz, font=("Segoe UI", 11, "bold"))
            self.marcador.pack(pady=(0, 6))

            self.mostrar()

        # ── Navegación ───────────────────────────────────────────────────────
        def siguiente(self) -> None:
            if self.indice + 1 < len(captchas):
                self.indice += 1
                self.mostrar()

        def anterior(self) -> None:
            if self.indice > 0:
                self.indice -= 1
                self.mostrar()

        # ── Dibujar ──────────────────────────────────────────────────────────
        def foto(self, imagen: Image.Image):
            """Amplía a ANCHO_VISTA sin deformar (NEAREST = se ven los píxeles reales) y la convierte para tkinter."""
            alto = max(1, round(imagen.height * ANCHO_VISTA / imagen.width))
            foto = ImageTk.PhotoImage(imagen.convert("RGB").resize((ANCHO_VISTA, alto), Image.NEAREST))
            self.fotos.append(foto)
            return foto

        def mostrar(self) -> None:
            """Muestra el original, lee el captcha (si no se había leído) y revela el resultado."""
            if self.animacion:  # si quedaba una animación del captcha anterior, se cancela
                self.raiz.after_cancel(self.animacion)
                self.animacion = None
            self.fotos = []
            ruta_original, _, real = captchas[self.indice]
            original = comun.abrir_sobre_blanco(ruta_original)

            self.progreso.config(text=f"{self.indice + 1} de {len(captchas)}   ·   {ruta_original.name}")
            self.original.config(image=self.foto(original))
            self.limpia.config(image="", text="")
            self.real.config(text=" ".join(real))
            for hijo in self.caja_leido.winfo_children():  # borra los caracteres del captcha anterior
                hijo.destroy()
            self.veredicto.config(text="La red está leyendo...", fg=GRIS)
            self.detalle.config(text="")
            self.boton_anterior.config(state="normal" if self.indice > 0 else "disabled")
            self.boton_siguiente.config(state="normal" if self.indice + 1 < len(captchas) else "disabled")
            self.actualizar_marcador()

            self.animar = self.indice not in self.vistos  # solo la primera vez se anima
            # Se deja ver el "leyendo..." antes de que la red trabaje (update_idletasks dibuja la ventana ya)
            self.raiz.update_idletasks()
            self.animacion = self.raiz.after(PAUSA_LEYENDO if self.animar else 0, lambda: self.leer(original))

        def leer(self, original: Image.Image) -> None:
            """EN VIVO: limpia la original igual que al entrenar y la red la lee."""
            if self.indice not in self.lecturas:
                # Misma limpieza que 03_limpiar.py; si la red se entrenó sin limpiar, ve la imagen tal cual
                limpia = lector.limpiar(original) if lector.limpiar else original.convert("L")
                texto, confianza = lector.leer([limpia], ya_limpias=True)[0]
                self.lecturas[self.indice] = (texto, confianza, limpia)
            texto, confianza, limpia = self.lecturas[self.indice]
            self.limpia.config(image=self.foto(limpia))
            self.revelar(texto, confianza, 0)

        def revelar(self, texto: str, confianza: float, cuantos: int) -> None:
            """Muestra los caracteres leídos uno por uno; al terminar, el veredicto."""
            real = captchas[self.indice][2]
            if cuantos < len(texto):
                c = texto[cuantos]
                bien = cuantos < len(real) and c == real[cuantos]  # ¿coincide en su posición?
                tk.Label(self.caja_leido, text=c, font=("Consolas", 30, "bold"), width=2, fg="white",
                         bg=VERDE if bien else ROJO).pack(side="left", padx=2)
                espera = PAUSA_CARACTER if self.animar else 0
                self.animacion = self.raiz.after(espera, lambda: self.revelar(texto, confianza, cuantos + 1))
                return
            self.animacion = None
            self.vistos.add(self.indice)
            if not texto:  # no leyó nada
                tk.Label(self.caja_leido, text="(nada)", font=("Consolas", 20), fg=ROJO).pack()

            acerto = texto == real
            duda = confianza < umbral_duda
            if acerto:
                self.veredicto.config(text="✔ ACERTÓ", fg=VERDE)
            else:
                self.veredicto.config(text="✘ FALLÓ", fg=ROJO)
            nota = f"Confianza {confianza:.1%}"
            if duda:
                nota += f"  ·  DUDOSA (menor a {umbral_duda:.0%}): en producción se pediría otro captcha"
            if not acerto and len(texto) != len(real):
                nota += f"  ·  leyó {len(texto)} caracteres y son {len(real)}"
            self.detalle.config(text=nota, fg=AMARILLO if duda else GRIS)
            self.actualizar_marcador()

        def actualizar_marcador(self) -> None:
            """Aciertos de los captchas que ya se han leído en esta demostración."""
            leidos = [(self.lecturas[i][0], captchas[i][2]) for i in self.vistos]
            if not leidos:
                self.marcador.config(text="Marcador: aún no hay lecturas", fg=GRIS)
                return
            aciertos = sum(texto == real for texto, real in leidos)
            self.marcador.config(text=f"Marcador: {aciertos} de {len(leidos)} acertados ({aciertos / len(leidos):.0%})",
                                 fg=VERDE if aciertos == len(leidos) else "#202124")

    raiz = tk.Tk()
    Demostracion(raiz)
    raiz.mainloop()


def main() -> None:
    comun.consola_utf8()
    parser = argparse.ArgumentParser(description="Demostración en vivo con los captchas de prueba")
    parser.add_argument("--azar", action="store_true", help="mostrar en orden al azar")
    parser.add_argument("--errores", action="store_true", help="solo los que falla o en los que duda")
    argumentos = parser.parse_args()

    captchas = imagenes_de_prueba()
    print(f"{len(captchas)} captchas de prueba. Cargando la red...")
    predecir = importlib.import_module("05_predecir")  # reutiliza el Lector de 05 (misma limpieza y lectura)
    lector = predecir.Lector()

    if argumentos.azar:
        random.shuffle(captchas)

    precalculadas = {}
    if argumentos.errores:  # hay que leer todas para saber cuáles falla
        print("Leyendo todas para encontrar errores y dudosas...")
        originales = [comun.abrir_sobre_blanco(o) for o, _, _ in captchas]
        limpias = [lector.limpiar(o) if lector.limpiar else o.convert("L") for o in originales]
        leidas = lector.leer(limpias, ya_limpias=True)
        elegidos = [i for i, ((texto, conf), (_, _, real)) in enumerate(zip(leidas, captchas))
                    if texto != real or conf < predecir.UMBRAL_DUDA]
        if not elegidos:
            print("No falló ni dudó en ninguna. ¡Todas bien!")
            return
        precalculadas = {n: (*leidas[i], limpias[i]) for n, i in enumerate(elegidos)}
        captchas = [captchas[i] for i in elegidos]
        print(f"Errores o dudosas: {len(captchas)}")

    abrir_ventana(captchas, lector, predecir.UMBRAL_DUDA, precalculadas)


if __name__ == "__main__":
    main()
