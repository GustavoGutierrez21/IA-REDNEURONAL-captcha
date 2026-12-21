"""
PASO 6 · Demostración: muestra en una ventana cómo la red lee captchas que nunca vio.

Usa las imágenes del examen final. De cada una muestra la original, la limpia, lo que leyó la red
(verde si acertó la letra, rojo si no), la respuesta correcta, la confianza y cuántas lleva bien.
La red lee cada captcha en ese momento. Con --errores los lee todos al inicio.

Cómo se usa:
    python 06_demostracion.py            en orden
    python 06_demostracion.py --azar     en orden al azar
    python 06_demostracion.py --errores  solo los que falla o en los que duda

Teclas: Enter, Espacio o → siguiente · ← anterior · Esc salir.
"""
import argparse                                     # herramienta para leer opciones como --azar
import importlib                                    # herramienta para usar 05_predecir.py
import json                                         # herramienta para leer archivos .json
import random                                       # herramienta para revolver el orden
import sys                                          # herramienta para terminar con un mensaje

from PIL import Image                               # herramienta para abrir imágenes

import comun                                        # carpetas y funciones del proyecto

# ── Configuración ────────────────────────────────────────────────────────────
ANCHO_VISTA = 480                                   # ancho de las imágenes en la ventana
PAUSA_LEYENDO = 600                                 # pausa antes de mostrar la respuesta, en milisegundos; 0 = sin pausa
PAUSA_CARACTER = 180                                # pausa entre cada letra, en milisegundos; 0 = salen todas juntas
# ─────────────────────────────────────────────────────────────────────────────

VERDE, ROJO, AMARILLO, GRIS = "#1e8e3e", "#d93025", "#f9ab00", "#5f6368"  # colores de la ventana


def imagenes_de_prueba() -> list[tuple]:
    """Busca las imágenes del examen final. Regresa la original, la limpia y la respuesta de cada una."""
    if not comun.ARCHIVO_DIVISION.exists():         # si todavía no has entrenado
        sys.exit("No existe resultados/04_division.json. Entrena primero: python 04_entrenar.py")  # avisa y termina el programa
    division = json.loads(comun.ARCHIVO_DIVISION.read_text(encoding="utf-8"))  # lee cómo se repartieron las imágenes
    carpeta = comun.RAIZ / division["carpeta"]      # ubica la carpeta de las imágenes

    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # lee las imágenes originales etiquetadas
    originales = {ruta.stem: ruta for ruta, _ in pares}       # las guarda por nombre, para encontrarlas fácil

    lista = []                                                 # lista vacía para las imágenes
    for nombre in division["prueba"]:                          # recorre las del examen final
        limpia = carpeta / nombre                              # ubica la imagen limpia
        coincide = comun.PATRON_ETIQUETADA.match(limpia.stem)  # revisa el nombre, que trae la respuesta
        original = originales.get(limpia.stem)                 # busca su original
        if coincide and (original or limpia.exists()):         # si hay respuesta y al menos una imagen
            lista.append((original or limpia, limpia, coincide.group(2)))  # guarda la original, la limpia y la respuesta
    if not lista:                                              # si no encontró ninguna
        sys.exit(f"No se encontraron las imágenes de prueba en {comun.DIR_ETIQUETADAS} ni en {carpeta}")  # avisa y termina el programa
    return lista                                               # regresa la lista


def abrir_ventana(captchas, lector, umbral_duda: float, precalculadas: dict) -> None:
    import tkinter as tk                            # herramienta para hacer ventanas

    from PIL import ImageTk                         # herramienta para poner imágenes en la ventana

    class Demostracion:
        """La ventana de la demostración."""

        def __init__(self, raiz: tk.Tk):
            self.raiz = raiz                        # guarda la ventana
            self.indice = 0                         # lleva la cuenta de en qué captcha va
            self.lecturas = dict(precalculadas)     # guarda lo que ya leyó, para no repetirlo
            self.vistos = set()                     # guarda cuáles ya se mostraron
            self.fotos = []                         # guarda las imágenes en pantalla, para que no desaparezcan
            self.animacion = None                   # guarda la animación, para poder detenerla

            raiz.title("Demostración: la red lee captchas que nunca vio")  # pone el título de la ventana
            raiz.configure(padx=20, pady=10)                    # deja espacio en las orillas
            raiz.bind("<Return>", lambda _e: self.siguiente())  # Enter pasa al siguiente
            raiz.bind("<space>", lambda _e: self.siguiente())   # cuántas épocas espera sin mejorar antes de detenerse, para que no memorice
            raiz.bind("<Right>", lambda _e: self.siguiente())   # la flecha derecha pasa al siguiente
            raiz.bind("<Left>", lambda _e: self.anterior())     # cuántas épocas espera sin mejorar antes de corregirse a la mitad, para afinar
            raiz.bind("<Escape>", lambda _e: raiz.destroy())    # Esc cierra la ventana

            tk.Label(raiz, text="Captchas de PRUEBA: la red nunca los vio al entrenar",  # escribe el título de arriba
                     font=("Segoe UI", 14, "bold")).pack()  # le pone letra grande y lo coloca
            self.progreso = tk.Label(raiz, fg=GRIS, font=("Segoe UI", 10))  # crea el texto que dice en cuál va
            self.progreso.pack()                            # lo coloca en la ventana

            tk.Label(raiz, text="Imagen original", font=("Segoe UI", 10, "bold")).pack(pady=(10, 0))  # escribe "Imagen original"
            self.original = tk.Label(raiz, bd=1, relief="solid", bg="white")  # crea el espacio de la original
            self.original.pack()                    # lo coloca en la ventana
            tk.Label(raiz, text="Lo que ve la red (limpia)", font=("Segoe UI", 10, "bold")).pack(pady=(8, 0))  # escribe "Lo que ve la red"
            self.limpia = tk.Label(raiz, bd=1, relief="solid", bg="white")  # crea el espacio de la limpia
            self.limpia.pack()                      # lo coloca en la ventana

            tk.Label(raiz, text="La red leyó", font=("Segoe UI", 10, "bold")).pack(pady=(12, 0))  # escribe "La red leyó"
            self.caja_leido = tk.Frame(raiz, height=60)                 # crea el espacio para las letras leídas
            self.caja_leido.pack()                                      # lo coloca en la ventana
            tk.Label(raiz, text="Valor real (etiqueta)", font=("Segoe UI", 10, "bold")).pack(pady=(6, 0))  # escribe "Valor real"
            self.real = tk.Label(raiz, font=("Consolas", 26), fg=GRIS)  # crea el texto de la respuesta correcta
            self.real.pack()                                            # lo coloca en la ventana

            self.veredicto = tk.Label(raiz, font=("Segoe UI", 18, "bold"))  # crea el texto de ACERTÓ o FALLÓ
            self.veredicto.pack(pady=(6, 0))        # lo coloca en la ventana
            self.detalle = tk.Label(raiz, font=("Segoe UI", 10), fg=GRIS)  # crea el texto de la confianza
            self.detalle.pack()                     # lo coloca en la ventana

            botones = tk.Frame(raiz)                        # crea el renglón de los botones
            botones.pack(pady=12)                           # lo coloca en la ventana
            self.boton_anterior = tk.Button(botones, text="← Anterior", width=12, command=self.anterior)  # crea el botón Anterior
            self.boton_anterior.pack(side="left", padx=4)   # lo coloca en su renglón
            self.boton_siguiente = tk.Button(botones, text="Siguiente →  (Enter)", width=18,  # crea el botón Siguiente
                                             font=("Segoe UI", 10, "bold"), command=self.siguiente)  # le pone letra y dice qué hace al darle clic
            self.boton_siguiente.pack(side="left", padx=4)  # lo coloca en su renglón
            tk.Button(botones, text="Salir (Esc)", width=12, command=raiz.destroy).pack(side="left", padx=4)  # crea el botón Salir

            self.marcador = tk.Label(raiz, font=("Segoe UI", 11, "bold"))  # crea el marcador de aciertos
            self.marcador.pack(pady=(0, 6))         # lo coloca en la ventana

            self.mostrar()                          # muestra el primer captcha

        # ── Pasar de un captcha a otro ───────────────────────────────────────
        def siguiente(self) -> None:                # pasa al siguiente captcha
            if self.indice + 1 < len(captchas):     # si todavía quedan
                self.indice += 1                    # avanza uno
                self.mostrar()                      # lo muestra

        def anterior(self) -> None:                 # regresa al captcha anterior
            if self.indice > 0:                     # si no es el primero
                self.indice -= 1                    # regresa uno
                self.mostrar()                      # lo muestra

        # ── Mostrar en la ventana ────────────────────────────────────────────
        def foto(self, imagen: Image.Image):
            """Agranda una imagen y la prepara para la ventana."""
            alto = max(1, round(imagen.height * ANCHO_VISTA / imagen.width))  # calcula el alto para no deformarla
            foto = ImageTk.PhotoImage(imagen.convert("RGB").resize((ANCHO_VISTA, alto), Image.NEAREST))  # la agranda y la convierte para la ventana
            self.fotos.append(foto)                 # la guarda para que no desaparezca
            return foto                             # regresa la imagen lista

        def mostrar(self) -> None:
            """Muestra el captcha que toca y pide a la red que lo lea."""
            if self.animacion:                                  # si hay una animación en curso
                self.raiz.after_cancel(self.animacion)          # la detiene
                self.animacion = None                           # la borra
            self.fotos = []                                     # quita las imágenes anteriores
            ruta_original, _, real = captchas[self.indice]      # toma la imagen que toca y su respuesta
            original = comun.abrir_sobre_blanco(ruta_original)  # la abre

            self.progreso.config(text=f"{self.indice + 1} de {len(captchas)}   ·   {ruta_original.name}")  # muestra en cuál va y el nombre
            self.original.config(image=self.foto(original))  # muestra la original
            self.limpia.config(image="", text="")            # quita la limpia anterior
            self.real.config(text=" ".join(real))            # muestra la respuesta correcta
            for hijo in self.caja_leido.winfo_children():    # recorre las letras del captcha anterior
                hijo.destroy()                               # las borra
            self.veredicto.config(text="La red está leyendo...", fg=GRIS)  # muestra que la red está leyendo
            self.detalle.config(text="")                     # borra la confianza anterior
            self.boton_anterior.config(state="normal" if self.indice > 0 else "disabled")  # apaga el botón Anterior si es el primero
            self.boton_siguiente.config(state="normal" if self.indice + 1 < len(captchas) else "disabled")  # apaga el botón Siguiente si es el último
            self.actualizar_marcador()                       # actualiza el marcador

            self.animar = self.indice not in self.vistos  # hace la animación solo la primera vez
            self.raiz.update_idletasks()                  # actualiza la ventana
            self.animacion = self.raiz.after(PAUSA_LEYENDO if self.animar else 0, lambda: self.leer(original))  # hace una pausa y luego lee

        def leer(self, original: Image.Image) -> None:
            """La red lee el captcha en ese momento."""
            if self.indice not in self.lecturas:                         # si no lo ha leído
                limpia = lector.limpiar(original) if lector.limpiar else original.convert("L")  # lo limpia; si la red estudió sin limpiar, solo le quita el color
                texto, confianza = lector.leer([limpia], ya_limpias=True)[0]  # la red lo lee
                self.lecturas[self.indice] = (texto, confianza, limpia)  # guarda lo que leyó
            texto, confianza, limpia = self.lecturas[self.indice]        # toma lo que leyó
            self.limpia.config(image=self.foto(limpia))                  # muestra la imagen limpia
            self.revelar(texto, confianza, 0)                            # empieza a mostrar las letras

        def revelar(self, texto: str, confianza: float, cuantos: int) -> None:
            """Muestra las letras una por una y al final dice si acertó."""
            real = captchas[self.indice][2]                        # toma la respuesta correcta
            if cuantos < len(texto):                               # si faltan letras por mostrar
                c = texto[cuantos]                                 # toma la letra que sigue
                bien = cuantos < len(real) and c == real[cuantos]  # revisa si es correcta
                tk.Label(self.caja_leido, text=c, font=("Consolas", 30, "bold"), width=2, fg="white",  # crea el cuadro de la letra
                         bg=VERDE if bien else ROJO).pack(side="left", padx=2)  # verde si es correcta, rojo si no
                espera = PAUSA_CARACTER if self.animar else 0      # define la pausa entre letras
                self.animacion = self.raiz.after(espera, lambda: self.revelar(texto, confianza, cuantos + 1))  # hace la pausa y muestra la siguiente letra
                return                                             # sale de la función
            self.animacion = None                                  # marca que terminó la animación
            self.vistos.add(self.indice)                           # guarda que este ya se mostró
            if not texto:                                          # si no leyó nada
                tk.Label(self.caja_leido, text="(nada)", font=("Consolas", 20), fg=ROJO).pack()  # escribe "(nada)"

            acerto = texto == real                                # revisa si acertó todo
            duda = confianza < umbral_duda                        # revisa si tiene poca confianza
            if acerto:                                            # si acertó
                self.veredicto.config(text="✔ ACERTÓ", fg=VERDE)  # muestra ACERTÓ en verde
            else:                                                 # si falló
                self.veredicto.config(text="✘ FALLÓ", fg=ROJO)    # muestra FALLÓ en rojo
            nota = f"Confianza {confianza:.1%}"                   # escribe la confianza
            if duda:                                              # si es dudosa
                nota += f"  ·  DUDOSA (menor a {umbral_duda:.0%}): en producción se pediría otro captcha"  # lo agrega a la nota
            if not acerto and len(texto) != len(real):            # si leyó letras de más o de menos
                nota += f"  ·  leyó {len(texto)} caracteres y son {len(real)}"  # lo agrega a la nota
            self.detalle.config(text=nota, fg=AMARILLO if duda else GRIS)  # muestra la nota
            self.actualizar_marcador()                            # actualiza el marcador

        def actualizar_marcador(self) -> None:
            """Muestra cuántos captchas lleva bien."""
            leidos = [(self.lecturas[i][0], captchas[i][2]) for i in self.vistos]  # junta lo que leyó y la respuesta de los ya mostrados
            if not leidos:                                           # si no hay ninguno
                self.marcador.config(text="Marcador: aún no hay lecturas", fg=GRIS)  # lo dice en el marcador
                return                                               # sale de la función
            aciertos = sum(texto == real for texto, real in leidos)  # cuenta cuántos acertó
            self.marcador.config(text=f"Marcador: {aciertos} de {len(leidos)} acertados ({aciertos / len(leidos):.0%})",  # muestra los aciertos y el porcentaje
                                 fg=VERDE if aciertos == len(leidos) else "#202124")  # verde si lleva todos bien

    raiz = tk.Tk()                                  # crea la ventana
    Demostracion(raiz)                              # le pone todo el contenido
    raiz.mainloop()                                 # la deja abierta hasta que la cierres


def main() -> None:
    comun.consola_utf8()                            # activa los acentos en la consola
    parser = argparse.ArgumentParser(description="Demostración en vivo con los captchas de prueba")  # prepara las opciones del comando
    parser.add_argument("--azar", action="store_true", help="mostrar en orden al azar")  # opción para mostrarlos al azar
    parser.add_argument("--errores", action="store_true", help="solo los que falla o en los que duda")  # opción para ver solo los errores
    argumentos = parser.parse_args()                # lee las opciones que escribiste

    captchas = imagenes_de_prueba()                                   # busca las imágenes del examen final
    print(f"{len(captchas)} captchas de prueba. Cargando la red...")  # muestra cuántas son
    predecir = importlib.import_module("05_predecir")                 # carga 05_predecir.py para usar sus funciones
    lector = predecir.Lector()                                        # carga la red

    if argumentos.azar:                             # si escribiste --azar
        random.shuffle(captchas)                    # revuelve el orden

    precalculadas = {}                                                # vacío = los lee en el momento
    if argumentos.errores:                                            # si escribiste --errores
        print("Leyendo todas para encontrar errores y dudosas...")    # avisa que los va a leer todos
        originales = [comun.abrir_sobre_blanco(o) for o, _, _ in captchas]  # abre las originales
        limpias = [lector.limpiar(o) if lector.limpiar else o.convert("L") for o in originales]  # las limpia
        leidas = lector.leer(limpias, ya_limpias=True)                # la red las lee
        elegidos = [i for i, ((texto, conf), (_, _, real)) in enumerate(zip(leidas, captchas))  # escoge los que falló
                    if texto != real or conf < predecir.UMBRAL_DUDA]  # y también los dudosos
        if not elegidos:                                              # si no hay ninguno
            print("No falló ni dudó en ninguna. ¡Todas bien!")        # avisa que todas están bien
            return                                                    # termina el programa
        precalculadas = {n: (*leidas[i], limpias[i]) for n, i in enumerate(elegidos)}  # guarda lo que ya leyó, para no repetirlo
        captchas = [captchas[i] for i in elegidos]                    # deja solo esos captchas
        print(f"Errores o dudosas: {len(captchas)}")                  # muestra cuántos son

    abrir_ventana(captchas, lector, predecir.UMBRAL_DUDA, precalculadas)  # abre la ventana


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
