"""
PASO 1 · Etiquetar: escribir qué dice cada captcha.

Sirve para darle a la red las respuestas correctas, porque aprende viendo la imagen con su respuesta.
Abre una ventana, muestra un captcha, escribes lo que dice y presionas Enter.
Guarda una copia en datos/02_etiquetadas con la respuesta en el nombre: "0001 aB3x9.png".
Los originales no se modifican. Puedes cerrar y seguir después: solo muestra los que faltan.

Etiqueta mínimo 300; con 500 o más aprende mejor. Escribe bien las respuestas y procura
que salgan todas las letras, porque la red no aprende las que nunca ve.

Cómo se usa:
    python 01_etiquetar.py                     abre la ventana
    python 01_etiquetar.py --importar-nombres  si tus archivos ya se llaman como su respuesta ("aB3x9.png")

Teclas: Enter guarda · Ctrl+Z deshace · botón Saltar para los que no se leen.
"""
import argparse                                     # herramienta para leer opciones como --importar-nombres
import csv                                          # herramienta para leer y guardar tablas .csv
import shutil                                       # herramienta para copiar archivos
import string                                       # trae ya hechas las listas de números y letras
from collections import Counter                     # herramienta para contar cuántas veces sale algo

import comun                                        # carpetas y funciones del proyecto

# ── Configuración (ajústala a tu captcha) ────────────────────────────────────
LARGO_ESPERADO = None                               # cuántas letras tiene tu captcha, ej. 5 o (5, 6); None = no revisa
CONVERTIR = None                                    # pasa todo a "mayusculas" o "minusculas"; None = lo deja igual
PERMITIDOS = string.digits + string.ascii_uppercase + string.ascii_lowercase  # letras y números que se pueden escribir
ANCHO_VISTA = 480                                   # ancho de la imagen en la ventana
# ─────────────────────────────────────────────────────────────────────────────

GRUPOS = [("0-9", string.digits), ("A-Z", string.ascii_uppercase), ("a-z", string.ascii_lowercase)]  # grupos de letras que se muestran en el tablero
COLUMNAS_REGISTRO = ["numero", "original", "valor", "estado"]  # columnas de la tabla de registro


# ── Registro: tabla que guarda qué ya se etiquetó. Así se ve por dentro: ─────
# numero,original,valor,estado
# 0001,645hgdfhdfgyg5,aB3x9,etiquetada
# ,hbgfy456g.jpg,,saltada

def leer_registro() -> list[dict]:
    """Lee la tabla de lo que ya se etiquetó."""
    if not comun.ARCHIVO_REGISTRO.exists():         # si todavía no existe la tabla
        return []                                   # regresa una lista vacía
    with comun.ARCHIVO_REGISTRO.open(encoding="utf-8", newline="") as archivo:  # abre la tabla y la cierra al terminar
        return list(csv.DictReader(archivo))        # regresa todos los renglones


def escribir_registro(filas: list[dict]) -> None:
    """Guarda la tabla completa."""
    with comun.ARCHIVO_REGISTRO.open("w", encoding="utf-8", newline="") as archivo:  # abre el archivo para escribirlo desde cero
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_REGISTRO)  # prepara las columnas
        escritor.writeheader()                                            # escribe los títulos
        escritor.writerows(filas)                                         # escribe todos los renglones


def siguiente_numero() -> int:
    """Dice qué número le toca a la siguiente imagen."""
    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # lee las que ya están etiquetadas
    numeros = [int(comun.PATRON_ETIQUETADA.match(ruta.stem).group(1)) for ruta, _ in pares]  # saca el número de cada nombre: "0007 abc" -> 7
    return max(numeros, default=0) + 1                        # regresa el más alto + 1; si no hay ninguna, el 1


# ── Revisar lo que escribes ─────────────────────────────────────────────────

def normalizar(valor: str) -> str:
    """Acomoda lo que escribiste antes de guardarlo."""
    valor = valor.strip()                           # quita los espacios de las orillas
    if CONVERTIR == "mayusculas":                   # si pediste mayúsculas
        return valor.upper()                        # lo pasa a mayúsculas
    if CONVERTIR == "minusculas":                   # si pediste minúsculas
        return valor.lower()                        # lo pasa a minúsculas
    return valor                                    # si no pediste nada, lo deja igual


def problema_del_valor(valor: str) -> str | None:
    """Dice qué está mal en lo que escribiste. Si todo está bien, regresa None."""
    if not valor:                                                  # si no escribiste nada
        return "Escribe el texto del captcha."                     # te pide que escribas el texto
    invalidos = sorted({c for c in valor if c not in PERMITIDOS})  # busca letras o símbolos que no se permiten
    if invalidos:                                                  # si encontró alguno
        return f"Caracteres no permitidos: {' '.join(invalidos)}  (solo 0-9, A-Z, a-z)"  # te dice cuáles son
    return None                                                    # todo está bien


def largo_correcto(valor: str) -> bool:
    """Dice si escribiste la cantidad de letras esperada."""
    if LARGO_ESPERADO is None:                      # si no pusiste un largo arriba
        return True                                 # acepta cualquiera
    permitidos = LARGO_ESPERADO if isinstance(LARGO_ESPERADO, (tuple, list)) else (LARGO_ESPERADO,)  # si es un solo número, lo mete en una lista
    return len(valor) in permitidos                 # revisa si el largo está en la lista


def copiar_etiquetada(original, numero: int, valor: str):
    """Copia la imagen con su número y su respuesta en el nombre: "0001 aB3x9.png"."""
    destino = comun.DIR_ETIQUETADAS / f"{numero:04d} {valor}{comun.extension_de(original)}"  # arma el nombre nuevo; :04d escribe el número con 4 cifras
    shutil.copy2(original, destino)                 # copia la imagen; la original queda igual
    return destino                                  # regresa dónde quedó la copia


# ── Sin ventana: tus archivos ya se llaman como su respuesta ────────────────

def importar_nombres() -> None:
    registro = leer_registro()                                      # lee lo que ya se hizo
    tratados = {fila["original"] for fila in registro}              # junta los nombres ya hechos, para no repetirlos
    numero = siguiente_numero()                                     # ve qué número sigue
    copiados, omitidos = 0, []                                      # contador de copiadas y lista de las que no sirven
    for original in comun.listar_imagenes(comun.DIR_ORIGINALES):    # revisa cada imagen original
        if original.name in tratados:                               # si ya se hizo antes
            continue                                                # pasa a la siguiente
        valor = normalizar(original.stem)                           # toma el nombre del archivo como respuesta
        if problema_del_valor(valor) or not largo_correcto(valor):  # si el nombre no sirve como respuesta
            omitidos.append(original.name)                          # la anota en las que no sirven
            continue                                                # pasa a la siguiente
        copiar_etiquetada(original, numero, valor)                  # copia la imagen con su nombre nuevo
        registro.append({"numero": f"{numero:04d}", "original": original.name, "valor": valor, "estado": "etiquetada"})  # la agrega al registro
        numero += 1                                                 # avanza al siguiente número
        copiados += 1                                               # suma una copiada
    escribir_registro(registro)                                     # guarda el registro
    print(f"Copiadas a {comun.DIR_ETIQUETADAS.name}: {copiados}")   # muestra cuántas copió
    if omitidos:                                                    # si hubo alguna que no sirvió
        print(f"Omitidas porque el nombre no es un valor válido ({len(omitidos)}): {', '.join(omitidos[:20])}"  # muestra hasta 20 de ellas
              + (" ..." if len(omitidos) > 20 else ""))


# ── Con ventana ─────────────────────────────────────────────────────────────

def abrir_ventana(pendientes) -> None:
    import tkinter as tk                            # herramienta para hacer ventanas
    from tkinter import messagebox                  # herramienta para mostrar avisos y preguntas

    from PIL import Image, ImageTk                  # herramienta para poner imágenes en la ventana

    class Etiquetador:
        """La ventana para etiquetar: imagen, caja de texto, botones y tablero de letras."""

        def __init__(self, raiz: tk.Tk):
            self.raiz = raiz                        # guarda la ventana
            self.pendientes = pendientes            # guarda las imágenes que faltan
            self.indice = 0                         # lleva la cuenta de en qué imagen va
            self.historial = []                     # guarda lo que haces, para poder deshacerlo
            self.foto = None                        # guarda la imagen en pantalla, para que no desaparezca

            raiz.title("Etiquetar captchas")                 # pone el título de la ventana
            raiz.protocol("WM_DELETE_WINDOW", raiz.destroy)  # hace que la X cierre la ventana

            self.titulo = tk.Label(raiz, font=("Segoe UI", 13, "bold"))  # crea el texto con el nombre del archivo
            self.titulo.pack(pady=(10, 0))                               # lo coloca en la ventana
            self.progreso = tk.Label(raiz, fg="#555")                    # crea el texto que dice cuántas llevas
            self.progreso.pack()                                         # lo coloca en la ventana

            self.imagen = tk.Label(raiz, bd=1, relief="solid", bg="white")  # crea el espacio de la imagen
            self.imagen.pack(padx=15, pady=10)      # lo coloca en la ventana

            self.entrada = tk.Entry(raiz, font=("Consolas", 26), width=12, justify="center")  # crea la caja donde escribes
            self.entrada.pack(pady=5)               # la coloca en la ventana
            self.entrada.bind("<Return>", lambda _evento: self.guardar())  # al presionar Enter, guarda
            self.entrada.bind("<Control-z>", lambda _evento: self.deshacer())  # al presionar Ctrl+Z, deshace

            botones = tk.Frame(raiz)                # crea el renglón de los botones
            botones.pack(pady=8)                    # lo coloca en la ventana
            tk.Button(botones, text="Guardar y siguiente (Enter)", command=self.guardar).pack(side="left", padx=4)  # botón para guardar
            tk.Button(botones, text="Saltar (ilegible)", command=self.saltar).pack(side="left", padx=4)  # botón para saltar las que no se leen
            tk.Button(botones, text="Deshacer (Ctrl+Z)", command=self.deshacer).pack(side="left", padx=4)  # botón para deshacer
            tk.Button(botones, text="Terminar", command=raiz.destroy).pack(side="left", padx=4)  # botón para cerrar

            tk.Label(raiz, text="Caracteres usados (veces)", font=("Segoe UI", 10, "bold")).pack(pady=(8, 0))  # título del tablero
            panel = tk.Frame(raiz)                  # crea el espacio del tablero
            panel.pack(padx=15)                     # lo coloca en la ventana
            self.celdas: dict[str, tk.Label] = {}   # guarda el cuadrito de cada letra, para actualizarlo
            fila = 0                                # renglón donde va dibujando
            for nombre, grupo in GRUPOS:            # dibuja cada grupo: 0-9, A-Z y a-z
                tk.Label(panel, text=nombre, font=("Segoe UI", 9, "bold")).grid(row=fila, column=0, sticky="w", pady=(4, 0))  # escribe el título del grupo
                fila += 1                           # baja un renglón
                for i, c in enumerate(grupo):       # recorre cada letra del grupo
                    celda = tk.Label(panel, width=6, font=("Consolas", 10), bd=1, relief="groove")  # crea su cuadrito
                    celda.grid(row=fila + i // 13, column=i % 13, padx=1, pady=1)  # lo coloca; caben 13 por renglón
                    self.celdas[c] = celda          # lo guarda
                fila += (len(grupo) + 12) // 13     # baja los renglones que ocupó el grupo
            self.resumen = tk.Label(raiz, fg="#333", font=("Segoe UI", 9), justify="left")  # crea el texto del resumen
            self.resumen.pack(pady=(6, 12))         # lo coloca en la ventana

            self.actualizar_panel()                 # llena el tablero con lo que ya hay
            self.mostrar()                          # muestra la primera imagen

        def actualizar_panel(self) -> None:
            """Cuenta las letras otra vez y actualiza el tablero."""
            pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # lee las imágenes etiquetadas
            veces = Counter(c for _, valor in pares for c in valor)   # cuenta cuántas veces sale cada letra
            for c, celda in self.celdas.items():                      # recorre cada cuadrito
                celda.config(text=f"{c}:{veces[c]}", bg="#ffd6d6" if veces[c] == 0 else "#dff5df")  # escribe la cuenta; rojo si no ha salido, verde si ya salió
            largos = Counter(len(valor) for _, valor in pares)        # cuenta cuántos captchas hay de cada largo
            texto_largos = ", ".join(f"{n} de {largo} caracteres" for largo, n in sorted(largos.items())) or "—"  # arma el texto de los largos
            usados = sum(1 for c in PERMITIDOS if veces[c])           # cuenta cuántas letras distintas han salido
            self.resumen.config(text=f"Etiquetadas: {len(pares)}   |   caracteres distintos usados: {usados}\nLargos: {texto_largos}")  # muestra el resumen

        def mostrar(self) -> None:
            """Muestra la imagen que sigue."""
            if self.indice >= len(self.pendientes):  # si ya no quedan imágenes
                messagebox.showinfo("Listo", "No quedan imágenes por etiquetar.")  # avisa que terminaste
                self.raiz.destroy()                  # cierra la ventana
                return                               # sale de la función
            ruta = self.pendientes[self.indice]      # toma la imagen que sigue
            imagen = comun.abrir_sobre_blanco(ruta)  # la abre
            alto = max(1, round(imagen.height * ANCHO_VISTA / imagen.width))  # calcula el alto para no deformarla
            self.foto = ImageTk.PhotoImage(imagen.resize((ANCHO_VISTA, alto), Image.NEAREST))  # la agranda y la prepara para la ventana
            self.imagen.config(image=self.foto)      # la muestra
            self.titulo.config(text=ruta.name)       # muestra el nombre del archivo
            self.progreso.config(text=f"{self.indice + 1} de {len(self.pendientes)} pendientes")  # muestra en cuál vas
            self.entrada.delete(0, "end")            # borra lo que escribiste antes
            self.entrada.focus_set()                 # pone el cursor en la caja de texto

        def registrar(self, destino, valor: str, estado: str) -> None:
            """Anota la imagen en el registro y pasa a la siguiente."""
            registro = leer_registro()                     # lee el registro
            numero = comun.PATRON_ETIQUETADA.match(destino.stem).group(1) if destino else ""  # saca el número de la copia; si la saltaste, queda vacío
            registro.append({"numero": numero, "original": self.pendientes[self.indice].name, "valor": valor, "estado": estado})  # agrega la imagen al registro
            escribir_registro(registro)                    # guarda el registro
            self.historial.append((self.indice, destino))  # guarda lo que hiciste, para poder deshacerlo
            self.indice += 1                               # avanza a la siguiente

        def guardar(self) -> None:
            """Guarda lo que escribiste. Se usa al presionar Enter."""
            valor = normalizar(self.entrada.get())                     # toma lo que escribiste
            problema = problema_del_valor(valor)                       # revisa si hay algo mal
            if problema:                                               # si hay algo mal
                messagebox.showwarning("Valor no válido", problema)    # te avisa qué es
                return                                                 # no guarda y te deja corregir
            if not largo_correcto(valor) and not messagebox.askyesno(  # si el largo es distinto, te pregunta si lo guardas así
                "Largo distinto", f"'{valor}' tiene {len(valor)} caracteres y se esperaba {LARGO_ESPERADO}. ¿Guardar así?"
            ):
                return                                                 # si dijiste que no, no guarda
            destino = copiar_etiquetada(self.pendientes[self.indice], siguiente_numero(), valor)  # copia la imagen con su respuesta
            self.registrar(destino, valor, "etiquetada")               # la anota en el registro
            self.actualizar_panel()                                    # actualiza el tablero
            self.mostrar()                                             # muestra la siguiente

        def saltar(self) -> None:
            """Salta una imagen que no se lee: no la copia ni la vuelve a mostrar."""
            self.registrar(None, "", "saltada")     # la anota como saltada
            self.mostrar()                          # muestra la siguiente

        def deshacer(self) -> None:
            """Deshace lo último que hiciste."""
            if not self.historial:                        # si no has hecho nada
                messagebox.showinfo("Deshacer", "No hay nada que deshacer en esta sesión.")  # te avisa
                return                                    # sale de la función
            self.indice, destino = self.historial.pop()   # saca lo último que hiciste y regresa a esa imagen
            if destino is not None and destino.exists():  # si se había hecho una copia
                destino.unlink()                          # borra la copia; la original queda igual
            escribir_registro(leer_registro()[:-1])       # quita el último renglón del registro
            self.actualizar_panel()                       # actualiza el tablero
            self.mostrar()                                # muestra la imagen otra vez

    raiz = tk.Tk()                                  # crea la ventana
    Etiquetador(raiz)                               # le pone todo el contenido
    raiz.mainloop()                                 # la deja abierta hasta que la cierres


def main() -> None:
    comun.consola_utf8()                            # activa los acentos en la consola
    parser = argparse.ArgumentParser(description="Etiquetar captchas a mano")  # prepara las opciones del comando
    parser.add_argument("--importar-nombres", action="store_true", help="los originales ya traen el valor en el nombre")  # agrega la opción --importar-nombres
    argumentos = parser.parse_args()                # lee las opciones que escribiste

    comun.DIR_ETIQUETADAS.mkdir(parents=True, exist_ok=True)  # crea la carpeta si no existe
    originales = comun.listar_imagenes(comun.DIR_ORIGINALES)  # busca los captchas originales
    if not originales:                                        # si no hay ninguno
        print(f"No hay imágenes en {comun.DIR_ORIGINALES}\nCopia ahí los captchas originales y vuelve a correr.")  # te avisa dónde ponerlos
        return                                                # termina el programa

    if argumentos.importar_nombres:                 # si escribiste --importar-nombres
        importar_nombres()                          # usa los nombres de los archivos como respuesta
        return                                      # termina el programa

    tratados = {fila["original"] for fila in leer_registro()}  # junta los que ya se hicieron
    pendientes = [ruta for ruta in originales if ruta.name not in tratados]  # deja solo los que faltan
    print(f"Originales: {len(originales)} | ya tratados: {len(tratados)} | pendientes: {len(pendientes)}")  # muestra cuántos hay y cuántos faltan
    if pendientes:                                             # si falta alguno
        abrir_ventana(pendientes)                              # abre la ventana
    else:                                                      # si no falta ninguno
        print("No quedan imágenes por etiquetar.")             # te avisa


if __name__ == "__main__":                          # si corres este archivo
    main()                                          # inicia el programa
