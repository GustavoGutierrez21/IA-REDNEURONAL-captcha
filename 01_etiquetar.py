"""
PASO 1 · Etiquetar: escribir lo que dice cada captcha.

POR QUÉ
La red aprende con APRENDIZAJE SUPERVISADO: estudia ejemplos que ya traen la respuesta correcta
(la "etiqueta"). Aquí es donde una persona le da esas respuestas. Es el paso más importante:
  - Una etiqueta mal escrita le enseña algo falso: si aprende de ejemplos malos, aprende mal.
  - Mientras más ejemplos (y más variados), mejor aprende. Mínimo 300-500.
  - Todos los caracteres deben salir varias veces: lo que nunca ve, nunca lo aprende.

Muestra una por una las imágenes de datos/01_originales; escribes el texto y con Enter se guarda
una COPIA en datos/02_etiquetadas como "0001 VALOR.png". El nombre es la etiqueta.
Los originales no se tocan. Sus nombres no importan (pueden no tener número ni extensión).

Se puede cerrar y seguir después: lo hecho se anota en datos/etiquetado.csv y al reabrir solo
muestra lo pendiente. El tablero de abajo cuenta cuántas veces usaste cada carácter (rojo = 0).

Uso:
    python 01_etiquetar.py                     ventana para etiquetar
    python 01_etiquetar.py --importar-nombres  si los originales ya se llaman como su respuesta ("aB3x9.png")

Teclas: Enter guarda · Ctrl+Z deshace la última · botón Saltar para las ilegibles.
"""
import argparse  # opciones de la línea de comandos
import csv  # leer/escribir el registro .csv
import shutil  # copiar archivos
import string  # string.digits = "0123456789", ascii_uppercase = "A..Z", ascii_lowercase = "a..z"
from collections import Counter  # cuenta repeticiones: Counter("aab") -> {"a": 2, "b": 1}

import comun  # carpetas y funciones compartidas

# ── Configuración (ajústala a tu captcha) ────────────────────────────────────
LARGO_ESPERADO = None  # ej. 5 o (5, 6): si escribes otro largo, pregunta antes de guardar. None = no revisar
CONVERTIR = None  # "mayusculas" / "minusculas" si el captcha NO distingue entre ellas. None = tal cual
PERMITIDOS = string.digits + string.ascii_uppercase + string.ascii_lowercase  # 0-9 A-Z a-z
ANCHO_VISTA = 480  # ancho (px) al que se muestra la imagen en la ventana
# ─────────────────────────────────────────────────────────────────────────────

# Bloques del tablero de caracteres: (título, caracteres)
GRUPOS = [("0-9", string.digits), ("A-Z", string.ascii_uppercase), ("a-z", string.ascii_lowercase)]
COLUMNAS_REGISTRO = ["numero", "original", "valor", "estado"]  # columnas de datos/etiquetado.csv


# ── Registro (datos/etiquetado.csv): qué originales ya se trataron ──────────
# numero,original,valor,estado
# 0001,645hgdfhdfgyg5,aB3x9,etiquetada
# ,hbgfy456g.jpg,,saltada

def leer_registro() -> list[dict]:
    """Todas las filas del registro; lista vacía si todavía no existe."""
    if not comun.ARCHIVO_REGISTRO.exists():  # si aún no se ha etiquetado nada
        return []
    with comun.ARCHIVO_REGISTRO.open(encoding="utf-8", newline="") as archivo:  # `with` cierra el archivo al terminar
        return list(csv.DictReader(archivo))  # cada fila -> {"numero": ..., "original": ..., ...}


def escribir_registro(filas: list[dict]) -> None:
    """Reescribe el registro completo con las filas dadas."""
    with comun.ARCHIVO_REGISTRO.open("w", encoding="utf-8", newline="") as archivo:  # "w" = escribir desde cero
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_REGISTRO)
        escritor.writeheader()  # primera línea: nombres de las columnas
        escritor.writerows(filas)  # una línea por fila


def siguiente_numero() -> int:
    """Uno más que el mayor número que ya hay en 02_etiquetadas (se cuenta de los archivos, por si se editaron a mano)."""
    pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)  # `_` = valor que no se usa
    # Saca el número de cada nombre: "0007 abc" -> 7
    numeros = [int(comun.PATRON_ETIQUETADA.match(ruta.stem).group(1)) for ruta, _ in pares]
    return max(numeros, default=0) + 1  # default=0: si está vacía empieza en 1


# ── Validar lo que se escribe ────────────────────────────────────────────────

def normalizar(valor: str) -> str:
    """Quita espacios y aplica CONVERTIR."""
    valor = valor.strip()  # quita espacios al inicio y al final
    if CONVERTIR == "mayusculas":  # si se configuró, todo a mayúsculas
        return valor.upper()
    if CONVERTIR == "minusculas":  # o todo a minúsculas
        return valor.lower()
    return valor  # si no, tal cual


def problema_del_valor(valor: str) -> str | None:
    """Mensaje de qué está mal, o None si el valor es válido."""
    if not valor:  # si está vacío
        return "Escribe el texto del captcha."
    invalidos = sorted({c for c in valor if c not in PERMITIDOS})  # caracteres no permitidos ({…} = sin repetidos)
    if invalidos:  # si hay alguno
        return f"Caracteres no permitidos: {' '.join(invalidos)}  (solo 0-9, A-Z, a-z)"
    return None  # todo bien


def largo_correcto(valor: str) -> bool:
    """True si el largo coincide con LARGO_ESPERADO (o si no se configuró)."""
    if LARGO_ESPERADO is None:  # si no se configuró, cualquier largo vale
        return True
    # Acepta un número (5) o varios ((5, 6)): si es un solo número se vuelve tupla para revisar igual
    permitidos = LARGO_ESPERADO if isinstance(LARGO_ESPERADO, (tuple, list)) else (LARGO_ESPERADO,)
    return len(valor) in permitidos


def copiar_etiquetada(original, numero: int, valor: str):
    """Copia el original como "0001 VALOR.ext" (:04d = 4 dígitos con ceros; extensión según el formato real)."""
    destino = comun.DIR_ETIQUETADAS / f"{numero:04d} {valor}{comun.extension_de(original)}"
    shutil.copy2(original, destino)  # copia (el original queda igual)
    return destino


# ── Sin ventana: los originales ya se llaman como su respuesta ──────────────

def importar_nombres() -> None:
    registro = leer_registro()
    tratados = {fila["original"] for fila in registro}  # nombres ya importados, para no repetirlos
    numero = siguiente_numero()
    copiados, omitidos = 0, []
    for original in comun.listar_imagenes(comun.DIR_ORIGINALES):  # recorre cada original
        if original.name in tratados:  # si ya se importó antes: se salta
            continue
        valor = normalizar(original.stem)  # el nombre sin extensión es la respuesta
        if problema_del_valor(valor) or not largo_correcto(valor):  # si el nombre no es un valor válido: se omite
            omitidos.append(original.name)
            continue
        copiar_etiquetada(original, numero, valor)  # copia como "0001 valor.ext"
        registro.append({"numero": f"{numero:04d}", "original": original.name, "valor": valor, "estado": "etiquetada"})
        numero += 1
        copiados += 1
    escribir_registro(registro)  # guarda el registro con lo nuevo
    print(f"Copiadas a {comun.DIR_ETIQUETADAS.name}: {copiados}")
    if omitidos:  # si hubo omitidas, se listan (máximo 20)
        print(f"Omitidas porque el nombre no es un valor válido ({len(omitidos)}): {', '.join(omitidos[:20])}"
              + (" ..." if len(omitidos) > 20 else ""))


# ── Con ventana ──────────────────────────────────────────────────────────────

def abrir_ventana(pendientes) -> None:
    # Se importan aquí para que --importar-nombres funcione aunque tkinter no esté instalado
    import tkinter as tk  # ventanas; viene con Python
    from tkinter import messagebox  # avisos y preguntas Sí/No

    from PIL import Image, ImageTk  # ImageTk: convierte una imagen de Pillow para mostrarla en tkinter

    class Etiquetador:
        """La ventana: imagen, caja de texto, botones y tablero de caracteres."""

        def __init__(self, raiz: tk.Tk):
            self.raiz = raiz  # la ventana principal
            self.pendientes = pendientes  # originales por etiquetar, en orden
            self.indice = 0  # posición de la imagen que se está mostrando
            self.historial = []  # lo hecho en esta sesión, para deshacer: [(indice, destino o None)]
            self.foto = None  # hay que guardar la imagen mostrada; si no, Python la borra y se ve vacía

            raiz.title("Etiquetar captchas")
            raiz.protocol("WM_DELETE_WINDOW", raiz.destroy)  # al cerrar con la X, se cierra

            # Arriba: nombre del archivo y avance. pack() acomoda los elementos uno debajo de otro
            self.titulo = tk.Label(raiz, font=("Segoe UI", 13, "bold"))
            self.titulo.pack(pady=(10, 0))
            self.progreso = tk.Label(raiz, fg="#555")
            self.progreso.pack()

            # Espacio para la imagen
            self.imagen = tk.Label(raiz, bd=1, relief="solid", bg="white")
            self.imagen.pack(padx=15, pady=10)

            # Caja de texto: Enter = guardar, Ctrl+Z = deshacer (bind conecta una tecla con una función)
            self.entrada = tk.Entry(raiz, font=("Consolas", 26), width=12, justify="center")
            self.entrada.pack(pady=5)
            self.entrada.bind("<Return>", lambda _evento: self.guardar())
            self.entrada.bind("<Control-z>", lambda _evento: self.deshacer())

            # Botones (command = función que se ejecuta al hacer clic)
            botones = tk.Frame(raiz)
            botones.pack(pady=8)
            tk.Button(botones, text="Guardar y siguiente (Enter)", command=self.guardar).pack(side="left", padx=4)
            tk.Button(botones, text="Saltar (ilegible)", command=self.saltar).pack(side="left", padx=4)
            tk.Button(botones, text="Deshacer (Ctrl+Z)", command=self.deshacer).pack(side="left", padx=4)
            tk.Button(botones, text="Terminar", command=raiz.destroy).pack(side="left", padx=4)

            # Tablero: un recuadro "c:veces" por carácter, en bloques 0-9 / A-Z / a-z, 13 por renglón (grid = cuadrícula)
            tk.Label(raiz, text="Caracteres usados (veces)", font=("Segoe UI", 10, "bold")).pack(pady=(8, 0))
            panel = tk.Frame(raiz)
            panel.pack(padx=15)
            self.celdas: dict[str, tk.Label] = {}  # carácter -> su recuadro, para actualizarlo después
            fila = 0  # renglón actual de la cuadrícula
            for nombre, grupo in GRUPOS:  # recorre cada bloque (0-9, A-Z, a-z)
                # Título del bloque en su propio renglón
                tk.Label(panel, text=nombre, font=("Segoe UI", 9, "bold")).grid(row=fila, column=0, sticky="w", pady=(4, 0))
                fila += 1
                for i, c in enumerate(grupo):  # recorre cada carácter del bloque; enumerate da posición y valor
                    celda = tk.Label(panel, width=6, font=("Consolas", 10), bd=1, relief="groove")
                    celda.grid(row=fila + i // 13, column=i % 13, padx=1, pady=1)  # i // 13 = renglón, i % 13 = columna
                    self.celdas[c] = celda
                fila += (len(grupo) + 12) // 13  # avanza los renglones que ocupó el bloque (redondeo hacia arriba)
            self.resumen = tk.Label(raiz, fg="#333", font=("Segoe UI", 9), justify="left")  # total y largos
            self.resumen.pack(pady=(6, 12))

            self.actualizar_panel()  # llena el tablero con lo que ya había
            self.mostrar()  # muestra la primera imagen

        def actualizar_panel(self) -> None:
            """Recuenta desde los nombres de 02_etiquetadas (incluye sesiones anteriores y renombres a mano)."""
            pares, _ = comun.leer_etiquetadas(comun.DIR_ETIQUETADAS)
            veces = Counter(c for _, valor in pares for c in valor)  # recorre cada letra de cada valor y las cuenta
            for c, celda in self.celdas.items():  # recorre cada recuadro del tablero
                # Rojo si ese carácter aún no aparece, verde si ya apareció
                celda.config(text=f"{c}:{veces[c]}", bg="#ffd6d6" if veces[c] == 0 else "#dff5df")
            largos = Counter(len(valor) for _, valor in pares)  # cuántos captchas hay de cada largo
            texto_largos = ", ".join(f"{n} de {largo} caracteres" for largo, n in sorted(largos.items())) or "—"
            usados = sum(1 for c in PERMITIDOS if veces[c])  # cuántos caracteres distintos han salido
            self.resumen.config(text=f"Etiquetadas: {len(pares)}   |   caracteres distintos usados: {usados}\nLargos: {texto_largos}")

        def mostrar(self) -> None:
            """Muestra la imagen actual, o cierra si ya no hay más."""
            if self.indice >= len(self.pendientes):  # si ya se recorrieron todas: avisa y cierra
                messagebox.showinfo("Listo", "No quedan imágenes por etiquetar.")
                self.raiz.destroy()
                return
            ruta = self.pendientes[self.indice]
            imagen = comun.abrir_sobre_blanco(ruta)
            # Amplía a ANCHO_VISTA sin deformar; NEAREST = sin suavizar, se ven los píxeles reales
            alto = max(1, round(imagen.height * ANCHO_VISTA / imagen.width))
            self.foto = ImageTk.PhotoImage(imagen.resize((ANCHO_VISTA, alto), Image.NEAREST))
            self.imagen.config(image=self.foto)  # pone la imagen en la ventana
            self.titulo.config(text=ruta.name)
            self.progreso.config(text=f"{self.indice + 1} de {len(self.pendientes)} pendientes")
            self.entrada.delete(0, "end")  # borra lo escrito antes
            self.entrada.focus_set()  # cursor listo para escribir

        def registrar(self, destino, valor: str, estado: str) -> None:
            """Anota la imagen actual en el registro (al momento: si se cierra de golpe no se pierde) y avanza."""
            registro = leer_registro()
            # El número sale del nombre de la copia; si se saltó (sin copia) queda vacío
            numero = comun.PATRON_ETIQUETADA.match(destino.stem).group(1) if destino else ""
            registro.append({"numero": numero, "original": self.pendientes[self.indice].name, "valor": valor, "estado": estado})
            escribir_registro(registro)
            self.historial.append((self.indice, destino))  # para poder deshacer
            self.indice += 1  # pasa a la siguiente

        def guardar(self) -> None:
            """Valida lo escrito, copia la imagen con su etiqueta y pasa a la siguiente."""
            valor = normalizar(self.entrada.get())  # lo escrito, sin espacios y con CONVERTIR aplicado
            problema = problema_del_valor(valor)
            if problema:  # si no es válido: avisa y se queda en la misma imagen
                messagebox.showwarning("Valor no válido", problema)
                return
            # Si el largo no es el esperado, pregunta; si responde "No", se queda para corregir
            if not largo_correcto(valor) and not messagebox.askyesno(
                "Largo distinto", f"'{valor}' tiene {len(valor)} caracteres y se esperaba {LARGO_ESPERADO}. ¿Guardar así?"
            ):
                return
            destino = copiar_etiquetada(self.pendientes[self.indice], siguiente_numero(), valor)
            self.registrar(destino, valor, "etiquetada")
            self.actualizar_panel()
            self.mostrar()

        def saltar(self) -> None:
            """Marca la imagen como ilegible: no se copia y no se vuelve a mostrar."""
            self.registrar(None, "", "saltada")
            self.mostrar()

        def deshacer(self) -> None:
            """Regresa a la imagen anterior: borra su copia y su fila del registro."""
            if not self.historial:  # si no se ha hecho nada en esta sesión
                messagebox.showinfo("Deshacer", "No hay nada que deshacer en esta sesión.")
                return
            self.indice, destino = self.historial.pop()  # saca lo último que se hizo y regresa a esa imagen
            if destino is not None and destino.exists():  # si se había copiado (no era saltada):
                destino.unlink()  # borra solo la COPIA; el original sigue intacto
            escribir_registro(leer_registro()[:-1])  # [:-1] = todas las filas menos la última
            self.actualizar_panel()
            self.mostrar()

    raiz = tk.Tk()  # crea la ventana
    Etiquetador(raiz)  # le pone el contenido
    raiz.mainloop()  # deja la ventana abierta esperando teclas y clics


def main() -> None:
    comun.consola_utf8()
    # Opciones de la línea de comandos
    parser = argparse.ArgumentParser(description="Etiquetar captchas a mano")
    parser.add_argument("--importar-nombres", action="store_true", help="los originales ya traen el valor en el nombre")
    argumentos = parser.parse_args()

    comun.DIR_ETIQUETADAS.mkdir(parents=True, exist_ok=True)  # crea la carpeta si no existe
    originales = comun.listar_imagenes(comun.DIR_ORIGINALES)
    if not originales:  # si no hay imágenes en 01_originales: avisa y termina
        print(f"No hay imágenes en {comun.DIR_ORIGINALES}\nCopia ahí los captchas originales y vuelve a correr.")
        return

    if argumentos.importar_nombres:  # si se pidió --importar-nombres: importa sin ventana y termina
        importar_nombres()
        return

    # Pendientes = los originales que no están en el registro (ni etiquetados ni saltados)
    tratados = {fila["original"] for fila in leer_registro()}
    pendientes = [ruta for ruta in originales if ruta.name not in tratados]
    print(f"Originales: {len(originales)} | ya tratados: {len(tratados)} | pendientes: {len(pendientes)}")
    if pendientes:  # si queda alguno, abre la ventana
        abrir_ventana(pendientes)
    else:
        print("No quedan imágenes por etiquetar.")


if __name__ == "__main__":  # solo corre al ejecutar este archivo, no al importarlo
    main()
