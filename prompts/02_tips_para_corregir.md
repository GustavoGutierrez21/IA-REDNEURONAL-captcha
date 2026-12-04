# Tips y prompts para ir corrigiendo

Después del prompt de inicio, la limpieza se mejora en rondas cortas: ves la hoja de muestra,
describes UN problema concreto y pides que lo corrija. Estos son los problemas más comunes y
cómo pedirlo.

## Reglas de oro

1. **Un problema por mensaje.** "Arregla todo" da cambios grandes que rompen lo que ya servía.
2. **Señala imágenes concretas** por su nombre: `0042 Hk3p9.png`. La IA puede abrirlas y comparar.
3. **Di qué ves, no cómo arreglarlo** (a menos que lo sepas): "la línea sigue cruzando la H" es
   mejor que "sube la apertura a 4".
4. **Pide que no rompa lo anterior:** "sin que las letras delgadas como la l o la i se borren".
5. **Revisa varias imágenes, no solo una.** Cambia `SEMILLA_MUESTRA` en `03_limpiar.py` para ver
   otra tanda en la hoja de muestra, o sube `MUESTRAS`.
6. **Guarda versiones que funcionaron** (con git: `git commit -am "limpieza v2"`), así puedes
   regresar si una ronda empeora todo.
7. **La meta es la red, no la foto.** Si la limpieza ya se ve "bastante bien", entrena (paso 4) y
   mira qué falla en `05_predecir.py`. Puede que el problema que te preocupa no afecte.

## Problemas frecuentes y qué escribir

**Siguen quedando líneas que cruzan las letras**
```text
En 0012 y 0087 la línea delgada que cruza el captcha sigue apareciendo sobre las letras.
Quítala sin borrar los trazos de las letras. Si la línea es del mismo grosor que las letras,
prueba detectarla como un camino largo de izquierda a derecha (por ejemplo con programación
dinámica o Hough) y borrar solo ese camino, reparando después los cortes en las letras.
```

**Las letras quedan rotas o con huecos**
```text
Después de quitar las líneas, las letras quedan partidas donde la línea las cruzaba (ver 0031, 0102).
Repara esos cortes: por ejemplo con un cierre morfológico solo en la zona donde estaba la línea,
o rellenando píxeles que tengan tinta arriba y abajo a poca distancia.
```

**Las letras quedan muy delgadas o se pierden letras finas (i, l, 1, j)**
```text
La apertura está borrando las letras delgadas: en 0045 desaparece la "l" y en 0078 el punto
de la "i". Ajusta para conservarlas aunque quede un poco más de ruido.
```

**Queda ruido (puntos, manchitas, restos del fondo)**
```text
Quedan manchas pequeñas sueltas alrededor de las letras (0009, 0150). Bórralas por tamaño, pero
sin borrar el punto de la i ni de la j (es una mancha chica justo encima de otra más grande).
```

**El fondo es un degradado y media imagen queda negra**

Antes de pedir nada, prueba tú: en `PARAMETROS` pon `"ADAPTATIVO": 31` (umbral por zonas en
lugar de uno solo para toda la imagen). Si el texto queda hueco o se cuela fondo, ajusta
`ADAPTATIVO` (más grande = zonas más grandes) y `ADAPTATIVO_C` (más alto = menos ruido).

**El fondo tiene color/textura y el umbral automático falla**
```text
En los captchas con fondo oscuro (0066, 0120) el umbral automático deja todo negro.
Usa el color en vez de solo el brillo: las letras son [saturadas / de un color] y el fondo [gris].
Por ejemplo trabaja en HSV y quédate con lo que tenga saturación alta.
```

**Cada letra es de un color distinto y la línea es del color de una letra**
```text
Las letras son de colores distintos y la línea es de alguno de esos colores. Separa la tinta por
grupos de color (tono), limpia cada grupo por su lado (así la línea de otro color no se pega a la
letra) y al final júntalos.
```

**Letras pegadas entre sí**
```text
En 0023 la "r" y la "n" quedan pegadas. No hace falta separarlas (la red CTC lee el texto
completo), pero revisa que la limpieza no esté engordando las letras de más (dilatación/cierre).
```

**Bordes, marcos o partes fijas de la imagen**
```text
Todas las imágenes traen un marco de 2 px gris y una franja blanca a la derecha. Recórtalos con
RECORTE en PARAMETROS.
```

**El % de "tantas manchas como caracteres" es bajo**
```text
Corrí python 03_limpiar.py y solo el 45% queda con tantas manchas como caracteres. Revisa
resultados/03_limpieza.txt, abre 5 de las que fallan y dime qué patrón tienen en común antes
de cambiar nada.
```

**Una ronda empeoró todo**
```text
El último cambio empeoró las imágenes 0012 y 0040 que antes estaban bien. Regresa a la versión
anterior de [ese paso] y busca otra forma de resolver [el problema].
```

## Prompts útiles para las otras etapas

**Antes de etiquetar: entender el captcha**
```text
Mira 10 captchas de datos/01_originales y dime: cuántos caracteres parecen tener, si usan
mayúsculas, minúsculas o ambas, qué caracteres podrían confundirse (0/O, 1/l/I, 5/S) y qué
ruido traen. Sugiere los valores de LARGO_ESPERADO y CONVERTIR para 01_etiquetar.py.
```

**Después de 02_analizar.py**
```text
Este es mi resultados/02_analisis.txt. ¿Tengo suficientes ejemplos de cada carácter para
entrenar? ¿Qué caracteres debo buscar y etiquetar más?
```

**Después de entrenar (04/05)**
```text
Este es el resultado de 05_predecir.py: [pega el resumen y la lista de confusiones].
La red confunde sobre todo [g->q, 1->l]. ¿Es problema de la limpieza, de etiquetas mal
escritas o de pocos ejemplos? Abre las imágenes que falló y revisa si la etiqueta es correcta.
```

**La red no aprende (la pérdida no baja después de muchas épocas)**
```text
Corrí 04_entrenar.py y después de [N] épocas la pérdida de validación sigue en [valor] y no
acierta ningún captcha completo. Revisa resultados/04_curvas.png y 04_historial.csv y sugiere
qué cambiar (ritmo de aprendizaje, BATCH, tamaño de entrada, aumento de datos) sin cambiar la
arquitectura general.
```

**Sobreajuste (entrenamiento casi 100% pero validación/prueba bajas)**
```text
En entrenamiento acierta 99% pero en prueba solo 60%. ¿Es sobreajuste? ¿Conviene más aumento
de datos, más dropout o etiquetar más imágenes?
```

**Revisar etiquetas mal escritas**
```text
Estas imágenes de la prueba fallaron con confianza alta: [lista]. Ábrelas y dime si la red tiene
razón y la etiqueta (el nombre del archivo) está mal escrita.
```
