# Prompt de inicio: adaptar la limpieza a TU captcha

Úsalo cuando ya tengas imágenes etiquetadas (paso 1) y quieras que una IA (Claude Code, Claude,
ChatGPT, etc.) adapte la función `limpiar()` de `03_limpiar.py` a tu captcha.

## Antes de pedirlo

1. Corre `python 03_limpiar.py --muestra` para tener la hoja `resultados/03_muestra_limpieza.png`.
2. Elige de 5 a 10 captchas ORIGINALES representativos: uno "fácil", uno con muchas líneas,
   uno con letras pegadas, uno con colores raros, etc.
3. Si usas Claude Code dentro de esta carpeta, la IA puede abrir las imágenes ella misma:
   solo dale las rutas. Si usas un chat, adjunta las imágenes y pega el contenido de `03_limpiar.py`.

## Prompt (copia, rellena lo que está entre [corchetes] y pega)

```text
Estoy entrenando una red neuronal (CNN + BiLSTM + CTC) para leer un captcha. Necesito que
adaptes la limpieza de imágenes del archivo 03_limpiar.py.

OBJETIVO DE LA LIMPIEZA
Dejar SOLO los caracteres en negro sobre fondo blanco: sin líneas, sin puntos, sin marcas de agua
y sin fondo, conservando la forma completa de cada carácter (que no se rompan ni se adelgacen de más).

CÓMO ES MI CAPTCHA
- Tamaño: [ej. 200x60 px] (sale en resultados/02_analisis.txt)
- Caracteres: [ej. 5 o 6, mayúsculas, minúsculas y dígitos] (sale en resultados/02_analisis.txt)
- Color del texto: [ej. cada letra de un color distinto / todo negro / gris]
- Fondo: [ej. blanco liso / gris con remolinos / degradado / textura]
- Ruido: [ej. 2 o 3 líneas de 1 px del mismo color que las letras que cruzan todo el captcha,
  puntitos de colores, una curva gruesa que atraviesa las letras]
- Lo que más me preocupa: [ej. la línea tiene el mismo grosor que las letras / las letras se tocan]

IMÁGENES DE EJEMPLO
[rutas como datos/02_etiquetadas/0001 aB3x9.png, o las adjunto]
El nombre trae el texto correcto, así puedes comprobar qué caracteres deben quedar.

REGLAS
1. Modifica SOLO la función limpiar() y el diccionario PARAMETROS de 03_limpiar.py.
   No cambies su firma: recibe una imagen PIL original y devuelve una imagen PIL modo "L"
   con texto negro (0) y fondo blanco (255). 05_predecir.py la usa igual en producción.
2. Puedes usar numpy, opencv (cv2) y Pillow, que ya están en requirements.txt. Nada más.
3. Cada valor ajustable va en PARAMETROS con un comentario de qué hace y qué pasa si lo subo o bajo.
4. Comenta cada paso de la limpieza en español explicando POR QUÉ funciona (es para una capacitación).
5. La solución debe servir para TODAS las imágenes, no solo para las de ejemplo: no metas
   coordenadas ni casos especiales de una imagen en particular.
6. Al terminar corre `python 03_limpiar.py --muestra`, revisa la hoja
   resultados/03_muestra_limpieza.png y dime qué quedó bien y qué falta.

Primero describe lo que ves en las imágenes y qué método propones (umbral por color, apertura,
detección de líneas, etc.) y después haz el cambio.
```

## Qué esperar

- Casi nunca queda perfecto a la primera. Es normal hacer de 3 a 10 rondas de corrección.
  Los tips para esas rondas están en `02_tips_para_corregir.md`.
- No hace falta la perfección: la red tolera algo de ruido. Busca que en la mayoría de las
  imágenes cada carácter se lea claramente a simple vista.
- Cuando la hoja de muestra se vea bien, corre `python 03_limpiar.py` (sin `--muestra`) para
  limpiar todas y revisa el % de "tantas manchas como caracteres" del final.
