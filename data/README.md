# Datos

Esta carpeta no contiene los datos crudos de captura.

## Formato

Cada muestra capturada con `paper.ipynb` (celda de recolección) es una secuencia de vectores de 26 características por mano (52 por las dos manos), uno por frame, guardada como JSON:

```
[participante]/[gesto]/muestra_[n].json
```

Cada archivo contiene una lista de listas, donde cada elemento interno es el vector `X_t` descrito en la Sección 2.1 del paper:

```
[D1..D5, theta1..theta5, H1..H5, DD1..DD4, Theta1..Theta4, x, y, z]
```

## Cómo recolectar los datos

1. Conectar el Leap Motion Controller.
2. Abrir `notebooks/paper.ipynb`.
3. Definir `ACTIVE_BLOCK` con el bloque que se va a capturar (`b1`–`b4`).
4. Correr la celda de `GestureDataCollector` y seguir las instrucciones en pantalla para cada seña.
