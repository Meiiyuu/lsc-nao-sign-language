# LSC Sign Tutor — Aprendizaje de Lengua de Señas Colombiana con NAO

Sistema que combina un Leap Motion Controller, una red neuronal recurrente bidireccional (BRNN) y un robot NAO para enseñar señas del Lenguaje de Señas Colombiano (LSC) mediante actividades interactivas con retroalimentación en tiempo real.

El robot guía al usuario a través de historias, juegos de repetición y actividades contrarreloj. El usuario hace la seña frente al Leap Motion, el sistema la clasifica en vivo y el NAO reacciona según si la seña fue correcta o no.

## Arquitectura del pipeline

```
 Leap Motion Controller
        │  (frames de la mano: posición, orientación, dedos)
        ▼
 lsc_clasificador_2b.py  (Python 3)
   - extrae 26 features/mano (52 para dos manos)
   - detecta inicio/fin del gesto (Algoritmo 1 del paper)
   - clasifica con la BRNN entrenada (modelo del bloque activo)
        │  TCP  "GESTO:<seña>"
        ▼
 comunicacion_robot_auto.py  (Python 2 + NAOqi)
   - recibe el gesto por TCP
   - lo publica en ALMemory como evento "VSCode/Gesto"
        │  ALMemory
        ▼
 Choregraphe (proyecto en el NAO)
   - los Python Box reaccionan al evento y ejecutan la actividad
   - puede enviar comandos de vuelta (bloque, ready, stop) al puerto 5011
```

El modelo de clasificación está basado en:
> Yang, Chen & Zhu. *Dynamic Hand Gesture Recognition Based on a Leap Motion Controller and Two-Layer Bidirectional Recurrent Neural Network*. Sensors, 20(2106), 2020.

## Estructura del repositorio

```
lsc-nao-sign-language/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements_lsc.txt
│
├── notebooks/
│   └── paper.ipynb                  # extracción de features, entrenamiento y evaluación de la BRNN
│
├── leap_motion/
│   └── lsc_clasificador_2b.py       # clasificación en vivo + envío de gestos por TCP
│
├── robot/
│   ├── comunicacion_robot_auto.py   # puente TCP <-> ALMemory del NAO
│   └── choreographe/
│       ├── choreographe_boxes.ipynb # documentación de los Python Box embebidos en el proyecto
│       └── proyecto_choregraphe/    # proyecto .pml/.xar exportado de Choregraphe (ambas versiones)
│
├── models/                          # modelos entrenados por bloque
│   ├── modelo_brnn_b1.pth
│   ├── scaler_b1.pkl
│   ├── modelo_brnn_b2.pth
│   ├── scaler_b2.pkl
│   └── ...
│
└── data/
    └── README.md                    # describe el formato de los datos, no los datos crudos
```

## Las 10 señas

| Bloque | Señas |
|---|---|
| b1 | hola, mucho gusto, porfavor, gracias, permiso |
| b2 | como estas, bien, mal, feliz, triste |
| b3 | repetir, no entiendo, no, si, perdon |
| b4 | comer, bano, agua, donde, necesitar |

Cada versión de la actividad en Choregraphe usa dos de estos bloques:

- **Versión 1**: bloques b1 y b3 — historia + llenar espacios + contrarreloj.
- **Versión 2**: bloques b4 y b2 — historia + antónimos + contrarreloj.

## Requisitos

Este proyecto usa **dos entornos distintos** porque NAOqi solo soporta Python 2.7:

**Entorno 1 — Entrenamiento y clasificación en vivo (Python 3.8+)**
Usado por `notebooks/paper.ipynb` y `leap_motion/lsc_clasificador_2b.py`.
Instalar con:
```bash
pip install -r requirements_lsc.txt
```
Además necesitas el SDK de Ultraleap/Leap Motion (Gemini) instalado y corriendo, y el dispositivo Leap Motion conectado.

**Entorno 2 — Comunicación con el robot (Python 2.7 + NAOqi)**
Usado por `robot/comunicacion_robot_auto.py`.
Requiere el SDK de NAOqi (`naoqi`), que es propietario de SoftBank Robotics/Aldebaran y se descarga con licencia académica desde su portal de desarrolladores. No se incluye en este repositorio.

## Cómo ejecutar el sistema completo

1. **Entrenar (o cargar) los modelos**: corre `notebooks/paper.ipynb` por cada bloque (`b1`–`b4`), cambiando `ACTIVE_BLOCK`. Esto genera `modelo_brnn_bX.pth` y `scaler_bX.pkl` en `models/`.
2. **Cargar el proyecto en Choregraphe** desde `robot/choreographe/proyecto_choregraphe/` y conectarlo al NAO (o al simulador).
3. **Correr el puente TCP↔ALMemory** en la PC conectada al robot:
   ```bash
   python comunicacion_robot_auto.py
   ```
   (ajusta `IP_ROBOT` a la IP de tu NAO)
4. **Correr el clasificador en vivo** con el Leap Motion conectado:
   ```bash
   python lsc_clasificador_2b.py
   ```
   Selecciona la versión (1 o 2) cuando se te pida.
5. Iniciar la actividad desde Choregraphe en el NAO.

## Datos y modelos

- Los **datos crudos de captura** (secuencias de los participantes) no están en este repositorio porque incluyen identificadores personales. Ver `data/README.md` para el formato y cómo recolectar tus propios datos con la celda de captura de `paper.ipynb`.
- Los **modelos entrenados** (`models/*.pth`, `models/*.pkl`) sí están incluidos para poder correr el clasificador en vivo sin reentrenar.

## Licencia

[Por definir — MIT/CC BY-NC, según corresponda]

## Autoría

Proyecto desarrollado por [tu nombre], Universidad del Rosario.