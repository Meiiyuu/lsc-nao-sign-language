# -*- coding: utf-8 -*-
"""
lsc_classifier.py  —  Python 3 + Leap Motion SDK
===========================================================
Carga los modelos correspondientes a la versión seleccionada,
clasifica gestos en tiempo real con el Leap Motion y envía
el resultado al servidor TCP que corre en comunicacion_robot_auto.py.
"""

import leap
import math
import time
import socket
import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import threading
import sys

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────────────────

TCP_IP   = "127.0.0.1"  
TCP_PORT = 5010          # Debe coincidir con robot_communication.py

MODEL_DIR = "."

# Mapeo completo de etiquetas por bloque
BLOCK_LABELS = {
    "b1": ["hola", "mucho gusto", "porfavor", "gracias", "permiso"],
    "b2": ["como estas", "bien", "mal", "feliz", "triste"],
    "b3": ["repetir", "no entiendo", "no", "si", "perdon"],
    "b4": ["comer", "bano", "agua", "donde", "necesitar"]
}

# Configuración de las versiones disponibles
VERSIONES = {
    "1": {"bloques": ["b1", "b3"], "inicio": "b1"},
    "2": {"bloques": ["b4", "b2"], "inicio": "b4"}  
}

THRESHOLD_ROTATION = 0.0180   # Ajustar
THRESHOLD_VELOCITY = 180.0    # Ajustar

CAPTURE_TIMEOUT = 8.0

# ──────────────────────────────────────────────────────────────────────────────
# ARQUITECTURA DEL MODELO
# ──────────────────────────────────────────────────────────────────────────────

class TwoLayerBRNN(nn.Module):
    def __init__(self, input_size=52, hidden_size=128, num_classes=5, dropout_rate=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm1_fwd = nn.LSTM(input_size,   hidden_size, batch_first=True)
        self.lstm1_bwd = nn.LSTM(input_size,   hidden_size, batch_first=True)
        self.lstm2_fwd = nn.LSTM(hidden_size,  hidden_size, batch_first=True)
        self.lstm2_bwd = nn.LSTM(hidden_size,  hidden_size, batch_first=True)
        self.dropout   = nn.Dropout(p=dropout_rate)
        self.fc_fwd    = nn.Linear(hidden_size, num_classes)
        self.fc_bwd    = nn.Linear(hidden_size, num_classes)

    def forward(self, x, lengths=None):
        h1_fwd, _    = self.lstm1_fwd(x)
        x_rev        = torch.flip(x, dims=[1])
        h1_bwd_r, _  = self.lstm1_bwd(x_rev)
        h1_bwd       = torch.flip(h1_bwd_r, dims=[1])
        h1           = self.dropout(h1_fwd + h1_bwd)

        h2_fwd, _    = self.lstm2_fwd(h1)
        h2_rev       = torch.flip(h1, dims=[1])
        h2_bwd_r, _  = self.lstm2_bwd(h2_rev)
        h2_bwd       = torch.flip(h2_bwd_r, dims=[1])

        sum_fwd = h2_fwd.sum(dim=1)
        sum_bwd = h2_bwd.sum(dim=1)
        logits  = self.fc_fwd(sum_fwd) + self.fc_bwd(sum_bwd)
        return logits

# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES DE EXTRACCIÓN DE FEATURES
# ──────────────────────────────────────────────────────────────────────────────

def _dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def _mag(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def _sub(v1, v2):
    return [v1[0]-v2[0], v1[1]-v2[1], v1[2]-v2[2]]

def _smul(s, v):
    return [s*v[0], s*v[1], s*v[2]]

def _angle(v1, v2):
    m1, m2 = _mag(v1), _mag(v2)
    if m1 == 0 or m2 == 0:
        return 0.0
    val = max(-1.0, min(1.0, _dot(v1, v2) / (m1 * m2)))
    return math.acos(val)

def extraer_features_paper(hand):
    palm_pos = hand.palm.position
    C = [palm_pos.x, palm_pos.y, palm_pos.z]
    N_leap = hand.palm.normal
    N = [N_leap.x, N_leap.y, N_leap.z]

    fingertips = []
    for i in range(5):
        tip = hand.digits[i].distal.next_joint
        fingertips.append([tip.x, tip.y, tip.z])

    D, theta, H, v = [], [], [], []
    for i in range(5):
        v_i = _sub(fingertips[i], C)
        v.append(v_i)
        D.append(_mag(v_i))
        Hi_scalar = _dot(v_i, N)
        H.append(Hi_scalar)
        h_vec = _smul(Hi_scalar, N)
        v_pi  = _sub(v_i, h_vec)
        theta.append(_angle(v_pi, v_i))

    DD, Theta = [], []
    for i in range(4):
        DD.append(_mag(_sub(fingertips[i+1], fingertips[i])))
        Theta.append(_angle(v[i], v[i+1]))

    return D + theta + H + DD + Theta + C   # 26 features

EMPTY_HAND = [0.0] * 26

def extraer_features_2manos(hands):
    left_f  = EMPTY_HAND.copy()
    right_f = EMPTY_HAND.copy()

    if not hands:
        return left_f + right_f

    for hand in hands:
        is_left = False
        if hasattr(hand, 'type'):
            if hand.type == leap.HandType.Left or hand.type.value == 0:
                is_left = True
        elif getattr(hand, 'is_left', False):
            is_left = True

        feats = extraer_features_paper(hand)

        if is_left:
            left_f = feats
        else:
            right_f = feats

    return left_f + right_f   # 52 features

def algoritmo1(hand, last_rot, last_tips):
    cur_rot = [hand.palm.orientation.x,
               hand.palm.orientation.y,
               hand.palm.orientation.z]
    rot_mag = 0.0
    if last_rot is not None:
        dr = [cur_rot[i] - last_rot[i] for i in range(3)]
        rot_mag = math.sqrt(sum(x**2 for x in dr))

    if last_tips is None:
        last_tips = [None] * 5
    max_vel = 0.0
    new_tips = []
    for i in range(5):
        tip = hand.digits[i].distal.next_joint
        cur_pos = [tip.x, tip.y, tip.z]
        if last_tips[i] is not None:
            d = math.sqrt(sum((cur_pos[j]-last_tips[i][j])**2 for j in range(3)))
            vel = d / 0.05
            if vel < 1000:
                max_vel = max(max_vel, vel)
        new_tips.append(cur_pos)

    en_movimiento = (rot_mag > THRESHOLD_ROTATION or max_vel > THRESHOLD_VELOCITY)
    return en_movimiento, cur_rot, new_tips

# ──────────────────────────────────────────────────────────────────────────────
# CARGA DE MODELOS
# ──────────────────────────────────────────────────────────────────────────────

def cargar_modelo(block_id):
    labels = BLOCK_LABELS[block_id]
    model_path  = os.path.join(MODEL_DIR, f"modelo_brnn_{block_id}.pth")
    scaler_path = os.path.join(MODEL_DIR, f"scaler_{block_id}.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró {model_path}.")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"No se encontró {scaler_path}.")

    checkpoint = torch.load(model_path, map_location="cpu")

    hidden_size  = checkpoint.get("hidden_size",  128)
    num_classes  = checkpoint.get("num_classes",  len(labels))
    dropout_rate = checkpoint.get("dropout_rate", 0.3)

    if "gesture_labels" in checkpoint:
        labels = checkpoint["gesture_labels"]

    model = TwoLayerBRNN(input_size=52, hidden_size=hidden_size,
                         num_classes=num_classes, dropout_rate=dropout_rate)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    print(f" Modelo {block_id} cargado exitosamente. Gestos: {labels}")
    return model, scaler, labels

# ──────────────────────────────────────────────────────────────────────────────
# LISTENER DE LEAP MOTION
# ──────────────────────────────────────────────────────────────────────────────

class ClasificadorLSC(leap.Listener):
    def __init__(self):
        super().__init__()
        self.model   = None
        self.scaler  = None
        self.labels  = []
        self._modo_continuo = False

        self._capturando    = False
        self._collecting    = False
        self._current_seq   = []
        self._last_rot      = None
        self._last_tips     = None
        self._idle_frames   = 0
        self._MIN_FRAMES    = 5
        self._MAX_IDLE      = 15
        self._resultado_listo = threading.Event()

        self.ultimo_gesto     = None
        self.ultima_confianza = 0.0

    def cambiar_bloque(self, model, scaler, labels):
        self.model  = model
        self.scaler = scaler
        self.labels = labels
        self.ultimo_gesto = None

    def iniciar_captura(self):
        self._current_seq   = []
        self._collecting    = False
        self._idle_frames   = 0
        self._last_rot      = None
        self._last_tips     = None
        self.ultimo_gesto   = None
        self._capturando    = True
        self._modo_continuo = True

        print("Captura continua iniciada")

    def detener_captura(self):
        self._capturando = False
        self._modo_continuo = False
        self._collecting = False
        self._current_seq = []

        print("Captura detenida")
    def on_tracking_event(self, event):
        if not self._capturando or self.model is None:
            return

        hands = event.hands
        if len(hands) == 0:
            if self._collecting and len(self._current_seq) >= self._MIN_FRAMES:
                self._clasificar()
            self._collecting  = False
            self._last_rot    = None
            self._last_tips   = None
            self._idle_frames = 0
            return

        hand = hands[0]
        en_mov, self._last_rot, self._last_tips = algoritmo1(
            hand, self._last_rot, self._last_tips)

        if en_mov:
            if not self._collecting:
                self._collecting  = True
                self._current_seq = []
            self._idle_frames = 0
            try:
                self._current_seq.append(extraer_features_2manos(hands))
            except Exception:
                pass
        else:
            if self._collecting:
                self._idle_frames += 1
                try:
                    self._current_seq.append(extraer_features_2manos(hands))
                except Exception:
                    pass
                if self._idle_frames >= self._MAX_IDLE:
                    if len(self._current_seq) >= self._MIN_FRAMES:
                        self._clasificar()
                    self._collecting  = False
                    self._current_seq = []
                    self._idle_frames = 0

    def _clasificar(self):
        seq = np.array(self._current_seq, dtype=np.float32)
        seq_norm = self.scaler.transform(seq)

        x = torch.tensor(seq_norm, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(x)
            probs  = torch.softmax(logits, dim=1).squeeze(0).numpy()
            pred   = probs.argmax()

        self.ultimo_gesto     = self.labels[pred]
        self.ultima_confianza = float(probs[pred]) * 100

        print(f"  → Gesto detectado: '{self.ultimo_gesto}' ({self.ultima_confianza:.1f}%)")

        enviar_a_robot(f"GESTO:{self.ultimo_gesto}")

        # limpiar para permitir otro intento
        self._current_seq = []

# ──────────────────────────────────────────────────────────────────────────────
# COMUNICACIÓN TCP CON comunicacion_robot_auto.py
# ──────────────────────────────────────────────────────────────────────────────

def enviar_a_robot(mensaje):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(3)
        s.connect((TCP_IP, TCP_PORT))
        s.sendall(mensaje.encode("utf-8"))
        s.close()
        print(f"  [TCP → Robot] '{mensaje}'")
    except Exception as e:
        print(f"  [TCP ERROR] {e}")

# ──────────────────────────────────────────────────────────────────────────────
# SERVIDOR TCP
# ──────────────────────────────────────────────────────────────────────────────

class ServidorDesdeChoregraphe(threading.Thread):
    PORT_ENTRADA = 5011

    def __init__(self):
        super().__init__(daemon=True)
        self.cola = []
        self._lock = threading.Lock()

    def run(self):
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", self.PORT_ENTRADA))
            srv.listen(5)
            print(f"[ServidorDesdeChoregraphe] Escuchando comandos en puerto {self.PORT_ENTRADA}")
            while True:
                conn, _ = srv.accept()
                data = conn.recv(1024)
                if data:
                    msg = data.decode("utf-8").strip()
                    with self._lock:
                        self.cola.append(msg)
                    conn.close()
        except Exception as e:
            print(f"[ServidorDesdeChoregraphe ERROR] {e}")

    def leer(self):
        with self._lock:
            msgs = list(self.cola)
            self.cola.clear()
        return msgs

# ──────────────────────────────────────────────────────────────────────────────
# BUCLE PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  LSC CLASIFICADOR INTEGRADO — Modo Dual Actividades")
    print("=" * 60)

    # 1. Cargar todos los modelos al inicio para el intercambio en caliente
    modelos = {}
    for block_id in ["b1", "b2", "b3", "b4"]:
        try:
            modelos[block_id] = cargar_modelo(block_id)
        except FileNotFoundError as e:
            print(e)

    if not modelos:
        print("No se cargó ningún modelo disponible.")
        return

    # 2. SELECCIÓN DE VERSIÓN (Restaurada)
    print("\n" + "-"*40)
    print(" VERSIONES DISPONIBLES:")
    print("  [1] Actividades con Bloques 1 y 3")
    print("  [2] Actividades con Bloques 4 y 2")
    print("-"*40)
    
    version_elegida = ""
    while version_elegida not in VERSIONES:
        if sys.version_info[0] < 3:
            version_elegida = raw_input("Seleccione la versión (1 o 2): ").strip()
        else:
            version_elegida = input("Seleccione la versión (1 o 2): ").strip()
        
        if version_elegida not in VERSIONES:
            print("Versión inválida. Intente de nuevo.")

    # Configurar el orden secuencial y el bloque de inicio según la versión elegida
    bloques_de_version = VERSIONES[version_elegida]["bloques"]
    bloque_actual = VERSIONES[version_elegida]["inicio"]
    
    print(f"\nVersión {version_elegida} seleccionada.")
    print(f" Bloques asignados a esta versión: {bloques_de_version}")
    print(f" Iniciando en el bloque: {bloque_actual.upper()}")

    # 3. Inicializar componentes
    clasificador = ClasificadorLSC()
    connection   = leap.Connection()
    connection.add_listener(clasificador)

    servidor_entrada = ServidorDesdeChoregraphe()
    servidor_entrada.start()

    # Cargar el bloque inicial de la versión en el clasificador
    if bloque_actual in modelos:
        m, s, l = modelos[bloque_actual]
        clasificador.cambiar_bloque(m, s, l)
    else:
        print(f" Error crítico: El bloque de inicio {bloque_actual} no está cargado.")
        return

    with connection.open():
        connection.set_tracking_mode(leap.TrackingMode.Desktop)
        time.sleep(1)
        print(f"\n Clasificador listo [Versión {version_elegida}] escuchando en puerto 5011...\n")

        try:
            while True:
                mensajes = servidor_entrada.leer()
                for msg in mensajes:
                    msg_lower = msg.strip().lower()

                    # CASO A: Mensaje de "BLOQUE:X" (Enviado por la actividad Llenar el espacio)
                    if msg_lower.startswith("bloque:"):
                        n = msg_lower.split(":")[1].strip()
                        nuevo_bloque = f"b{n}"
                        
                        # Validar si el bloque solicitado pertenece a la versión actual
                        if nuevo_bloque in bloques_de_version:
                            if nuevo_bloque in modelos:
                                bloque_actual = nuevo_bloque
                                m, s, l = modelos[bloque_actual]
                                clasificador.cambiar_bloque(m, s, l)
                                print(f"  [CONMUTACIÓN] Bloque cambiado a {bloque_actual.upper()} por comando directo.")
                            else:
                                print(f"  [ERROR] Modelo {nuevo_bloque} no cargado en memoria.")
                        else:
                            print(f"  [ADVERTENCIA] El bloque {nuevo_bloque.upper()} no pertenece a la Versión {version_elegida}.")

                    # CASO B: Mensaje de "SIGUIENTE_BLOQUE" (Enviado al final de la Historia)
                    elif msg_lower in ["siguiente_bloque", "sig_bloque", "siguiente"]:
                        print(f"  [AVANCE AUTOMÁTICO] Recibida señal de fin de actividad.")
                        
                        # Avanza respetando estrictamente el orden de la versión seleccionada
                        if bloque_actual in bloques_de_version:
                            idx = bloques_de_version.index(bloque_actual)
                            if idx + 1 < len(bloques_de_version):
                                bloque_actual = bloques_de_version[idx + 1]
                                m, s, l = modelos[bloque_actual]
                                clasificador.cambiar_bloque(m, s, l)
                                print(f"  [AVANCE] Movido secuencialmente a {bloque_actual.upper()}: {l}")
                            else:
                                print(f"  [FIN] Ya estás en el último bloque asignado a la Versión {version_elegida} ({bloque_actual.upper()}).")

                    # CASO C: Captura estándar de señas
                    elif msg_lower == "ready":
                        print(f"  [READY] Iniciando captura continua ({bloque_actual.upper()})")
                        clasificador.iniciar_captura()

                    elif msg_lower == "stop":
                        print("  [STOP] Finalizando ronda")
                        clasificador.detener_captura()

                time.sleep(0.05)

        except KeyboardInterrupt:
            print("\n Cerrando clasificador.")

if __name__ == "__main__":
    main()