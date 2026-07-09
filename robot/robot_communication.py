# -*- coding: utf-8 -*-
import socket
import sys

try:
    from naoqi import ALProxy
except ImportError:
    print("Error: importar naoqi fallo. Abre este script en Python 2.7 + NaoQi.")
    sys.exit(1)

IP_ROBOT   = "10.155.222.220" # Direccion IP del Robot. Cambiar.
PORT_ROBOT = 9559

try:
    memory = ALProxy("ALMemory", IP_ROBOT, PORT_ROBOT)
    tts    = ALProxy("ALTextToSpeech", IP_ROBOT, PORT_ROBOT)
    print("Conectado a ALMemory y ALTextToSpeech de NAO.")
except Exception as e:
    print("Falla al conectar a NaoQi: " + str(e))
    sys.exit(1)

# 0.0.0.0 — acepta conexiones desde cualquier IP (robot fisico, localhost, etc.)
TCP_BIND        = "0.0.0.0"
TCP_LEAP        = "127.0.0.1"  # lsc_classifier corre en la misma PC
PORT_DESDE_LEAP = 5010
PORT_HACIA_LEAP = 5011

def enviar_control(mensaje):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(3)
        s.connect((TCP_LEAP, PORT_HACIA_LEAP))
        s.sendall(mensaje.encode("utf-8"))
        s.close()
        print("-> Control enviado al clasificador: " + mensaje)
    except Exception as e:
        print("Error enviando control: " + str(e))

try:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((TCP_BIND, PORT_DESDE_LEAP))  # escucha en todas las interfaces
    server.listen(5)
    print("Servidor TCP escuchando en 0.0.0.0:" + str(PORT_DESDE_LEAP))
except Exception as e:
    print("Error al abrir puerto TCP: " + str(e))
    sys.exit(1)

print("")
print("== comunicacion_robot_auto.py listo ==")
print("   Esperando gestos en puerto " + str(PORT_DESDE_LEAP))
print("")

while True:
    try:
        conn, addr = server.accept()
        data = conn.recv(1024)
        if data:
            mensaje = str(data.strip()).lower()
            print("-> Recibido de " + str(addr) + ": '" + mensaje + "'")

            if mensaje.startswith("gesto:"):
                gesto = mensaje.split(":", 1)[1].strip()
                memory.raiseEvent("VSCode/Gesto", gesto)
                print("   -> ALMemory VSCode/Gesto = '" + gesto + "'")

            elif mensaje == "timeout":
                memory.raiseEvent("VSCode/Gesto", "timeout")
                print("   -> ALMemory VSCode/Gesto = 'timeout'")

            else:
                memory.raiseEvent("VSCode/Gesto", mensaje)
                print("   -> ALMemory VSCode/Gesto = '" + mensaje + "'")

        conn.close()
    except KeyboardInterrupt:
        print("\nCerrando servidor...")
        break
    except Exception as e:
        print("Excepcion: " + str(e))

server.close()
