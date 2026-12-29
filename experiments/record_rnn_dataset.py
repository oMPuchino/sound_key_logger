import os
import sys
import glob
import time
import random
import threading
import numpy as np
import tkinter as tk
from tkinter import font
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

# ==========================================
# CONFIGURACIÓN DEL DATASET
# ==========================================
SAMPLE_RATE = 44100
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DATA_DIR  # noqa: E402
DIRECTORIO_DATASET = os.path.join(DATA_DIR, "dataset_rnn")
VOCALES = "aeiou"
CONSONANTES = "bcdfghjklmnñpqrstvwxyz"

class GeneradorDatasetGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratorio Acústico RNN - Control de Integridad")
        self.root.geometry("650x550")
        self.root.configure(bg="#0b0f19")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.is_running = False
        self.hilo_grabacion = None
        self.id_actual = self.obtener_siguiente_id()
        
        # Variables de control del teclado y audio
        self.palabra_objetivo = ""
        self.teclas_pulsadas = ""
        self.frames_audio = []
        self.evento_tecleo_completado = threading.Event()
        self.listener_teclado = None

        self.setup_ui()

    def obtener_siguiente_id(self):
        if not os.path.exists(DIRECTORIO_DATASET):
            os.makedirs(DIRECTORIO_DATASET)
            return 1
        archivos = glob.glob(os.path.join(DIRECTORIO_DATASET, "*.wav"))
        if not archivos: return 1
        ids = [int(os.path.basename(a).split('_')[0]) for a in archivos if '_' in os.path.basename(a)]
        return max(ids) + 1 if ids else 1

    def generar_pseudopalabra(self):
        longitud = random.randint(4, 8)
        if random.random() < 0.15:
            return "".join(random.choice(VOCALES + CONSONANTES) for _ in range(longitud))
        palabra = ""
        turno_vocal = random.choice([True, False])
        for _ in range(longitud):
            palabra += random.choice(VOCALES) if turno_vocal else random.choice(CONSONANTES)
            turno_vocal = not turno_vocal
        return palabra

    def setup_ui(self):
        fuente_titulo = font.Font(family="Courier New", size=14, weight="bold")
        fuente_palabra = font.Font(family="Courier New", size=40, weight="bold")
        fuente_estado = font.Font(family="Courier New", size=14)

        tk.Label(self.root, text="[ OBJETIVO A TECLEAR ]", bg="#0b0f19", fg="#718096", font=fuente_titulo).pack(pady=(20, 0))
        self.lbl_palabra = tk.Label(self.root, text="---", bg="#0b0f19", fg="#ecc94b", font=fuente_palabra)
        self.lbl_palabra.pack(pady=5)

        tk.Label(self.root, text="[ LO QUE ESCUCHA EL SISTEMA ]", bg="#0b0f19", fg="#718096", font=fuente_titulo).pack(pady=(20, 0))
        self.lbl_escrito = tk.Label(self.root, text="", bg="#1a202c", fg="#a0aec0", font=fuente_palabra, width=15, relief=tk.SUNKEN, bd=0)
        self.lbl_escrito.pack(pady=5)

        self.lbl_estado = tk.Label(self.root, text="SISTEMA ARMADO. Esperando inicio.", bg="#0b0f19", fg="#a0aec0", font=fuente_estado)
        self.lbl_estado.pack(pady=20)

        self.lbl_contador = tk.Label(self.root, text=f"Audios válidos hoy: 0 | Siguiente ID: {self.id_actual:05d}", bg="#0b0f19", fg="#718096")
        self.lbl_contador.pack(pady=5)

        self.btn_toggle = tk.Button(self.root, text="▶ INICIAR CAPTURA", bg="#3182ce", fg="white", font=fuente_titulo, command=self.toggle_grabacion, width=25, relief=tk.FLAT)
        self.btn_toggle.pack(pady=20)

    # --- MOTOR DE AUDIO ---
    def audio_callback(self, indata, frames, time_info, status):
        """Guarda el audio en el buffer continuamente mientras esté activo"""
        self.frames_audio.append(indata.copy())

    # --- MOTOR DE TECLADO ---
    def on_key_press(self, key):
        """Intercepta las teclas y cuenta los golpes"""
        try:
            # Solo capturamos letras (ignoramos Shift, Ctrl, etc.)
            if hasattr(key, 'char') and key.char is not None:
                letra = key.char.lower()
                if letra.isalpha():
                    self.teclas_pulsadas += letra
                    # Actualizar la pantalla
                    self.root.after(0, lambda: self.lbl_escrito.config(text=self.teclas_pulsadas.upper()))
                    
                    # Si hemos llegado al número exacto de teclas de la palabra objetivo
                    if len(self.teclas_pulsadas) >= len(self.palabra_objetivo):
                        self.evento_tecleo_completado.set() # Despierta al hilo principal
        except Exception:
            pass

    def toggle_grabacion(self):
        if self.is_running:
            self.is_running = False
            self.btn_toggle.config(text="⏳ DETENIENDO...", bg="#e53e3e", state=tk.DISABLED)
            if self.evento_tecleo_completado:
                self.evento_tecleo_completado.set() # Para desenquistar el hilo si estaba esperando
        else:
            self.is_running = True
            self.btn_toggle.config(text="⏸ PAUSAR (Descansar)", bg="#e53e3e")
            self.hilo_grabacion = threading.Thread(target=self.ciclo_grabacion, daemon=True)
            self.hilo_grabacion.start()

    def ciclo_grabacion(self):
        muestras_sesion = 0
        
        while self.is_running:
            self.palabra_objetivo = self.generar_pseudopalabra()
            self.teclas_pulsadas = ""
            self.frames_audio = []
            self.evento_tecleo_completado.clear()
            
            # Preparar UI
            self.root.after(0, lambda p=self.palabra_objetivo: self.lbl_palabra.config(text=p.upper(), fg="#ecc94b"))
            self.root.after(0, lambda: self.lbl_escrito.config(text="", fg="#a0aec0"))
            self.root.after(0, lambda: self.lbl_estado.config(text="Memoriza la palabra...", fg="#a0aec0"))
            time.sleep(1.0) 

            if not self.is_running: break

            self.root.after(0, lambda: self.lbl_estado.config(text="🔴 GRABANDO... ¡Escribe!", fg="#fc8181"))
            
            # 1. Abrimos el micro (se queda escuchando en segundo plano)
            stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=self.audio_callback)
            stream.start()
            
            # 2. Activamos el Keylogger
            self.listener_teclado = keyboard.Listener(on_press=self.on_key_press)
            self.listener_teclado.start()

            # 3. Esperamos aquí hasta que el usuario teclee el número exacto de letras
            self.evento_tecleo_completado.wait()
            
            # 4. Apagamos Keylogger y Micro
            self.listener_teclado.stop()
            time.sleep(0.3) # 🔴 CRÍTICO: Esperamos 300ms para capturar el eco del rebote de la ÚLTIMA tecla
            stream.stop()
            stream.close()

            if not self.is_running: break

            # 5. JUEZ DE INTEGRIDAD (Validación)
            # Fase 3: EL JUEZ DE INTEGRIDAD (Ahora con modo Debug)
            if self.teclas_pulsadas == self.palabra_objetivo:
                try:
                    # 1. Aseguramos que la carpeta exista de verdad
                    os.makedirs(DIRECTORIO_DATASET, exist_ok=True)
                    
                    # 2. Forzamos la ruta absoluta para saber EXACTAMENTE dónde lo guarda
                    audio_completo = np.concatenate(self.frames_audio, axis=0)
                    nombre_archivo = f"{self.id_actual:05d}_{self.palabra_objetivo}.wav"
                    ruta_absoluta = os.path.abspath(os.path.join(DIRECTORIO_DATASET, nombre_archivo))
                    
                    # 3. Intentamos guardar
                    sf.write(ruta_absoluta, audio_completo, SAMPLE_RATE)
                    print(f"[+] ÉXITO: Archivo guardado en -> {ruta_absoluta}") # Chivato en la consola negra
                    
                    self.id_actual += 1
                    self.muestras_sesion += 1
                    
                    self.root.after(0, lambda: self.lbl_escrito.config(fg="#48bb78"))
                    self.root.after(0, lambda: self.lbl_estado.config(text="✅ PERFECTO. Audio guardado.", fg="#48bb78"))
                    self.root.after(0, lambda t=self.muestras_sesion: self.lbl_contador.config(text=f"Válidos hoy: {t} | ID: {self.id_actual:05d}"))
                
                except Exception as e:
                    print(f"[!] ERROR CRÍTICO AL GUARDAR: {e}") # Si falla, te lo grita en la consola
                    self.root.after(0, lambda: self.lbl_estado.config(text="⚠️ ERROR DE ESCRITURA EN DISCO", fg="#e53e3e"))
            else:
                # Chivato para ver por qué el juez te está suspendiendo
                print(f"[-] RECHAZADO: Objetivo era '{self.palabra_objetivo}' pero escribiste '{self.teclas_pulsadas}'")
                self.root.after(0, lambda: self.lbl_escrito.config(fg="#e53e3e"))
                self.root.after(0, lambda: self.lbl_estado.config(text="❌ ERROR TIPOGRÁFICO. Audio Destruido.", fg="#e53e3e"))
            
            time.sleep(1.2)

    def on_closing(self):
        self.is_running = False
        if self.evento_tecleo_completado: self.evento_tecleo_completado.set()
        if self.listener_teclado: self.listener_teclado.stop()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = GeneradorDatasetGUI(root)
    root.mainloop()