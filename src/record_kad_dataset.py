import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import time
import threading
import csv
import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

# ==========================================
# CONFIGURACIÓN DE RUTAS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
AUDIO_PATH = resolve('dataset_kad_audio.wav')
CSV_PATH = resolve('dataset_kad_labels.csv')

SAMPLE_RATE = 44100
CHANNELS = 1
QUOTA_PER_CLASS = 1000

class GeneradorKAD_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Generador de Dataset KAD (IA Segmentadora)")
        self.root.geometry("700x550")
        self.root.configure(padx=20, pady=20, bg="#2C3E50")

        # Variables de estado
        self.count_class_1 = 0 # Teclas
        self.count_class_0 = 0 # Ruidos/Silencio
        self.records = []
        self.audio_chunks = []
        
        self.is_recording = False
        self.current_mode = None # 1 para Teclas, 0 para Ruido
        self.current_frame_count = 0
        
        self.stream = None
        self.listener = None
        self.noise_timer = None

        self.setup_ui()

    def setup_ui(self):
        # Cabecera
        tk.Label(self.root, text="Recolección de Datos KAD", font=("Arial", 18, "bold"), bg="#2C3E50", fg="white").pack(pady=(0, 10))
        tk.Label(self.root, text="Entrenando la IA para distinguir teclas vs ruido de fondo", font=("Arial", 11, "italic"), bg="#2C3E50", fg="#BDC3C7").pack(pady=(0, 20))

        # Panel de Progreso
        frame_prog = tk.Frame(self.root, bg="#2C3E50")
        frame_prog.pack(fill=tk.X, pady=10)

        # Progreso Clase 1 (Teclas)
        tk.Label(frame_prog, text="Clase 1 (Teclas):", font=("Arial", 12, "bold"), bg="#2C3E50", fg="#2ECC71").grid(row=0, column=0, sticky="w")
        self.prog_c1_var = tk.DoubleVar()
        ttk.Progressbar(frame_prog, variable=self.prog_c1_var, maximum=QUOTA_PER_CLASS, length=400).grid(row=0, column=1, padx=15)
        self.lbl_c1 = tk.Label(frame_prog, text=f"0 / {QUOTA_PER_CLASS}", font=("Arial", 12), bg="#2C3E50", fg="white")
        self.lbl_c1.grid(row=0, column=2)

        # Progreso Clase 0 (Ruido)
        tk.Label(frame_prog, text="Clase 0 (Ruido):", font=("Arial", 12, "bold"), bg="#2C3E50", fg="#E74C3C").grid(row=1, column=0, sticky="w", pady=15)
        self.prog_c0_var = tk.DoubleVar()
        ttk.Progressbar(frame_prog, variable=self.prog_c0_var, maximum=QUOTA_PER_CLASS, length=400).grid(row=1, column=1, padx=15)
        self.lbl_c0 = tk.Label(frame_prog, text=f"0 / {QUOTA_PER_CLASS}", font=("Arial", 12), bg="#2C3E50", fg="white")
        self.lbl_c0.grid(row=1, column=2)

        # Panel de Instrucciones
        self.lbl_instruccion = tk.Label(self.root, text="[ SISTEMA EN PAUSA ]", font=("Courier New", 16, "bold"), bg="#34495E", fg="#F1C40F", pady=15)
        self.lbl_instruccion.pack(fill=tk.X, pady=20)

        # Botones de Control
        frame_btns = tk.Frame(self.root, bg="#2C3E50")
        frame_btns.pack(pady=10)

        self.btn_keys = tk.Button(frame_btns, text="▶ Grabar TECLAS", font=("Arial", 11, "bold"), bg="#27AE60", fg="white", width=20, command=self.start_keys)
        self.btn_keys.grid(row=0, column=0, padx=10)

        self.btn_noise = tk.Button(frame_btns, text="▶ Grabar RUIDO", font=("Arial", 11, "bold"), bg="#C0392B", fg="white", width=20, command=self.start_noise)
        self.btn_noise.grid(row=0, column=1, padx=10)

        self.btn_pause = tk.Button(frame_btns, text="⏸ Pausar", font=("Arial", 11, "bold"), bg="#F39C12", fg="white", state=tk.DISABLED, width=15, command=self.pause_recording)
        self.btn_pause.grid(row=0, column=2, padx=10)

        self.btn_save = tk.Button(self.root, text="💾 FINALIZAR Y GUARDAR DATASET", font=("Arial", 12, "bold"), bg="#2980B9", fg="white", command=self.save_data)
        self.btn_save.pack(pady=20)

    # ==========================================
    # LÓGICA DE AUDIO
    # ==========================================
    def audio_callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.audio_chunks.append(indata.copy())
            self.current_frame_count += frames

    def get_audio_time(self):
        return self.current_frame_count / SAMPLE_RATE

    # ==========================================
    # LÓGICA DE CAPTURA DE TECLAS (CLASE 1)
    # ==========================================
    def start_keys(self):
        self.current_mode = 1
        self.lbl_instruccion.config(text="Escribe un texto normal.\n(Levanta los dedos entre teclas)", fg="#2ECC71")
        self.prepare_recording()
        
        self.listener = keyboard.Listener(on_press=self.on_press_key)
        self.listener.start()

    def on_press_key(self, key):
        if not self.is_recording or self.current_mode != 1: return
        
        if self.count_class_1 >= QUOTA_PER_CLASS:
            self.root.after(0, self.pause_recording)
            return

        timestamp = self.get_audio_time()
        self.records.append({'label': 1, 'timestamp': round(timestamp, 4)})
        self.count_class_1 += 1
        self.root.after(0, self.update_progress)

    # ==========================================
    # LÓGICA DE CAPTURA DE RUIDO (CLASE 0)
    # ==========================================
    def start_noise(self):
        self.current_mode = 0
        self.lbl_instruccion.config(text="NO TOQUES EL TECLADO.\nHaz clics, habla, tose, o quédate en silencio.", fg="#E74C3C")
        self.prepare_recording()
        
        # Iniciar un hilo que guarde un marcador de ruido cada 400ms automáticamente
        self.noise_timer = threading.Thread(target=self.auto_log_noise, daemon=True)
        self.noise_timer.start()

    def auto_log_noise(self):
        while self.is_recording and self.current_mode == 0:
            time.sleep(0.4) # Guarda un dato de ruido cada 400 milisegundos
            if not self.is_recording: break
            
            if self.count_class_0 >= QUOTA_PER_CLASS:
                self.root.after(0, self.pause_recording)
                break

            timestamp = self.get_audio_time()
            self.records.append({'label': 0, 'timestamp': round(timestamp, 4)})
            self.count_class_0 += 1
            self.root.after(0, self.update_progress)

    # ==========================================
    # CONTROLES GENERALES
    # ==========================================
    def prepare_recording(self):
        self.is_recording = True
        self.btn_keys.config(state=tk.DISABLED)
        self.btn_noise.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL)
        self.root.focus_set()

        if self.stream is None:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=self.audio_callback)
            self.stream.start()

    def pause_recording(self):
        self.is_recording = False
        self.current_mode = None
        self.lbl_instruccion.config(text="[ SISTEMA EN PAUSA ]", fg="#F1C40F")
        
        self.btn_keys.config(state=tk.NORMAL)
        self.btn_noise.config(state=tk.NORMAL)
        self.btn_pause.config(state=tk.DISABLED)

        if self.listener:
            self.listener.stop()
            self.listener = None

    def update_progress(self):
        self.prog_c1_var.set(self.count_class_1)
        self.lbl_c1.config(text=f"{self.count_class_1} / {QUOTA_PER_CLASS}")
        
        self.prog_c0_var.set(self.count_class_0)
        self.lbl_c0.config(text=f"{self.count_class_0} / {QUOTA_PER_CLASS}")

    def save_data(self):
        self.pause_recording()
        
        if not self.records:
            messagebox.showwarning("Atención", "No hay datos para guardar.")
            return

        if self.stream:
            self.stream.stop()
            self.stream.close()

        # Guardar Audio
        try:
            audio_data = np.concatenate(self.audio_chunks, axis=0)
            with open(AUDIO_PATH, 'wb') as f:
                sf.write(f, audio_data, SAMPLE_RATE, format='WAV')
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar audio:\n{e}")

        # Guardar CSV
        try:
            with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['label', 'timestamp'])
                writer.writeheader()
                writer.writerows(self.records)
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar CSV:\n{e}")

        messagebox.showinfo("Éxito", f"Dataset KAD guardado.\nTotal Teclas: {self.count_class_1}\nTotal Ruidos: {self.count_class_0}")
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = GeneradorKAD_GUI(root)
    root.mainloop()