import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import time
import threading
import random
import csv
import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

# ==========================================
# CONFIGURACIÓN DE RUTAS Y PROYECTO
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
AUDIO_PATH = resolve('dataset_audio_10.wav')
CSV_PATH = resolve('dataset_labels_10.csv')
DICT_PATH = resolve('palabras.txt')

TARGET_KEYS = ['e', 'r', 't', 'y', 'u', 'i', 'o', 'p', 'a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'c', 'b', 'space']
QUOTA_PER_KEY = 300
TOTAL_QUOTA = len(TARGET_KEYS) * QUOTA_PER_KEY
SAMPLE_RATE = 44100
CHANNELS = 1

class DatasetGeneratorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Generador de Dataset Acústico - CNN")
        self.root.geometry("800x650")
        self.root.configure(padx=20, pady=20)

        # Variables de estado (NUNCA se resetean al pausar)
        self.quotas = {key: 0 for key in TARGET_KEYS}
        self.active_presses = {}
        self.records = []
        self.audio_chunks = []
        
        self.is_recording = False
        self.current_frame_count = 0  # <--- El nuevo "reloj" maestro basado en audio
        
        # Audio y Teclado
        self.stream = None
        self.listener = None
        self.diccionario = self.cargar_diccionario()

        self.setup_ui()
        self.update_prompt()

    def cargar_diccionario(self):
        try:
            with open(DICT_PATH, 'r', encoding='utf-8') as f:
                return [line.strip().lower() for line in f if line.strip()]
        except FileNotFoundError:
            return ["casa", "perro", "gato", "arbol", "dedo", "pelo", "sapo", 
                    "foco", "cielo", "tierra", "hielo", "fuego", "cable", "radio", 
                    "taza", "plato", "beso", "lago", "sopa", "calor", "color"]

    def setup_ui(self):
        title = tk.Label(self.root, text="Recolección de Firmas Acústicas", font=("Arial", 18, "bold"))
        title.pack(pady=(0, 10))

        self.global_progress_var = tk.DoubleVar()
        self.global_progress = ttk.Progressbar(self.root, variable=self.global_progress_var, maximum=TOTAL_QUOTA)
        self.global_progress.pack(fill=tk.X, pady=5)
        
        self.lbl_global_status = tk.Label(self.root, text=f"0 / {TOTAL_QUOTA} pulsaciones", font=("Arial", 12))
        self.lbl_global_status.pack()

        frame_prompt = tk.LabelFrame(self.root, text="Texto a teclear (Pulsa ESPACIO para cambiar de frase)", font=("Arial", 12, "bold"), pady=20)
        frame_prompt.pack(fill=tk.BOTH, expand=True, pady=15)
        
        self.lbl_prompt = tk.Label(frame_prompt, text="[ PULSA INICIAR ]", font=("Courier New", 24, "bold"), fg="#2E86C1")
        self.lbl_prompt.pack(expand=True)

        frame_quotas = tk.Frame(self.root)
        frame_quotas.pack(fill=tk.X, pady=10)
        
        self.lbl_quotas = {}
        for i, key in enumerate(TARGET_KEYS):
            row = i // 5
            col = i % 5
            lbl = tk.Label(frame_quotas, text=f"[{key.upper()}]: 0/{QUOTA_PER_KEY}", font=("Arial", 10), width=12, relief="groove")
            lbl.grid(row=row, column=col, padx=5, pady=5)
            self.lbl_quotas[key] = lbl

        # --- NUEVOS CONTROLES DE PAUSA Y REANUDACIÓN ---
        frame_controls = tk.Frame(self.root)
        frame_controls.pack(pady=10)

        self.btn_start = tk.Button(frame_controls, text="▶ Iniciar / Continuar", font=("Arial", 11, "bold"), bg="#28B463", fg="white", command=self.resume_recording, width=18)
        self.btn_start.grid(row=0, column=0, padx=10)

        self.btn_pause = tk.Button(frame_controls, text="⏸ Pausar", font=("Arial", 11, "bold"), bg="#F39C12", fg="white", command=self.pause_recording, state=tk.DISABLED, width=15)
        self.btn_pause.grid(row=0, column=1, padx=10)

        self.btn_save = tk.Button(frame_controls, text="💾 Finalizar y Guardar", font=("Arial", 11, "bold"), bg="#E74C3C", fg="white", command=self.stop_and_save, state=tk.DISABLED, width=20)
        self.btn_save.grid(row=0, column=2, padx=10)

    # ==========================================
    # LÓGICA DE INTERFAZ
    # ==========================================
    def update_prompt(self, is_paused=False):
        if is_paused:
            self.lbl_prompt.config(text="[ EN PAUSA ]", fg="#F39C12")
            return

        self.lbl_prompt.config(fg="#2E86C1")
        letras_disponibles = set(k for k, v in self.quotas.items() if v < QUOTA_PER_KEY and k != 'space')
        
        if not letras_disponibles:
            if self.quotas.get('space', 0) < QUOTA_PER_KEY:
                self.lbl_prompt.config(text="¡SOLO FALTA PULSAR ESPACIO!")
            else:
                self.lbl_prompt.config(text="¡DATASET COMPLETADO!", fg="#28B463")
            return

        palabras_validas = [p for p in self.diccionario if all(letra in letras_disponibles for letra in p)]
        words = []
        for _ in range(4):
            if palabras_validas:
                words.append(random.choice(palabras_validas))
            else:
                word_len = random.randint(3, 6)
                words.append("".join(random.choices(list(letras_disponibles), k=word_len)))
                
        self.lbl_prompt.config(text=" ".join(words))

    def refresh_ui(self):
        total = sum(self.quotas.values())
        self.global_progress_var.set(total)
        self.lbl_global_status.config(text=f"{total} / {TOTAL_QUOTA} pulsaciones")

        for key, count in self.quotas.items():
            if count >= QUOTA_PER_KEY:
                self.lbl_quotas[key].config(text=f"[{key.upper()}]: OK", bg="#A9DFBF")
            else:
                self.lbl_quotas[key].config(text=f"[{key.upper()}]: {count}/{QUOTA_PER_KEY}")

        if total >= TOTAL_QUOTA and self.is_recording:
            self.stop_and_save()

    # ==========================================
    # LÓGICA DE CAPTURA Y SINCRONIZACIÓN MILIMÉTRICA
    # ==========================================
    def audio_callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.audio_chunks.append(indata.copy())
            # Sumamos los frames grabados. Esto equivale al tiempo exacto del archivo final.
            self.current_frame_count += frames 

    def get_audio_time(self):
        """Devuelve los segundos exactos relativos al inicio de la grabación de audio, ignorando pausas."""
        return self.current_frame_count / SAMPLE_RATE

    def parse_key(self, key):
        if hasattr(key, 'char') and key.char is not None:
            return key.char.lower()
        elif key == keyboard.Key.space:
            return 'space'
        return None

    def on_press(self, key):
        if not self.is_recording: return
        key_str = self.parse_key(key)
        
        if key_str not in TARGET_KEYS or self.quotas[key_str] >= QUOTA_PER_KEY:
            if key_str == 'space':
                self.root.after(0, self.update_prompt)
            return

        if key_str in self.active_presses: return

        # Usamos el reloj de frames de audio, NO el del ordenador
        timestamp_press = self.get_audio_time()
        self.active_presses[key_str] = timestamp_press
        self.quotas[key_str] += 1

        if key_str == 'space':
            self.root.after(0, self.update_prompt)
        
        self.root.after(0, self.refresh_ui)

    def on_release(self, key):
        if not self.is_recording: return
        key_str = self.parse_key(key)
        
        if key_str in self.active_presses:
            timestamp_release = self.get_audio_time()
            timestamp_press = self.active_presses.pop(key_str)
            
            self.records.append({
                'tecla': key_str,
                'timestamp_press': round(timestamp_press, 4),
                'timestamp_release': round(timestamp_release, 4)
            })

    # ==========================================
    # CONTROLES PRINCIPALES
    # ==========================================
    def resume_recording(self):
        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL)
        self.btn_save.config(state=tk.NORMAL)
        self.root.focus_set()

        # Solo abrimos el flujo de hardware si es la primera vez
        if self.stream is None:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=self.audio_callback)
            self.stream.start()
            self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
            self.listener.start()

        self.is_recording = True
        self.update_prompt(is_paused=False)

    def pause_recording(self):
        self.is_recording = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_pause.config(state=tk.DISABLED)
        self.update_prompt(is_paused=True)

    def stop_and_save(self):
        self.is_recording = False
        
        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)

        if self.listener: self.listener.stop()
        if self.stream:
            self.stream.stop()
            self.stream.close()

        self.save_data()

    def save_data(self):
        if not self.records:
            messagebox.showwarning("Atención", "No se han capturado datos válidos.")
            self.root.destroy()
            return

        if self.audio_chunks:
            try:
                audio_data = np.concatenate(self.audio_chunks, axis=0)
                with open(AUDIO_PATH, 'wb') as f:
                    sf.write(f, audio_data, SAMPLE_RATE, format='WAV')
            except Exception as e:
                messagebox.showerror("Error de Audio", f"No se pudo guardar el audio:\n{e}")

        try:
            with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['tecla', 'timestamp_press', 'timestamp_release'])
                writer.writeheader()
                writer.writerows(self.records)
        except Exception as e:
            messagebox.showerror("Error de CSV", f"No se pudo guardar el CSV:\n{e}")

        messagebox.showinfo("¡Éxito!", f"Grabación finalizada.\nSe han guardado {len(self.records)} registros en:\n{SCRIPT_DIR}")
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = DatasetGeneratorGUI(root)
    root.mainloop()