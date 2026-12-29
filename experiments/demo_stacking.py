import os
import sys
import tkinter as tk
from tkinter import ttk
import numpy as np
import sounddevice as sd
import librosa
import threading
from tensorflow.keras.models import load_model

# ==========================================
# CONFIGURACIÓN DEL ENJAMBRE DE EXPERTOS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

# Rutas de los 5 Expertos y el Meta-Modelo
RUTAS_EXPERTOS = [resolve(f'modelo_experto_{i}.h5') for i in range(1, 6)]
MODEL_META_PATH = resolve('meta_modelo_final.h5')
MODEL_KAD_PATH = resolve('modelo_kad_binario.h5')
CLASSES_PATH = resolve('clases_teclas.npy')

SAMPLE_RATE = 44100

# Parámetros del Perro Guardián (KAD)
KAD_WINDOW = 0.1  
KAD_MELS = 64
KAD_STEP = 0.02   

# Parámetros Acústicos (Fijos para los Expertos)
MAIN_BEFORE = 0.05
MAIN_AFTER = 0.15
MAIN_MELS = 128

class DemoStackingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("KAD - SISTEMA DE INTERCEPTACIÓN POR STACKING")
        self.root.geometry("900x700")
        self.root.configure(bg="#1a1a2e", padx=20, pady=20)

        self.expertos = []
        self.meta_modelo = None
        self.model_kad = None
        self.clases = None
        
        self.is_recording = False
        self.audio_frames = []
        self.stream = None

        self.setup_ui()
        threading.Thread(target=self.load_all_models, daemon=True).start()

    def setup_ui(self):
        # Título Estilo Hacker / Científico
        tk.Label(self.root, text="SISTEMA DE ANÁLISIS POR ENJAMBRE (5 EXPERTOS)", 
                 font=("Courier New", 18, "bold"), bg="#1a1a2e", fg="#4d96ff").pack(pady=(0, 5))
        
        self.lbl_status = tk.Label(self.root, text="Cargando Redes Neuronales...", 
                                   font=("Courier New", 12), bg="#1a1a2e", fg="#f1c40f")
        self.lbl_status.pack(pady=(0, 15))

        # Botones
        frame_btns = tk.Frame(self.root, bg="#1a1a2e")
        frame_btns.pack(pady=10)

        self.btn_record = tk.Button(frame_btns, text="🔴 INICIAR ESCUCHA", font=("Arial", 12, "bold"), 
                                    bg="#e94560", fg="white", state=tk.DISABLED, width=20, command=self.start_recording)
        self.btn_record.grid(row=0, column=0, padx=10)

        self.btn_analyze = tk.Button(frame_btns, text="🔍 DESCIFRAR CANAL", font=("Arial", 12, "bold"), 
                                     bg="#0f3460", fg="white", state=tk.DISABLED, width=20, command=self.stop_and_analyze)
        self.btn_analyze.grid(row=0, column=1, padx=10)

        # Consola de diagnóstico
        tk.Label(self.root, text="> FLUJO DE DATOS DEL ENJAMBRE:", font=("Courier New", 11, "bold"), 
                 bg="#1a1a2e", fg="white").pack(anchor="w", pady=(15, 5))
        
        self.txt_console = tk.Text(self.root, height=15, bg="#0f0f1a", fg="#00ff41", 
                                   font=("Courier New", 10), state=tk.DISABLED)
        self.txt_console.pack(fill=tk.BOTH, expand=True)

        # Resultado final gigante
        self.lbl_result = tk.Label(self.root, text="", font=("Courier New", 32, "bold"), 
                                   bg="#1a1a2e", fg="#f1c40f")
        self.lbl_result.pack(pady=20)

    def load_all_models(self):
        try:
            # 1. Clases
            self.clases = np.load(CLASSES_PATH)
            
            # 2. Cargar los 5 Expertos
            for i, ruta in enumerate(RUTAS_EXPERTOS):
                self.root.after(0, lambda idx=i: self.lbl_status.config(text=f"Despertando Experto {idx+1}/5..."))
                self.expertos.append(load_model(ruta))
            
            # 3. Meta-Modelo
            self.root.after(0, lambda: self.lbl_status.config(text="Sincronizando Meta-Modelo Decisor..."))
            self.meta_modelo = load_model(MODEL_META_PATH)
            
            # 4. KAD
            self.root.after(0, lambda: self.lbl_status.config(text="Calibrando Perro Guardián (KAD)..."))
            self.model_kad = load_model(MODEL_KAD_PATH)
            
            self.root.after(0, self.ready)
        except Exception as e:
            self.log(f"[-] ERROR CARGANDO MODELOS: {e}", "#ff4d4d")

    def ready(self):
        self.lbl_status.config(text="SISTEMA ARMADO. 5 Expertos listos para votación.", fg="#00ff41")
        self.btn_record.config(state=tk.NORMAL)

    def log(self, text, color="#00ff41"):
        self.root.after(0, self._log_ts, text, color)

    def _log_ts(self, text, color):
        self.txt_console.config(state=tk.NORMAL)
        self.txt_console.insert(tk.END, text + "\n")
        self.txt_console.see(tk.END)
        self.txt_console.config(state=tk.DISABLED)

    def start_recording(self):
        self.audio_frames = []
        self.is_recording = True
        self.btn_record.config(state=tk.DISABLED)
        self.btn_analyze.config(state=tk.NORMAL)
        self.lbl_status.config(text="🎙️ CAPTURANDO VIBRACIONES ACÚSTICAS...", fg="#e94560")
        self.lbl_result.config(text="")
        self.clear_console()
        
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=lambda i, f, t, s: self.audio_frames.append(i[:, 0].copy()) if self.is_recording else None)
        self.stream.start()

    def stop_and_analyze(self):
        self.is_recording = False
        self.btn_analyze.config(state=tk.DISABLED)
        if self.stream: self.stream.stop(); self.stream.close()
        threading.Thread(target=self.pipeline_stacking, daemon=True).start()

    def pipeline_stacking(self):
        try:
            audio_full = np.concatenate(self.audio_frames)
            
            # 1. KAD
            self.log("[*] FASE 1: Filtrado de transitorios por KAD...")
            window_samples = int(KAD_WINDOW * SAMPLE_RATE)
            step_samples = int(KAD_STEP * SAMPLE_RATE)
            kad_specs = []
            for start in range(0, len(audio_full) - window_samples, step_samples):
                chunk = audio_full[start : start + window_samples]
                mel = librosa.feature.melspectrogram(y=chunk, sr=SAMPLE_RATE, n_mels=KAD_MELS, fmax=10000)
                mel_norm = (librosa.power_to_db(mel, ref=np.max) + 80) / 80
                kad_specs.append(mel_norm)
            
            preds_kad = self.model_kad.predict(np.array(kad_specs)[..., np.newaxis], verbose=0)
            hits = [ (i * KAD_STEP + KAD_WINDOW/2) for i, p in enumerate(preds_kad) if p[0] > 0.85 ]
            
            # Agrupar hits cercanos
            zonas = []
            last = -1.0
            for h in hits:
                if h - last > 0.25: zonas.append(h); last = h
            
            self.log(f"[+] Detectadas {len(zonas)} pulsaciones mecánicas.")

            # 2. PROCESADO POR ENJAMBRE
            palabra = []
            for i, t in enumerate(zonas):
                self.log(f"\n[Analizando Tecla {i+1}]")
                start = int((t - MAIN_BEFORE) * SAMPLE_RATE)
                end = int((t + MAIN_AFTER) * SAMPLE_RATE)
                if start < 0 or end > len(audio_full): continue
                
                chunk = audio_full[start:end]
                mel = librosa.feature.melspectrogram(y=chunk, sr=SAMPLE_RATE, n_mels=MAIN_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                X_img = mel_norm[np.newaxis, ..., np.newaxis]
                
                # Cada experto da su opinión
                opiniones = []
                for idx, exp in enumerate(self.expertos):
                    pred = exp.predict(X_img, verbose=0)
                    opiniones.append(pred)
                    letra_exp = self.clases[np.argmax(pred)]
                    self.log(f"  ├─ Experto {idx+1}: {letra_exp.upper()} ({np.max(pred)*100:.1f}%)")
                
                # El Meta-Modelo decide
                X_meta = np.hstack(opiniones)
                final_pred = self.meta_modelo.predict(X_meta, verbose=0)
                ganadora = self.clases[np.argmax(final_pred)]
                confianza = np.max(final_pred) * 100
                
                char = " " if ganadora == 'space' else ganadora
                palabra.append(char)
                self.log(f"  └─> VERDICTO FINAL: {ganadora.upper()} [Confianza: {confianza:.1f}%]")

            self.root.after(0, lambda: self.lbl_result.config(text="".join(palabra)))
            self.log("\n[!] PROCESO FINALIZADO.")
            self.root.after(0, self.reset_ui)
        except Exception as e:
            self.log(f"[-] ERROR: {e}", "#ff4d4d")
            self.root.after(0, self.reset_ui)

    def reset_ui(self):
        self.btn_record.config(state=tk.NORMAL)
        self.lbl_status.config(text="SISTEMA ARMADO. Esperando señal...", fg="#00ff41")

    def clear_console(self):
        self.txt_console.config(state=tk.NORMAL)
        self.txt_console.delete(1.0, tk.END)
        self.txt_console.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = DemoStackingGUI(root)
    root.mainloop()