import os
import sys
import tkinter as tk
import numpy as np
import sounddevice as sd
import librosa
import threading
from tensorflow.keras.models import load_model

# ==========================================
# CONFIGURACIÓN DEL PROYECTO ECOC
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

# Rutas ECOC
NUM_CRIPTOGRAFOS = 20
MODEL_META_PATH = resolve('meta_modelo_ecoc.h5')
MODEL_KAD_PATH = resolve('modelo_kad_binario.h5')
CLASSES_PATH = resolve('clases_ecoc.npy')

SAMPLE_RATE = 44100

# Parámetros KAD
KAD_WINDOW = 0.1  
KAD_MELS = 64
KAD_STEP = 0.02   

# Parámetros Acústicos
MAIN_BEFORE = 0.05
MAIN_AFTER = 0.15
MAIN_MELS = 128

class AtaqueMaestroECOC_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Ataque KAD + Enjambre ECOC (Corrección de Errores)")
        self.root.geometry("850x650")
        self.root.configure(bg="#0a0a10", padx=20, pady=20)

        self.criptografos = []
        self.meta_modelo = None
        self.model_kad = None
        self.clases = None
        
        self.is_recording = False
        self.audio_frames = []
        self.stream = None

        self.setup_ui()
        threading.Thread(target=self.load_models, daemon=True).start()

    def setup_ui(self):
        tk.Label(self.root, text="INTERCEPTACIÓN ACÚSTICA (ENJAMBRE ECOC)", font=("Courier New", 18, "bold"), bg="#0a0a10", fg="#00ffff").pack(pady=(0, 5))
        self.lbl_status = tk.Label(self.root, text="Inicializando Criptógrafos y Matriz de Códigos...", font=("Courier New", 12), bg="#0a0a10", fg="#f1c40f")
        self.lbl_status.pack(pady=(0, 15))

        frame_controls = tk.Frame(self.root, bg="#0a0a10")
        frame_controls.pack(pady=10)

        self.btn_record = tk.Button(frame_controls, text="🔴 INICIAR GRABACIÓN", font=("Arial", 12, "bold"), bg="#c0392b", fg="white", state=tk.DISABLED, width=20, command=self.start_recording)
        self.btn_record.grid(row=0, column=0, padx=10)

        self.btn_analyze = tk.Button(frame_controls, text="⚙️ DETENER Y DESENCRIPTAR", font=("Arial", 12, "bold"), bg="#2980b9", fg="white", state=tk.DISABLED, width=25, command=self.stop_and_analyze)
        self.btn_analyze.grid(row=0, column=1, padx=10)

        tk.Label(self.root, text="> LOG DE DECODIFICACIÓN:", font=("Courier New", 12, "bold"), bg="#0a0a10", fg="white").pack(anchor="w", pady=(15, 5))
        self.txt_console = tk.Text(self.root, height=12, bg="#050505", fg="#00ff00", font=("Courier New", 11), state=tk.DISABLED, insertbackground="white")
        self.txt_console.pack(fill=tk.BOTH, expand=True)

        self.lbl_final_result = tk.Label(self.root, text="", font=("Courier New", 28, "bold"), bg="#0a0a10", fg="#00ffff")
        self.lbl_final_result.pack(pady=15)

    def load_models(self):
        try:
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            self.clases = np.load(CLASSES_PATH)
            
            # Cargar a los 20 Criptógrafos ECOC
            for i in range(NUM_CRIPTOGRAFOS):
                ruta_cripto = resolve(f"modelo_ecoc_{i}.h5")
                self.root.after(0, lambda idx=i: self.lbl_status.config(text=f"Despertando Criptógrafo ({idx+1}/{NUM_CRIPTOGRAFOS})..."))
                self.criptografos.append(load_model(ruta_cripto))
                
            # Cargar Meta-Modelo y KAD
            self.root.after(0, lambda: self.lbl_status.config(text="Cargando Decodificador Meta-Modelo..."))
            self.meta_modelo = load_model(MODEL_META_PATH)
            
            self.root.after(0, lambda: self.lbl_status.config(text="Cargando Perro Guardián KAD..."))
            self.model_kad = load_model(MODEL_KAD_PATH)
            
            self.root.after(0, self.models_ready)
            
        except Exception as e:
            self.root.after(0, lambda err=str(e): self.lbl_status.config(text=f"ERROR DE CARGA: {err}", fg="#ff4d4d"))

    def models_ready(self):
        self.lbl_status.config(text=f"SISTEMA ARMADO. {NUM_CRIPTOGRAFOS} Criptógrafos listos.", fg="#00ff00")
        self.btn_record.config(state=tk.NORMAL)

    def audio_callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.audio_frames.append(indata[:, 0].copy())

    def start_recording(self):
        self.audio_frames = []
        self.is_recording = True
        self.btn_record.config(state=tk.DISABLED)
        self.btn_analyze.config(state=tk.NORMAL)
        self.lbl_status.config(text="🎙️ ESCUCHANDO EL CANAL ACÚSTICO...", fg="#ff4d4d")
        self.lbl_final_result.config(text="")
        
        self.clear_console()
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=self.audio_callback)
        self.stream.start()

    def stop_and_analyze(self):
        self.is_recording = False
        self.btn_analyze.config(state=tk.DISABLED)
        if self.stream:
            self.stream.stop()
            self.stream.close()

        self.lbl_status.config(text="⚙️ Procesando con Matriz ECOC...", fg="#f1c40f")
        threading.Thread(target=self.run_master_pipeline, daemon=True).start()

    def run_master_pipeline(self):
        try:
            if not self.audio_frames: return
            audio_full = np.concatenate(self.audio_frames)
            total_samples = len(audio_full)
            
            self.log("[*] FASE 1: Oteador KAD en acción...")
            
            window_samples = int(KAD_WINDOW * SAMPLE_RATE)
            step_samples = int(KAD_STEP * SAMPLE_RATE)
            kad_spectrograms, timestamps = [], []
            
            for start in range(0, total_samples - window_samples, step_samples):
                chunk = audio_full[start : start + window_samples]
                mel = librosa.feature.melspectrogram(y=chunk, sr=SAMPLE_RATE, n_mels=KAD_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                kad_spectrograms.append(mel_norm)
                timestamps.append((start + window_samples/2) / SAMPLE_RATE) 
            
            X_kad = np.array(kad_spectrograms)[..., np.newaxis]
            predicciones_kad = self.model_kad.predict(X_kad, verbose=0)
            
            zonas_interes = []
            ultimo_hit = -1.0
            for i, pred in enumerate(predicciones_kad):
                if pred[0] > 0.85: 
                    t = timestamps[i]
                    if t - ultimo_hit > 0.25:
                        zonas_interes.append(t)
                        ultimo_hit = t

            self.log(f"[+] KAD detectó {len(zonas_interes)} pulsaciones.")
            if not zonas_interes:
                self.root.after(0, self.reset_ui)
                return

            self.log("\n[*] FASE 2 y 3: Generando Códigos ECOC y Decodificando...")
            texto_descifrado = []

            for t_aprox in zonas_interes:
                # Extracción quirúrgica
                start_macro = int((t_aprox - 0.1) * SAMPLE_RATE)
                end_macro = int((t_aprox + 0.3) * SAMPLE_RATE)
                if start_macro < 0 or end_macro > total_samples: continue
                
                macro_chunk = audio_full[start_macro:end_macro]
                onsets = librosa.onset.onset_detect(y=macro_chunk, sr=SAMPLE_RATE, delta=0.05)
                if len(onsets) == 0: continue 
                    
                t_exact_global = (start_macro / SAMPLE_RATE) + librosa.frames_to_time(onsets, sr=SAMPLE_RATE)[0]
                
                start_micro = int((t_exact_global - MAIN_BEFORE) * SAMPLE_RATE)
                end_micro = int((t_exact_global + MAIN_AFTER) * SAMPLE_RATE)
                if start_micro < 0 or end_micro > total_samples: continue
                
                chunk_final = audio_full[start_micro:end_micro]
                mel = librosa.feature.melspectrogram(y=chunk_final, sr=SAMPLE_RATE, n_mels=MAIN_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                
                X_img = mel_norm[np.newaxis, ..., np.newaxis]
                
                # --- LA MAGIA ECOC ---
                # 1. Los 20 criptógrafos generan el "Código de Barras" acústico
                opiniones = [modelo.predict(X_img, verbose=0) for modelo in self.criptografos]
                X_meta = np.hstack(opiniones)
                
                # 2. El Meta-Modelo decodifica la firma
                prediccion_final = self.meta_modelo.predict(X_meta, verbose=0)
                
                indice_ganador = np.argmax(prediccion_final)
                tecla = self.clases[indice_ganador]
                certeza = prediccion_final[0][indice_ganador] * 100
                
                # Mostrar los primeros 5 bits del código generado visualmente
                codigo_visual = "".join(["1" if x > 0.5 else "0" for x in X_meta[0][:5]]) + "..."
                
                char_display = "[_]" if tecla == 'space' else tecla.upper()
                texto_descifrado.append(" " if tecla == 'space' else tecla)
                
                self.log(f" ├─ [{t_exact_global:.2f}s] Cod:{codigo_visual} -> {char_display} ({certeza:.1f}%)")

            resultado_final = "".join(texto_descifrado)
            self.log("\n[*] =========================================")
            self.log("[*] DECODIFICACIÓN ECOC COMPLETADA")
            self.root.after(0, lambda: self.lbl_final_result.config(text=f"> {resultado_final}"))
            self.root.after(0, self.reset_ui)

        except Exception as e:
            self.log(f"\n[-] ERROR CRÍTICO: {e}", color="#ff4d4d")
            self.root.after(0, self.reset_ui)

    def log(self, text, color="#00ff00"):
        self.root.after(0, self._log_thread_safe, text, color)

    def _log_thread_safe(self, text, color):
        self.txt_console.config(state=tk.NORMAL)
        self.txt_console.insert(tk.END, text + "\n")
        self.txt_console.see(tk.END)
        self.txt_console.config(state=tk.DISABLED)

    def clear_console(self):
        self.txt_console.config(state=tk.NORMAL)
        self.txt_console.delete(1.0, tk.END)
        self.txt_console.config(state=tk.DISABLED)

    def reset_ui(self):
        self.btn_record.config(state=tk.NORMAL)
        self.lbl_status.config(text=f"SISTEMA ARMADO. {NUM_CRIPTOGRAFOS} Criptógrafos listos.", fg="#00ff00")

if __name__ == "__main__":
    root = tk.Tk()
    app = AtaqueMaestroECOC_GUI(root)
    root.mainloop()