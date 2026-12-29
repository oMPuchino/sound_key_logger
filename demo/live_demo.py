import os
import sys
import tkinter as tk
import numpy as np
import sounddevice as sd
import librosa
import threading
import time
from tensorflow.keras.models import load_model

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

MODELO_PRINCIPAL_PATH = resolve('modelo_actual_cnn.h5')
MODELO_ESPACIO_PATH = resolve('modelo_especialista_espacio.h5')
MODEL_KAD_PATH = resolve('modelo_kad_binario.h5')
CLASSES_PATH = resolve('clases_teclas.npy')

SAMPLE_RATE = 44100
KAD_WINDOW = 0.1  
KAD_MELS = 64
KAD_STEP = 0.02   
MAIN_BEFORE = 0.05
MAIN_AFTER = 0.15
MAIN_MELS = 128

class DemoInteractiva_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("KAD - Interceptación Acústica en Vivo")
        self.root.geometry("950x650")
        self.root.configure(bg="#0a0a0a", padx=20, pady=20)
        
        self.modelo_principal = None
        self.modelo_espacio = None
        self.model_kad = None
        self.clases = None
        
        self.current_pred_str = ""
        
        self.setup_ui()
        self.is_recording = False
        self.audio_frames = []
        
        threading.Thread(target=self.load_models, daemon=True).start()

    def setup_ui(self):
        tk.Label(self.root, text="INTERCEPTACIÓN DINÁMICA (LIVE)", font=("Consolas", 20, "bold"), bg="#0a0a0a", fg="#00ff00").pack(pady=(0, 10))
        
        self.lbl_status = tk.Label(self.root, text="Cargando motores de IA...", font=("Consolas", 11), bg="#0a0a0a", fg="#f1c40f")
        self.lbl_status.pack(pady=(0, 15))

        self.btn_run = tk.Button(self.root, text="🔴 INICIAR GRABACIÓN", bg="#222", fg="#ff4d4d", font=("Arial", 14, "bold"), state=tk.DISABLED, width=25, command=self.toggle_record, relief=tk.FLAT)
        self.btn_run.pack(pady=10)

        # PANEL DE REVELADO (La magia interactiva)
        frame_display = tk.Frame(self.root, bg="#0a0a0a", pady=20)
        frame_display.pack(fill=tk.X)

        # Fila Real (Ahora es una caja de texto donde el usuario escribe)
        tk.Label(frame_display, text="TÚ ESCRIBES:", font=("Consolas", 14, "bold"), bg="#0a0a0a", fg="#3498db").grid(row=0, column=0, sticky="e", padx=15, pady=10)
        self.entry_real = tk.Entry(frame_display, font=("Consolas", 32, "bold"), bg="#111", fg="#3498db", bd=1, insertbackground="white", width=20, justify="left", state=tk.DISABLED)
        self.entry_real.grid(row=0, column=1, sticky="w")

        # Fila IA (Muestra la predicción después de grabar)
        tk.Label(frame_display, text="IA ESCUCHA:", font=("Consolas", 14, "bold"), bg="#0a0a0a", fg="#f1c40f").grid(row=1, column=0, sticky="e", padx=15, pady=10)
        self.lbl_pred = tk.Label(frame_display, text="", font=("Consolas", 32, "bold"), bg="#0a0a0a", fg="#f1c40f")
        self.lbl_pred.grid(row=1, column=1, sticky="w")

        # Monitor de eventos (Terminal)
        tk.Label(self.root, text="> CONSOLA DE EVENTOS:", font=("Consolas", 10, "bold"), bg="#0a0a0a", fg="#555").pack(anchor="w", pady=(10,0))
        self.txt_log = tk.Text(self.root, height=10, bg="#000", fg="#444", font=("Consolas", 10), bd=0, padx=10, pady=10)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def load_models(self):
        try:
            self.clases = np.load(CLASSES_PATH)
            self.modelo_principal = load_model(MODELO_PRINCIPAL_PATH)
            self.modelo_espacio = load_model(MODELO_ESPACIO_PATH)
            self.model_kad = load_model(MODEL_KAD_PATH)
            self.root.after(0, lambda: self.lbl_status.config(text="SISTEMA ARMADO. LISTO PARA INTERCEPTAR.", fg="#00ff00"))
            self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL, bg="#c0392b", fg="white"))
        except Exception as e:
            self.log(f"[-] ERROR: {e}")

    def audio_callback(self, indata, frames, time, status):
        if self.is_recording:
            self.audio_frames.append(indata[:, 0].copy())

    def toggle_record(self):
        if not self.is_recording:
            # EMPEZAR GRABACIÓN
            self.is_recording = True
            self.audio_frames = []
            self.current_pred_str = ""
            self.lbl_pred.config(text="")
            self.txt_log.delete('1.0', tk.END)
            
            # Habilitar el cajón de texto y poner el foco ahí
            self.entry_real.config(state=tk.NORMAL)
            self.entry_real.delete(0, tk.END)
            self.entry_real.focus_set()
            
            self.btn_run.config(text="⏹️ DETENER Y ANALIZAR", bg="#2980b9")
            self.lbl_status.config(text="🎙️ GRABANDO... ESCRIBE AHORA TU PALABRA", fg="#ff4d4d")
            
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=self.audio_callback)
            self.stream.start()
        else:
            # DETENER GRABACIÓN
            self.is_recording = False
            self.btn_run.config(text="⚙️ PROCESANDO...", bg="#444", state=tk.DISABLED)
            
            # Bloqueamos el cajón de texto para que no se edite durante el análisis
            self.entry_real.config(state=tk.DISABLED)
            self.lbl_status.config(text="⚙️ EXTRAYENDO FIRMAS ACÚSTICAS...", fg="#f1c40f")
            
            self.stream.stop()
            self.stream.close()
            threading.Thread(target=self.procesar_y_revelar, daemon=True).start()

    def procesar_y_revelar(self):
        try:
            if not self.audio_frames:
                self.log("[-] No se grabó audio.")
                return
                
            audio_full = np.concatenate(self.audio_frames)
            total_samples = len(audio_full)
            
            # --- KAD ---
            self.log("[*] FASE 1: KAD aislando impactos...")
            window_samples = int(KAD_WINDOW * SAMPLE_RATE)
            step_samples = int(KAD_STEP * SAMPLE_RATE)
            
            kad_spectrograms = []
            timestamps = []
            for start in range(0, total_samples - window_samples, step_samples):
                chunk = audio_full[start : start + window_samples]
                mel = librosa.feature.melspectrogram(y=chunk, sr=SAMPLE_RATE, n_mels=KAD_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                kad_spectrograms.append(mel_norm)
                timestamps.append((start + window_samples/2) / SAMPLE_RATE) 
            
            X_kad = np.array(kad_spectrograms)[..., np.newaxis]
            preds_kad = self.model_kad.predict(X_kad, verbose=0)
            
            zonas_interes = []
            ultimo_hit = -1.0
            for i, pred in enumerate(preds_kad):
                if pred[0] > 0.85: 
                    t = timestamps[i]
                    if t - ultimo_hit > 0.25:
                        zonas_interes.append(t)
                        ultimo_hit = t

            self.log(f"[+] Se aislaron {len(zonas_interes)} impactos mecánicos.")
            target_real = self.entry_real.get()

            # --- PREDICCIÓN CON REVELADO LETRA A LETRA ---
            self.log("[*] FASE 2: Inferencia de red neuronal...")
            for i, t_aprox in enumerate(zonas_interes):
                start_macro = int((t_aprox - 0.1) * SAMPLE_RATE)
                end_macro = int((t_aprox + 0.3) * SAMPLE_RATE)
                if start_macro < 0 or end_macro > total_samples: continue
                macro_chunk = audio_full[start_macro:end_macro]
                onsets = librosa.onset.onset_detect(y=macro_chunk, sr=SAMPLE_RATE, delta=0.05)
                if len(onsets) == 0: continue 
                t_exact = (start_macro / SAMPLE_RATE) + librosa.frames_to_time(onsets, sr=SAMPLE_RATE)[0]
                
                start_micro = int((t_exact - MAIN_BEFORE) * SAMPLE_RATE)
                end_micro = int((t_exact + MAIN_AFTER) * SAMPLE_RATE)
                chunk_final = audio_full[start_micro:end_micro]
                mel = librosa.feature.melspectrogram(y=chunk_final, sr=SAMPLE_RATE, n_mels=MAIN_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                
                X_img = mel_norm[np.newaxis, ..., np.newaxis]
                
                # Inferencia
                prob_espacio = self.modelo_espacio.predict(X_img, verbose=0)[0][0]
                pred_general = self.modelo_principal.predict(X_img, verbose=0)[0]
                idx_top = np.argmax(pred_general)
                
                if prob_espacio > 0.85:
                    letra_ia = " "
                else:
                    tecla = self.clases[idx_top]
                    letra_ia = " " if tecla == "space" else tecla

                # Añadimos la letra a la cadena de predicción y actualizamos UI
                self.current_pred_str += letra_ia
                self.root.after(0, lambda p=self.current_pred_str: self.lbl_pred.config(text=p))
                
                letra_real = target_real[i] if i < len(target_real) else "?"
                self.log(f" ├─ Hit {i+1}: IA predice '{letra_ia}' (Realidad era '{letra_real}')")
                
                # Pequeña pausa para el efecto "revelado" en la UI
                time.sleep(0.15) 

            self.log("\n[*] =====================================")
            self.log("[*] INTERCEPTACIÓN FINALIZADA.")
            
        except Exception as e:
            self.log(f"[-] ERROR: {e}")
        finally:
            self.root.after(0, lambda: self.btn_run.config(text="🔴 INICIAR GRABACIÓN", bg="#c0392b", state=tk.NORMAL))
            self.root.after(0, lambda: self.lbl_status.config(text="ESPERANDO NUEVO OBJETIVO...", fg="#00ff00"))

    def log(self, msg):
        self.root.after(0, lambda: self.txt_log.insert(tk.END, msg + "\n"))
        self.root.after(0, lambda: self.txt_log.see(tk.END))

if __name__ == "__main__":
    root = tk.Tk()
    app = DemoInteractiva_GUI(root)
    root.mainloop()