import os
import sys
import csv
import math
import threading
import difflib
import numpy as np
import librosa
import tkinter as tk
from tkinter import font, ttk, messagebox
from scipy.stats import norm

# ==========================================
# CONFIGURACIÓN Y RUTAS BLINDADAS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
DIRECTORIO_SCRIPT = ROOT_DIR
ARCHIVO_METADATOS = resolve("metadatos_validacion.csv")
CLASSES_PATH = resolve('clases_teclas.npy')

SAMPLE_RATE = 44100
KAD_WINDOW = 0.1  
KAD_MELS = 64
KAD_STEP = 0.02   
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

# ---------------------------------------------------------
# CARGA DE IA (GLOBAL PARA EVITAR RECARGAS)
# ---------------------------------------------------------
from tensorflow.keras.models import load_model

print("[*] Despertando Inteligencias Artificiales...")
try:
    clases = np.load(CLASSES_PATH)
    model_kad = load_model(resolve('modelo_kad_binario.h5'))
    model_cnn = load_model(resolve('meta_modelo_final.h5'))
    expertos = [load_model(resolve(f'modelo_experto_{i}.h5')) for i in range(1, 6)]
    print("[+] Todos los modelos cargados correctamente.")
except Exception as e:
    print(f"[-] ADVERTENCIA: No se pudieron cargar todos los modelos. Error: {e}")


class EvaluadorEstadisticoGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Validación Científica - KAD + CNN (Z-Score)")
        self.root.geometry("850x750")
        self.root.configure(bg="#0b0f19")
        
        self.is_running = False
        self.total_caracteres_evaluados = 0
        self.total_caracteres_acertados = 0
        self.precision_actual = 0.0
        
        self.setup_ui()

    def setup_ui(self):
        f_tit = font.Font(family="Courier New", size=14, weight="bold")
        f_num = font.Font(family="Courier New", size=24, weight="bold")
        f_texto = font.Font(family="Courier New", size=12)

        # --- SECCIÓN 1: PIPELINE ---
        frame_eval = tk.Frame(self.root, bg="#1a202c", bd=2, relief=tk.GROOVE)
        frame_eval.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(frame_eval, text="1. EVALUACIÓN END-TO-END (Dataset de Oro)", bg="#1a202c", fg="#63b3ed", font=f_tit).pack(pady=10)
        
        self.btn_iniciar = tk.Button(frame_eval, text="▶ INICIAR AUDITORÍA", bg="#3182ce", fg="white", font=f_tit, command=self.iniciar_evaluacion)
        self.btn_iniciar.pack(pady=5)
        
        self.progress = ttk.Progressbar(frame_eval, orient=tk.HORIZONTAL, length=650, mode='determinate')
        self.progress.pack(pady=10)
        
        self.lbl_estado = tk.Label(frame_eval, text="Esperando inicio...", bg="#1a202c", fg="#a0aec0", font=f_texto)
        self.lbl_estado.pack(pady=5)

        # Resultados 
        frame_res = tk.Frame(frame_eval, bg="#1a202c")
        frame_res.pack(pady=10)
        
        self.lbl_acc = tk.Label(frame_res, text="Precisión: --%", bg="#1a202c", fg="#48bb78", font=f_num, width=16)
        self.lbl_acc.grid(row=0, column=0, padx=10)
        
        self.lbl_ci = tk.Label(frame_res, text="IC (95%): ± --%", bg="#1a202c", fg="#ecc94b", font=f_tit, width=16)
        self.lbl_ci.grid(row=0, column=1, padx=10)

        self.lbl_chars = tk.Label(frame_eval, text="Caracteres analizados (n): 0", bg="#1a202c", fg="#718096", font=f_texto)
        self.lbl_chars.pack(pady=5)

        # --- SECCIÓN 2: Z-SCORE ---
        frame_z = tk.Frame(self.root, bg="#2d3748", bd=2, relief=tk.GROOVE)
        frame_z.pack(fill=tk.X, padx=20, pady=20)
        
        tk.Label(frame_z, text="2. COMPARATIVA DE MODELOS (Z-SCORE)", bg="#2d3748", fg="#9f7aea", font=f_tit).pack(pady=10)
        tk.Label(frame_z, text="Introduce los datos del modelo BASE (ej. CNN Única):", bg="#2d3748", fg="#e2e8f0", font=f_texto).pack()

        frame_inputs = tk.Frame(frame_z, bg="#2d3748")
        frame_inputs.pack(pady=10)
        
        tk.Label(frame_inputs, text="Precisión Base (%):", bg="#2d3748", fg="white", font=f_texto).grid(row=0, column=0, padx=5)
        self.entry_acc_vieja = tk.Entry(frame_inputs, font=f_texto, width=8)
        self.entry_acc_vieja.grid(row=0, column=1, padx=5)
        self.entry_acc_vieja.insert(0, "27.3") # Ponemos el 27.3% que sacaste antes en CNN única
        
        tk.Label(frame_inputs, text="Caracteres (n):", bg="#2d3748", fg="white", font=f_texto).grid(row=0, column=2, padx=5)
        self.entry_n_vieja = tk.Entry(frame_inputs, font=f_texto, width=8)
        self.entry_n_vieja.grid(row=0, column=3, padx=5)
        self.entry_n_vieja.insert(0, "161")

        tk.Button(frame_z, text="⚖️ CALCULAR SIGNIFICANCIA", bg="#805ad5", fg="white", font=f_tit, command=self.calcular_z_score).pack(pady=10)
        
        self.lbl_z_result = tk.Label(frame_z, text="Z-Score: --- | Valor-p: ---", bg="#2d3748", fg="white", font=f_tit)
        self.lbl_z_result.pack(pady=5)
        self.lbl_conclusion = tk.Label(frame_z, text="", bg="#2d3748", fg="#48bb78", font=f_texto)
        self.lbl_conclusion.pack(pady=5)

    def iniciar_evaluacion(self):
        if not os.path.exists(ARCHIVO_METADATOS):
            messagebox.showerror("Falta el CSV", f"No se encuentra '{ARCHIVO_METADATOS}'.\nAsegúrate de que está en la misma carpeta.")
            return
            
        self.btn_iniciar.config(state=tk.DISABLED)
        self.is_running = True
        self.total_caracteres_evaluados = 0
        self.total_caracteres_acertados = 0
        
        threading.Thread(target=self.hilo_procesamiento, daemon=True).start()

    # ---------------------------------------------------------
    # PIPELINE ACÚSTICO COMPLETO (KAD + STACKING)
    # ---------------------------------------------------------
    def ejecutar_tu_modelo(self, ruta_absoluta_audio):
        try:
            audio_data, sr = librosa.load(ruta_absoluta_audio, sr=SAMPLE_RATE)
            total_samples = len(audio_data)
            
            # 1. FASE KAD: Extraer pulsaciones
            window_samples = int(KAD_WINDOW * sr)
            step_samples = int(KAD_STEP * sr)
            kad_specs, timestamps = [], []
            
            for start in range(0, total_samples - window_samples, step_samples):
                chunk = audio_data[start : start + window_samples]
                mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=KAD_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                kad_specs.append(mel_norm)
                timestamps.append((start + window_samples/2) / sr)
                
            predicciones_kad = model_kad.predict(np.array(kad_specs)[..., np.newaxis], verbose=0)
            
            zonas_interes = []
            ultimo_hit = -1.0
            for i, pred in enumerate(predicciones_kad):
                if pred[0] > 0.85: 
                    t = timestamps[i]
                    if t - ultimo_hit > 0.25:
                        zonas_interes.append(t)
                        ultimo_hit = t
            
            # 2. FASE STACKING: Clasificar cada pulsación
            frase_reconstruida = ""
            for t_aprox in zonas_interes:
                start_macro = int((t_aprox - 0.1) * sr)
                end_macro = int((t_aprox + 0.3) * sr)
                if start_macro < 0 or end_macro > total_samples: continue
                
                macro_chunk = audio_data[start_macro:end_macro]
                onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
                if len(onsets) == 0: continue 
                
                t_exact = (start_macro / sr) + librosa.frames_to_time(onsets, sr=sr)[0]
                start_micro = int((t_exact - WINDOW_BEFORE) * sr)
                end_micro = int((t_exact + WINDOW_AFTER) * sr)
                if start_micro < 0 or end_micro > total_samples: continue
                
                chunk_final = audio_data[start_micro:end_micro]
                mel = librosa.feature.melspectrogram(y=chunk_final, sr=sr, n_mels=N_MELS, fmax=10000)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                
                X_img = mel_norm[np.newaxis, ..., np.newaxis]
                
                # Voto del Enjambre (Stacking)
                opiniones = [exp.predict(X_img, verbose=0) for exp in expertos]
                X_meta = np.hstack(opiniones)
                pred_final = model_cnn.predict(X_meta, verbose=0)
                
                # Top-1 Crudo para comparar la palabra
                ganadora = clases[np.argmax(pred_final)]
                frase_reconstruida += " " if ganadora == "space" else ganadora
                
            return frase_reconstruida
        except Exception as e:
            print(f"Error procesando audio: {e}")
            return ""
    # ---------------------------------------------------------

    def hilo_procesamiento(self):
        filas = []
        with open(ARCHIVO_METADATOS, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader) 
            for row in reader: filas.append(row)
            
        self.progress['maximum'] = len(filas)
        
        for i, (ruta_relativa, etiqueta_real) in enumerate(filas):
            if not self.is_running: break
            
            nombre_archivo = os.path.basename(ruta_relativa)
            # Asegúrate de que la carpeta de validación se llama así
            ruta_absoluta = resolve("dataset_validacion_final", nombre_archivo)
            
            self.root.after(0, lambda n=nombre_archivo: self.lbl_estado.config(text=f"Analizando: {n}"))
            
            # Llama a la IA
            frase_predicha = self.ejecutar_tu_modelo(ruta_absoluta)
            
            # CÁLCULO DE PRECISIÓN (Distancia de Levenshtein)
            etiqueta_limpia = str(etiqueta_real).lower()
            similitud = difflib.SequenceMatcher(None, etiqueta_limpia, frase_predicha).ratio()
            
            longitud = len(etiqueta_limpia)
            self.total_caracteres_evaluados += longitud
            self.total_caracteres_acertados += similitud * longitud
            
            self.root.after(0, self.actualizar_metricas_ui)
            self.root.after(0, lambda val=i+1: self.progress.configure(value=val))
            
        self.root.after(0, lambda: self.lbl_estado.config(text="✅ AUDITORÍA COMPLETADA", fg="#48bb78"))
        self.root.after(0, lambda: self.btn_iniciar.config(state=tk.NORMAL))

    def actualizar_metricas_ui(self):
        if self.total_caracteres_evaluados == 0: return
        
        self.precision_actual = self.total_caracteres_acertados / self.total_caracteres_evaluados
        acc_porcentaje = self.precision_actual * 100
        
        p = self.precision_actual
        n = self.total_caracteres_evaluados
        margen_error = 1.96 * math.sqrt((p * (1 - p)) / n) * 100 if n > 0 else 0
            
        self.lbl_acc.config(text=f"Precisión: {acc_porcentaje:.2f}%")
        self.lbl_ci.config(text=f"IC (95%): ± {margen_error:.2f}%")
        self.lbl_chars.config(text=f"Caracteres analizados (n): {int(n)}")

    def calcular_z_score(self):
        try:
            p1 = self.precision_actual
            n1 = self.total_caracteres_evaluados
            
            if n1 == 0:
                messagebox.showwarning("Aviso", "Primero ejecuta la auditoría.")
                return

            p2 = float(self.entry_acc_vieja.get()) / 100.0
            n2 = int(self.entry_n_vieja.get())
            
            p_agrupada = ((p1 * n1) + (p2 * n2)) / (n1 + n2)
            error_std = math.sqrt(p_agrupada * (1 - p_agrupada) * (1/n1 + 1/n2)) if p_agrupada > 0 else 0.0001
            
            z_score = (p1 - p2) / error_std
            p_value = norm.sf(abs(z_score)) * 2 
            
            self.lbl_z_result.config(text=f"Z-Score: {z_score:.3f} | Valor-p: {p_value:.5f}")
            
            if z_score > 1.96:
                msg = "✅ MEJORA ESTADÍSTICAMENTE SIGNIFICATIVA (Confianza > 95%)"
                color = "#48bb78"
            elif z_score < -1.96:
                msg = "❌ REGRESIÓN (El modelo nuevo es peor)"
                color = "#e53e3e"
            else:
                msg = "⚠️ EMPATE (La diferencia podría ser pura casualidad)"
                color = "#ecc94b"
                
            self.lbl_conclusion.config(text=msg, fg=color)
            
        except ValueError:
            messagebox.showerror("Error", "Revisa los números del modelo base.")

if __name__ == "__main__":
    root = tk.Tk()
    app = EvaluadorEstadisticoGUI(root)
    root.mainloop()