import os
import sys
import tkinter as tk
from tkinter import messagebox
import threading
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
CSV_METADATOS = 'metadatos_validacion.csv'
CLASSES_PATH = resolve('clases_teclas.npy')
MODEL_KAD_PATH = resolve('modelo_kad_binario.h5')

SAMPLE_RATE = 44100
KAD_WINDOW = 0.1  
KAD_MELS = 64
KAD_STEP = 0.02   
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

class EvaluadorArquitecturasGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Evaluador Estadístico Definitivo - TFG")
        self.root.geometry("1200x800")
        self.root.configure(padx=20, pady=20)
        
        self.X_val = None
        self.y_val = None
        self.resultados = []
        self.clases = None
        self.modelo_kad = None
        
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="COMPARATIVA ESTADÍSTICA DE ARQUITECTURAS FINALES", font=("Arial", 16, "bold")).pack(pady=(0,5))
        self.lbl_status = tk.Label(self.root, text="Listo para extraer datos y evaluar...", font=("Arial", 11), fg="#34495e")
        self.lbl_status.pack(pady=(0,10))
        
        self.btn_run = tk.Button(self.root, text="🔬 Extraer Audios y Evaluar", font=("Arial", 12, "bold"), bg="#8e44ad", fg="white", command=self.iniciar_evaluacion)
        self.btn_run.pack(pady=5)
        
        self.frame_grafico = tk.Frame(self.root, bg="white", relief=tk.SUNKEN, bd=2)
        self.frame_grafico.pack(fill=tk.BOTH, expand=True, pady=10)

    def iniciar_evaluacion(self):
        self.btn_run.config(state=tk.DISABLED)
        for widget in self.frame_grafico.winfo_children():
            widget.destroy()
        threading.Thread(target=self.proceso_evaluacion, daemon=True).start()

    def evaluar_arquitectura(self, nombre, probabilidades, n_samples):
        # Top-1
        predicciones_top1 = np.argmax(probabilidades, axis=1)
        aciertos_top1 = np.sum(predicciones_top1 == self.y_val)
        p_top1 = aciertos_top1 / n_samples
        margen_error_top1 = 1.96 * np.sqrt((p_top1 * (1 - p_top1)) / n_samples)
        
        # Top-3
        aciertos_top3 = 0
        for i in range(n_samples):
            top3_indices = np.argsort(probabilidades[i])[-3:]
            if self.y_val[i] in top3_indices:
                aciertos_top3 += 1
                
        p_top3 = aciertos_top3 / n_samples
        margen_error_top3 = 1.96 * np.sqrt((p_top3 * (1 - p_top3)) / n_samples)
        
        self.resultados.append({
            'nombre': nombre,
            'p': p_top1,
            'acc_pct': p_top1 * 100,
            'error': margen_error_top1 * 100,
            'p_top3': p_top3,
            'top3_pct': p_top3 * 100,
            'error_top3': margen_error_top3 * 100
        })
        self.root.after(0, lambda: self.lbl_status.config(text=f"[+] {nombre} evaluada con éxito.", fg="#27ae60"))

    def proceso_evaluacion(self):
        try:
            self.root.after(0, lambda: self.lbl_status.config(text="Cargando KAD y Clases...", fg="#2980b9"))
            self.clases = np.load(CLASSES_PATH)
            self.modelo_kad = load_model(MODEL_KAD_PATH)
            
            self.root.after(0, lambda: self.lbl_status.config(text="Procesando Audios Reales con KAD...", fg="#e67e22"))
            self.cargar_datos_dinamicos()
            
            n_samples = len(self.X_val)
            if n_samples == 0: raise ValueError("El dataset está vacío o KAD falló.")

            self.resultados = []
            
            # --- ARQUITECTURA 1 ---
            ruta_single = resolve('modelo_actual_cnn.h5')
            if os.path.exists(ruta_single):
                self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 1 (Modelo Único)..."))
                modelo_single = load_model(ruta_single)
                probs_single = modelo_single.predict(self.X_val, verbose=0)
                self.evaluar_arquitectura("CNN Única Optimizada", probs_single, n_samples)

            # --- ARQUITECTURA 2 ---
            ruta_meta_stack = resolve('meta_modelo_final.h5')
            rutas_expertos = [resolve(f'modelo_experto_{i}.h5') for i in range(1, 6)]
            if os.path.exists(ruta_meta_stack) and all(os.path.exists(r) for r in rutas_expertos):
                self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 2 (Stacking)..."))
                meta_modelo_stack = load_model(ruta_meta_stack)
                expertos = [load_model(r) for r in rutas_expertos]
                opiniones = [exp.predict(self.X_val, verbose=0) for exp in expertos]
                X_meta_stack = np.hstack(opiniones)
                probs_stack = meta_modelo_stack.predict(X_meta_stack, verbose=0)
                self.evaluar_arquitectura("5 Modelos CNN diferentes", probs_stack, n_samples)

            # --- ARQUITECTURA 3 ---
            ruta_meta_ecoc = resolve('meta_modelo_ecoc.h5')
            rutas_ecoc = [resolve(f'modelo_ecoc_{i}.h5') for i in range(20)]
            if os.path.exists(ruta_meta_ecoc) and all(os.path.exists(r) for r in rutas_ecoc):
                self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 3 (ECOC)..."))
                meta_modelo_ecoc = load_model(ruta_meta_ecoc)
                criptografos = [load_model(r) for r in rutas_ecoc]
                opiniones_ecoc = [crip.predict(self.X_val, verbose=0) for crip in criptografos]
                X_meta_ecoc = np.hstack(opiniones_ecoc)
                probs_ecoc = meta_modelo_ecoc.predict(X_meta_ecoc, verbose=0)
                self.evaluar_arquitectura("20 Grupos de Teclas", probs_ecoc, n_samples)

            # --- ARQUITECTURA 4 (MODIFICADA: OVR POR VOTACIÓN DIRECTA) ---
            self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 4 (OVR Directo)..."))
            try:
                opiniones_ovr = []
                todos_cargados = True
                for nombre_tecla in self.clases:
                    tecla_segura = "espacio" if nombre_tecla == "space" else nombre_tecla
                    ruta_esp = resolve(f"modelo_especialista_{tecla_segura}.h5")
                    if not os.path.exists(ruta_esp):
                        print(f"[-] Falta el modelo especialista: {ruta_esp}")
                        todos_cargados = False
                        break
                    
                    esp_model = load_model(ruta_esp)
                    # Guardamos la probabilidad que da este experto
                    opiniones_ovr.append(esp_model.predict(self.X_val, verbose=0))
                    
                if todos_cargados:
                    # Al hacer hstack, apilamos todas las probabilidades en una matriz.
                    # Queda exactamente igual que si un solo modelo hubiera dado la salida completa.
                    probs_ovr_directo = np.hstack(opiniones_ovr)
                    self.evaluar_arquitectura("Un Modelo por Tecla (Votación)", probs_ovr_directo, n_samples)
            except Exception as e:
                print(f"[-] Error evaluando OVR: {e}")

            if not self.resultados:
                raise ValueError("No se encontraron los modelos de ninguna arquitectura.")

            self.root.after(0, lambda: self.lbl_status.config(text="Generando gráfico estadístico...", fg="#27ae60"))
            self.generar_reporte(n_samples)
            
        except Exception as e:
            self.root.after(0, lambda err=str(e): messagebox.showerror("Error", f"Fallo en evaluación:\n{err}"))
            self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL))
    def cargar_datos_dinamicos(self):
            csv_path = resolve(CSV_METADATOS)
            df = pd.read_csv(csv_path)
            spectrograms, labels = [], []
            
            audios_procesados = 0
            teclas_extraidas = 0
            
            for _, row in df.iterrows():
                audio_rel_path = str(row['archivo']).replace('\\', os.sep).replace('/', os.sep)
                audio_path = resolve(audio_rel_path)
                etiqueta_palabra = str(row['etiqueta']).lower()
                
                if not os.path.exists(audio_path): continue
                audio_data, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
                total_samples = len(audio_data)
                
                window_samples = int(KAD_WINDOW * SAMPLE_RATE)
                step_samples = int(KAD_STEP * SAMPLE_RATE)
                kad_spectrograms, timestamps = [], []
                for start in range(0, total_samples - window_samples, step_samples):
                    chunk = audio_data[start : start + window_samples]
                    mel = librosa.feature.melspectrogram(y=chunk, sr=SAMPLE_RATE, n_mels=KAD_MELS, fmax=10000)
                    mel_db = librosa.power_to_db(mel, ref=np.max)
                    mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                    kad_spectrograms.append(mel_norm)
                    timestamps.append((start + window_samples/2) / SAMPLE_RATE)
                    
                predicciones_kad = self.modelo_kad.predict(np.array(kad_spectrograms)[..., np.newaxis], verbose=0)
                
                zonas_interes, ultimo_hit = [], -1.0
                
                # 1. BAJAMOS EL UMBRAL DEL KAD (de 0.85 a 0.70) PARA QUE NO SE PIERDA TECLAS SUAVES
                for i, pred in enumerate(predicciones_kad):
                    if pred[0] > 0.70: 
                        t = timestamps[i]
                        if t - ultimo_hit > 0.25:
                            zonas_interes.append(t)
                            ultimo_hit = t
                
                # 2. SISTEMA TOLERANTE: En vez de saltarnos el audio, emparejamos lo que podamos
                min_len = min(len(zonas_interes), len(etiqueta_palabra))
                
                for i in range(min_len):
                    t_aprox = zonas_interes[i]
                    letra_real = etiqueta_palabra[i]
                    
                    letra_mapeada = "space" if letra_real == " " else letra_real
                    if letra_mapeada not in self.clases: continue
                    
                    start_macro = int((t_aprox - 0.1) * SAMPLE_RATE)
                    end_macro = int((t_aprox + 0.3) * SAMPLE_RATE)
                    if start_macro < 0 or end_macro > total_samples: continue
                    macro_chunk = audio_data[start_macro:end_macro]
                    onsets = librosa.onset.onset_detect(y=macro_chunk, sr=SAMPLE_RATE, delta=0.05)
                    if len(onsets) == 0: continue 
                    t_exact_global = (start_macro / SAMPLE_RATE) + librosa.frames_to_time(onsets, sr=SAMPLE_RATE)[0]
                    
                    start_micro = int((t_exact_global - WINDOW_BEFORE) * SAMPLE_RATE)
                    end_micro = int((t_exact_global + WINDOW_AFTER) * SAMPLE_RATE)
                    if start_micro < 0 or end_micro > total_samples: continue
                    chunk_final = audio_data[start_micro:end_micro]
                    
                    mel = librosa.feature.melspectrogram(y=chunk_final, sr=SAMPLE_RATE, n_mels=N_MELS, fmax=10000)
                    mel_db = librosa.power_to_db(mel, ref=np.max)
                    mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
                    
                    spectrograms.append(mel_norm)
                    labels.append(letra_mapeada)
                    teclas_extraidas += 1
                    
                audios_procesados += 1

            print(f"[*] Extracción completada: Se han recuperado {teclas_extraidas} teclas de {audios_procesados} audios.")

            self.X_val = np.array(spectrograms)[..., np.newaxis]
            le = LabelEncoder()
            le.classes_ = self.clases
            self.y_val = le.transform(labels)
            
    def generar_reporte(self, n_samples):
        self.resultados.sort(key=lambda x: x['top3_pct'], reverse=True)
        
        nombres = [r['nombre'] for r in self.resultados]
        prec_top1 = [r['acc_pct'] for r in self.resultados]
        err_top1 = [r['error'] for r in self.resultados]
        prec_top3 = [r['top3_pct'] for r in self.resultados]
        err_top3 = [r['error_top3'] for r in self.resultados]
        p_top3_list = [r['p_top3'] for r in self.resultados]
        
        campeon_p = p_top3_list[0]
        textos_significancia = []
        colores_top3 = []
        
        for i in range(len(self.resultados)):
            if i == 0:
                textos_significancia.append("🏆 Mejor Arquitectura")
                colores_top3.append("#f1c40f")
                continue
                
            p_rival = p_top3_list[i]
            p_pool = (campeon_p + p_rival) / 2
            se_pool = np.sqrt(p_pool * (1 - p_pool) * (2 / n_samples)) if p_pool > 0 else 0.0001
            z_score = abs(campeon_p - p_rival) / se_pool
            
            if z_score <= 1.96:
                textos_significancia.append("🤝 Empate Estadístico")
                colores_top3.append("#f1c40f")
            else:
                textos_significancia.append("❌ Inferior (Dif. Sig.)")
                colores_top3.append("#2ecc71")
        
        fig, ax = plt.subplots(figsize=(12, 7))
        x = np.arange(len(nombres))
        width = 0.35 
        
        barras1 = ax.bar(x - width/2, prec_top1, width, yerr=err_top1, capsize=5, alpha=0.8, color='#3498db', label='Top-1 (Tecla Exacta)')
        barras3 = ax.bar(x + width/2, prec_top3, width, yerr=err_top3, capsize=5, alpha=0.9, color=colores_top3, label='Top-3 (Ataque Diccionario)')
        
        ax.set_ylabel('Precisión (%)', fontsize=12)
        ax.set_title(f'Evaluación Definitiva Top-1 vs Top-3 | Muestra Total: N={n_samples} Teclas Reales', fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(nombres, fontsize=11, fontweight='bold')
        ax.set_ylim([0, 115])
        ax.legend(loc='upper right', fontsize=11)
        
        for i in range(len(nombres)):
            ax.text(x[i] - width/2, prec_top1[i] + err_top1[i] + 1.5, 
                    f"{prec_top1[i]:.1f}%\n±{err_top1[i]:.1f}%", 
                    ha='center', fontsize=9, color='#2980b9', fontweight='bold')
            color_txt3 = '#b7950b' if colores_top3[i] == '#f1c40f' else '#1d8348'
            ax.text(x[i] + width/2, prec_top3[i] + err_top3[i] + 1.5, 
                    f"{prec_top3[i]:.1f}%\n±{err_top3[i]:.1f}%", 
                    ha='center', fontsize=10, color=color_txt3, fontweight='bold')
            
            y_max_local = max(prec_top1[i] + err_top1[i], prec_top3[i] + err_top3[i])
            ax.text(x[i], y_max_local + 12, textos_significancia[i], 
                    ha='center', fontsize=11, fontweight='bold', 
                    bbox=dict(facecolor='white', alpha=0.9, edgecolor='#bdc3c7', boxstyle='round,pad=0.4'))
            
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.frame_grafico)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.lbl_status.config(text=f"✅ Evaluación Finalizada. Listo para exportar imagen a la memoria.", fg="#27ae60"))

if __name__ == "__main__":
    root = tk.Tk()
    app = EvaluadorArquitecturasGUI(root)
    root.mainloop()