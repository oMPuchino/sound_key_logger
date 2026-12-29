import os
import sys
import tkinter as tk
from tkinter import messagebox
import threading
import numpy as np
import pandas as pd
import librosa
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
        self.root.title("Evaluador Estadístico - Métrica de Secuencia (CER)")
        self.root.geometry("1200x800")
        self.root.configure(padx=20, pady=20)
        
        self.X_val = None
        self.indices_palabras = [] # Guarda dónde empieza y acaba cada palabra en X_val
        self.resultados = []
        self.clases = None
        self.modelo_kad = None
        
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="COMPARATIVA ESTADÍSTICA A NIVEL DE PALABRA", font=("Arial", 16, "bold")).pack(pady=(0,5))
        self.lbl_status = tk.Label(self.root, text="Métrica de precisión de secuencia con penalización de longitud activada.", font=("Arial", 11), fg="#34495e")
        self.lbl_status.pack(pady=(0,10))
        
        self.btn_run = tk.Button(self.root, text="🔬 Iniciar Evaluación de Secuencias", font=("Arial", 12, "bold"), bg="#8e44ad", fg="white", command=self.iniciar_evaluacion)
        self.btn_run.pack(pady=5)
        
        self.frame_grafico = tk.Frame(self.root, bg="white", relief=tk.SUNKEN, bd=2)
        self.frame_grafico.pack(fill=tk.BOTH, expand=True, pady=10)

    def iniciar_evaluacion(self):
        self.btn_run.config(state=tk.DISABLED)
        for widget in self.frame_grafico.winfo_children():
            widget.destroy()
        threading.Thread(target=self.proceso_evaluacion, daemon=True).start()

    def evaluar_arquitectura(self, nombre, probabilidades, n_palabras):
        scores_top1 = []
        scores_top3 = []
        
        for item in self.indices_palabras:
            verdadera = item['verdadera'].lower()
            start = item['start']
            end = item['end']
            
            # 1. Reconstruir cadena real
            true_chars = ["space" if c == " " else c for c in verdadera]
            len_true = len(true_chars)
            
            # 2. Extraer probabilidades solo de los sonidos detectados en esta palabra
            probs_palabra = probabilidades[start:end]
            len_pred = len(probs_palabra)
            
            # 3. PENALIZADOR DE LONGITUD: El denominador es la longitud más larga
            max_len = max(len_true, len_pred)
            if max_len == 0: continue
            
            # --- CÁLCULO TOP-1 ---
            pred_indices = np.argmax(probs_palabra, axis=1)
            pred_chars = [self.clases[idx] for idx in pred_indices]
            
            aciertos_1 = 0
            # Zip empareja hasta la longitud más corta automáticamente (alineación)
            for v, p in zip(true_chars, pred_chars):
                if v == p: aciertos_1 += 1
                
            scores_top1.append(aciertos_1 / max_len)
            
            # --- CÁLCULO TOP-3 ---
            aciertos_3 = 0
            for i, v in enumerate(true_chars):
                if i < len_pred:
                    top3_idx = np.argsort(probs_palabra[i])[-3:]
                    top3_chars = [self.clases[idx] for idx in top3_idx]
                    if v in top3_chars:
                        aciertos_3 += 1
                        
            scores_top3.append(aciertos_3 / max_len)
            
        p_top1 = np.mean(scores_top1)
        error_top1 = 1.96 * np.std(scores_top1) / np.sqrt(n_palabras) if n_palabras > 0 else 0
        
        p_top3 = np.mean(scores_top3)
        error_top3 = 1.96 * np.std(scores_top3) / np.sqrt(n_palabras) if n_palabras > 0 else 0
        
        self.resultados.append({
            'nombre': nombre,
            'p': p_top1,
            'acc_pct': p_top1 * 100,
            'error': error_top1 * 100,
            'p_top3': p_top3,
            'top3_pct': p_top3 * 100,
            'error_top3': error_top3 * 100
        })
        self.root.after(0, lambda: self.lbl_status.config(text=f"[+] {nombre} evaluada con éxito.", fg="#27ae60"))

    def proceso_evaluacion(self):
        try:
            self.root.after(0, lambda: self.lbl_status.config(text="Cargando KAD y Clases...", fg="#2980b9"))
            self.clases = np.load(CLASSES_PATH)
            self.modelo_kad = load_model(MODEL_KAD_PATH)
            
            self.root.after(0, lambda: self.lbl_status.config(text="Procesando Audios Reales con KAD...", fg="#e67e22"))
            self.cargar_datos_dinamicos()
            
            n_palabras = len(self.indices_palabras)
            if n_palabras == 0: raise ValueError("El dataset está vacío o KAD falló al extraer secuencias.")

            self.resultados = []
            
            # --- ARQUITECTURA 1 ---
            ruta_single = resolve('modelo_actual_cnn.h5')
            if os.path.exists(ruta_single):
                self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 1 (Modelo Único)..."))
                modelo_single = load_model(ruta_single)
                probs_single = modelo_single.predict(self.X_val, verbose=0)
                self.evaluar_arquitectura("CNN Única", probs_single, n_palabras)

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
                self.evaluar_arquitectura("Ensemble 5 Modelos", probs_stack, n_palabras)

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
                self.evaluar_arquitectura("Criptografía ECOC", probs_ecoc, n_palabras)

            # --- ARQUITECTURA 4 (OVR VOTACIÓN DIRECTA) ---
            self.root.after(0, lambda: self.lbl_status.config(text="Evaluando Arquitectura 4 (OVR Directo)..."))
            try:
                opiniones_ovr = []
                todos_cargados = True
                for nombre_tecla in self.clases:
                    tecla_segura = "espacio" if nombre_tecla == "space" else nombre_tecla
                    ruta_esp = resolve(f"modelo_especialista_{tecla_segura}.h5")
                    if not os.path.exists(ruta_esp):
                        todos_cargados = False
                        break
                    
                    esp_model = load_model(ruta_esp)
                    opiniones_ovr.append(esp_model.predict(self.X_val, verbose=0))
                    
                if todos_cargados:
                    probs_ovr_directo = np.hstack(opiniones_ovr)
                    self.evaluar_arquitectura("Votación OVR", probs_ovr_directo, n_palabras)
            except Exception as e:
                print(f"[-] Error evaluando OVR: {e}")

            if not self.resultados:
                raise ValueError("No se encontraron los modelos de ninguna arquitectura.")

            self.root.after(0, lambda: self.lbl_status.config(text="Generando gráfico estadístico...", fg="#27ae60"))
            self.generar_reporte(n_palabras)
            
        except Exception as e:
            self.root.after(0, lambda err=str(e): messagebox.showerror("Error", f"Fallo en evaluación:\n{err}"))
            self.root.after(0, lambda: self.btn_run.config(state=tk.NORMAL))

    def cargar_datos_dinamicos(self):
        csv_path = resolve(CSV_METADATOS)
        df = pd.read_csv(csv_path)
        
        self.indices_palabras = []
        spectrograms = []
        audios_procesados = 0
        teclas_extraidas = 0
        
        for _, row in df.iterrows():
            audio_rel_path = str(row['archivo']).replace('\\', os.sep).replace('/', os.sep)
            audio_path = resolve(audio_rel_path)
            etiqueta_palabra = str(row['etiqueta'])
            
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
            
            # KAD al 0.70 de tolerancia
            for i, pred in enumerate(predicciones_kad):
                if pred[0] > 0.70: 
                    t = timestamps[i]
                    if t - ultimo_hit > 0.25:
                        zonas_interes.append(t)
                        ultimo_hit = t
            
            # GUARDAMOS LA REFERENCIA DE DÓNDE EMPIEZA LA PALABRA
            start_idx = len(spectrograms)
            
            # Procesamos todos los golpes que KAD haya escuchado (sean más o menos que la palabra real)
            for t_aprox in zonas_interes:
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
                teclas_extraidas += 1
                
            end_idx = len(spectrograms)
            
            # Si hemos extraído al menos 1 letra, guardamos la palabra entera como un bloque
            if end_idx > start_idx:
                self.indices_palabras.append({
                    'verdadera': etiqueta_palabra,
                    'start': start_idx,
                    'end': end_idx
                })
                audios_procesados += 1

        print(f"\n[*] SECUENCIAS EXTRAÍDAS: {audios_procesados} palabras (con un total de {teclas_extraidas} pulsaciones detectadas).")
        self.X_val = np.array(spectrograms)[..., np.newaxis]

    def generar_reporte(self, n_palabras):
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
            se_pool = np.sqrt(p_pool * (1 - p_pool) * (2 / n_palabras)) if p_pool > 0 else 0.0001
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
        
        barras1 = ax.bar(x - width/2, prec_top1, width, yerr=err_top1, capsize=5, alpha=0.8, color='#3498db', label='Top-1 (Firma Exacta)')
        barras3 = ax.bar(x + width/2, prec_top3, width, yerr=err_top3, capsize=5, alpha=0.9, color=colores_top3, label='Top-3 (Ataque Diccionario)')
        
        ax.set_ylabel('Precisión por Secuencia (%)', fontsize=12)
        ax.set_title(f'Evaluación a Nivel de Palabra (Penalizada por Longitud) | Muestra: N={n_palabras} Palabras', fontsize=14, fontweight='bold', pad=20)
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
        self.root.after(0, lambda: self.lbl_status.config(text=f"✅ Evaluación de Secuencias Finalizada.", fg="#27ae60"))

if __name__ == "__main__":
    root = tk.Tk()
    app = EvaluadorArquitecturasGUI(root)
    root.mainloop()