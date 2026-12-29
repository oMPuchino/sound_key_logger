import os
import sys
import glob
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import pandas as pd
import numpy as np
import librosa
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

class VisorLDAGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Análisis Forense Acústico (Clustering LDA)")
        self.root.geometry("1000x700")
        self.root.configure(bg="#2C3E50", padx=10, pady=10)

        self.figure = None
        self.canvas = None

        self.setup_ui()
        threading.Thread(target=self.procesar_y_dibujar, daemon=True).start()

    def setup_ui(self):
        # Cabecera
        tk.Label(self.root, text="Visualizador de Espacio Latente (LDA)", font=("Arial", 16, "bold"), bg="#2C3E50", fg="white").pack(pady=(0, 5))
        self.lbl_status = tk.Label(self.root, text="🔍 Buscando datasets y extrayendo acústica... (Esto puede tardar un poco)", font=("Arial", 11, "italic"), bg="#2C3E50", fg="#F1C40F")
        self.lbl_status.pack(pady=(0, 10))

        # Contenedor para el gráfico
        self.frame_plot = tk.Frame(self.root, bg="#111111")
        self.frame_plot.pack(fill=tk.BOTH, expand=True)

    def procesar_y_dibujar(self):
        try:
            # 1. Buscar todos los datasets que sigan el patrón auto-incremental
            patron_audios = resolve('dataset_audio_*.wav')
            archivos_audio = glob.glob(patron_audios)
            
            # Si no hay con números, buscamos el original sin número
            if not archivos_audio and os.path.exists(resolve('dataset_audio.wav')):
                archivos_audio = [resolve('dataset_audio.wav')]

            if not archivos_audio:
                raise FileNotFoundError("No se encontraron archivos dataset_audio_X.wav")

            X_features = []
            y_labels = []

            # 2. Extracción de características (Exactamente igual que la CNN)
            for audio_path in archivos_audio:
                # Deducir el nombre del CSV correspondiente
                nombre_base = os.path.basename(audio_path).replace('audio', 'labels').replace('.wav', '.csv')
                csv_path = resolve(nombre_base)
                
                if not os.path.exists(csv_path): continue

                audio_data, sr = librosa.load(audio_path, sr=None)
                df = pd.read_csv(csv_path)

                for index, row in df.iterrows():
                    tecla = row['tecla']
                    t_press = row['timestamp_press']
                    
                    # Francotirador de Alineación
                    start_macro = int((t_press - 0.1) * sr)
                    end_macro = int((t_press + 0.15) * sr)
                    if start_macro < 0 or end_macro > len(audio_data): continue
                    
                    macro_chunk = audio_data[start_macro:end_macro]
                    onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
                    
                    if len(onsets) > 0:
                        t_exact_global = (start_macro / sr) + librosa.frames_to_time(onsets, sr=sr)[0]
                    else:
                        t_exact_global = t_press
                    
                    start_sample = int((t_exact_global - WINDOW_BEFORE) * sr)
                    end_sample = int((t_exact_global + WINDOW_AFTER) * sr)
                    if start_sample < 0 or end_sample > len(audio_data): continue
                    
                    chunk = audio_data[start_sample:end_sample]
                    
                    # Espectrograma y Normalización Local
                    mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
                    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                    mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
                    
                    # APLASTAR: Para LDA necesitamos un vector 1D, no una imagen 2D
                    vector_1d = mel_norm.flatten()
                    
                    X_features.append(vector_1d)
                    y_labels.append(tecla)

            # --- INICIO LÓGICA DE BALANCEO ESTRICTO (UNDERSAMPLING) ---
            X_raw = np.array(X_features)
            y_raw = np.array(y_labels)

            # 1. Contamos cuántas muestras hay de cada clase
            clases_unicas, conteos = np.unique(y_raw, return_counts=True)
            min_muestras = np.min(conteos) # El eslabón más débil
            
            clase_mas_debil = clases_unicas[np.argmin(conteos)]
            self.root.after(0, lambda: print(f"[*] Balanceo LDA: La clase minoritaria es '{clase_mas_debil}' con {min_muestras} muestras. Recortando el resto..."))

            X_balanceado = []
            y_balanceado = []

            # 2. Extraemos exactamente 'min_muestras' de cada clase al azar
            for clase in clases_unicas:
                indices_clase = np.where(y_raw == clase)[0]
                # Elegimos al azar sin repetir
                indices_seleccionados = np.random.choice(indices_clase, min_muestras, replace=False)
                
                for idx in indices_seleccionados:
                    X_balanceado.append(X_raw[idx])
                    y_balanceado.append(y_raw[idx])

            X = np.array(X_balanceado)
            y_labels_bal = np.array(y_balanceado)
            # --- FIN LÓGICA DE BALANCEO ---

            self.root.after(0, lambda: self.lbl_status.config(text=f"⚙️ Aplicando LDA equilibrado a {len(X)} muestras ({min_muestras} por tecla)...", fg="#3498DB"))

            le = LabelEncoder()
            y = le.fit_transform(y_labels_bal)
            # 3. Aplicar Linear Discriminant Analysis (Reducción a 2D)
            # Nota: Si el número de clases es muy alto o hay pocos datos, LDA puede tardar unos segundos
            lda = LinearDiscriminantAnalysis(n_components=2)
            X_lda = lda.fit_transform(X, y)

            # 4. Dibujar en Tkinter
            self.root.after(0, self.dibujar_grafico, X_lda, y, le.classes_)

        except Exception as e:
            self.root.after(0, lambda msg=str(e): self.lbl_status.config(text=f"❌ Error: {msg}", fg="#E74C3C"))

    def dibujar_grafico(self, X_lda, y_encoded, clases):
        self.lbl_status.config(text=f"✅ Mapeo LDA Completado. (Nubes separadas = Alta precisión. Nubes solapadas = Confusión).", fg="#2ECC71")
        
        self.figure = plt.Figure(figsize=(10, 6), dpi=100)
        ax = self.figure.add_subplot(111)
        
        # Colores consistentes
        cmap = plt.get_cmap('tab20')
        colores = [cmap(i % 20) for i in range(len(clases))]

        # Dibujar cada clase por separado para generar la leyenda
        for i, clase_nombre in enumerate(clases):
            indices = np.where(y_encoded == i)
            # Solo pintamos si la clase tiene datos
            if len(indices[0]) > 0:
                ax.scatter(X_lda[indices, 0], X_lda[indices, 1], 
                           alpha=0.7, label=clase_nombre.upper(), color=colores[i], edgecolors='w', linewidth=0.5)

        ax.set_title("Separabilidad Acústica del Teclado (2D Projection)", fontsize=14, pad=15)
        ax.set_xlabel("Componente Discriminante 1")
        ax.set_ylabel("Componente Discriminante 2")
        
        # Leyenda fuera del gráfico para que no tape los puntos
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), title="Teclas", fontsize='small')
        self.figure.tight_layout()

        # Incrustar matplotlib en Tkinter
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame_plot)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = VisorLDAGUI(root)
    root.mainloop()