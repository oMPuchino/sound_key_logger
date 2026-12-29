import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.callbacks as callbacks
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURACIÓN DE RUTAS Y PARÁMETROS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
AUDIO_FILE = resolve('dataset_kad_audio.wav')
CSV_FILE = resolve('dataset_kad_labels.csv')
MODEL_SAVE_PATH = resolve('modelo_kad_binario.h5')

# ¡IMPORTANTE! Para KAD, usamos una ventana un poco más corta que la CNN principal 
# porque solo queremos detectar el "golpe" inicial, no la tecla entera.
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.05  # Solo 100ms totales para ser ultra-rápidos
N_MELS = 64          # Menos resolución para mayor velocidad de predicción en directo

class EntrenadorKAD_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Entrenamiento de IA Segmentadora (KAD)")
        self.root.geometry("800x650")
        self.root.configure(bg="#2C3E50", padx=20, pady=20)

        self.X_train, self.X_test = None, None
        self.y_train, self.y_test = None, None
        self.is_training = False
        self.history = None

        self.setup_ui()
        
        # Iniciar carga de datos
        threading.Thread(target=self.load_and_preprocess_data, daemon=True).start()

    def setup_ui(self):
        # --- CABECERA ---
        tk.Label(self.root, text="Entrenador de Segmentación KAD (Binario)", font=("Arial", 16, "bold"), bg="#2C3E50", fg="white").pack(pady=(0, 5))
        self.lbl_status = tk.Label(self.root, text="⏳ Cargando datos KAD y extrayendo espectrogramas...", font=("Arial", 11, "italic"), bg="#2C3E50", fg="#F1C40F")
        self.lbl_status.pack(pady=(0, 15))

        # --- PARÁMETROS DE ENTRENAMIENTO ---
        frame_config = tk.LabelFrame(self.root, text="⚙️ Configuración KAD (Modelo Ligero)", font=("Arial", 10, "bold"), bg="#34495E", fg="white", padx=15, pady=10)
        frame_config.pack(fill=tk.X, pady=10)

        self.var_epochs = tk.IntVar(value=15)
        self.var_batch = tk.IntVar(value=64) # Batch más grande porque los datos son pequeños
        self.var_lr = tk.DoubleVar(value=0.001)

        tk.Label(frame_config, text="Épocas:", bg="#34495E", fg="#BDC3C7").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        tk.Entry(frame_config, textvariable=self.var_epochs, width=10).grid(row=0, column=1, padx=5, pady=5, sticky="w")

        tk.Label(frame_config, text="Batch Size:", bg="#34495E", fg="#BDC3C7").grid(row=0, column=2, padx=5, pady=5, sticky="e")
        tk.Entry(frame_config, textvariable=self.var_batch, width=10).grid(row=0, column=3, padx=5, pady=5, sticky="w")

        tk.Label(frame_config, text="Learning Rate:", bg="#34495E", fg="#BDC3C7").grid(row=0, column=4, padx=5, pady=5, sticky="e")
        tk.Entry(frame_config, textvariable=self.var_lr, width=10).grid(row=0, column=5, padx=5, pady=5, sticky="w")

        # --- BOTÓN ENTRENAR ---
        self.btn_train = tk.Button(self.root, text="🚀 Iniciar Entrenamiento Binario", font=("Arial", 12, "bold"), bg="#2980B9", fg="white", state=tk.DISABLED, command=self.start_training)
        self.btn_train.pack(pady=15)

        # --- BARRA DE PROGRESO ---
        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(self.root, variable=self.progress_var, maximum=100).pack(fill=tk.X, pady=5)

        # --- CONSOLA DE RESULTADOS ---
        frame_results = tk.LabelFrame(self.root, text="📊 Resultados Finales", font=("Arial", 10, "bold"), bg="#34495E", fg="white", padx=10, pady=10)
        frame_results.pack(fill=tk.BOTH, expand=True, pady=10)

        self.txt_console = tk.Text(frame_results, height=8, bg="#111111", fg="#2ECC71", font=("Courier New", 11), state=tk.DISABLED)
        self.txt_console.pack(fill=tk.BOTH, expand=True)

        self.btn_plot = tk.Button(self.root, text="📈 Ver Gráfica de Aprendizaje", font=("Arial", 11, "bold"), bg="#8E44AD", fg="white", state=tk.DISABLED, command=self.show_plot)
        self.btn_plot.pack(pady=10)

    # ==========================================
    # LÓGICA DE DATOS
    # ==========================================
    def load_and_preprocess_data(self):
        try:
            if not os.path.exists(AUDIO_FILE) or not os.path.exists(CSV_FILE):
                raise FileNotFoundError("No se encontró dataset_kad_audio.wav o dataset_kad_labels.csv. ¿Ejecutaste el paso anterior?")

            audio_data, sr = librosa.load(AUDIO_FILE, sr=None) 
            df = pd.read_csv(CSV_FILE)
            
            spectrograms = []
            labels = []
            
            for index, row in df.iterrows():
                label = int(row['label'])
                t_event = row['timestamp']
                
                start_sample = int((t_event - WINDOW_BEFORE) * sr)
                end_sample = int((t_event + WINDOW_AFTER) * sr)
                
                if start_sample < 0 or end_sample > len(audio_data):
                    continue
                    
                chunk = audio_data[start_sample:end_sample]
                mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                
                spectrograms.append(mel_spec_db)
                labels.append(label)

            X_raw = np.array(spectrograms)
            X = X_raw[..., np.newaxis]
            X = (X - np.min(X)) / (np.max(X) - np.min(X))

            y = np.array(labels) # Ya son 0 y 1, no hace falta to_categorical (Usaremos Sigmoid)

            # Dividir datos equilibradamente
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            self.root.after(0, lambda: self.lbl_status.config(text=f"✅ Datos KAD cargados. (Total muestras: {len(X)})", fg="#2ECC71"))
            self.root.after(0, lambda: self.btn_train.config(state=tk.NORMAL))

        except Exception as e:
            self.root.after(0, lambda msg=str(e): self.log_to_console(f"[-] ERROR AL CARGAR DATOS:\n{msg}", color="#E74C3C"))
            self.root.after(0, lambda: self.lbl_status.config(text="❌ Error crítico de carga.", fg="#E74C3C"))

    # ==========================================
    # LÓGICA DE ENTRENAMIENTO (CNN MINIATURA)
    # ==========================================
    def start_training(self):
        if self.is_training: return
        self.is_training = True
        self.btn_train.config(state=tk.DISABLED, text="Entrenando KAD...")
        self.btn_plot.config(state=tk.DISABLED)
        self.lbl_status.config(text="⚙️ Entrenando modelo...", fg="#F39C12")
        self.progress_var.set(0)
        self.clear_console()
        
        epochs = self.var_epochs.get()
        batch = self.var_batch.get()
        lr = self.var_lr.get()

        threading.Thread(target=self.train_worker, args=(epochs, batch, lr), daemon=True).start()

    def train_worker(self, epochs, batch, lr):
        try:
            # ARQUITECTURA ULTRA-LIGERA: Solo queremos distinguir ruido de tecla
           # ARQUITECTURA ULTRA-LIGERA: Solo queremos distinguir ruido de tecla
            model = Sequential([
                # Añadimos padding='same' para que TensorFlow rellene con ceros si la imagen se encoge demasiado
                Conv2D(16, kernel_size=(3, 3), activation='relu', padding='same', input_shape=self.X_train.shape[1:]),
                MaxPooling2D(pool_size=(2, 2), padding='same'),
                BatchNormalization(), # Ayuda a que aprenda rapidísimo
                
                Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'),
                MaxPooling2D(pool_size=(2, 2), padding='same'), # ¡Aquí era donde petaba!
                
                Flatten(),
                Dense(32, activation='relu'),
                Dropout(0.3),
                # UNA SOLA NEURONA DE SALIDA: 0 (Ruido) o 1 (Tecla)
                Dense(1, activation='sigmoid') 
            ])

            optimizer = Adam(learning_rate=lr)
            # binary_crossentropy porque es un problema de Sí/No
            model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

            class TkinterCallback(callbacks.Callback):
                def __init__(self, gui):
                    self.gui = gui
                def on_epoch_end(self, epoch, logs=None):
                    progress = ((epoch + 1) / epochs) * 100
                    acc = logs.get('val_accuracy') * 100
                    self.gui.root.after(0, lambda p=progress, a=acc: self.update_progress(p, a))

            self.history = model.fit(
                self.X_train, self.y_train, 
                epochs=epochs, batch_size=batch, 
                validation_data=(self.X_test, self.y_test), 
                callbacks=[TkinterCallback(self)], verbose=0
            )

            # Evaluar Final
            loss, accuracy = model.evaluate(self.X_test, self.y_test, verbose=0)
            
            # Guardar el mini-modelo
            model.save(MODEL_SAVE_PATH)

            self.root.after(0, lambda acc=accuracy: self.training_finished(acc))

        except Exception as e:
            self.root.after(0, lambda msg=str(e): self.log_to_console(f"[-] ERROR EN ENTRENAMIENTO:\n{msg}", color="#E74C3C"))
            self.root.after(0, self.reset_ui)

    # ==========================================
    # ACTUALIZACIONES UI
    # ==========================================
    def update_progress(self, progress, val_acc):
        self.progress_var.set(progress)
        self.lbl_status.config(text=f"⚙️ Entrenando... Precisión Validación: {val_acc:.1f}%", fg="#F1C40F")

    def training_finished(self, accuracy):
        acc_str = f"{accuracy * 100:.2f}%"
        self.log_to_console(f"[*] ENTRENAMIENTO KAD COMPLETADO.")
        self.log_to_console(f"[+] Precisión discriminando teclas vs ruido: {acc_str}")
        self.log_to_console(f"[+] Modelo ligero guardado en:\n{MODEL_SAVE_PATH}")
        
        self.lbl_status.config(text=f"✅ KAD Entrenado y Guardado. Precisión Final: {acc_str}", fg="#2ECC71")
        self.btn_plot.config(state=tk.NORMAL)
        self.reset_ui()

    def reset_ui(self):
        self.is_training = False
        self.btn_train.config(state=tk.NORMAL, text="🚀 Iniciar Entrenamiento Binario")

    def show_plot(self):
        if not self.history: return
        plt.figure(figsize=(8, 4))
        plt.plot(self.history.history['accuracy'], label='Precisión (Entrenamiento)')
        plt.plot(self.history.history['val_accuracy'], label='Precisión (Validación/Test)')
        plt.title('evolución del aprendizaje')
        plt.xlabel('Época')
        plt.ylabel('Precisión')
        plt.legend()
        plt.show()

    def log_to_console(self, text, color="#2ECC71"):
        self.txt_console.config(state=tk.NORMAL, fg=color)
        self.txt_console.insert(tk.END, text + "\n")
        self.txt_console.see(tk.END)
        self.txt_console.config(state=tk.DISABLED)

    def clear_console(self):
        self.txt_console.config(state=tk.NORMAL)
        self.txt_console.delete(1.0, tk.END)
        self.txt_console.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = EntrenadorKAD_GUI(root)
    root.mainloop()