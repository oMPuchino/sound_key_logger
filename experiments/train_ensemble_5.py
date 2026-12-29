import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GaussianNoise
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

DATASETS_A_CARGAR = [
    ('dataset_audio_0.wav', 'dataset_labels_0.csv'),
    ('dataset_audio_1.wav', 'dataset_labels_1.csv'),
    ('dataset_audio_2.wav', 'dataset_labels_2.csv'),
    ('dataset_audio_3.wav', 'dataset_labels_3.csv')
]

WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

class TrainingLaboratoryGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratorio CNN - Generador de Ensemble (5 Expertos)")
        self.root.geometry("900x700")
        self.root.configure(padx=20, pady=20)

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.num_classes = 0
        self.is_training = False
        self.run_counter = 1

        self.setup_ui()
        threading.Thread(target=self.load_and_preprocess_data, daemon=True).start()

    def setup_ui(self):
        tk.Label(self.root, text="Forja de Modelos: El Consejo de Sabios", font=("Arial", 16, "bold")).pack(pady=(0, 5))
        self.lbl_status = tk.Label(self.root, text="⏳ Cargando y procesando audios...", font=("Arial", 11, "italic"), fg="#E74C3C")
        self.lbl_status.pack(pady=(0, 15))

        frame_config = tk.LabelFrame(self.root, text="⚙️ Parámetros Base", font=("Arial", 10, "bold"), padx=15, pady=10)
        frame_config.pack(fill=tk.X, pady=10)

        self.var_epochs = tk.IntVar(value=30)
        self.var_batch = tk.IntVar(value=32)
        self.var_lr = tk.DoubleVar(value=0.001)

        params = [
            ("Épocas Máximas:", self.var_epochs),
            ("Batch Size:", self.var_batch),
            ("Learning Rate Base:", self.var_lr),
        ]

        for i, (text, var) in enumerate(params):
            tk.Label(frame_config, text=text).grid(row=i//3, column=(i%3)*2, sticky="e", padx=5, pady=5)
            tk.Entry(frame_config, textvariable=var, width=10).grid(row=i//3, column=(i%3)*2+1, sticky="w", padx=5, pady=5)

        self.btn_train = tk.Button(self.root, text="🚀 Reclutar y Entrenar a los 5 Expertos", font=("Arial", 12, "bold"), bg="#8E44AD", fg="white", state=tk.DISABLED, command=self.start_training)
        self.btn_train.pack(pady=15)

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.root, variable=self.progress_var, maximum=5)
        self.progress_bar.pack(fill=tk.X, pady=5)

        frame_results = tk.LabelFrame(self.root, text="📊 Rendimiento del Equipo", font=("Arial", 10, "bold"), padx=10, pady=10)
        frame_results.pack(fill=tk.BOTH, expand=True)

        columns = ("Modelo", "Especialidad", "Filtros", "Ruido", "Dropout", "Precisión Individual")
        self.tree = ttk.Treeview(frame_results, columns=columns, show="headings", height=6)
        
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=120, anchor=tk.CENTER)
        
        self.tree.pack(fill=tk.BOTH, expand=True)

    # ==========================================
    # LÓGICA DE DATOS (Mantenida intacta)
    # ==========================================
    def load_and_preprocess_data(self):
        try:
            spectrograms, labels = [], []
            for audio_filename, csv_filename in DATASETS_A_CARGAR:
                audio_path = resolve(audio_filename)
                csv_path = resolve(csv_filename)
                
                if not os.path.exists(audio_path) or not os.path.exists(csv_path):
                    continue
                    
                audio_data, sr = librosa.load(audio_path, sr=None) 
                df = pd.read_csv(csv_path)
                
                for index, row in df.iterrows():
                    tecla = row['tecla']
                    t_press = row['timestamp_press']
                    
                    start_macro = int((t_press - 0.1) * sr)
                    end_macro = int((t_press + 0.15) * sr)
                    
                    if start_macro < 0 or end_macro > len(audio_data): continue
                    macro_chunk = audio_data[start_macro:end_macro]
                    
                    onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
                    if len(onsets) > 0:
                        t_exact_relative = librosa.frames_to_time(onsets, sr=sr)[0]
                        t_exact_global = (start_macro / sr) + t_exact_relative
                    else:
                        t_exact_global = t_press
                    
                    start_sample = int((t_exact_global - WINDOW_BEFORE) * sr)
                    end_sample = int((t_exact_global + WINDOW_AFTER) * sr)
                    
                    if start_sample < 0 or end_sample > len(audio_data): continue
                    chunk = audio_data[start_sample:end_sample]
                    
                    mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
                    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                    mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
                    
                    spectrograms.append(mel_norm)
                    labels.append(tecla)

            X_raw = np.array(spectrograms)
            X = X_raw[..., np.newaxis]
            
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(np.array(labels))
            y_categorical = to_categorical(y_encoded)

            np.save(resolve('clases_teclas.npy'), label_encoder.classes_)

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
            self.num_classes = len(label_encoder.classes_)

            self.root.after(0, self.data_loaded_success)

        except Exception as e:
            self.root.after(0, lambda msg=str(e): messagebox.showerror("Error", f"Fallo al cargar:\n{msg}"))
            self.root.after(0, lambda: self.lbl_status.config(text="❌ Error cargando datos.", fg="#E74C3C"))
    
    def data_loaded_success(self):
        self.lbl_status.config(text=f"✅ Base de datos unificada en RAM. (Muestras: {len(self.X_train) + len(self.X_test)})", fg="#28B463")
        self.btn_train.config(state=tk.NORMAL)

    # ==========================================
    # LÓGICA DE ENTRENAMIENTO DEL ENSEMBLE
    # ==========================================
    def start_training(self):
        if self.is_training: return
        self.is_training = True
        self.btn_train.config(state=tk.DISABLED, text="Entrenando al Equipo...")
        
        # Limpiar tabla
        for item in self.tree.get_children():
            self.tree.delete(item)

        params = {
            'epochs': self.var_epochs.get(),
            'batch': self.var_batch.get(),
            'lr': self.var_lr.get()
        }

        threading.Thread(target=self.train_ensemble_worker, args=(params,), daemon=True).start()

    def build_expert_model(self, filtros, dropout, ruido):
        """Construye un modelo con arquitectura forzada para especializarlo"""
        model = Sequential([
            GaussianNoise(ruido, input_shape=self.X_train.shape[1:]),
            
            Conv2D(filtros, kernel_size=(3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            
            Conv2D(filtros * 2, kernel_size=(3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),

            Conv2D(filtros * 4, kernel_size=(3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            
            Flatten(),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(dropout),
            Dense(self.num_classes, activation='softmax')
        ])
        return model

    def train_ensemble_worker(self, params):
        try:
            # Calcular pesos de clase una sola vez
            y_integers = np.argmax(self.y_train, axis=1)
            pesos_diccionario = dict(enumerate(compute_class_weight('balanced', classes=np.unique(y_integers), y=y_integers)))

            # ----------------------------------------------------
            # LOS 5 PERFILES DE ESPECIALISTAS
            # ----------------------------------------------------
            expertos = [
                {"id": 1, "nombre": "El Generalista", "filtros": 32, "dropout": 0.3, "ruido": 0.02},
                {"id": 2, "nombre": "El Sordo (Anti-Ecos)", "filtros": 32, "dropout": 0.3, "ruido": 0.15},
                {"id": 3, "nombre": "El Detallista (Profundo)", "filtros": 64, "dropout": 0.4, "ruido": 0.01},
                {"id": 4, "nombre": "El Global (Superficial)","filtros": 16, "dropout": 0.2, "ruido": 0.02},
                {"id": 5, "nombre": "El Estricto (Anti-Memoria)","filtros": 32, "dropout": 0.6, "ruido": 0.05}
            ]

            for i, exp in enumerate(expertos):
                self.root.after(0, lambda n=exp["nombre"]: self.lbl_status.config(text=f"🧠 Forjando Modelo {n}... Mira la consola.", fg="#2980B9"))
                
                model = self.build_expert_model(exp["filtros"], exp["dropout"], exp["ruido"])
                model.compile(optimizer=Adam(learning_rate=params['lr']), loss='categorical_crossentropy', metrics=['accuracy'])
                
                nombre_archivo = resolve(f"modelo_experto_{exp['id']}.h5")
                
                # Callbacks para guardar siempre la mejor versión de cada experto
                callbacks = [
                    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
                    ModelCheckpoint(nombre_archivo, monitor='val_accuracy', save_best_only=True, verbose=0)
                ]

                # Entrenamiento (Bagging: Podrías hacer que cada uno viera datos distintos, pero con pesos distintos basta)
                print(f"\n[{exp['id']}/5] ENTRENANDO A: {exp['nombre']}")
                model.fit(
                    self.X_train, self.y_train,
                    epochs=params['epochs'],
                    batch_size=params['batch'],
                    validation_data=(self.X_test, self.y_test),
                    #class_weight=pesos_diccionario,
                    callbacks=callbacks,
                    verbose=1
                )

                # Evaluar para la UI
                model.load_weights(nombre_archivo) # Asegurar cargar el mejor peso
                _, acc = model.evaluate(self.X_test, self.y_test, verbose=0)
                
                # Insertar en tabla
                self.root.after(0, lambda e=exp, a=acc: self.tree.insert("", tk.END, values=(
                    f"Experto {e['id']}", e["nombre"], e["filtros"], f"{e['ruido']*100}%", e["dropout"], f"{a*100:.2f}%"
                )))
                
                # Actualizar barra
                self.root.after(0, lambda val=i+1: self.progress_var.set(val))

            self.root.after(0, self.training_finished)

        except Exception as e:
            self.root.after(0, lambda err=str(e): messagebox.showerror("Error en Entrenamiento", err))
            self.root.after(0, self.reset_ui)

    def training_finished(self):
        self.lbl_status.config(text=f"✅ Los 5 Expertos han sido entrenados y guardados en disco. ¡Equipo listo!", fg="#28B463")
        messagebox.showinfo("Éxito", "Todos los modelos se han guardado como 'modelo_experto_1.h5', 'modelo_experto_2.h5', etc.")
        self.reset_ui()

    def reset_ui(self):
        self.is_training = False
        self.btn_train.config(state=tk.NORMAL, text="🚀 Reentrenar al Equipo")
        self.progress_var.set(5)

if __name__ == "__main__":
    root = tk.Tk()
    app = TrainingLaboratoryGUI(root)
    root.mainloop()