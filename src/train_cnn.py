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
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GaussianNoise
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import keras_tuner as kt

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

# Cargamos los 4 datasets (del 0 al 3)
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
        self.root.title("Laboratorio CNN - Undersampling Estricto")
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

    def dibujar_graficas(self, historial):
        import matplotlib.pyplot as plt
        
        plt.style.use('dark_background')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # ==========================================
        # 1. GRÁFICA DE PRECISIÓN (ACCURACY)
        # ==========================================
        ax1.plot(historial['accuracy'], label='Entrenamiento (Train)', color='#2ecc71', linewidth=2)
        ax1.plot(historial['val_accuracy'], label='Validación (Test)', color='#f1c40f', linewidth=2, linestyle='--')
        ax1.set_title('Evolución de la Precisión (Accuracy)', fontsize=14, fontweight='bold', color='white')
        ax1.set_xlabel('Épocas (Vueltas de aprendizaje)', color='#a0aec0')
        ax1.set_ylabel('Precisión (%)', color='#a0aec0')
        ax1.legend(facecolor='#121212', edgecolor='#4a5568')
        ax1.grid(color='#2d3748', linestyle='--', alpha=0.5)

        # ==========================================
        # 2. GRÁFICA DE PÉRDIDA (LOSS / ERROR)
        # ==========================================
        ax2.plot(historial['loss'], label='Entrenamiento (Train)', color='#e74c3c', linewidth=2)
        ax2.plot(historial['val_loss'], label='Validación (Test)', color='#3498db', linewidth=2, linestyle='--')
        ax2.set_title('Evolución del Error (Loss)', fontsize=14, fontweight='bold', color='white')
        ax2.set_xlabel('Épocas (Vueltas de aprendizaje)', color='#a0aec0')
        ax2.set_ylabel('Margen de Error', color='#a0aec0')
        ax2.legend(facecolor='#121212', edgecolor='#4a5568')
        ax2.grid(color='#2d3748', linestyle='--', alpha=0.5)

        plt.tight_layout()
        
        # Guardar la imagen automáticamente para usarla en el PowerPoint o Word
        ruta_imagen = resolve('curvas_aprendizaje.png')
        plt.savefig(ruta_imagen, dpi=300, transparent=True)
        print(f"\n✅ Gráficas guardadas en: {ruta_imagen}")
        
        # Mostrar la ventana al usuario
        plt.show()
    def setup_ui(self):
        tk.Label(self.root, text="Laboratorio de Entrenamiento CNN (Undersampling)", font=("Arial", 16, "bold")).pack(pady=(0, 5))
        self.lbl_status = tk.Label(self.root, text="⏳ Cargando y balanceando audios... Por favor, espera.", font=("Arial", 11, "italic"), fg="#E74C3C")
        self.lbl_status.pack(pady=(0, 15))

        frame_config = tk.LabelFrame(self.root, text="⚙️ Hiperparámetros del Modelo", font=("Arial", 10, "bold"), padx=15, pady=10)
        frame_config.pack(fill=tk.X, pady=10)

        self.var_epochs = tk.IntVar(value=20)
        self.var_batch = tk.IntVar(value=32)
        self.var_lr = tk.DoubleVar(value=0.001)
        self.var_dropout = tk.DoubleVar(value=0.5)
        self.var_filtros = tk.IntVar(value=32)

        params = [
            ("Épocas (Vueltas de entrenamiento):", self.var_epochs),
            ("Batch Size (Audios por lote):", self.var_batch),
            ("Learning Rate (Velocidad de apje.):", self.var_lr),
            ("Dropout (Evitar Overfitting 0.1-0.9):", self.var_dropout),
            ("Filtros Capa 1 (Complejidad visual):", self.var_filtros)
        ]

        for i, (text, var) in enumerate(params):
            tk.Label(frame_config, text=text).grid(row=i//3, column=(i%3)*2, sticky="e", padx=5, pady=5)
            tk.Entry(frame_config, textvariable=var, width=10).grid(row=i//3, column=(i%3)*2+1, sticky="w", padx=5, pady=5)

        self.btn_train = tk.Button(self.root, text="🚀 Entrenar Modelo Balanceado", font=("Arial", 12, "bold"), bg="#2E86C1", fg="white", state=tk.DISABLED, command=self.start_training)
        self.btn_train.pack(pady=15)

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.root, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=5)

        frame_results = tk.LabelFrame(self.root, text="📊 Historial de Pruebas", font=("Arial", 10, "bold"), padx=10, pady=10)
        frame_results.pack(fill=tk.BOTH, expand=True)

        columns = ("ID", "Épocas", "Batch", "LR", "Dropout", "Filtros", "Precisión (Test)")
        self.tree = ttk.Treeview(frame_results, columns=columns, show="headings", height=8)
        
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor=tk.CENTER)
        
        self.tree.pack(fill=tk.BOTH, expand=True)

    # ==========================================
    # LÓGICA DE DATOS Y UNDERSAMPLING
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
                    tecla = str(row['tecla']).strip()
                    t_press = row['timestamp_press']
                    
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
                    
                    mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
                    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                    mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
                    spectrograms.append(mel_norm)
                    labels.append(tecla)

            # --- APLICACIÓN DEL UNDERSAMPLING ESTRICTO ---
            labels_array = np.array(labels)
            X_raw = np.array(spectrograms)

            # 1. Contar cuántas muestras hay de cada clase
            unique_classes, counts = np.unique(labels_array, return_counts=True)
            
            # 2. Encontrar el límite (la clase con menos datos)
            min_samples = np.min(counts)
            clase_minoritaria = unique_classes[np.argmin(counts)]
            print(f"[*] Undersampling: La clase minoritaria es '{clase_minoritaria}' con {min_samples} muestras.")
            print(f"[*] Reduciendo TODAS las clases a {min_samples} muestras aleatorias...")

            X_balanced = []
            labels_balanced = []

            # 3. Extraer 'min_samples' aleatorios de cada clase
            np.random.seed(42) # Para que siempre borre los mismos aleatoriamente si lo repites
            for cls in unique_classes:
                idx_cls = np.where(labels_array == cls)[0]
                idx_selected = np.random.choice(idx_cls, min_samples, replace=False)
                
                X_balanced.extend(X_raw[idx_selected])
                labels_balanced.extend(labels_array[idx_selected])

            # 4. Sustituir los datos originales por los balanceados
            X_raw_bal = np.array(X_balanced)
            labels_bal = np.array(labels_balanced)

            # Formateo final para Keras
            X = X_raw_bal[..., np.newaxis]
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(labels_bal)
            y_categorical = to_categorical(y_encoded)

            np.save(resolve('clases_teclas.npy'), label_encoder.classes_)

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
            self.num_classes = len(label_encoder.classes_)

            self.root.after(0, lambda: self.data_loaded_success(len(labels_array), len(labels_bal), min_samples))

        except Exception as e:
            self.root.after(0, lambda msg=str(e): messagebox.showerror("Error", f"Fallo al cargar datos:\n{msg}"))
            self.root.after(0, lambda: self.lbl_status.config(text="❌ Error cargando datos.", fg="#E74C3C"))
    
    def data_loaded_success(self, originales, balanceados, min_samples):
        msg = f"✅ Balanceo listo. De {originales} audios, nos quedamos con {balanceados} ({min_samples} por tecla)."
        self.lbl_status.config(text=msg, fg="#28B463")
        self.btn_train.config(state=tk.NORMAL)

    # ==========================================
    # LÓGICA DE ENTRENAMIENTO
    # ==========================================
    def start_training(self):
        if self.is_training: return
        self.is_training = True
        self.btn_train.config(state=tk.DISABLED, text="Entrenando...")
        self.lbl_status.config(text="⚙️ Entrenando modelo... Revisa la consola de Python.", fg="#F39C12")
        self.progress_var.set(0)

        params = {
            'epochs': self.var_epochs.get(),
            'batch': self.var_batch.get(),
            'lr': self.var_lr.get(),
            'dropout': self.var_dropout.get(),
            'filtros': self.var_filtros.get()
        }

        threading.Thread(target=self.train_worker, args=(params,), daemon=True).start()

    def train_worker(self, params):
        try:
            # NOTA: Se ha eliminado el bloque de compute_class_weight 
            
            def build_model(hp):
                hp_filtros = hp.Int('filtros', min_value=32, max_value=64, step=32)
                hp_dropout = hp.Float('dropout', min_value=0.2, max_value=0.5, step=0.1)
                hp_lr = hp.Choice('learning_rate', values=[1e-3, 5e-4, 1e-4])
                hp_ruido = hp.Float('ruido_blanco', min_value=0.01, max_value=0.1, step=0.02)

                model = Sequential([
                    GaussianNoise(hp_ruido, input_shape=self.X_train.shape[1:]),
                    Conv2D(hp_filtros, kernel_size=(3, 3), activation='relu'),
                    BatchNormalization(),
                    MaxPooling2D(pool_size=(2, 2)),
                    Conv2D(hp_filtros * 2, kernel_size=(3, 3), activation='relu'),
                    BatchNormalization(),
                    MaxPooling2D(pool_size=(2, 2)),
                    Conv2D(hp_filtros * 4, kernel_size=(3, 3), activation='relu', padding='same'),
                    BatchNormalization(),
                    MaxPooling2D(pool_size=(2, 2)),
                    Flatten(),
                    Dense(256, activation='relu'),
                    BatchNormalization(),
                    Dropout(hp_dropout),
                    Dense(self.num_classes, activation='softmax')
                ])

                optimizer = Adam(learning_rate=hp_lr)
                model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
                return model

            tuner = kt.BayesianOptimization(
                build_model,
                objective='val_accuracy',
                max_trials=8,
                directory=TUNER_DIR,
                project_name='busqueda_acustica_bayesiana',
                overwrite=True
            )

            early_stop = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True)

            # Ya no le pasamos el parámetro class_weight porque los datos son físicamente iguales en número
            tuner.search(self.X_train, self.y_train, 
                         epochs=params['epochs'], 
                         batch_size=params['batch'], 
                         validation_data=(self.X_test, self.y_test), 
                         callbacks=[early_stop], 
                         verbose=1)
            best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]

            print("\n[*] Entrenando el modelo definitivo para extraer las gráficas...")
            best_model = build_model(best_hps)
            history = best_model.fit(self.X_train, self.y_train, 
                                     epochs=params['epochs'], 
                                     batch_size=params['batch'], 
                                     validation_data=(self.X_test, self.y_test), 
                                     callbacks=[early_stop], 
                                     verbose=1)

            loss, accuracy = best_model.evaluate(self.X_test, self.y_test, verbose=0)
            best_model.save(resolve('modelo_actual_cnn.h5'))

            # Lanzamos la gráfica de forma segura en el hilo principal
            self.root.after(0, lambda: self.dibujar_graficas(history.history))
            # -------------------------------------------------------------

            mensaje_exito = f"Campeón: Filtros={best_hps.get('filtros')} | LR={best_hps.get('learning_rate')} | Drop={best_hps.get('dropout')}"
            self.root.after(0, lambda: messagebox.showinfo("Optimización Completada", f"¡Pico encontrado!\n\n{mensaje_exito}\nPrecisión: {accuracy*100:.2f}%"))
            self.root.after(0, self.training_finished, params, accuracy)

        except Exception as e:
            self.root.after(0, lambda err=str(e): messagebox.showerror("Error en Búsqueda", err))
            self.root.after(0, self.reset_ui)

    def training_finished(self, params, accuracy):
        acc_str = f"{accuracy * 100:.2f}%"
        self.tree.insert("", tk.END, values=(
            f"Run #{self.run_counter}", params['epochs'], params['batch'], params['lr'], params['dropout'], params['filtros'], acc_str
        ))
        
        self.run_counter += 1
        self.lbl_status.config(text=f"✅ Entrenamiento finalizado. Precisión obtenida: {acc_str}", fg="#28B463")
        self.reset_ui()

    def reset_ui(self):
        self.is_training = False
        self.btn_train.config(state=tk.NORMAL, text="🚀 Entrenar Modelo Balanceado")
        self.progress_var.set(100)

if __name__ == "__main__":
    root = tk.Tk()
    app = TrainingLaboratoryGUI(root)
    root.mainloop()