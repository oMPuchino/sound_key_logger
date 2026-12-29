import os
import sys
import pandas as pd
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

# Los datos vírgenes para el Meta-Modelo
AUDIO_FILE = 'dataset_audio_10.wav'
CSV_FILE = 'dataset_labels_10.csv'

# Parámetros acústicos (¡DEBEN SER IDÉNTICOS a los de los expertos!)
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

def procesar_audios_virgenes():
    """Convierte el nuevo dataset de 500 letras en espectrogramas"""
    print(f"\n[1/4] Procesando audios de {AUDIO_FILE}...")
    audio_path = resolve(AUDIO_FILE)
    csv_path = resolve(CSV_FILE)
    
    audio_data, sr = librosa.load(audio_path, sr=None) 
    df = pd.read_csv(csv_path)
    
    spectrograms = []
    labels = []
    
    for index, row in df.iterrows():
        tecla = row['tecla']
        t_press = row['timestamp_press']
        
        # Búsqueda del pico de sonido exacto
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
        
        # Recorte final
        start_sample = int((t_exact_global - WINDOW_BEFORE) * sr)
        end_sample = int((t_exact_global + WINDOW_AFTER) * sr)
        
        if start_sample < 0 or end_sample > len(audio_data): continue
        chunk = audio_data[start_sample:end_sample]
        
        # Espectrograma Mel
        mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
        
        spectrograms.append(mel_norm)
        labels.append(tecla)

    # Darles la forma (Samples, Alto, Ancho, Canales)
    X_raw = np.array(spectrograms)
    X = X_raw[..., np.newaxis]
    
    # 🔴 CRÍTICO: Cargar el LabelEncoder original para que las clases coincidan
    print("[2/4] Codificando etiquetas con el mapa original...")
    clases_guardadas = np.load(resolve('clases_teclas.npy'))
    label_encoder = LabelEncoder()
    label_encoder.classes_ = clases_guardadas
    
    y_encoded = label_encoder.transform(np.array(labels))
    y_categorical = to_categorical(y_encoded, num_classes=len(clases_guardadas))
    
    print(f"      -> {len(X)} muestras procesadas correctamente.")
    return X, y_categorical, len(clases_guardadas)

def generar_dataset_meta_modelo(X_datos):
    """Pasa los datos vírgenes por los 5 expertos"""
    print("\n[3/4] Consultando a los 5 Expertos (Generando Meta-Dataset)...")
    meta_inputs = []
    
    for i in range(1, 6):
        nombre_modelo = f"modelo_experto_{i}.h5"
        ruta_modelo = resolve(nombre_modelo)
        
        print(f"      -> Despertando al Experto {i} ({nombre_modelo})...")
        experto = load_model(ruta_modelo)
        
        # El experto opina sobre los audios nuevos
        predicciones = experto.predict(X_datos, verbose=0)
        meta_inputs.append(predicciones)
        
    # Unimos las 5 columnas de predicciones. 
    # Si hay 20 letras, 5 expertos * 20 = 100 columnas por audio.
    X_meta = np.hstack(meta_inputs)
    print(f"      -> Meta-Dataset creado con forma: {X_meta.shape}")
    return X_meta

def entrenar_jefe():
    # 1. Preparar datos
    X_imagenes, y_real, num_classes = procesar_audios_virgenes()
    
    # 2. Generar el input del meta-modelo (las opiniones)
    X_meta = generar_dataset_meta_modelo(X_imagenes)
    
    # Separar un poquito para validación interna del meta-modelo
    X_train_m, X_val_m, y_train_m, y_val_m = train_test_split(X_meta, y_real, test_size=0.15, random_state=42)
    
    print("\n[4/4] Entrenando al Meta-Modelo (El Cerebro Final)...")
    # 3. Arquitectura del Meta-Modelo
    # Es muy ligera porque no mira imágenes, solo mira números de probabilidad
    meta_model = Sequential([
        Input(shape=(X_meta.shape[1],)),
        
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(num_classes, activation='softmax')
    ])
    
    meta_model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # 4. Entrenar
    # Como son muy pocos datos (500 letras), usamos un batch_size pequeño (8 o 16)
    history = meta_model.fit(
        X_train_m, y_train_m,
        validation_data=(X_val_m, y_val_m),
        epochs=60,
        batch_size=16,
        verbose=1
    )
    
    # 5. Guardar el modelo maestro
    ruta_guardado = resolve("meta_modelo_final.h5")
    meta_model.save(ruta_guardado)
    
    acc_final = history.history['val_accuracy'][-1] * 100
    print(f"\n✅ ¡META-MODELO COMPLETADO Y GUARDADO!")
    print(f"🎯 Precisión interna del Jefe: {acc_final:.2f}%")
    print(f"💾 Guardado como: {ruta_guardado}")

if __name__ == "__main__":
    entrenar_jefe()