import os
import sys
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

# ==========================================
# 1. CONFIGURACIÓN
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
NUM_MODELOS_ECOC = 20  # Número de Criptógrafos (Bits del código)

def cargar_datos():
    print("[*] Cargando espectrogramas normalizados localmente...")
    spectrograms, labels = [], []
    for audio_filename, csv_filename in DATASETS_A_CARGAR:
        audio_path = resolve(audio_filename)
        csv_path = resolve(csv_filename)
        if not os.path.exists(audio_path): continue
            
        audio_data, sr = librosa.load(audio_path, sr=None) 
        df = pd.read_csv(csv_path)
        
        for index, row in df.iterrows():
            tecla = row['tecla']
            t_press = row['timestamp_press']
            start_sample = int((t_press - WINDOW_BEFORE) * sr)
            end_sample = int((t_press + WINDOW_AFTER) * sr)
            if start_sample < 0 or end_sample > len(audio_data): continue
                
            chunk = audio_data[start_sample:end_sample]
            mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            # Normalización Local (Crucial)
            mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels.append(tecla)

    X = np.array(spectrograms)[..., np.newaxis]
    le = LabelEncoder()
    y_encoded = le.fit_transform(labels)
    np.save(resolve('clases_ecoc.npy'), le.classes_)
    
    return X, y_encoded, le.classes_

def generar_matriz_ecoc(num_clases, num_modelos):
    """Genera la Matriz de Códigos donde cada columna es un modelo 50/50"""
    print(f"\n[*] Forjando Matriz ECOC ({num_clases} clases x {num_modelos} bits)...")
    matriz = np.zeros((num_clases, num_modelos), dtype=int)
    
    mitad = num_clases // 2
    for j in range(num_modelos):
        # Creamos una columna con exactamente 50% de unos y 50% de ceros
        columna = np.array([1]*mitad + [0]*(num_clases - mitad))
        np.random.shuffle(columna)
        matriz[:, j] = columna
        
    np.save(resolve('matriz_ecoc.npy'), matriz)
    return matriz

def construir_micro_cnn(input_shape):
    """Red rápida binaria para adivinar grupos"""
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(16, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid') # Clasificación BINARIA (Pertenece a mi grupo: Sí/No)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def entrenar_sistema_ecoc():
    X, y_encoded, clases = cargar_datos()
    num_clases = len(clases)
    
    # 1. Generar la "Tabla de la Verdad"
    matriz_ecoc = generar_matriz_ecoc(num_clases, NUM_MODELOS_ECOC)
    
    X_train, X_test, y_train_base, y_test_base = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    modelos_entrenados = []
    
    # ==========================================
    # FASE 1: ENTRENAR A LOS 20 CRIPTÓGRAFOS
    # ==========================================
    print("\n=========================================")
    print("[*] FASE 1: Entrenando Enjambre ECOC (Subespacios Aleatorios)")
    print("=========================================")
    
    for i in range(NUM_MODELOS_ECOC):
        print(f"\n[*] Entrenando Modelo Criptógrafo {i+1}/{NUM_MODELOS_ECOC}...")
        
        # Traducir las etiquetas reales (0-19) a etiquetas binarias (0-1) según la matriz
        # Si la tecla real es la 'A' (índice 3), miramos qué valor tiene en matriz_ecoc[3, i]
        y_train_binario = np.array([matriz_ecoc[label, i] for label in y_train_base])
        y_test_binario = np.array([matriz_ecoc[label, i] for label in y_test_base])
        
        modelo = construir_micro_cnn(X_train.shape[1:])
        cb = [EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True)]
        
        modelo.fit(X_train, y_train_binario, epochs=25, batch_size=32, validation_data=(X_test, y_test_binario), callbacks=cb, verbose=0)
        
        _, acc = modelo.evaluate(X_test, y_test_binario, verbose=0)
        print(f"  └─ Precisión detectando su grupo aleatorio: {acc*100:.2f}%")
        
        ruta = resolve(f'modelo_ecoc_{i}.h5')
        modelo.save(ruta)
        modelos_entrenados.append(modelo)

    # ==========================================
    # FASE 2: ENTRENAR AL DECODIFICADOR META-MODELO
    # ==========================================
    print("\n=========================================")
    print("[*] FASE 2: Entrenando al Decodificador Final")
    print("=========================================")
    
    print("[*] Generando Códigos de Barras Acústicos (Traduciendo el dataset)...")
    meta_inputs_train = []
    meta_inputs_test = []
    
    # Pasamos los audios por los 20 modelos para obtener las 20 probabilidades (el código)
    for modelo in modelos_entrenados:
        meta_inputs_train.append(modelo.predict(X_train, verbose=0))
        meta_inputs_test.append(modelo.predict(X_test, verbose=0))
        
    X_meta_train = np.hstack(meta_inputs_train)
    X_meta_test = np.hstack(meta_inputs_test)
    
    # El Meta-Modelo sí tiene que adivinar las 20 clases reales, así que usamos One-Hot Encoding
    y_meta_train = to_categorical(y_train_base, num_classes=num_clases)
    y_meta_test = to_categorical(y_test_base, num_classes=num_clases)
    
    meta_model = Sequential([
        Input(shape=(NUM_MODELOS_ECOC,)), # Recibe un código de barras de 20 números
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(num_clases, activation='softmax')
    ])
    
    meta_model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("[*] Entrenando Meta-Modelo con Corrección de Errores...")
    meta_model.fit(X_meta_train, y_meta_train, epochs=50, batch_size=16, validation_data=(X_meta_test, y_meta_test), verbose=1)
    
    meta_model.save(resolve('meta_modelo_ecoc.h5'))
    
    _, final_acc = meta_model.evaluate(X_meta_test, y_meta_test, verbose=0)
    print(f"\n✅ ¡SISTEMA ECOC COMPLETADO!")
    print(f"🎯 Precisión Final de Letras Descifradas: {final_acc*100:.2f}%")

if __name__ == "__main__":
    entrenar_sistema_ecoc()