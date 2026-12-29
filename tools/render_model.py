import os
import sys
import visualkeras
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import GaussianNoise, Dropout, BatchNormalization

# 1. Blindaje de rutas
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
RUTA_MODELO = resolve('modelo_experto_1.h5')
RUTA_IMAGEN = resolve('arquitectura_experto.png')

print(f"[*] Buscando modelo en: {RUTA_MODELO}")

try:
    # 2. Cargar modelo
    modelo = load_model(RUTA_MODELO)
    print("[+] Modelo cargado correctamente. Generando render 3D...")
    
    # 3. Generar la imagen ignorando las capas "invisibles" o de regularización
    visualkeras.layered_view(
        modelo, 
        to_file=RUTA_IMAGEN, 
        legend=True,
        type_ignore=[GaussianNoise, Dropout, BatchNormalization] # <--- El parche mágico
    )
    print(f"[+] ¡Éxito! Imagen guardada en: {RUTA_IMAGEN}")
    
except FileNotFoundError:
    print(f"[-] ERROR CRÍTICO: No se ha encontrado el archivo.")
except Exception as e:
    print(f"[-] ERROR INESPERADO: {e}")