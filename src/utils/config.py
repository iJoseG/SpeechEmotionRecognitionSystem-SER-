"""
Configuración global del proyecto de Reconocimiento de Emociones.
"""
import os

# Rutas principales
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
FEATURES_DIR = os.path.join(DATA_DIR, 'features')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Configuración de Audio
SAMPLE_RATE = 22050
DURATION = 3  # segundos
MAX_LEN = SAMPLE_RATE * DURATION

# Emociones a detectar y su mapeo
TARGET_EMOTIONS = ['Alegre', 'Triste', 'Enojado', 'Neutral', 'Ansioso']

# Mapeo de RAVDESS (01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised)
RAVDESS_MAP = {
    '01': 'Neutral',
    '02': 'Neutral', # Calm as neutral
    '03': 'Alegre',
    '04': 'Triste',
    '05': 'Enojado',
    '06': 'Ansioso', # Fearful as anxious
    # 07 and 08 are ignored
}

# Mapeo de TESS
TESS_MAP = {
    'happy': 'Alegre',
    'sad': 'Triste',
    'angry': 'Enojado',
    'neutral': 'Neutral',
    'fear': 'Ansioso'
    # disgust and ps are ignored
}
