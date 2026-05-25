"""
Pipeline profesional de procesamiento de audio.
Extrae características para el MLP y el modelo avanzado CNN+LSTM.
"""
import librosa
import numpy as np
import warnings
from src.utils.config import SAMPLE_RATE, MAX_LEN
from src.utils.logger import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)

class AudioProcessor:
    def __init__(self, sample_rate=SAMPLE_RATE, max_len=MAX_LEN):
        self.sample_rate = sample_rate
        self.max_len = max_len

    def load_audio(self, file_path):
        """Carga el audio, normaliza y recorta el silencio."""
        try:
            y, sr = librosa.load(file_path, sr=self.sample_rate)
            # Eliminar silencios
            y, _ = librosa.effects.trim(y, top_db=20)
            
            # Normalizar audio
            if len(y) > 0:
                y = y / np.max(np.abs(y))
                
            # Padding o Truncate para duración uniforme
            if len(y) < self.max_len:
                y = np.pad(y, (0, self.max_len - len(y)), 'constant')
            else:
                y = y[:self.max_len]
                
            return y
        except Exception as e:
            logger.error(f"Error procesando {file_path}: {e}")
            return None

    def extract_features_1d(self, y):
        """Extrae características agregadas para modelos simples (MLP)."""
        try:
            # Extraer características obligatorias
            mfcc = librosa.feature.mfcc(y=y, sr=self.sample_rate, n_mfcc=40)
            chroma = librosa.feature.chroma_stft(y=y, sr=self.sample_rate)
            rms = librosa.feature.rms(y=y)
            zcr = librosa.feature.zero_crossing_rate(y=y)
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)
            mel = librosa.feature.melspectrogram(y=y, sr=self.sample_rate)
            
            # Agregamos (promedio temporal)
            features = np.hstack((
                np.mean(mfcc, axis=1),
                np.mean(chroma, axis=1),
                np.mean(rms, axis=1),
                np.mean(zcr, axis=1),
                np.mean(spectral_centroid, axis=1),
                np.mean(mel, axis=1)
            ))
            return features
        except Exception as e:
            logger.error(f"Error extrayendo 1D features: {e}")
            return None

    def extract_features_2d(self, y):
        """Extrae espectrograma de Mel para modelo avanzado (CNN+LSTM)."""
        try:
            mel = librosa.feature.melspectrogram(y=y, sr=self.sample_rate, n_mels=128)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            return mel_db
        except Exception as e:
            logger.error(f"Error extrayendo 2D features: {e}")
            return None
