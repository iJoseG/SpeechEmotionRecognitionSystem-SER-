import os
import joblib
import numpy as np
import tensorflow as tf
from src.utils.config import MODELS_DIR
from src.preprocessing.audio_processor import AudioProcessor

class EmotionPredictor:
    def __init__(self):
        self.processor = AudioProcessor()
        self.mlp_model = None
        self.mlp_scaler = None
        self.cnn_model = None
        self.label_encoder = None
        
        self.load_models()

    def load_models(self):
        # Load MLP
        mlp_path = os.path.join(MODELS_DIR, 'mlp', 'mlp_model.pkl')
        scaler_path = os.path.join(MODELS_DIR, 'mlp', 'scaler.pkl')
        if os.path.exists(mlp_path) and os.path.exists(scaler_path):
            self.mlp_model = joblib.load(mlp_path)
            self.mlp_scaler = joblib.load(scaler_path)
            
        # Load CNN-LSTM
        cnn_path = os.path.join(MODELS_DIR, 'cnn_lstm', 'cnn_lstm_model.h5')
        le_path = os.path.join(MODELS_DIR, 'cnn_lstm', 'label_encoder.pkl')
        if os.path.exists(cnn_path) and os.path.exists(le_path):
            self.cnn_model = tf.keras.models.load_model(cnn_path)
            self.label_encoder = joblib.load(le_path)

    def predict_mlp(self, audio_path):
        if not self.mlp_model:
            return None, {}
            
        y = self.processor.load_audio(audio_path)
        if y is None:
            return None, {}
            
        features = self.processor.extract_features_1d(y).reshape(1, -1)
        features_scaled = self.mlp_scaler.transform(features)
        
        probs = self.mlp_model.predict_proba(features_scaled)[0]
        classes = self.mlp_model.classes_
        
        prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
        dominant = str(classes[np.argmax(probs)])
        
        return dominant, prob_dict

    def predict_cnn_lstm(self, audio_path):
        if not self.cnn_model:
            return None, {}
            
        y = self.processor.load_audio(audio_path)
        if y is None:
            return None, {}
            
        features = self.processor.extract_features_2d(y)
        features = np.expand_dims(features, axis=0)
        features = np.expand_dims(features, axis=-1)
        
        if np.max(features) - np.min(features) != 0:
            features = (features - np.min(features)) / (np.max(features) - np.min(features) + 1e-8)
            
        probs = self.cnn_model.predict(features, verbose=0)[0]
        classes = self.label_encoder.classes_
        
        prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
        dominant = str(classes[np.argmax(probs)])
        
        return dominant, prob_dict
