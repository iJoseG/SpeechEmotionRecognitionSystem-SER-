import os
import streamlit as st
import librosa
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import sys

# Agregar ruta base para importaciones
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predictor import EmotionPredictor
from src.visualization.plots import plot_waveform, plot_spectrogram, plot_mfcc, plot_chroma
from src.utils.config import SAMPLE_RATE

st.set_page_config(page_title="SER Dashboard", page_icon="🧠", layout="wide")

# CSS personalizado para estilo moderno
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #e0e6ed;
    }
    .stMetric {
        background-color: rgba(31, 38, 51, 0.7);
        padding: 15px;
        border-radius: 15px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        -webkit-backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    h1, h2, h3 {
        color: #ffffff;
        font-family: 'Inter', sans-serif;
    }
    /* Estilos dinámicos para los headers */
    .title-anim {
        animation: fadeIn 2s;
    }
    @keyframes fadeIn {
        0% { opacity: 0; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return EmotionPredictor()

def draw_gauge(emotion, confidence):
    color_map = {
        'Alegre': '#2ecc71',
        'Triste': '#3498db',
        'Enojado': '#e74c3c',
        'Neutral': '#95a5a6',
        'Ansioso': '#9b59b6'
    }
    color = color_map.get(emotion, '#3498db')
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Nivel de Confianza (%)", 'font': {'color': 'white'}},
        number = {'font': {'color': 'white'}},
        gauge = {
            'axis': {'range': [None, 100], 'tickcolor': "white"},
            'bar': {'color': color},
            'bgcolor': "rgba(0,0,0,0)",
            'steps' : [
                {'range': [0, 50], 'color': "rgba(255,255,255,0.1)"},
                {'range': [50, 80], 'color': "rgba(255,255,255,0.2)"}],
            'threshold' : {'line': {'color': "white", 'width': 4}, 'thickness': 0.75, 'value': 90}
        }
    ))
    fig.update_layout(
        height=300, 
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "white"}
    )
    return fig

def main():
    st.markdown('<h1 class="title-anim">🧠 Dashboard Analítico: Detección Emocional</h1>', unsafe_allow_html=True)
    st.markdown("Sistema avanzado de **Reconocimiento de Emociones en el Habla (SER)** utilizando modelos de Deep Learning.")
    
    predictor = load_predictor()
    
    # Sidebar
    st.sidebar.header("🛠 Configuración de Análisis")
    model_choice = st.sidebar.radio("Seleccionar Motor AI:", ["MLP Básico", "CNN + LSTM Avanzado"])
    
    st.sidebar.markdown("---")
    st.sidebar.info("Este sistema analiza características acústicas avanzadas para detectar micro-expresiones emocionales.")
    
    # Carga de Audio
    st.subheader("1. Ingesta de Audio")
    uploaded_file = st.file_uploader("Sube un archivo de audio (.wav)", type=["wav"])
    
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        
        temp_path = "temp_audio.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.markdown("---")
        
        col1, col2 = st.columns([1, 2])
        
        with st.spinner('Procesando señal acústica y ejecutando modelo...'):
            if model_choice == "MLP Básico":
                dominant, probs = predictor.predict_mlp(temp_path)
            else:
                dominant, probs = predictor.predict_cnn_lstm(temp_path)
                
        if not dominant:
            st.error("Error: Modelo no entrenado o archivo corrupto. Entrena los modelos primero ejecutando 'python main.py --step all'.")
            return
            
        with col1:
            st.subheader("💡 Veredicto")
            st.metric(label="Emoción Dominante", value=dominant)
            st.plotly_chart(draw_gauge(dominant, probs[dominant]), use_container_width=True)
            
        with col2:
            st.subheader("📊 Distribución Emocional")
            df_probs = pd.DataFrame({
                'Emoción': list(probs.keys()),
                'Probabilidad': [p*100 for p in probs.values()]
            }).sort_values('Probabilidad', ascending=True)
            
            fig = px.bar(df_probs, x='Probabilidad', y='Emoción', orientation='h',
                         color='Emoción', color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(
                xaxis_title="Probabilidad (%)", 
                yaxis_title="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "white"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
        st.markdown("---")
        st.subheader("🔬 Espectro Acústico Detallado")
        
        try:
            y, sr = librosa.load(temp_path, sr=SAMPLE_RATE)
            
            # Estilo matplotlib oscuro para que cuadre con el dashboard
            plt.style.use('dark_background')
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            plot_waveform(y, sr, axes[0, 0])
            plot_spectrogram(y, sr, axes[0, 1])
            plot_mfcc(y, sr, axes[1, 0])
            plot_chroma(y, sr, axes[1, 1])
            
            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error generando visualizaciones de señal: {e}")
            
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    main()
