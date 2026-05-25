# 🧠 Speech Emotion Recognition System (SER)

Sistema avanzado para la clasificación de emociones humanas a partir de la voz utilizando Inteligencia Artificial.
Desarrollado en Python con Streamlit para una interfaz moderna, dinámica y profesional.

## 🚀 Características Principales
- **Descarga y Procesamiento Automático:** Pipeline automatizado para procesar los datasets públicos (RAVDESS y TESS).
- **Modelos de Machine y Deep Learning:** 
  - **MLP Básico:** Red neuronal clásica mediante Scikit-Learn.
  - **CNN + LSTM:** Arquitectura temporal avanzada con TensorFlow/Keras, utilizando convoluciones 2D y celdas de memoria a largo y corto plazo.
- **Emociones Detectadas:** Alegre, Triste, Enojado, Neutral, Ansioso.
- **Procesamiento de Señal:** Extracción de características avanzadas de audio usando Librosa (MFCC, Chroma, RMS, Zero Crossing Rate, Spectral Centroid, Mel Spectrogram).
- **Interfaz Gráfica Moderna:** Dashboard psicológico en Streamlit, con animaciones, métricas en tiempo real y gráficos interactivos (Plotly y Altair).

## 📦 Instalación

1. Clona este repositorio o navega hasta su carpeta raíz.
2. (Opcional pero recomendado) Crea un entorno virtual:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```
3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## 🛠 Cómo Ejecutar y Entrenar (Pipeline Automatizado)

El archivo `main.py` funciona como orquestador general de todo el proyecto.

Puedes ejecutar **TODO el pipeline** (desde la descarga hasta el entrenamiento de todos los modelos):
```bash
python main.py --step all
```

**Ejecución por pasos independientes:**
```bash
# 1. Descargar RAVDESS y TESS
python main.py --step download    

# 2. Extraer características y crear datasets (X_1d.npy, X_2d.npy)
python main.py --step preprocess  

# 3. Entrenar modelo Scikit-Learn (MLP)
python main.py --step train_mlp   

# 4. Entrenar modelo de Deep Learning (CNN+LSTM)
python main.py --step train_dl    
```

> **Nota sobre Datasets:** El enlace de TESS utiliza la API de Kaggle (`kaggle datasets download`). Si no tienes configurado el token de Kaggle, el script continuará procesando únicamente con RAVDESS, o puedes descargar manualmente TESS de Kaggle y extraerlo dentro de `data/raw/TESS`.

## 🖥 Interfaz Gráfica (Streamlit)

Una vez que los modelos estén entrenados (o si ya posees los archivos `.pkl` y `.h5` dentro de la carpeta `models/`), puedes arrancar el dashboard interactivo:

```bash
python main.py --step app
```
o alternativamente:
```bash
streamlit run streamlit_app/app.py
```

La interfaz mostrará:
- Carga de archivo de audio `.wav`.
- Indicador visual tipo *Gauge chart* de la emoción principal.
- Distribución animada de la probabilidad de todas las emociones.
- Gráficas profesionales de análisis acústico: Forma de onda, Espectrograma, MFCC Heatmap y Chroma.

## 📂 Arquitectura y Estructura del Código
```
speech_emotion_recognition/
├── data/                  # Datos crudos y matrices extraídas
├── models/                # Checkpoints de los modelos (.pkl, .h5)
├── reports/               # Matrices de confusión y reportes JSON
├── src/                   # Módulos core de la app
│   ├── preprocessing/     # Descarga, limpieza de silencios y extracciones
│   ├── training/          # Lógica de entrenamiento (Early Stopping, LR Plateau)
│   ├── evaluation/        # Generación de métricas (Precision, Recall, F1)
│   ├── inference/         # Clase Singleton para predicciones rápidas
│   └── utils/             # Configuración general y logs
├── streamlit_app/         # Vistas de la aplicación interactiva
├── main.py                # Interfaz CLI del sistema
└── requirements.txt       # Librerías exactas requeridas
```

## 🧠 Arquitectura Avanzada (CNN + LSTM)
El modelo híbrido captura características espaciales y temporales del audio.
1. **Input:** Mel Spectrogram (Formato de Imagen + Tiempo).
2. **CNN Block:** Capas `Conv2D` con `BatchNormalization` y `MaxPooling2D` para reducción espacial.
3. **TimeDistributed:** Aplanamiento manteniendo la dimensión de tiempo para secuencia.
4. **LSTM:** Retención y análisis temporal secuencial.
5. **Softmax Output:** Clasificación final en multicategoría.
