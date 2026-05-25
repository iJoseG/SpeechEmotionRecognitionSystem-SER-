import librosa
import numpy as np
import matplotlib.pyplot as plt

def plot_waveform(y, sr, ax):
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Forma de Onda")

def plot_spectrogram(y, sr, ax):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', ax=ax)
    ax.set_title("Espectrograma")

def plot_mfcc(y, sr, ax):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    librosa.display.specshow(mfcc, x_axis='time', ax=ax)
    ax.set_title("MFCC Heatmap")

def plot_chroma(y, sr, ax):
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', ax=ax)
    ax.set_title("Chroma Visualization")
