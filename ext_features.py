import librosa
import numpy as np


# def extract_features(file_path):
#     y, sr = librosa.load(file_path, duration=3, offset=0.5)
#     mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
#     return mfccs

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return mfccs

# def extract_features_lstm(file_path):
#     y, sr = librosa.load(file_path, duration=3, offset=0.5)
#     # Don't average — keep the full (time_frames, 40) matrix
#     mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T
#     # Pad or truncate to fixed length
#     max_len = 130  # fixed number of time frames
#     if mfccs.shape[0] < max_len:
#         mfccs = np.pad(mfccs, ((0, max_len - mfccs.shape[0]), (0, 0)))
#     else:
#         mfccs = mfccs[:max_len, :]
#     return mfccs