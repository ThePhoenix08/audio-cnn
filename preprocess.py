"""
Audio preprocessing and feature extraction
"""
import librosa
import numpy as np
import torch


class AdvancedFeatureExtractor:
    def __init__(self, sr=22050, n_mels=128):
        self.sr = sr
        self.n_mels = n_mels
    
    def extract_mel_spectrogram(self, audio):
        """Enhanced mel spectrogram with better parameters"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sr, n_mels=self.n_mels,
            n_fft=2048, hop_length=256, win_length=1024,
            fmin=20, fmax=self.sr//2, power=2.0
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_mfcc(self, audio, n_mfcc=20):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(
            y=audio, sr=self.sr, n_mfcc=n_mfcc,
            n_fft=2048, hop_length=256
        )
        return mfcc
    
    def extract_chroma(self, audio):
        """Extract chroma features"""
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=self.sr, hop_length=256
        )
        return chroma
    
    def extract_spectral_centroid(self, audio):
        """Extract spectral centroid"""
        cent = librosa.feature.spectral_centroid(
            y=audio, sr=self.sr, hop_length=256
        )
        return cent
    
    def extract_zero_crossing_rate(self, audio):
        """Extract zero crossing rate"""
        zcr = librosa.feature.zero_crossing_rate(
            y=audio, hop_length=256
        )
        return zcr


def load_and_preprocess_audio(file_path, sr=22050, duration=30):
    """Load and preprocess audio file"""
    try:
        audio, _ = librosa.load(file_path, sr=sr, duration=duration)
        
        # Ensure consistent length
        target_length = sr * duration
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)), mode='wrap')
        else:
            audio = audio[:target_length]
        
        return audio
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return np.zeros(sr * duration)


def extract_multi_features(audio, sr=22050, n_mels=128):
    """Extract multiple audio features"""
    extractor = AdvancedFeatureExtractor(sr=sr, n_mels=n_mels)
    
    # Mel spectrogram
    mel_spec = extractor.extract_mel_spectrogram(audio)
    
    # MFCC
    mfcc = extractor.extract_mfcc(audio, n_mfcc=20)
    
    # Chroma
    chroma = extractor.extract_chroma(audio)
    
    # Spectral centroid
    spec_cent = extractor.extract_spectral_centroid(audio)
    
    # Zero crossing rate
    zcr = extractor.extract_zero_crossing_rate(audio)
    
    # Normalize all features
    mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
    chroma = (chroma - chroma.mean()) / (chroma.std() + 1e-8)
    spec_cent = (spec_cent - spec_cent.mean()) / (spec_cent.std() + 1e-8)
    zcr = (zcr - zcr.mean()) / (zcr.std() + 1e-8)
    
    return {
        'mel_spec': mel_spec,
        'mfcc': mfcc,
        'chroma': chroma,
        'spec_cent': spec_cent,
        'zcr': zcr
    }


def prepare_input_tensors(features):
    """Convert extracted features to model input tensors"""
    # Convert mel spectrogram to tensor [1, 1, H, W]
    mel_spec = torch.FloatTensor(features['mel_spec']).unsqueeze(0).unsqueeze(0)
    
    # Combine additional features
    mfcc = torch.FloatTensor(features['mfcc'])
    chroma = torch.FloatTensor(features['chroma'])
    spec_cent = torch.FloatTensor(features['spec_cent'])
    zcr = torch.FloatTensor(features['zcr'])
    
    additional_features = torch.cat([
        mfcc.flatten(), 
        chroma.flatten(), 
        spec_cent.flatten(), 
        zcr.flatten()
    ]).unsqueeze(0)
    
    return mel_spec, additional_features