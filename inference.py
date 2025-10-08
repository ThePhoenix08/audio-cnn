"""
Inference module for Music Emotion Recognition
"""
import torch
import torch.nn.functional as F
from model import AdvancedMusicEmotionCNN
from preprocess import load_and_preprocess_audio, extract_multi_features, prepare_input_tensors


class MusicEmotionPredictor:
    def __init__(self, model_path, num_classes=5, additional_features_dim=87856, device=None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to the .pth model file
            num_classes: Number of emotion classes
            additional_features_dim: Dimension of additional features
            device: torch device (cuda/cpu)
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        
        # Load model
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
                self.label_to_idx = checkpoint.get("label_to_idx", None)
                self.idx_to_label = checkpoint.get("idx_to_label", None)
            else:
                state_dict = checkpoint
                self.label_to_idx = None
                self.idx_to_label = None
        else:
            state_dict = checkpoint
            self.label_to_idx = None
            self.idx_to_label = None
        
        # Initialize model
        self.model = AdvancedMusicEmotionCNN(
            num_classes=num_classes,
            additional_features_dim=additional_features_dim
        ).to(self.device)
        
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Model loaded successfully on {self.device}")
        
        # Default emotion labels if not in checkpoint
        if self.idx_to_label is None:
            self.idx_to_label = {
                0: "devotional",
                1: "happy",
                2: "party",
                3: "romantic",
                4: "sad"
            }
    
    def predict(self, audio_file, sr=22050, duration=30, n_mels=128):
        """
        Predict emotion from audio file
        
        Args:
            audio_file: Path to audio file
            sr: Sample rate
            duration: Audio duration to process (seconds)
            n_mels: Number of mel bands
            
        Returns:
            Dictionary with emotion probabilities and predicted label
        """
        # Load and preprocess audio
        print(f"Processing {audio_file}...")
        audio = load_and_preprocess_audio(audio_file, sr=sr, duration=duration)
        
        # Extract features
        features = extract_multi_features(audio, sr=sr, n_mels=n_mels)
        
        # Prepare input tensors
        mel_spec, additional_features = prepare_input_tensors(features)
        
        # Move to device
        mel_spec = mel_spec.to(self.device)
        additional_features = additional_features.to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(mel_spec, additional_features)
            probs = F.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_idx = probs.argmax()
        
        # Prepare results
        emotion_probs = {
            self.idx_to_label[i]: float(probs[i]) 
            for i in range(len(probs))
        }
        
        predicted_emotion = self.idx_to_label[pred_idx]
        confidence = float(probs[pred_idx])
        
        return {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'all_probabilities': emotion_probs
        }
    
    def predict_batch(self, audio_files, sr=22050, duration=30, n_mels=128):
        """
        Predict emotions for multiple audio files
        
        Args:
            audio_files: List of audio file paths
            
        Returns:
            List of prediction results
        """
        results = []
        for audio_file in audio_files:
            result = self.predict(audio_file, sr, duration, n_mels)
            results.append(result)
        return results