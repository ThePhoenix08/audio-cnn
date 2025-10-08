# test_setup.py
from inference import MusicEmotionPredictor

predictor = MusicEmotionPredictor(
    model_path='model/advanced_music_emotion_model.pth'
)
print("✅ Model loaded successfully!")