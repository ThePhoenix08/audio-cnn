# 🎵 Advanced Music Emotion Recognition

A deep learning system for classifying music emotions using advanced CNN architecture with attention mechanisms and residual blocks.

## 🎯 Features

- **Advanced Architecture**: ResNet-style blocks with attention mechanisms
- **Multi-feature Extraction**: Mel spectrogram, MFCC, Chroma, Spectral Centroid, ZCR
- **High Accuracy**: Designed for 90%+ accuracy
- **Easy Inference**: Simple API and web interface
- **Batch Processing**: Process multiple files at once

## 📁 Project Structure

```
music-emotion-recognition/
│
├── model.py              # Model architecture
├── preprocess.py         # Audio preprocessing & feature extraction
├── inference.py          # Inference engine
├── test.py              # Command-line testing script
├── app.py               # Gradio web interface
├── requirements.txt     # Python dependencies
├── README.md           # This file
│
└── model/advanced_music_emotion_model.pth  # Your trained model (download separately)
```

## 🚀 Quick Start

### 1. Clone/Download the Project

Download all the Python files to a directory on your local machine.

### 2. Install Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download the Model

Download your trained model file (`model/advanced_music_emotion_model.pth`) from Kaggle and place it in the project directory.

**Kaggle Model Download:**
```bash
# If you have kaggle API configured:
kaggle kernels output <your-username>/<your-kernel-name> -p .
```

Or manually download from your Kaggle output and place it in the project folder.

### 4. Run Predictions

#### Option A: Command Line Interface

**Single file prediction:**
```bash
python test.py --model model/advanced_music_emotion_model.pth --audio your_audio.mp3
```

**Batch prediction (entire folder):**
```bash
python test.py --model model/advanced_music_emotion_model.pth --audio /path/to/audio/folder --batch
```

**With JSON output:**
```bash
python test.py --model model/advanced_music_emotion_model.pth --audio your_audio.mp3 --output results.json
```

#### Option B: Web Interface (Gradio)

```bash
python app.py
```

Then open your browser to `http://localhost:7860`

#### Option C: Python API

```python
from inference import MusicEmotionPredictor

# Initialize predictor
predictor = MusicEmotionPredictor(
    model_path='model/advanced_music_emotion_model.pth',
    num_classes=5,
    additional_features_dim=87856
)

# Predict single file
result = predictor.predict('your_audio.mp3')
print(f"Emotion: {result['predicted_emotion']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"All probabilities: {result['all_probabilities']}")

# Predict multiple files
results = predictor.predict_batch(['audio1.mp3', 'audio2.mp3'])
```

## 🎼 Supported Emotions

The model classifies music into 5 emotion categories:

- **Devotional** 🙏
- **Happy** 😊
- **Party** 🎉
- **Romantic** 💕
- **Sad** 😢

## 📊 Model Details

### Architecture
- **Base**: ResNet-style CNN with residual blocks
- **Attention**: Channel attention modules for feature emphasis
- **Input Features**:
  - Mel Spectrogram (128 bands)
  - MFCC (20 coefficients)
  - Chroma features
  - Spectral Centroid
  - Zero Crossing Rate

### Processing Parameters
- **Sample Rate**: 22,050 Hz
- **Duration**: 30 seconds
- **Feature Dimension**: 87,856 additional features
- **Classes**: 5 emotions

## 🔧 Advanced Usage

### Custom Parameters

```bash
python test.py \
    --model model/advanced_music_emotion_model.pth \
    --audio music.mp3 \
    --num_classes 5 \
    --additional_features_dim 87856 \
    --sr 22050 \
    --duration 30 \
    --output results.json
```

### Modify Model Path in Web App

Edit `app.py` and change:
```python
MODEL_PATH = "model/advanced_music_emotion_model.pth"  # Your path here
```

### Integration Example

```python
from inference import MusicEmotionPredictor
import os

# Initialize once
predictor = MusicEmotionPredictor('model/advanced_music_emotion_model.pth')

# Process directory
audio_dir = 'music_collection/'
for filename in os.listdir(audio_dir):
    if filename.endswith(('.mp3', '.wav')):
        filepath = os.path.join(audio_dir, filename)
        result = predictor.predict(filepath)
        print(f"{filename}: {result['predicted_emotion']} ({result['confidence']:.2%})")
```

## 🐛 Troubleshooting

### Issue: "Model file not found"
**Solution**: Ensure `model/advanced_music_emotion_model.pth` is in the same directory as the scripts, or provide the full path.

### Issue: "CUDA out of memory"
**Solution**: The model will automatically use CPU if CUDA is not available. If you have GPU but face memory issues:
```python
predictor = MusicEmotionPredictor(
    model_path='model/advanced_music_emotion_model.pth',
    device=torch.device('cpu')  # Force CPU
)
```

### Issue: "librosa load error"
**Solution**: Install ffmpeg for better audio format support:
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

### Issue: "Feature dimension mismatch"
**Solution**: The `additional_features_dim` must match your trained model. Check your model training configuration. Default is 87856.

## 📦 Dependencies Explained

- **torch**: Deep learning framework
- **torchaudio**: Audio processing for PyTorch
- **librosa**: Audio feature extraction
- **numpy**: Numerical operations
- **scipy**: Scientific computing
- **gradio**: Web interface
- **matplotlib**: Plotting (optional)
- **scikit-learn**: Machine learning utilities

## 🎯 Performance Tips

1. **Audio Quality**: Use high-quality audio files (MP3 320kbps, WAV, FLAC)
2. **Duration**: Longer clips (30+ seconds) provide better predictions
3. **Batch Processing**: More efficient for multiple files
4. **GPU**: Use CUDA-enabled GPU for faster inference (optional)

## 📝 Example Output

### Command Line
```
============================================================
PREDICTION RESULTS
============================================================
File: happy_song.mp3
Predicted Emotion: happy
Confidence: 0.9234

All Probabilities:
  happy: 0.9234
  party: 0.0543
  romantic: 0.0123
  devotional: 0.0067
  sad: 0.0033
============================================================
```

### JSON Output
```json
{
  "predicted_emotion": "happy",
  "confidence": 0.9234,
  "all_probabilities": {
    "happy": 0.9234,
    "party": 0.0543,
    "romantic": 0.0123,
    "devotional": 0.0067,
    "sad": 0.0033
  }
}
```

## 🔬 Technical Details

### Feature Extraction Pipeline
1. Load audio at 22,050 Hz
2. Pad/trim to 30 seconds
3. Extract Mel spectrogram (128 bands)
4. Extract MFCC (20 coefficients)
5. Extract Chroma features (12 bands)
6. Extract Spectral Centroid
7. Extract Zero Crossing Rate
8. Normalize all features
9. Combine into tensor

### Model Architecture
```
Input: Mel Spectrogram [1, 128, T]
  ↓
Conv2d + BatchNorm + MaxPool
  ↓
ResidualBlock × 2 (64 channels)
  ↓
ResidualBlock × 2 (128 channels) + Attention
  ↓
ResidualBlock × 2 (256 channels) + Attention
  ↓
ResidualBlock × 2 (512 channels) + Attention
  ↓
Global Avg/Max Pooling
  ↓
Additional Features (87,856 dim) → FC Layers
  ↓
Concatenate → FC → Softmax → Output (5 classes)
```

## 📄 License

This code is for educational and research purposes. Ensure you have the rights to use any audio files you process.

## 🤝 Contributing

Feel free to extend this project:
- Add more emotion categories
- Improve preprocessing
- Experiment with different architectures
- Create visualizations

## 📧 Support

If you encounter issues:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure audio files are in supported formats
4. Check that model file dimensions match

## 🎓 Citation

If you use this code in your research, please cite appropriately.

---

**Happy Music Emotion Recognition! 🎵🎭**