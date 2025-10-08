"""
Gradio web interface for Music Emotion Recognition
"""
import gradio as gr
from inference import MusicEmotionPredictor
import os


# Configuration
MODEL_PATH = "model/advanced_music_emotion_model.pth"  # Update this path
NUM_CLASSES = 5
ADDITIONAL_FEATURES_DIM = 87856

# Initialize predictor
predictor = None


def init_predictor():
    """Initialize the predictor (lazy loading)"""
    global predictor
    if predictor is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}\n"
                f"Please download the .pth file and place it in the same directory."
            )
        predictor = MusicEmotionPredictor(
            model_path=MODEL_PATH,
            num_classes=NUM_CLASSES,
            additional_features_dim=ADDITIONAL_FEATURES_DIM
        )


def predict_emotion(audio_file):
    """
    Predict emotion from uploaded audio file
    
    Args:
        audio_file: Path to uploaded audio file
        
    Returns:
        Dictionary with emotion probabilities
    """
    try:
        init_predictor()
        
        if audio_file is None:
            return {"error": "Please upload an audio file"}
        
        result = predictor.predict(audio_file)
        
        # Return probabilities for Gradio Label component
        return result['all_probabilities']
    
    except Exception as e:
        return {"error": str(e)}


def predict_with_details(audio_file):
    """
    Predict emotion with detailed output
    
    Args:
        audio_file: Path to uploaded audio file
        
    Returns:
        Tuple of (probabilities dict, detailed text)
    """
    try:
        init_predictor()
        
        if audio_file is None:
            return {}, "Please upload an audio file"
        
        result = predictor.predict(audio_file)
        
        # Format detailed output
        details = f"""
### Prediction Results

**Predicted Emotion:** {result['predicted_emotion'].upper()}  
**Confidence:** {result['confidence']:.2%}

---

#### All Emotion Probabilities:
"""
        for emotion, prob in sorted(result['all_probabilities'].items(), 
                                   key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 50)
            details += f"\n- **{emotion.capitalize()}**: {prob:.2%} {bar}"
        
        return result['all_probabilities'], details
    
    except Exception as e:
        return {}, f"Error: {str(e)}"


# Create Gradio interface
def create_interface():
    """Create and return Gradio interface"""
    
    with gr.Blocks(title="🎵 Music Emotion Recognition", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🎵 Advanced Music Emotion Classifier
            
            Upload an audio file to classify its emotional content using a deep learning model 
            with attention mechanisms and residual blocks.
            
            **Supported emotions:** Devotional, Happy, Party, Romantic, Sad
            """
        )
        
        with gr.Tab("Simple Prediction"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(
                        sources=["upload"],
                        type="filepath",
                        label="Upload Audio File"
                    )
                    predict_btn = gr.Button("🎯 Predict Emotion", variant="primary")
                
                with gr.Column():
                    label_output = gr.Label(
                        num_top_classes=5,
                        label="Emotion Probabilities"
                    )
            
            predict_btn.click(
                fn=predict_emotion,
                inputs=audio_input,
                outputs=label_output
            )
        
        with gr.Tab("Detailed Prediction"):
            with gr.Row():
                with gr.Column():
                    audio_input_detailed = gr.Audio(
                        sources=["upload"],
                        type="filepath",
                        label="Upload Audio File"
                    )
                    predict_btn_detailed = gr.Button("🎯 Predict Emotion", variant="primary")
                
                with gr.Column():
                    label_output_detailed = gr.Label(
                        num_top_classes=5,
                        label="Emotion Probabilities"
                    )
                    details_output = gr.Markdown(label="Detailed Results")
            
            predict_btn_detailed.click(
                fn=predict_with_details,
                inputs=audio_input_detailed,
                outputs=[label_output_detailed, details_output]
            )
        
        gr.Markdown(
            """
            ---
            ### About the Model
            
            This model uses:
            - **ResNet-style** architecture with residual connections
            - **Attention mechanisms** for important feature focus
            - **Multi-feature extraction** (Mel spectrogram, MFCC, Chroma, etc.)
            - **Advanced preprocessing** for robust predictions
            
            **Note:** For best results, use audio files of at least 30 seconds duration.
            """
        )
    
    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    )