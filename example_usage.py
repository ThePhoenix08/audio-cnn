"""
Example usage scripts for Music Emotion Recognition
"""

from inference import MusicEmotionPredictor
import json


def example_single_prediction():
    """Example: Predict emotion for a single audio file"""
    print("=" * 60)
    print("EXAMPLE 1: Single File Prediction")
    print("=" * 60)
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth',
        num_classes=5,
        additional_features_dim=87856
    )
    
    # Predict
    audio_file = 'your_audio.mp3'  # Replace with your audio file
    result = predictor.predict(audio_file)
    
    # Display results
    print(f"\nFile: {audio_file}")
    print(f"Predicted Emotion: {result['predicted_emotion']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("\nAll Probabilities:")
    for emotion, prob in sorted(result['all_probabilities'].items(), 
                               key=lambda x: x[1], reverse=True):
        print(f"  {emotion}: {prob:.2%}")


def example_batch_prediction():
    """Example: Predict emotions for multiple files"""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Batch Prediction")
    print("=" * 60)
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # List of audio files
    audio_files = [
        'song1.mp3',
        'song2.mp3',
        'song3.mp3'
    ]  # Replace with your audio files
    
    # Predict batch
    results = predictor.predict_batch(audio_files)
    
    # Display results
    for audio_file, result in zip(audio_files, results):
        print(f"\n{audio_file}:")
        print(f"  Emotion: {result['predicted_emotion']} ({result['confidence']:.2%})")


def example_with_custom_params():
    """Example: Prediction with custom parameters"""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Custom Parameters")
    print("=" * 60)
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # Predict with custom parameters
    result = predictor.predict(
        'your_audio.mp3',
        sr=22050,        # Sample rate
        duration=30,     # Process 30 seconds
        n_mels=128       # Number of mel bands
    )
    
    print(f"Emotion: {result['predicted_emotion']}")
    print(f"Confidence: {result['confidence']:.2%}")


def example_save_results():
    """Example: Save results to JSON file"""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Save Results to JSON")
    print("=" * 60)
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # Predict
    result = predictor.predict('your_audio.mp3')
    
    # Save to JSON
    output_file = 'prediction_results.json'
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Results saved to {output_file}")


def example_process_directory():
    """Example: Process all audio files in a directory"""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Process Entire Directory")
    print("=" * 60)
    
    import os
    from glob import glob
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # Find all audio files in directory
    audio_dir = 'music_folder/'  # Replace with your directory
    audio_files = []
    for ext in ['*.mp3', '*.wav', '*.m4a', '*.flac']:
        audio_files.extend(glob(os.path.join(audio_dir, ext)))
    
    print(f"Found {len(audio_files)} audio files")
    
    # Process all files
    results = {}
    for audio_file in audio_files:
        result = predictor.predict(audio_file)
        filename = os.path.basename(audio_file)
        results[filename] = result
        print(f"{filename}: {result['predicted_emotion']} ({result['confidence']:.2%})")
    
    # Save all results
    with open('all_predictions.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nAll results saved to all_predictions.json")


def example_emotion_statistics():
    """Example: Calculate emotion distribution across files"""
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Emotion Statistics")
    print("=" * 60)
    
    from collections import Counter
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # Audio files
    audio_files = ['song1.mp3', 'song2.mp3', 'song3.mp3']  # Your files
    
    # Predict
    results = predictor.predict_batch(audio_files)
    
    # Count emotions
    emotions = [result['predicted_emotion'] for result in results]
    emotion_counts = Counter(emotions)
    
    print("\nEmotion Distribution:")
    for emotion, count in emotion_counts.most_common():
        percentage = (count / len(audio_files)) * 100
        print(f"  {emotion}: {count} files ({percentage:.1f}%)")


def example_high_confidence_filter():
    """Example: Filter predictions by confidence threshold"""
    print("\n" + "=" * 60)
    print("EXAMPLE 7: High Confidence Filtering")
    print("=" * 60)
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path='model/advanced_music_emotion_model.pth'
    )
    
    # Audio files
    audio_files = ['song1.mp3', 'song2.mp3', 'song3.mp3']
    
    # Confidence threshold
    confidence_threshold = 0.80  # 80%
    
    # Predict and filter
    high_confidence_predictions = []
    low_confidence_predictions = []
    
    for audio_file in audio_files:
        result = predictor.predict(audio_file)
        if result['confidence'] >= confidence_threshold:
            high_confidence_predictions.append((audio_file, result))
        else:
            low_confidence_predictions.append((audio_file, result))
    
    print(f"\nHigh Confidence Predictions (>= {confidence_threshold:.0%}):")
    for audio_file, result in high_confidence_predictions:
        print(f"  {audio_file}: {result['predicted_emotion']} ({result['confidence']:.2%})")
    
    print(f"\nLow Confidence Predictions (< {confidence_threshold:.0%}):")
    for audio_file, result in low_confidence_predictions:
        print(f"  {audio_file}: {result['predicted_emotion']} ({result['confidence']:.2%})")


if __name__ == '__main__':
    print("Music Emotion Recognition - Example Usage\n")
    
    # Run examples (comment out the ones you don't need)
    try:
        # example_single_prediction()
        # example_batch_prediction()
        # example_with_custom_params()
        # example_save_results()
        # example_process_directory()
        # example_emotion_statistics()
        # example_high_confidence_filter()
        
        print("\nUncomment the examples you want to run in the main block!")
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please update the audio file paths in the examples.")
    except Exception as e:
        print(f"\nError: {e}")