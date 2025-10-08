"""
Test script for Music Emotion Recognition
"""
import argparse
from inference import MusicEmotionPredictor
import json


def main():
    parser = argparse.ArgumentParser(description='Music Emotion Recognition - Test')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model .pth file')
    parser.add_argument('--audio', type=str, required=True,
                       help='Path to audio file or directory')
    parser.add_argument('--batch', action='store_true',
                       help='Process multiple files in a directory')
    parser.add_argument('--num_classes', type=int, default=5,
                       help='Number of emotion classes')
    parser.add_argument('--additional_features_dim', type=int, default=87856,
                       help='Dimension of additional features')
    parser.add_argument('--sr', type=int, default=22050,
                       help='Sample rate')
    parser.add_argument('--duration', type=int, default=30,
                       help='Audio duration to process (seconds)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file path (optional)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = MusicEmotionPredictor(
        model_path=args.model,
        num_classes=args.num_classes,
        additional_features_dim=args.additional_features_dim
    )
    
    # Process single file or batch
    if not args.batch:
        # Single file prediction
        result = predictor.predict(
            args.audio,
            sr=args.sr,
            duration=args.duration
        )
        
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        print(f"File: {args.audio}")
        print(f"Predicted Emotion: {result['predicted_emotion']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("\nAll Probabilities:")
        for emotion, prob in sorted(result['all_probabilities'].items(), 
                                   key=lambda x: x[1], reverse=True):
            print(f"  {emotion}: {prob:.4f}")
        print("="*60)
        
        # Save to JSON if output path provided
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\nResults saved to {args.output}")
    
    else:
        # Batch processing
        import os
        from glob import glob
        
        # Find all audio files
        audio_files = []
        if os.path.isdir(args.audio):
            extensions = ['*.wav', '*.mp3', '*.m4a', '*.flac', '*.ogg']
            for ext in extensions:
                audio_files.extend(glob(os.path.join(args.audio, ext)))
        else:
            print(f"Error: {args.audio} is not a directory")
            return
        
        if not audio_files:
            print(f"No audio files found in {args.audio}")
            return
        
        print(f"Found {len(audio_files)} audio files")
        
        # Process batch
        results = predictor.predict_batch(
            audio_files,
            sr=args.sr,
            duration=args.duration
        )
        
        # Display results
        print("\n" + "="*60)
        print("BATCH PREDICTION RESULTS")
        print("="*60)
        for audio_file, result in zip(audio_files, results):
            print(f"\nFile: {os.path.basename(audio_file)}")
            print(f"  Emotion: {result['predicted_emotion']} ({result['confidence']:.4f})")
        
        # Save to JSON if output path provided
        if args.output:
            batch_results = {
                os.path.basename(audio_file): result
                for audio_file, result in zip(audio_files, results)
            }
            with open(args.output, 'w') as f:
                json.dump(batch_results, f, indent=2)
            print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()