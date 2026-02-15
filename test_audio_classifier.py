#!/usr/bin/env python3
"""
Test Audio Classifier
Load trained model and test on audio files
"""

import os
import sys
import numpy as np
from audio_classifier import AudioClassifier


def test_single_audio(classifier, audio_path):
    """
    Test a single audio file
    
    Args:
        classifier: Trained AudioClassifier instance
        audio_path: Path to audio file
    """
    print(f"\n🎤 Testing: {os.path.basename(audio_path)}")
    print("-" * 60)
    
    predicted_command, confidence = classifier.predict(audio_path)
    
    if predicted_command:
        print(f"✅ Predicted Command: {predicted_command}")
        print(f"📊 Confidence: {confidence*100:.2f}%")
        
        if confidence > 0.8:
            print("🟢 High confidence prediction")
        elif confidence > 0.6:
            print("🟡 Medium confidence prediction")
        else:
            print("🔴 Low confidence prediction")
    else:
        print("❌ Failed to process audio")


def test_directory(classifier, test_dir):
    """
    Test all audio files in a directory
    
    Args:
        classifier: Trained AudioClassifier instance
        test_dir: Directory containing test audio files
    """
    print(f"\n📁 Testing directory: {test_dir}")
    print("=" * 80)
    
    results = {
        'correct': 0,
        'incorrect': 0,
        'total': 0
    }
    
    # Test each command directory
    for command in os.listdir(test_dir):
        command_path = os.path.join(test_dir, command)
        
        if not os.path.isdir(command_path):
            continue
        
        print(f"\n🎯 Testing '{command}' samples...")
        
        audio_files = [f for f in os.listdir(command_path) if f.endswith('.wav')]
        
        for audio_file in audio_files[:5]:  # Test first 5 samples
            audio_path = os.path.join(command_path, audio_file)
            predicted_command, confidence = classifier.predict(audio_path)
            
            results['total'] += 1
            
            if predicted_command == command:
                results['correct'] += 1
                status = "✅"
            else:
                results['incorrect'] += 1
                status = "❌"
            
            print(f"  {status} {audio_file}: predicted '{predicted_command}' "
                  f"(confidence: {confidence*100:.1f}%)")
    
    # Print summary
    print("\n" + "=" * 80)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 80)
    print(f"Total Samples: {results['total']}")
    print(f"Correct: {results['correct']}")
    print(f"Incorrect: {results['incorrect']}")
    
    if results['total'] > 0:
        accuracy = (results['correct'] / results['total']) * 100
        print(f"\n🎯 Accuracy: {accuracy:.2f}%")
        
        if accuracy >= 90:
            print("🌟 Excellent performance!")
        elif accuracy >= 75:
            print("👍 Good performance!")
        elif accuracy >= 60:
            print("⚠️  Acceptable performance - consider more training")
        else:
            print("❌ Poor performance - model needs improvement")


def interactive_test(classifier):
    """
    Interactive testing mode
    
    Args:
        classifier: Trained AudioClassifier instance
    """
    print("\n" + "=" * 80)
    print(" " * 20 + "🎙️  INTERACTIVE TESTING MODE 🎙️")
    print("=" * 80)
    print("\nCommands:")
    print("  • Enter path to audio file to test")
    print("  • Type 'quit' or 'exit' to end")
    print("  • Type 'commands' to see available commands")
    print("-" * 80)
    
    while True:
        try:
            user_input = input("\n🎤 Audio file path (or command): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'commands':
                print(f"\n📋 Available commands: {', '.join(classifier.commands)}")
                continue
            
            if not user_input:
                continue
            
            if not os.path.exists(user_input):
                print(f"❌ File not found: {user_input}")
                continue
            
            test_single_audio(classifier, user_input)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main testing function"""
    print("=" * 80)
    print(" " * 20 + "🎙️  AUDIO CLASSIFIER TESTING 🎙️")
    print("=" * 80)
    
    # Check if model exists
    model_path = 'audio_classifier_model.h5'
    metadata_path = 'model_metadata.json'
    
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_path}")
        print("\n💡 Please train the model first:")
        print("   python audio_classifier.py")
        sys.exit(1)
    
    # Load model
    print("\n📥 Loading trained model...")
    classifier = AudioClassifier()
    classifier.load_model(model_path, metadata_path)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        # Test specific file or directory
        path = sys.argv[1]
        
        if os.path.isfile(path):
            test_single_audio(classifier, path)
        elif os.path.isdir(path):
            test_directory(classifier, path)
        else:
            print(f"❌ Path not found: {path}")
    else:
        # Interactive mode
        interactive_test(classifier)


if __name__ == "__main__":
    main()
