#!/usr/bin/env python3
"""
Audio Classification System for Voice Commands
Uses MFCC feature extraction and CNN-based classifier
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import json


class AudioClassifier:
    def __init__(self, sample_rate=22050, n_mfcc=40, max_pad_len=174):
        """
        Initialize Audio Classifier
        
        Args:
            sample_rate: Audio sampling rate (default: 22050 Hz)
            n_mfcc: Number of MFCC coefficients to extract (default: 40)
            max_pad_len: Maximum length for padding MFCC sequences (default: 174)
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.max_pad_len = max_pad_len
        self.model = None
        self.label_encoder = LabelEncoder()
        self.commands = []
        
    def extract_mfcc(self, audio_path):
        """
        Extract MFCC features from audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Padded MFCC features as numpy array
        """
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, duration=3)
            
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
            
            # Pad or truncate to max_pad_len
            if mfcc.shape[1] < self.max_pad_len:
                pad_width = self.max_pad_len - mfcc.shape[1]
                mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
            else:
                mfcc = mfcc[:, :self.max_pad_len]
            
            return mfcc
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def visualize_mfcc(self, audio_path, save_path='mfcc_visualization.png'):
        """
        Visualize MFCC features from an audio file
        
        Args:
            audio_path: Path to audio file
            save_path: Path to save visualization
        """
        mfcc = self.extract_mfcc(audio_path)
        
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(mfcc, x_axis='time', sr=self.sample_rate)
        plt.colorbar(format='%+2.0f dB')
        plt.title('MFCC Features')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"✓ MFCC visualization saved to {save_path}")
    
    def load_dataset(self, dataset_path):
        """
        Load audio dataset from directory structure:
        dataset_path/
            command1/
                audio1.wav
                audio2.wav
            command2/
                audio1.wav
                audio2.wav
        
        Args:
            dataset_path: Path to dataset directory
            
        Returns:
            features: MFCC features array
            labels: Command labels array
        """
        features = []
        labels = []
        
        print("\n🔊 Loading audio dataset...")
        
        # Get all command directories
        self.commands = sorted([d for d in os.listdir(dataset_path) 
                               if os.path.isdir(os.path.join(dataset_path, d))])
        
        print(f"📁 Found {len(self.commands)} commands: {', '.join(self.commands)}")
        
        # Process each command directory
        for command in self.commands:
            command_path = os.path.join(dataset_path, command)
            audio_files = [f for f in os.listdir(command_path) if f.endswith('.wav')]
            
            print(f"  Processing '{command}': {len(audio_files)} audio files...")
            
            for audio_file in audio_files:
                audio_path = os.path.join(command_path, audio_file)
                mfcc = self.extract_mfcc(audio_path)
                
                if mfcc is not None:
                    features.append(mfcc)
                    labels.append(command)
        
        # Convert to numpy arrays
        features = np.array(features)
        labels = np.array(labels)
        
        print(f"\n✓ Loaded {len(features)} audio samples")
        print(f"✓ Feature shape: {features.shape}")
        
        return features, labels
    
    def build_cnn_model(self, num_classes):
        """
        Build CNN-based audio classification model
        
        Args:
            num_classes: Number of voice command classes
            
        Returns:
            Compiled Keras model
        """
        print("\n🏗️  Building CNN model...")
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.n_mfcc, self.max_pad_len, 1)),
            
            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✓ CNN model built with {num_classes} output classes")
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the CNN model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        print("\n🚀 Training model...")
        
        # Reshape for CNN input (add channel dimension)
        X_train = X_train.reshape(X_train.shape[0], self.n_mfcc, self.max_pad_len, 1)
        X_val = X_val.reshape(X_val.shape[0], self.n_mfcc, self.max_pad_len, 1)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            test_loss, test_accuracy
        """
        print("\n📊 Evaluating model on test set...")
        
        X_test = X_test.reshape(X_test.shape[0], self.n_mfcc, self.max_pad_len, 1)
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"✓ Test Loss: {test_loss:.4f}")
        print(f"✓ Test Accuracy: {test_accuracy*100:.2f}%")
        
        return test_loss, test_accuracy
    
    def predict(self, audio_path):
        """
        Predict voice command from audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            predicted_command, confidence
        """
        mfcc = self.extract_mfcc(audio_path)
        
        if mfcc is None:
            return None, 0.0
        
        # Reshape for prediction
        mfcc = mfcc.reshape(1, self.n_mfcc, self.max_pad_len, 1)
        
        # Predict
        predictions = self.model.predict(mfcc, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        predicted_command = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return predicted_command, confidence
    
    def save_model(self, model_path='audio_classifier_model.h5', 
                   metadata_path='model_metadata.json'):
        """
        Save trained model and metadata
        
        Args:
            model_path: Path to save model weights
            metadata_path: Path to save metadata
        """
        self.model.save(model_path)
        
        metadata = {
            'commands': self.commands,
            'sample_rate': self.sample_rate,
            'n_mfcc': self.n_mfcc,
            'max_pad_len': self.max_pad_len,
            'label_encoder_classes': self.label_encoder.classes_.tolist()
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Model saved to {model_path}")
        print(f"✓ Metadata saved to {metadata_path}")
    
    def load_model(self, model_path='audio_classifier_model.h5',
                   metadata_path='model_metadata.json'):
        """
        Load trained model and metadata
        
        Args:
            model_path: Path to model weights
            metadata_path: Path to metadata
        """
        self.model = keras.models.load_model(model_path)
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.commands = metadata['commands']
        self.sample_rate = metadata['sample_rate']
        self.n_mfcc = metadata['n_mfcc']
        self.max_pad_len = metadata['max_pad_len']
        self.label_encoder.classes_ = np.array(metadata['label_encoder_classes'])
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Commands: {', '.join(self.commands)}")
    
    def plot_training_history(self, history, save_path='training_history.png'):
        """
        Plot training history
        
        Args:
            history: Training history object
            save_path: Path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Train Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2.plot(history.history['loss'], label='Train Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"\n✓ Training history saved to {save_path}")


def main():
    """Main training pipeline"""
    print("=" * 80)
    print(" " * 20 + "🎙️  AUDIO CLASSIFICATION SYSTEM 🎙️")
    print("=" * 80)
    print("\nVoice Command Recognition using MFCC + CNN")
    print("-" * 80)
    
    # Initialize classifier
    classifier = AudioClassifier(
        sample_rate=22050,
        n_mfcc=40,
        max_pad_len=174
    )
    
    # Check if dataset exists
    dataset_path = 'audio_dataset'
    
    if not os.path.exists(dataset_path):
        print(f"\n❌ Dataset not found at '{dataset_path}'")
        print("\n📁 Please organize your dataset as:")
        print("   audio_dataset/")
        print("       yes/")
        print("           yes_001.wav")
        print("           yes_002.wav")
        print("       no/")
        print("           no_001.wav")
        print("           no_002.wav")
        print("       stop/")
        print("           stop_001.wav")
        print("       go/")
        print("           go_001.wav")
        print("\n💡 Or run: python generate_sample_dataset.py")
        return
    
    # Load dataset
    features, labels = classifier.load_dataset(dataset_path)
    
    # Encode labels
    labels_encoded = classifier.label_encoder.fit_transform(labels)
    
    # Split dataset
    X_train, X_temp, y_train, y_temp = train_test_split(
        features, labels_encoded, test_size=0.3, random_state=42, stratify=labels_encoded
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\n📊 Dataset split:")
    print(f"   Training: {len(X_train)} samples")
    print(f"   Validation: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # Build model
    num_classes = len(classifier.commands)
    classifier.model = classifier.build_cnn_model(num_classes)
    
    # Print model summary
    print("\n📋 Model Architecture:")
    classifier.model.summary()
    
    # Train model
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=32
    )
    
    # Evaluate on test set
    classifier.evaluate(X_test, y_test)
    
    # Plot training history
    classifier.plot_training_history(history)
    
    # Save model
    classifier.save_model()
    
    print("\n" + "=" * 80)
    print("✅ Training complete!")
    print("=" * 80)
    print("\n💡 Next steps:")
    print("   1. Test predictions: python test_audio_classifier.py")
    print("   2. Use in real-time: python real_time_recognition.py")
    print("-" * 80)


if __name__ == "__main__":
    main()
