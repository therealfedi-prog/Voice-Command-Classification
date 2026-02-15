#!/usr/bin/env python3
"""
Generate sample audio dataset for voice command classification
Creates synthetic audio files with different commands
"""

import os
import numpy as np
import soundfile as sf
from scipy import signal


def generate_tone(frequency, duration=1.0, sample_rate=22050, amplitude=0.5):
    """
    Generate a simple tone
    
    Args:
        frequency: Frequency in Hz
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        amplitude: Amplitude (0-1)
        
    Returns:
        Audio signal as numpy array
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # Generate tone with some harmonics for more interesting sound
    audio = amplitude * np.sin(2 * np.pi * frequency * t)
    audio += 0.3 * amplitude * np.sin(2 * np.pi * frequency * 2 * t)  # 2nd harmonic
    audio += 0.1 * amplitude * np.sin(2 * np.pi * frequency * 3 * t)  # 3rd harmonic
    
    # Add envelope (fade in/out)
    envelope = signal.windows.hann(len(audio))
    audio = audio * envelope
    
    # Add slight noise
    noise = np.random.normal(0, 0.01, len(audio))
    audio = audio + noise
    
    return audio.astype(np.float32)


def generate_chirp(f0, f1, duration=1.0, sample_rate=22050, amplitude=0.5):
    """
    Generate a frequency sweep (chirp)
    
    Args:
        f0: Starting frequency in Hz
        f1: Ending frequency in Hz
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        amplitude: Amplitude (0-1)
        
    Returns:
        Audio signal as numpy array
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio = amplitude * signal.chirp(t, f0, duration, f1, method='linear')
    
    # Add envelope
    envelope = signal.windows.hann(len(audio))
    audio = audio * envelope
    
    # Add slight noise
    noise = np.random.normal(0, 0.01, len(audio))
    audio = audio + noise
    
    return audio.astype(np.float32)


def generate_pulse_train(frequency, pulse_width=0.1, duration=1.0, 
                        sample_rate=22050, amplitude=0.5):
    """
    Generate a pulse train
    
    Args:
        frequency: Pulse frequency in Hz
        pulse_width: Width of each pulse in seconds
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        amplitude: Amplitude (0-1)
        
    Returns:
        Audio signal as numpy array
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # Create pulse train
    period = 1.0 / frequency
    pulse_samples = int(pulse_width * sample_rate)
    period_samples = int(period * sample_rate)
    
    audio = np.zeros(len(t))
    for i in range(0, len(t), period_samples):
        if i + pulse_samples < len(t):
            audio[i:i+pulse_samples] = amplitude
    
    # Smooth pulses
    audio = signal.savgol_filter(audio, window_length=51, polyorder=3)
    
    # Add slight noise
    noise = np.random.normal(0, 0.01, len(audio))
    audio = audio + noise
    
    return audio.astype(np.float32)


def generate_command_audio(command_type, variation, duration=1.0, sample_rate=22050):
    """
    Generate synthetic audio for a specific command
    
    Args:
        command_type: Type of command ('yes', 'no', 'stop', 'go', etc.)
        variation: Variation number for diversity
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        
    Returns:
        Audio signal as numpy array
    """
    # Different acoustic patterns for different commands
    command_patterns = {
        'yes': lambda v: generate_chirp(400 + v*20, 800 + v*30, duration, sample_rate, 0.6),
        'no': lambda v: generate_tone(300 + v*15, duration, sample_rate, 0.7),
        'stop': lambda v: generate_pulse_train(5 + v*0.5, 0.05, duration, sample_rate, 0.8),
        'go': lambda v: generate_chirp(600 + v*25, 1200 + v*40, duration, sample_rate, 0.65),
        'left': lambda v: generate_tone(500 + v*20, duration, sample_rate, 0.6),
        'right': lambda v: generate_tone(700 + v*20, duration, sample_rate, 0.6),
        'up': lambda v: generate_chirp(500 + v*15, 1000 + v*25, duration, sample_rate, 0.7),
        'down': lambda v: generate_chirp(1000 + v*25, 500 + v*15, duration, sample_rate, 0.7),
    }
    
    if command_type in command_patterns:
        return command_patterns[command_type](variation)
    else:
        # Default pattern
        return generate_tone(440 + variation*10, duration, sample_rate, 0.5)


def create_dataset(output_dir='audio_dataset', commands=None, samples_per_command=50):
    """
    Create synthetic audio dataset
    
    Args:
        output_dir: Output directory for dataset
        commands: List of commands (default: ['yes', 'no', 'stop', 'go'])
        samples_per_command: Number of samples to generate per command
    """
    if commands is None:
        commands = ['yes', 'no', 'stop', 'go', 'left', 'right', 'up', 'down']
    
    print("=" * 80)
    print(" " * 20 + "🎵 AUDIO DATASET GENERATOR 🎵")
    print("=" * 80)
    print(f"\n📁 Creating dataset in: {output_dir}")
    print(f"🎙️  Commands: {', '.join(commands)}")
    print(f"📊 Samples per command: {samples_per_command}")
    print("-" * 80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    total_samples = 0
    
    # Generate samples for each command
    for command in commands:
        command_dir = os.path.join(output_dir, command)
        os.makedirs(command_dir, exist_ok=True)
        
        print(f"\n🔊 Generating '{command}' samples...")
        
        for i in range(samples_per_command):
            # Generate audio with variation
            audio = generate_command_audio(command, i, duration=1.0, sample_rate=22050)
            
            # Save audio file
            filename = f"{command}_{i+1:03d}.wav"
            filepath = os.path.join(command_dir, filename)
            sf.write(filepath, audio, 22050)
            
            total_samples += 1
            
            if (i + 1) % 10 == 0:
                print(f"  ✓ Generated {i+1}/{samples_per_command} samples")
    
    print("\n" + "=" * 80)
    print(f"✅ Dataset created successfully!")
    print(f"📊 Total samples: {total_samples}")
    print(f"📁 Location: {output_dir}")
    print("=" * 80)
    
    print("\n💡 Next steps:")
    print("   1. Train the model: python audio_classifier.py")
    print("   2. Test predictions: python test_audio_classifier.py")
    print("-" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate synthetic audio dataset')
    parser.add_argument('--output', type=str, default='audio_dataset',
                       help='Output directory (default: audio_dataset)')
    parser.add_argument('--commands', type=str, nargs='+',
                       default=['yes', 'no', 'stop', 'go', 'left', 'right', 'up', 'down'],
                       help='List of commands')
    parser.add_argument('--samples', type=int, default=50,
                       help='Samples per command (default: 50)')
    
    args = parser.parse_args()
    
    create_dataset(
        output_dir=args.output,
        commands=args.commands,
        samples_per_command=args.samples
    )
