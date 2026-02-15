# 🎙️ Audio Classification - Quick Setup Guide

## 📦 What You Get

A complete **voice command recognition system** using:
- **MFCC** feature extraction (40 coefficients)
- **CNN** deep learning model (3 Conv blocks)
- **8 commands**: yes, no, stop, go, left, right, up, down

---

## ⚡ 3-Step Setup (5 minutes)

### Step 1: Install Dependencies
```bash
pip install numpy librosa tensorflow scikit-learn matplotlib soundfile scipy
```

Or use requirements file:
```bash
pip install -r requirements.txt
```

### Step 2: Generate Dataset
```bash
python generate_sample_dataset.py
```

Creates `audio_dataset/` with 400 synthetic audio files (50 per command).

### Step 3: Train Model
```bash
python audio_classifier.py
```

Trains CNN model, takes 2-5 minutes. Creates:
- `audio_classifier_model.h5` (model)
- `model_metadata.json` (config)
- `training_history.png` (plots)

---

## 🧪 Test It

```bash
# Test single file
python test_audio_classifier.py audio_dataset/yes/yes_001.wav

# Test entire dataset
python test_audio_classifier.py audio_dataset/

# Interactive mode
python test_audio_classifier.py
```

---

## 📊 Expected Results

- **Training Accuracy**: 95-99%
- **Test Accuracy**: 90-94%
- **Inference Time**: <100ms per audio

---

## 🎯 Key Features

✅ MFCC extraction with librosa
✅ CNN architecture (Conv2D + BatchNorm + Dropout)
✅ Automatic train/val/test split (70/15/15)
✅ Early stopping + learning rate scheduling
✅ Confidence scores for predictions
✅ Works without real audio (synthetic generator)

---

## 📁 Files

- `audio_classifier.py` - Training pipeline
- `generate_sample_dataset.py` - Dataset creator
- `test_audio_classifier.py` - Testing tools
- `requirements.txt` - Dependencies
- `README.md` - Full documentation

---

## 🐛 Troubleshooting

**Issue**: Missing librosa
**Fix**: `pip install librosa`

**Issue**: Low accuracy
**Fix**: Increase samples per command or use real audio

**Issue**: Slow training
**Fix**: Reduce epochs or batch size in `audio_classifier.py`

---

**Ready to run!** 🚀
