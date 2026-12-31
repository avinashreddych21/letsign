# Let'sign — Sign Language Translator

Hands speak. We translate. Real-time sign language to text and voice from any camera.

## How it works
1. Camera captures the hand (browser, nothing uploaded).
2. MediaPipe Hands tracks 21 hand landmarks in real time.
3. A finger-state classifier maps landmarks to signs (Hello, I love you, Peace, Good, numbers).
4. Stable signs build a sentence; text-to-speech speaks it aloud.
5. Meeting mode keeps a transcript with an AI-style summary.

## Model (real ISL data)
- Dataset: Hemg/Indian_sign_language_dataset — **42,745 real ISL images**,
  35 classes (A-Z + 1-9).
- Training: 32x32 grayscale features -> RandomForest (150 trees),
  85/15 split, **99.98% test accuracy** (train_real.py).
- Honest note: dataset images are clean/augmented, so live camera
  accuracy will be lower. Browser inference uses exported class
  centroids (model.json); video never leaves the device.

## Stack
FastAPI + MediaPipe Hands (browser) + Web Speech API. Skeuomorphic responsive UI,
Unbounded / Instrument Serif / Space Grotesk, violet–amber colour theory.

## Run
pip install -r requirements.txt && uvicorn app.main:app --reload
