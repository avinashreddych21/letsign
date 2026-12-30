# ZynSign — Sign Language Translator

Hands speak. We translate. Real-time sign language to text and voice from any camera.

## How it works
1. Camera captures the hand (browser, nothing uploaded).
2. MediaPipe Hands tracks 21 hand landmarks in real time.
3. A finger-state classifier maps landmarks to signs (Hello, I love you, Peace, Good, numbers).
4. Stable signs build a sentence; text-to-speech speaks it aloud.
5. Meeting mode keeps a transcript with an AI-style summary.

## Honest scope (v1)
Rule-based classifier for common signs — not full ISL/ASL grammar yet.
Roadmap: trained model on ISL dataset, alphabet A–Z, word-level signs, accuracy measured on test set.

## Stack
FastAPI + MediaPipe Hands (browser) + Web Speech API. Skeuomorphic responsive UI,
Unbounded / Instrument Serif / Space Grotesk, violet–amber colour theory.

## Run
pip install -r requirements.txt && uvicorn app.main:app --reload
