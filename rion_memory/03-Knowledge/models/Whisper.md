---
type: model
developer: OpenAI
year: 2022
architecture: Encoder-Decoder Transformer
---

# Whisper

## Overview
Whisper is an open-weights automatic speech recognition (ASR) system trained on 680,000 hours of multilingual and multitask supervised web data, achieving robust zero-shot generalization.

## Technical Specifications
- **Input**: 80-channel log-magnitude Mel spectrogram.
- **Architecture**: Standard encoder-decoder Transformer.
- **Tasks**: Voice activity detection, language identification, speech translation, and transcription.

## Notes
Whisper is highly robust to background noise, accents, and technical jargon due to the scale and diversity of its training data. It is widely used as the audio ingestion layer for local AI systems.
