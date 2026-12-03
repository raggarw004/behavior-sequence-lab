---
title: Behavior Sequence Lab
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: docker
pinned: false
---

# Behavior Sequence Lab

A small demo that looks at patterns in mouse and keyboard activity over time. Recording starts when you begin a session.

The model uses a bidirectional LSTM with two layers and attention pooling. Smoothing inspired by a hidden Markov model helps keep predictions steady between updates.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

The bundled model was trained on synthetic data. If the model file is missing, the app trains a new one automatically when it starts. The labels are for demonstration only and are not validated psychological or medical assessments.
