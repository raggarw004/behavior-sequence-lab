---
title: Behavior Sequence Lab
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: docker
pinned: false
---

# Behavior Sequence Lab

A consent-based temporal ML demo using a 2-layer bidirectional LSTM, attention pooling, and HMM-style smoothing.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

Open http://127.0.0.1:7860.

The model trains automatically the first time. Its bundled training data is synthetic, so the labels are demonstration outputs—not validated psychological or medical assessments.
