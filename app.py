from __future__ import annotations

import math, random
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LABELS = ["focused", "tired", "confused", "expert"]
FEATURES = [
    "mouse_speed", "mouse_acceleration", "direction_changes",
    "click_rate", "click_error_rate", "typing_speed",
    "backspace_rate", "pause_ratio", "idle_ratio", "task_progress"
]
SEQ_LEN = 40
MODEL_FILE = Path("behavior_lstm.pt")
random.seed(42); np.random.seed(42); torch.manual_seed(42)

class BehaviorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(len(FEATURES))
        self.lstm = nn.LSTM(len(FEATURES), 64, 2, batch_first=True,
                            bidirectional=True, dropout=.25)
        self.attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.Linear(128, 96), nn.GELU(), nn.Dropout(.25),
                                  nn.Linear(96, len(LABELS)))
    def forward(self, x, mask):
        z, _ = self.lstm(self.norm(x))
        scores = self.attn(z).squeeze(-1).masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled = (z * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled), weights

def smooth_noise(n, scale):
    return np.convolve(np.random.normal(0, scale, n), np.ones(5)/5, mode="same")

def synth(label):
    t = np.linspace(0, 1, SEQ_LEN)
    x = np.zeros((SEQ_LEN, len(FEATURES)), np.float32)
    if label == "focused":
        base=[.48,.28,.32,.46,.12,.58,.14,.18,.08,0]
        for i,v in enumerate(base[:-1]): x[:,i]=v+smooth_noise(SEQ_LEN,.05)
        x[:,9]=t+smooth_noise(SEQ_LEN,.025)
    elif label == "tired":
        decay=1-.35*t
        x[:,0]=.30*decay+smooth_noise(SEQ_LEN,.07); x[:,1]=.18+smooth_noise(SEQ_LEN,.06)
        x[:,2]=.20+smooth_noise(SEQ_LEN,.07); x[:,3]=.28*decay+smooth_noise(SEQ_LEN,.06)
        x[:,4]=.24+smooth_noise(SEQ_LEN,.05); x[:,5]=.32*decay+smooth_noise(SEQ_LEN,.07)
        x[:,6]=.22+smooth_noise(SEQ_LEN,.05); x[:,7]=.48+.22*t+smooth_noise(SEQ_LEN,.07)
        x[:,8]=.34+.30*t+smooth_noise(SEQ_LEN,.08); x[:,9]=.65*t+smooth_noise(SEQ_LEN,.035)
    elif label == "confused":
        osc=.15*np.sin(8*math.pi*t)
        vals=[.50,.55,.72,.38,.48,.30,.55,.45,.24]
        for i,v in enumerate(vals): x[:,i]=v+(osc if i==0 else 0)+smooth_noise(SEQ_LEN,.09)
        x[:,9]=.48*t+.04*np.sin(6*math.pi*t)
    else:
        vals=[.70,.38,.18,.70,.05,.82,.07,.08,.03]
        for i,v in enumerate(vals): x[:,i]=v+smooth_noise(SEQ_LEN,.045)
        x[:,9]=np.minimum(1,1.25*t)+smooth_noise(SEQ_LEN,.02)
    x=x*np.random.uniform(.88,1.12,len(FEATURES))+np.random.normal(0,.025,len(FEATURES))
    return np.clip(x,0,1).astype(np.float32)

def train_model():
    xs=[]; ys=[]
    for yi,label in enumerate(LABELS):
        for _ in range(650): xs.append(synth(label)); ys.append(yi)
    order=np.random.permutation(len(xs)); X=torch.tensor(np.stack(xs)[order]); y=torch.tensor(np.array(ys)[order])
    loader=DataLoader(TensorDataset(X,y), batch_size=96, shuffle=True)
    model=BehaviorLSTM(); opt=torch.optim.AdamW(model.parameters(),lr=1.8e-3,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss(label_smoothing=.05)
    for epoch in range(10):
        model.train(); total=0
        for xb,yb in loader:
            mask=torch.ones(xb.shape[:2],dtype=torch.bool); opt.zero_grad()
            logits,_=model(xb,mask); loss=loss_fn(logits,yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); total+=loss.item()
        print(f"epoch {epoch+1}: loss={total/len(loader):.4f}")
    torch.save(model.state_dict(),MODEL_FILE)

if not MODEL_FILE.exists(): train_model()
model=BehaviorLSTM(); model.load_state_dict(torch.load(MODEL_FILE,map_location="cpu",weights_only=True)); model.eval()

app=FastAPI(title="Behavior Sequence Lab")
app.mount("/static",StaticFiles(directory="static"),name="static")
posterior_history=defaultdict(lambda:deque(maxlen=8)); lock=Lock()
transition=np.full((4,4),.06); np.fill_diagonal(transition,.82); transition/=transition.sum(1,keepdims=True)

class Payload(BaseModel):
    session_id:str=Field(min_length=8,max_length=80)
    features:list[list[float]]=Field(min_length=8,max_length=120)

def prepare(rows):
    a=np.clip(np.nan_to_num(np.asarray(rows,np.float32)),0,1)
    if a.ndim!=2 or a.shape[1]!=len(FEATURES): raise ValueError(f"Expected {len(FEATURES)} features")
    if len(a)>=SEQ_LEN: a=a[-SEQ_LEN:]; m=np.ones(SEQ_LEN,bool)
    else:
        p=np.zeros((SEQ_LEN,a.shape[1]),np.float32); p[-len(a):]=a
        m=np.zeros(SEQ_LEN,bool); m[-len(a):]=1; a=p
    return torch.tensor(a).unsqueeze(0),torch.tensor(m).unsqueeze(0)

@app.get("/")
def home(): return FileResponse("static/index.html")

@app.get("/api/model")
def info():
    return {"architecture":"2-layer BiLSTM + attention + HMM-style smoothing",
            "labels":LABELS,"features":FEATURES,"sequence_length":SEQ_LEN,
            "warning":"Synthetic demonstration model; not a validated psychological assessment."}

@app.post("/api/predict")
def predict(p:Payload):
    try:
        x,m=prepare(p.features)
        with torch.inference_mode():
            logits,attn=model(x,m); emission=torch.softmax(logits,-1)[0].numpy()
        with lock:
            hist=posterior_history[p.session_id]
            post=emission/emission.sum() if not hist else (hist[-1]@transition)*emission
            post=post/post.sum(); hist.append(post)
        winner=int(np.argmax(post))
        return {"label":LABELS[winner],"confidence":float(post[winner]),
                "probabilities":{LABELS[i]:float(post[i]) for i in range(4)},
                "raw_probabilities":{LABELS[i]:float(emission[i]) for i in range(4)},
                "attention_top_steps":attn[0].numpy().argsort()[::-1][:5].tolist(),
                "disclaimer":"Experimental interaction-pattern classification, not a medical, psychological, hiring, or educational diagnosis."}
    except Exception as e: raise HTTPException(400,str(e))
