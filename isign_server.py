"""ZynSign iSign Sentence Translation Inference Server.

Deploy on Hugging Face Spaces (or any GPU/CPU FastAPI host) with:
  - isign_model.pt
  - isign_vocab.json

Run locally:
  uvicorn isign_server:app --host 0.0.0.0 --port 7860
"""
import json, math
from pathlib import Path
from typing import List
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

PAD, BOS, EOS = 0, 1, 2
BASE = Path(__file__).parent
MODEL_PATH = BASE / "isign_model.pt"
VOCAB_PATH = BASE / "isign_vocab.json"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ISignTransformer(nn.Module):
    def __init__(self, vocab_size: int, in_dim: int = 150, d_model: int = 256, nhead: int = 4, num_layers: int = 3):
        super().__init__()
        self.pose_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.pos_enc = PositionalEncoding(d_model, max_len=256)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.tf = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=0.15,
            batch_first=True,
        )
        self.head = nn.Linear(d_model, vocab_size)

    @torch.no_grad()
    def greedy_decode(self, pose: torch.Tensor, max_len: int = 24) -> torch.Tensor:
        self.eval()
        mem = self.tf.encoder(self.pos_enc(self.pose_proj(pose)))
        ys = torch.full((pose.size(0), 1), BOS, dtype=torch.long, device=pose.device)
        for _ in range(max_len - 1):
            tgt = self.pos_enc(self.tok_emb(ys))
            L = tgt.size(1)
            causal = torch.triu(torch.ones(L, L, device=tgt.device, dtype=torch.bool), diagonal=1)
            out = self.tf.decoder(tgt, mem, tgt_mask=causal)
            nxt = self.head(out[:, -1]).argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            if (nxt == EOS).all():
                break
        return ys


def normalize_sequence(seq: np.ndarray, max_frames: int = 96, dim: int = 150) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0:
        return np.zeros((max_frames, dim), dtype=np.float32)
    if seq.shape[1] >= dim:
        seq = seq[:, :dim]
    else:
        seq = np.pad(seq, ((0, 0), (0, dim - seq.shape[1])))
    if seq.shape[0] != max_frames:
        idx = np.linspace(0, seq.shape[0] - 1, max_frames).astype(np.int64)
        seq = seq[idx]
    out = np.zeros_like(seq)
    for t in range(max_frames):
        row = seq[t]
        ls_x, ls_y, rs_x, rs_y = row[22], row[23], row[24], row[25]
        cx, cy = (ls_x + rs_x) * 0.5, (ls_y + rs_y) * 0.5
        scale = max(float(np.hypot(ls_x - rs_x, ls_y - rs_y)), 1e-3)
        out[t, 0::2] = np.clip((row[0::2] - cx) / scale, -4.0, 4.0)
        out[t, 1::2] = np.clip((row[1::2] - cy) / scale, -4.0, 4.0)
    return out


class TranslateRequest(BaseModel):
    frames: List[List[float]]


app = FastAPI(title="ZynSign iSign Translator", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_itos = None


def _load():
    global _model, _itos
    if _model is not None:
        return
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Missing isign_model.pt or isign_vocab.json. Train via train_isign_colab.ipynb first.",
        )
    _itos = json.loads(VOCAB_PATH.read_text())["itos"]
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    _model = ISignTransformer(**ckpt["config"])
    _model.load_state_dict(ckpt["state_dict"])
    _model.eval()


@app.get("/health")
def health():
    ready = MODEL_PATH.exists() and VOCAB_PATH.exists()
    return {"status": "ok", "model_ready": ready}


@app.post("/translate")
def translate(req: TranslateRequest):
    _load()
    if len(req.frames) < 4:
        raise HTTPException(status_code=400, detail="Send at least 4 landmark frames.")
    norm = normalize_sequence(np.array(req.frames, dtype=np.float32))
    ids = _model.greedy_decode(torch.from_numpy(norm).unsqueeze(0))[0].tolist()
    words = []
    for i in ids:
        if i == EOS:
            break
        if i in (PAD, BOS):
            continue
        words.append(_itos[i] if i < len(_itos) else "")
    sentence = " ".join(w for w in words if w).strip()
    return {"sentence": sentence}
