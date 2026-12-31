"""Let'sign iSign Sentence Translation Inference Server.

Matches the trained checkpoint from isign_outputs.zip:
  - isign_model.pt   (26.5 MB, 3-layer Transformer, d_model=256, vocab=2002)
  - isign_vocab.json (30.6 KB, flat {word: id} dictionary)

Run locally:
  uvicorn isign_server:app --host 0.0.0.0 --port 7860
Deploy on Hugging Face Spaces with this file + isign_model.pt + isign_vocab.json.
"""
import json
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


class ISignTransformer(nn.Module):
    def __init__(self, vocab: int, d_model: int = 256, nhead: int = 4, num_layers: int = 3, in_dim: int = 150, max_frames: int = 96, max_text: int = 24):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_frames, d_model))
        self.tpos = nn.Parameter(torch.zeros(1, max_text, d_model))
        self.inp = nn.Linear(in_dim, d_model)
        self.emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.tf = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=0.15,
            batch_first=True,
        )
        self.fc = nn.Linear(d_model, vocab)
        self.max_text = max_text

    @torch.no_grad()
    def greedy_decode(self, pose: torch.Tensor) -> List[int]:
        self.eval()
        src = self.inp(pose) + self.pos[:, : pose.size(1)]
        mem = self.tf.encoder(src)
        ys = torch.full((pose.size(0), 1), BOS, dtype=torch.long, device=pose.device)
        for _ in range(self.max_text - 1):
            L = ys.size(1)
            tgt = self.emb(ys) + self.tpos[:, :L]
            causal = torch.triu(torch.ones(L, L, device=tgt.device, dtype=torch.bool), diagonal=1)
            out = self.tf.decoder(tgt, mem, tgt_mask=causal)
            nxt = self.fc(out[:, -1]).argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            if (nxt == EOS).all():
                break
        return ys[0].tolist()


def normalize_sequence(seq: np.ndarray, max_frames: int = 96, dim: int = 150) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0:
        return np.zeros((max_frames, dim), dtype=np.float32)
    seq = seq[:, :dim] if seq.shape[1] >= dim else np.pad(seq, ((0, 0), (0, dim - seq.shape[1])))
    if seq.shape[0] != max_frames:
        seq = seq[np.linspace(0, seq.shape[0] - 1, max_frames).astype(np.int64)]
    out = np.zeros_like(seq)
    for t in range(max_frames):
        r = seq[t]
        cx, cy = (r[22] + r[24]) * 0.5, (r[23] + r[25]) * 0.5
        sc = max(float(np.hypot(r[22] - r[24], r[23] - r[25])), 1e-3)
        out[t, 0::2] = np.clip((r[0::2] - cx) / sc, -4.0, 4.0)
        out[t, 1::2] = np.clip((r[1::2] - cy) / sc, -4.0, 4.0)
    return out


class TranslateRequest(BaseModel):
    frames: List[List[float]]


app = FastAPI(title="Let'sign iSign Translator", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model = None
_itos = None


def _load():
    global _model, _itos
    if _model is not None:
        return
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise HTTPException(status_code=503, detail="Missing isign_model.pt or isign_vocab.json.")
    raw_vocab = json.loads(VOCAB_PATH.read_text())
    if isinstance(raw_vocab, dict) and "itos" in raw_vocab:
        _itos = raw_vocab["itos"]
    else:
        _itos = [""] * (max(raw_vocab.values()) + 1)
        for word, idx in raw_vocab.items():
            _itos[idx] = word
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    _model = ISignTransformer(vocab=cfg.get("vocab", len(_itos)), d_model=cfg.get("d_model", 256))
    _model.load_state_dict(ckpt["state_dict"], strict=True)
    _model.eval()


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists() and VOCAB_PATH.exists()}


@app.post("/translate")
def translate(req: TranslateRequest):
    _load()
    if len(req.frames) < 4:
        raise HTTPException(status_code=400, detail="Send at least 4 landmark frames.")
    norm = normalize_sequence(np.array(req.frames, dtype=np.float32))
    ids = _model.greedy_decode(torch.from_numpy(norm).unsqueeze(0))
    words = [_itos[i] for i in ids if i not in (PAD, BOS, EOS) and i < len(_itos)]
    return {"sentence": " ".join(w for w in words if w).strip()}
