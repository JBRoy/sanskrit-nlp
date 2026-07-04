"""
Tier 2: custom Transformer encoder-decoder (from scratch) for Sanskrit->English.

Small + regularized for the low-resource (10k pair) regime. Shared joint-vocab embeddings
(tied with the output projection), sinusoidal positional encoding, label smoothing, Noam
warmup schedule, and beam search decoding.
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass
import torch
import torch.nn as nn

from src import common as C


@dataclass
class TFConfig:
    vocab_size: int = 8000
    d_model: int = 256
    nhead: int = 4
    num_layers: int = 4
    ffn: int = 1024
    dropout: float = 0.3
    max_len: int = 128
    label_smoothing: float = 0.1
    batch_size: int = 64
    warmup: int = 2000
    epochs: int = 25
    beam: int = 5
    length_penalty: float = 0.6
    seed: int = 42


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):  # x: (B, T, d)
        return x + self.pe[:, : x.size(1)]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, cfg: TFConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=C.PAD_ID)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len + 8)
        self.drop = nn.Dropout(cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.nhead, cfg.ffn, cfg.dropout,
            batch_first=True, norm_first=True, activation="gelu")
        dec_layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.nhead, cfg.ffn, cfg.dropout,
            batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, cfg.num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.num_layers)
        self.proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.proj.weight = self.emb.weight  # tie input & output embeddings
        self._init()

    def _init(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _embed(self, ids):
        return self.drop(self.pos(self.emb(ids) * math.sqrt(self.d_model)))

    def encode(self, src):
        pad = src == C.PAD_ID
        mem = self.encoder(self._embed(src), src_key_padding_mask=pad)
        return mem, pad

    def decode(self, tgt_in, mem, mem_pad):
        T = tgt_in.size(1)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=tgt_in.device), 1)
        tgt_pad = tgt_in == C.PAD_ID
        h = self.decoder(self._embed(tgt_in), mem, tgt_mask=causal,
                         tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=mem_pad)
        return self.proj(h)

    def forward(self, src, tgt_in):
        mem, pad = self.encode(src)
        return self.decode(tgt_in, mem, pad)


def noam_lambda(cfg: TFConfig):
    d = cfg.d_model
    w = cfg.warmup
    return lambda step: (d ** -0.5) * min((step + 1) ** -0.5, (step + 1) * w ** -1.5)


# ------------------------------------------------------------------- training loop
def train(cfg: TFConfig, device: str, train_rows, dev_rows, sp, log_every=200,
          quick=False):
    C.set_seed(cfg.seed)
    model = Seq2SeqTransformer(cfg).to(device)
    train_ds = C.PairDataset(train_rows, sp, cfg.max_len)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size,
                                         shuffle=True, collate_fn=C.collate)
    crit = nn.CrossEntropyLoss(ignore_index=C.PAD_ID, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, noam_lambda(cfg))

    history, best_chrf, best_state, patience, bad = [], -1.0, None, 5, 0
    for epoch in range(cfg.epochs):
        model.train()
        running, nb = 0.0, 0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, cfg.vocab_size), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item(); nb += 1
            if quick and nb >= 20:
                break
        train_loss = running / max(1, nb)
        preds = greedy_decode(model, dev_rows, sp, device, cfg,
                              limit=(64 if quick else 300))  # subset for fast early-stop signal
        refs = [e for _, _, e in dev_rows][: len(preds)]
        dev_chrf = C.chrf_score(preds, refs)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_chrf": dev_chrf})
        print(f"epoch {epoch:2d} | loss {train_loss:.3f} | dev chrF {dev_chrf:.2f}")
        if dev_chrf > best_chrf:
            best_chrf, best_state, bad = dev_chrf, {k: v.detach().cpu().clone()
                                                    for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                print("early stop"); break
        if quick and epoch >= 1:
            break
    if best_state:
        model.load_state_dict(best_state)
    return model, history, best_chrf


# ------------------------------------------------------------------- decoding
@torch.no_grad()
def greedy_decode(model, rows, sp, device, cfg: TFConfig, limit=None):
    model.eval()
    rows = rows[:limit] if limit else rows
    src_ids = [C.encode_src(sp, s, cfg.max_len) for _, s, _ in rows]
    out = []
    B = 64
    for i in range(0, len(src_ids), B):
        chunk = src_ids[i:i + B]
        from torch.nn.utils.rnn import pad_sequence
        src = pad_sequence([torch.tensor(s) for s in chunk], batch_first=True,
                           padding_value=C.PAD_ID).to(device)
        mem, pad = model.encode(src)
        ys = torch.full((src.size(0), 1), C.BOS_ID, dtype=torch.long, device=device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=device)
        for _ in range(cfg.max_len):
            logits = model.decode(ys, mem, pad)[:, -1]
            nxt = logits.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == C.EOS_ID
            if done.all():
                break
        for row in ys.tolist():
            out.append(C.decode_ids(sp, row))
    return out


@torch.no_grad()
def beam_decode_one(model, src_ids, device, cfg: TFConfig):
    model.eval()
    src = torch.tensor(src_ids, device=device).unsqueeze(0)
    mem, pad = model.encode(src)
    k = cfg.beam
    beams = [([C.BOS_ID], 0.0)]
    finished = []
    for _ in range(cfg.max_len):
        cand = []
        for seq, sc in beams:
            if seq[-1] == C.EOS_ID:
                finished.append((seq, sc)); continue
            ys = torch.tensor(seq, device=device).unsqueeze(0)
            logp = torch.log_softmax(model.decode(ys, mem, pad)[:, -1], -1).squeeze(0)
            top = torch.topk(logp, k)
            for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((seq + [idx], sc + lp))
        if not cand:
            break
        cand.sort(key=lambda x: x[1] / (len(x[0]) ** cfg.length_penalty), reverse=True)
        beams = cand[:k]
        if all(s[-1] == C.EOS_ID for s, _ in beams):
            finished.extend(beams); break
    pool = finished or beams
    best = max(pool, key=lambda x: x[1] / (len(x[0]) ** cfg.length_penalty))
    return best[0]


@torch.no_grad()
def beam_decode(model, rows, sp, device, cfg: TFConfig, limit=None):
    rows = rows[:limit] if limit else rows
    out = []
    for _, s, _ in rows:
        ids = beam_decode_one(model, C.encode_src(sp, s, cfg.max_len), device, cfg)
        out.append(C.decode_ids(sp, ids))
    return out
