"""
Tier 1 baseline: BiLSTM encoder-decoder with Bahdanau (additive) attention.

The familiar seq2seq we already know end to end. Shared joint-vocab embedding tied with the
output projection (via a bottleneck), teacher forcing during training, greedy + beam decoding.
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import common as C


@dataclass
class LSTMConfig:
    vocab_size: int = 8000
    emb: int = 256
    enc_hidden: int = 512
    dec_hidden: int = 512
    dropout: float = 0.3
    max_len: int = 128
    label_smoothing: float = 0.1
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 30
    beam: int = 5
    length_penalty: float = 0.6
    teacher_forcing: float = 1.0
    seed: int = 42


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim=512):
        super().__init__()
        self.Wenc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.Wdec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_h, enc_out, mask):  # dec_h:(B,dec), enc_out:(B,S,enc)
        score = self.v(torch.tanh(self.Wenc(enc_out) + self.Wdec(dec_h).unsqueeze(1)))
        score = score.squeeze(-1).masked_fill(mask, float("-inf"))  # (B,S)
        attn = torch.softmax(score, -1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)      # (B,enc)
        return ctx, attn


class LSTMSeq2Seq(nn.Module):
    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.emb, padding_idx=C.PAD_ID)
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = nn.LSTM(cfg.emb, cfg.enc_hidden, batch_first=True,
                               bidirectional=True)
        enc_out_dim = cfg.enc_hidden * 2
        self.bridge_h = nn.Linear(enc_out_dim, cfg.dec_hidden)
        self.bridge_c = nn.Linear(enc_out_dim, cfg.dec_hidden)
        self.attn = BahdanauAttention(enc_out_dim, cfg.dec_hidden)
        self.cell = nn.LSTMCell(cfg.emb + enc_out_dim, cfg.dec_hidden)
        self.pre_out = nn.Linear(cfg.dec_hidden + enc_out_dim, cfg.emb)
        self.proj = nn.Linear(cfg.emb, cfg.vocab_size, bias=False)
        self.proj.weight = self.emb.weight  # tied

    def encode(self, src):
        mask = src == C.PAD_ID
        enc_out, (h, c) = self.encoder(self.drop(self.emb(src)))
        h = torch.cat([h[0], h[1]], -1)  # (B, 2*enc)
        c = torch.cat([c[0], c[1]], -1)
        return enc_out, mask, torch.tanh(self.bridge_h(h)), torch.tanh(self.bridge_c(c))

    def step(self, tok, enc_out, mask, h, c):
        ctx, _ = self.attn(h, enc_out, mask)
        h, c = self.cell(torch.cat([self.emb(tok), ctx], -1), (h, c))
        logits = self.proj(torch.tanh(self.pre_out(torch.cat([h, ctx], -1))))
        return logits, h, c

    def forward(self, src, tgt_in):
        enc_out, mask, h, c = self.encode(src)
        outs = []
        for t in range(tgt_in.size(1)):
            logits, h, c = self.step(tgt_in[:, t], enc_out, mask, h, c)
            outs.append(logits)
        return torch.stack(outs, 1)  # (B, T, V)


# ------------------------------------------------------------------- training
def train(cfg: LSTMConfig, device, train_rows, dev_rows, sp, quick=False):
    C.set_seed(cfg.seed)
    model = LSTMSeq2Seq(cfg).to(device)
    ds = C.PairDataset(train_rows, sp, cfg.max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                                         collate_fn=C.collate)
    crit = nn.CrossEntropyLoss(ignore_index=C.PAD_ID, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)

    history, best_chrf, best_state, patience, bad = [], -1.0, None, 5, 0
    for epoch in range(cfg.epochs):
        model.train(); running, nb = 0.0, 0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, cfg.vocab_size), tgt[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item(); nb += 1
            if quick and nb >= 20:
                break
        train_loss = running / max(1, nb)
        preds = greedy_decode(model, dev_rows, sp, device, cfg, limit=(64 if quick else 300))
        refs = [e for _, _, e in dev_rows][: len(preds)]
        dev_chrf = C.chrf_score(preds, refs)
        sched.step(dev_chrf)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_chrf": dev_chrf})
        print(f"epoch {epoch:2d} | loss {train_loss:.3f} | dev chrF {dev_chrf:.2f}")
        if dev_chrf > best_chrf:
            best_chrf, bad = dev_chrf, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
def greedy_decode(model, rows, sp, device, cfg, limit=None):
    model.eval()
    rows = rows[:limit] if limit else rows
    from torch.nn.utils.rnn import pad_sequence
    src_ids = [C.encode_src(sp, s, cfg.max_len) for _, s, _ in rows]
    out, B = [], 64
    for i in range(0, len(src_ids), B):
        chunk = src_ids[i:i + B]
        src = pad_sequence([torch.tensor(s) for s in chunk], batch_first=True,
                           padding_value=C.PAD_ID).to(device)
        enc_out, mask, h, c = model.encode(src)
        tok = torch.full((src.size(0),), C.BOS_ID, dtype=torch.long, device=device)
        seqs = [[] for _ in range(src.size(0))]
        done = torch.zeros(src.size(0), dtype=torch.bool, device=device)
        for _ in range(cfg.max_len):
            logits, h, c = model.step(tok, enc_out, mask, h, c)
            tok = logits.argmax(-1)
            for j in range(src.size(0)):
                if not done[j]:
                    seqs[j].append(tok[j].item())
            done |= tok == C.EOS_ID
            if done.all():
                break
        out.extend(C.decode_ids(sp, s) for s in seqs)
    return out


@torch.no_grad()
def beam_decode(model, rows, sp, device, cfg, limit=None):
    model.eval()
    rows = rows[:limit] if limit else rows
    out = []
    for _, s, _ in rows:
        src = torch.tensor(C.encode_src(sp, s, cfg.max_len), device=device).unsqueeze(0)
        enc_out, mask, h, c = model.encode(src)
        beams = [([C.BOS_ID], 0.0, h, c)]
        finished = []
        for _ in range(cfg.max_len):
            cand = []
            for seq, sc, hh, cc in beams:
                if seq[-1] == C.EOS_ID:
                    finished.append((seq, sc)); continue
                tok = torch.tensor([seq[-1]], device=device)
                logits, nh, nc = model.step(tok, enc_out, mask, hh, cc)
                logp = torch.log_softmax(logits, -1).squeeze(0)
                top = torch.topk(logp, cfg.beam)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((seq + [idx], sc + lp, nh, nc))
            if not cand:
                break
            cand.sort(key=lambda x: x[1] / (len(x[0]) ** cfg.length_penalty), reverse=True)
            beams = cand[:cfg.beam]
            if all(s[-1] == C.EOS_ID for s, *_ in beams):
                finished.extend((s, sc) for s, sc, *_ in beams); break
        pool = finished or [(s, sc) for s, sc, *_ in beams]
        best = max(pool, key=lambda x: x[1] / (len(x[0]) ** cfg.length_penalty))
        out.append(C.decode_ids(sp, best[0]))
    return out
