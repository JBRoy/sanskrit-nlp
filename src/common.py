"""
Shared pipeline for the Sanskrit->English NMT assignment.

This module is the single source of truth for: data loading, the joint SentencePiece
tokenizer, batching, decoding helpers, the metrics (BLEU / chrF / BERTScore), efficiency
measurement, the machine-readable result block, and the score simulator.

The notebooks inline the relevant pieces of this file (the submission must be a single .ipynb
with no .py imports), but during development we import from here so everything is tested by
actually running it.
"""
from __future__ import annotations
import csv, json, os, random, time, math, warnings
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict

warnings.filterwarnings("ignore")  # keep the console readable (nn.Transformer mask warnings, etc.)

import numpy as np
import torch

# ----------------------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "checkpoints")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(CKPT, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

# special token ids (must match the SentencePiece training flags below)
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


# ----------------------------------------------------------------------------- setup
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def sync(device: str):
    """Make async accelerator work finish before we stop a timer."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ----------------------------------------------------------------------------- data
def load_split(split: str) -> List[Tuple[str, str, str]]:
    """Return aligned (source_id, sanskrit, english) triples for a split.

    split in {"train", "dev", "test"}. Files carry a UTF-8 BOM -> utf-8-sig.
    """
    sizes = {"train": 10000, "dev": 1000, "test": 1000}
    n = sizes[split]
    sa = _read_csv(os.path.join(DATA, f"{split}_sa_{n}.csv"))
    en = _read_csv(os.path.join(DATA, f"{split}_en_{n}.csv"))
    ids = [i for i in sa if i in en]  # keep aligned ids, preserve sa order
    return [(i, sa[i], en[i]) for i in ids]


def _read_csv(path: str) -> Dict[str, str]:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        r = csv.reader(fh)
        next(r, None)  # header
        for row in r:
            if len(row) >= 2:
                out[row[0].strip()] = row[1]
    return out


# ------------------------------------------------------------------- tokenizer (SPM)
def train_tokenizer(vocab_size: int = 8000, model_prefix: str | None = None) -> str:
    """Train ONE joint SentencePiece (unigram) model over train SA+EN text.

    Returns the path to the .model file. Only trains if it doesn't already exist.
    """
    import sentencepiece as spm
    model_prefix = model_prefix or os.path.join(CKPT, f"spm_{vocab_size}")
    model_path = model_prefix + ".model"
    if os.path.exists(model_path):
        return model_path

    train = load_split("train")
    corpus_path = os.path.join(CKPT, "spm_corpus.txt")
    with open(corpus_path, "w", encoding="utf-8") as fh:
        for _, s, e in train:
            fh.write(s.strip() + "\n")
            fh.write(e.strip() + "\n")

    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,          # Devanagari + Latin -> cover everything
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
        input_sentence_size=1_000_000, shuffle_input_sentence=True,
    )
    return model_path


def load_tokenizer(vocab_size: int = 8000):
    import sentencepiece as spm
    path = train_tokenizer(vocab_size)
    sp = spm.SentencePieceProcessor(model_file=path)
    return sp


def encode_src(sp, text: str, max_len: int) -> List[int]:
    ids = sp.encode(text, out_type=int)[: max_len - 1]
    return ids + [EOS_ID]


def encode_tgt(sp, text: str, max_len: int) -> List[int]:
    ids = sp.encode(text, out_type=int)[: max_len - 2]
    return [BOS_ID] + ids + [EOS_ID]


def decode_ids(sp, ids: List[int]) -> str:
    ids = [i for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID)]
    return sp.decode(ids)


# ------------------------------------------------------------------- torch dataset
class PairDataset(torch.utils.data.Dataset):
    def __init__(self, rows, sp, max_len):
        self.src = [encode_src(sp, s, max_len) for _, s, _ in rows]
        self.tgt = [encode_tgt(sp, e, max_len) for _, _, e in rows]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    src, tgt = zip(*batch)
    src = pad_sequence([torch.tensor(s, dtype=torch.long) for s in src],
                       batch_first=True, padding_value=PAD_ID)
    tgt = pad_sequence([torch.tensor(t, dtype=torch.long) for t in tgt],
                       batch_first=True, padding_value=PAD_ID)
    return src, tgt


# ----------------------------------------------------------------------- metrics
def corpus_bleu_nltk(preds: List[str], refs: List[str]) -> float:
    """NLTK default BLEU (uniform 4-gram, no weights) at corpus level, as % (0-100)."""
    from nltk.translate.bleu_score import corpus_bleu
    hyps = [p.split() for p in preds]
    rr = [[r.split()] for r in refs]
    return 100.0 * corpus_bleu(rr, hyps)


def sentence_bleu_avg(preds: List[str], refs: List[str], smooth: bool = True) -> float:
    """Average NLTK sentence BLEU. smooth=True uses method1 to avoid zeros on short sents."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    sf = SmoothingFunction().method1 if smooth else None
    tot = 0.0
    for p, r in zip(preds, refs):
        kw = {"smoothing_function": sf} if sf else {}
        tot += sentence_bleu([r.split()], p.split(), **kw)
    return 100.0 * tot / max(1, len(preds))


def chrf_score(preds: List[str], refs: List[str]) -> float:
    import sacrebleu
    return sacrebleu.corpus_chrf(preds, [refs]).score


def bertscore_f1(preds: List[str], refs: List[str], device: str = "cpu") -> float:
    """BERTScore F1 with rescale_with_baseline=True, lang='en' (assignment spec)."""
    from bert_score import score as bscore
    P, R, F = bscore(preds, refs, lang="en", rescale_with_baseline=True,
                     device=device, verbose=False)
    return float(F.mean().item())


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def evaluate(rows, decode_fn, device, tag, want_bert=True):
    """Decode `rows` with decode_fn(rows)->List[str], then compute all metrics + timing.

    decode_fn must translate the whole list; we time it as the inference-time metric.
    """
    refs = [e for _, _, e in rows]
    sync(device); t = time.perf_counter()
    preds = decode_fn(rows)
    sync(device); infer = time.perf_counter() - t
    m = {
        f"{tag}_bleu_corpus": round(corpus_bleu_nltk(preds, refs), 2),
        f"{tag}_bleu_sent_smooth": round(sentence_bleu_avg(preds, refs), 2),
        f"{tag}_chrf": round(chrf_score(preds, refs), 2),
        f"{tag}_infer_time_s": round(infer, 2),
    }
    if want_bert:
        m[f"{tag}_bertscore_f1"] = round(bertscore_f1(preds, refs, device=device), 4)
    return m, preds


# ----------------------------------------------------------------------- reporting
def emit_result(result: dict):
    """Print the copy-pasteable block AND persist to results/<model>.json."""
    name = result.get("model", "model")
    with open(os.path.join(RESULTS, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print("\n===RESULT_JSON_BEGIN===")
    print(json.dumps(result, ensure_ascii=False))
    print("===RESULT_JSON_END===\n")


def write_submission(rows_ids: List[str], preds: List[str], path: str):
    """submission.csv : Source_id, Sentence_en (UTF-8)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Source_id", "Sentence_en"])
        for i, p in zip(rows_ids, preds):
            w.writerow([i, p])


# ----------------------------------------------------------------- score simulator
def simulate_scores(models: List[dict], class_min_params=None, class_min_time=None,
                    class_best_bleu=None, class_best_bert=None) -> str:
    """Compute the assignment weighted score for each model.

    Each model dict needs: model, params, test_bleu_corpus, test_bertscore_f1, infer_time_s.
    Class extremes default to the best/smallest AMONG the given models (i.e. 'if these were
    the whole class'); override to stress-test against a hypothetical tiny classmate model.
    """
    best_bleu = class_best_bleu or max(m["test_bleu_corpus"] for m in models)
    best_bert = class_best_bert or max(m["test_bertscore_f1"] for m in models)
    min_params = class_min_params or min(m["params"] for m in models)
    min_time = class_min_time or min(m["infer_time_s"] for m in models)

    lines = [f"{'model':<24}{'BLEU':>8}{'BERT':>8}{'time':>8}{'params':>12}{'SCORE':>8}"]
    lines.append("-" * 68)
    scored = []
    for m in models:
        mb = 0.40 * (m["test_bleu_corpus"] / best_bleu) * 100
        mB = 0.30 * (m["test_bertscore_f1"] / best_bert) * 100
        mt = 0.15 * (min_time / m["infer_time_s"]) * 100
        mp = 0.15 * (min_params / m["params"]) * 100
        total = mb + mB + mt + mp
        scored.append((m["model"], total))
        lines.append(f"{m['model']:<24}{m['test_bleu_corpus']:>8.2f}"
                     f"{m['test_bertscore_f1']:>8.3f}{m['infer_time_s']:>8.1f}"
                     f"{m['params']:>12,}{total:>8.2f}")
    lines.append("-" * 68)
    winner = max(scored, key=lambda x: x[1])
    lines.append(f"WINNER (weighted total, out of 100): {winner[0]}  ({winner[1]:.2f})")
    return "\n".join(lines)
