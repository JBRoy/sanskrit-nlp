"""Full training + evaluation driver for the Tier-2 Transformer. Run standalone.

Usage:  python -m src.run_transformer [beam]     # add 'beam' to decode with beam search
"""
import sys, torch
from src import common as C
from src import transformer as T


def main(use_beam=False):
    dev = C.get_device(); print("device:", dev, flush=True)
    C.set_seed(42)
    sp = C.load_tokenizer(8000)
    train_rows, dev_rows, test_rows = (C.load_split(s) for s in ("train", "dev", "test"))

    cfg = T.TFConfig(epochs=60, batch_size=64, dropout=0.2, warmup=1000, beam=5)
    model, history, best_chrf = T.train(cfg, dev, train_rows, dev_rows, sp)
    torch.save(model.state_dict(), f"{C.CKPT}/transformer.pt")
    print("best dev chrF (subset):", round(best_chrf, 2), flush=True)

    decode = ((lambda rows: T.beam_decode(model, rows, sp, dev, cfg)) if use_beam
              else (lambda rows: T.greedy_decode(model, rows, sp, dev, cfg)))
    dev_metrics, _ = C.evaluate(dev_rows, decode, dev, "dev")
    test_metrics, test_preds = C.evaluate(test_rows, decode, dev, "test")
    C.write_submission([i for i, _, _ in test_rows], test_preds,
                       f"{C.ROOT}/submission_transformer.csv")

    result = {"model": "transformer_scratch", "decode": "beam" if use_beam else "greedy",
              "params": C.count_params(model), "beam": cfg.beam if use_beam else 1,
              "vocab": cfg.vocab_size, "d_model": cfg.d_model, "layers": cfg.num_layers,
              "dropout": cfg.dropout, "epochs_run": len(history),
              "infer_time_s": test_metrics["test_infer_time_s"],
              "test_bleu_corpus": test_metrics["test_bleu_corpus"],
              "test_bertscore_f1": test_metrics["test_bertscore_f1"]}
    result.update(dev_metrics); result.update(test_metrics)
    C.emit_result(result)


if __name__ == "__main__":
    main(use_beam=(len(sys.argv) > 1 and sys.argv[1] == "beam"))
