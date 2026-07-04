"""Load all results/*.json and print the assignment weighted-score comparison.

Also runs a sensitivity check: what happens to each model's score if a hypothetical classmate
submits a very small / very fast model (which would set the efficiency minimum for everyone).
"""
import glob, json, os
from src import common as C


def load_results():
    out = []
    for p in sorted(glob.glob(os.path.join(C.RESULTS, "*.json"))):
        try:
            d = json.load(open(p))
            if "params" in d and "test_bleu_corpus" in d and "test_bertscore_f1" in d:
                d.setdefault("infer_time_s", d.get("test_infer_time_s", 1.0))
                out.append(d)
        except Exception:
            pass
    return out


def main():
    models = load_results()
    if not models:
        print("no results yet"); return
    print("=" * 68)
    print("SCENARIO A: graded only against THESE models (best/smallest among them)")
    print("=" * 68)
    print(C.simulate_scores(models))

    # sensitivity: a classmate submits a tiny 3M-param, 5s model that sets the class minimum
    print("\n" + "=" * 68)
    print("SCENARIO B: a classmate sets efficiency minimum at 3M params / 5.0s")
    print("(quality ceilings still the best among our models)")
    print("=" * 68)
    print(C.simulate_scores(models, class_min_params=3_000_000, class_min_time=5.0))

    # sensitivity: a classmate finetunes a strong model -> higher quality ceiling
    best_bleu = max(m["test_bleu_corpus"] for m in models)
    best_bert = max(m["test_bertscore_f1"] for m in models)
    print("\n" + "=" * 68)
    print("SCENARIO C: a classmate sets quality ceiling ~2x our best "
          f"(BLEU {2*best_bleu:.1f}, BERT {min(0.99, 1.6*best_bert):.2f})")
    print("=" * 68)
    print(C.simulate_scores(models, class_best_bleu=2 * best_bleu,
                            class_best_bert=min(0.99, 1.6 * best_bert)))

    # MOST REALISTIC: a competitive class -> someone finetunes (high quality ceiling)
    # AND someone submits a tiny model (low efficiency floor). Both pressures at once.
    print("\n" + "=" * 68)
    print("SCENARIO D (most realistic competitive class):")
    print("  quality ceiling BLEU 32 / BERT 0.72 (a finetuned IndicTrans2/NLLB)")
    print("  efficiency floor 3M params / 5.0s (someone's tiny model)")
    print("=" * 68)
    print(C.simulate_scores(models, class_best_bleu=32.0, class_best_bert=0.72,
                            class_min_params=3_000_000, class_min_time=5.0))


if __name__ == "__main__":
    main()
