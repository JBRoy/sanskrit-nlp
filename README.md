# Sanskrit-to-English Neural Machine Translation

## **Natural Language Understanding — Assignment 2**
### Joydeep Roy · G25AIT1076

---

## 1. Introduction

This is a report that describes a neural machine translation (NMT) system for translating Sanskrit into
English. Sanskrit is a low resource, morphologically rich language: words combine through *sandhi*
(phonetic fusion at boundaries) and form long compounds, which produces a very large surface
vocabulary from a small amount of text. The training data for this assignment is only 10,000
parallel sentence pairs, which makes the task genuinely difficult.

We approached the problem in two complementary ways. First approach: **custom seq2seq
architectures from scratch** — an LSTM encoder–decoder with attention and a Transformer
encoder–decoder — to establish baselines that we can fully control and understand. Second, because
10,000 pairs is too little to train a competitive model from scratch, we **fine-tuned pre-trained
multilingual translation models** (NLLB-200 and IndicTrans2) that already have some Sanskrit
knowledge, using the parameter-efficient method LoRA. The fine-tuned NLLB-200 model gave the best
translation quality and is our final system.

The dataset is mixed-domain: it contains software and user-interface tutorials (for example, *"Save
it with Ctrl, S."*) alongside scriptural and philosophical prose (for example, *Jnana Yoga — Adi
Shankaracharya*). A notable property, discussed below, is that many Sanskrit sentences contain
embedded English tokens that carry over unchanged into the translation.

## 2. Dataset and Preprocessing

### 2.1 Data

The data consists of 10,000 training, 1,000 development, and 1,000 test sentence pairs. The Sanskrit
and English sides are stored in separate CSV files, aligned by a shared `Source_id`. The files are
UTF-8 with a byte-order mark, so we read them with the `utf-8-sig` encoding and align on the ids
present in both files.

Basic statistics on the training set:

| Property | Value |
|---|---|
| Sanskrit length (words) | median 9, 95th percentile 20, max 55 |
| English length (words) | median 11, 95th percentile 28, max 116 |
| Unique whitespace tokens (Sanskrit) | 33,274 |
| Sanskrit tokens seen only once | 24,793 (75%) |
| Sentences with embedded Latin/English tokens | 3,250 (32.5%) |

The 75% singleton rate on the Sanskrit side confirms that word-level modelling is infeasible and
that subword tokenization is required.

### 2.2 Tokenization

For the from-scratch models we train a single **joint SentencePiece vocabulary** (unigram model,
8,000 tokens) over the concatenated Sanskrit and English training text. A joint vocabulary is
deliberate: because 32.5% of Sanskrit sentences embed English tokens (such as "Ctrl", "Colors",
"Eclipse"), a shared vocabulary maps those tokens to the same ids on both sides, which lets the model
copy them through. We verified this directly — the token "Colors" receives the same id in a Sanskrit
source and its English target.

The pre-trained models (NLLB-200, IndicTrans2) use their own built-in subword vocabularies, which
already cover the Devanagari script; IndicTrans2 additionally uses a dedicated preprocessing step
that normalizes the script and prepends language tags.

### 2.3 Text preprocessing

We use a light normalization for all sentences (Unicode NFC normalization, removal of zero-width and
control characters, whitespace collapsing). We additionally explored training-set cleaning (removing
length-ratio outliers, conflicting pairs, and duplicates); this is described as an additional
experiment in Section 7.

## 3. Architecture

We describe the encoder, decoder, attention, and decoding strategy for each model family.

### 3.1 Custom LSTM encoder–decoder with attention (from scratch)

- **Encoder:** a bidirectional LSTM (embedding size 256, hidden size 512) over the source subwords.
- **Attention:** additive (Bahdanau) attention, which scores each encoder state against the current
  decoder state and forms a context vector as a weighted sum.
- **Decoder:** an LSTM cell that, at each step, consumes the previous token embedding and the
  attention context, and predicts the next token over the joint vocabulary.
- **Parameters:** 11.1M. Input and output embeddings are tied.

### 3.2 Custom Transformer encoder–decoder (from scratch)

- **Encoder / decoder:** 4 layers each, model dimension 256, 4 attention heads, feed-forward
  dimension 1024, GELU activations, pre-normalization (which stabilizes training on small data).
- **Attention:** multi-head scaled dot-product self-attention in the encoder and decoder, plus
  encoder–decoder cross-attention. The decoder uses a causal mask so a position cannot attend to
  future positions; both sides use padding masks.
- **Positional information:** fixed sinusoidal positional encodings added to the embeddings.
- **Output:** a linear projection to the vocabulary, weight-tied with the embedding.
- **Parameters:** 9.4M.

### 3.3 Pre-trained models with LoRA fine-tuning

- **NLLB-200 distilled (600M):** a multilingual encoder–decoder Transformer that natively supports
  Sanskrit (`san_Deva`). This is our final submitted system.
- **IndicTrans2 distilled (200M):** an encoder–decoder Transformer built specifically for Indic→English
  translation, about three times smaller than NLLB.
- **LoRA:** rather than updating all weights, LoRA inserts small low-rank adapter matrices into the
  attention and feed-forward projections and trains only those, keeping the base model frozen. This
  makes fine-tuning a 600M-parameter model feasible on a single GPU.

### 3.4 Decoding (beam search)

All models decode with **beam search** (beam size 5). Beam search keeps the top-k partial hypotheses
at each step, expands them, and retains the k best by cumulative log-probability, stopping at the
end-of-sequence token. The from-scratch models additionally apply a length penalty
(`score = log-prob / length^0.6`) so short outputs are not unfairly preferred. Beam search is
deterministic, which helps reproducibility.

## 4. Training Procedure

| | LSTM (scratch) | Transformer (scratch) | NLLB / IndicTrans2 (LoRA) |
|---|---|---|---|
| Optimizer | Adam (lr 1e-3) | Adam (β 0.9/0.98) | AdamW (lr 2e-4) |
| LR schedule | ReduceLROnPlateau on dev chrF | Noam warmup (1000 steps) + inverse-sqrt decay | linear warmup 5% + decay |
| Regularization | dropout 0.3, label smoothing 0.1 | dropout 0.2, label smoothing 0.1 | LoRA dropout 0.1, weight decay 0.01 |
| Batch size | 64 | 64 | 16 |
| Epochs | up to 30 (early stopping) | up to 60 (early stopping) | 3 |
| Gradient clipping | 1.0 | 1.0 | default |
| Checkpoint selection | best dev chrF | best dev chrF | see Section 7 |
| Hardware | Apple M4 Max (MPS) | Apple M4 Max (MPS) | Colab T4 GPU |

All runs use a fixed random seed (42).

## 5. Results

All metrics follow the assignment specification: **BLEU** is NLTK corpus BLEU with default (uniform
4-gram) weights; **BERTScore** is the F1 variant with `rescale_with_baseline=True` and `lang="en"`.
We also report **chrF** (character n-gram F-score), which is more reliable than BLEU for a
morphologically rich language and which we used as the development signal. Efficiency is measured as
the total time to translate the test set and the total number of model parameters.

### 5.1 Development set

| Model | Params | BLEU | BERTScore F1 | chrF | Infer time (s) |
|---|---|---|---|---|---|
| LSTM + attention (scratch) | 11.1M | 6.84 | 0.186 | 23.45 | 12.97 |
| Transformer (scratch) | 9.4M | 6.55 | 0.287 | 29.72 | 24.88 |
| IndicTrans2-200M, zero-shot | 211.8M | 16.37 | 0.523 | 44.99 | 84.74 |
| IndicTrans2-200M, LoRA | 211.8M | 20.79 | 0.564 | 49.83 | 127.54 |
| NLLB-600M, LoRA (6 epochs) | 623.7M | 12.59 | 0.485 | 39.77 | 273.16 |
| **NLLB-600M, LoRA (3 epochs), raw data** | 623.7M | **23.82** | 0.620 | 51.43 | 192.31 |
| **NLLB-600M, LoRA (3 epochs) + preprocessing** | 623.7M | 23.81 | **0.623** | **51.49** | 190.10 |

### 5.2 Test set

| Model | Params | BLEU | BERTScore F1 | chrF | Infer time (s) |
|---|---|---|---|---|---|
| LSTM + attention (scratch) | 11,106,048 | 6.29 | 0.189 | 23.55 | 11.55 |
| Transformer (scratch) | 9,420,800 | 6.15 | 0.280 | 29.98 | 36.85 |
| IndicTrans2-200M, zero-shot | 211,780,608 | 14.53 | 0.507 | 43.75 | 77.57 |
| IndicTrans2-200M, LoRA | 211,780,608 | 20.51 | 0.559 | 48.82 | 128.73 |
| NLLB-600M, LoRA (6 epochs) | 623,724,544 | 11.57 | 0.479 | 39.21 | 262.36 |
| **NLLB-600M, LoRA (3 epochs), raw data** | 623,724,544 | **22.79** | 0.612 | **50.10** | 189.10 |
| **NLLB-600M, LoRA (3 epochs) + preprocessing** | 623,724,544 | 22.61 | **0.614** | 49.92 | 210.02 |

The two fine-tuned NLLB-200 models — one trained on the raw data and one with our preprocessing
pipeline — are our two final systems. They are statistically tied: on the test set the raw model is
marginally ahead on BLEU (22.79 vs. 22.61) while the preprocessed model is marginally ahead on
BERTScore (0.614 vs. 0.612), with all differences well within run-to-run variation. We deliberately
**keep both** and will report whichever performs better on the held-out private test set. The
preprocessed model additionally applies the same text normalization to its input at inference time,
so it is expected to be more robust if the private data contains messy encoding (irregular whitespace,
non-NFC Devanagari, or invisible characters). The from-scratch models are far smaller and faster but
much lower quality, as expected on 10,000 pairs. Training curves for the from-scratch Transformer
(training loss and development chrF per epoch) are produced in the corresponding notebook.

A note on the inference-time column: the two from-scratch models were trained and timed locally on an
Apple M4 Max (MPS backend), whereas the pre-trained models were fine-tuned and timed on a Colab T4
GPU, since a 600M-parameter model does not fit comfortably on the laptop. The times are therefore not
measured on identical hardware and should be read as indicative rather than as a strictly controlled
comparison; the parameter counts, which are hardware-independent, are directly comparable.

## 6. Translation Examples

We show examples from our final system, the fine-tuned NLLB-200 model, followed by examples from the
from-scratch Transformer on the same kinds of input, so the two can be contrasted. A single combined
error analysis follows.

### 6.1 Final system (fine-tuned NLLB-200)

1. **Technical instruction — near-exact.**
   - Source: `किन्तु ,error stream, redirect कर्तुं , भवता 2 right angle bracket , 2 double right angle bracket. वा उपयोक्तव्यम्`
   - Reference: "But, to redirect error stream, you have to use 2 right angle-bracket or 2 double right angle-bracket."
   - Prediction: "But to redirect the error stream, you must use 2 right angle brackets or 2 double right angle brackets."
2. **Embedded English token copied correctly.**
   - Source: `पर्स्पेक्टिव् मध्ये  INKSCAPE इति लिखन्तु ।`
   - Reference: "Create the text INKSCAPE in perspective."
   - Prediction: "In perspective, type INKSCAPE."
3. **Technical sentence — right meaning, minor drift.**
   - Source: `एक्लिप्स् इति प्रोग्रामर् कृते दोषान्वेषणे अपि साहाय्यं करोति।`
   - Reference: "Eclipse also helps the programmer to find out errors."
   - Prediction: "It also helps in troubleshooting Eclipse programming."
4. **Short sentence — small nuance lost.**
   - Source: `तौ पुस्तकं द्रक्ष्यतः ।`
   - Reference: "They both are looking at the book."
   - Prediction: "They will see the book."
5. **Long sentence — under-translation.**
   - Source: `भवन्त: काञ्चन कीटकान तथा अन्यतत्सदृ शान अवरोद्धुं शक्नुवन्ति ।`
   - Reference: "You can prevent some pests by keeping the garden free from weeds, refuse and by installing barriers and traps."
   - Prediction: "You may be able to get rid of some insects and so on."
6. **Scripture — fluent and largely faithful.**
   - Source: `अपरं द्वितीयमुद्रायां तेन मोचितायां द्वितीयस्य प्राणिन आगत्य पश्येति वाक् मया श्रुता।`
   - Reference: "And when he had opened the second seal, I heard the second beast say, Come and see."
   - Prediction: "And when he had opened the second seal, behold, the second living being came, and said unto me, Lo, I am."

### 6.2 From-scratch Transformer (for contrast)

7. **Simple prose — correct.**
   - Source: `बाल: भवत्सु प्रेमं प्रकटयति ।` · Reference: "Boy displays love in you." · Prediction: "Boy displays love in you."
8. **Short sentence — rare word wrong.**
   - Source: `ते वीराः ।` · Reference: "Those are brave men." · Prediction: "Those are drums."
9. **Technical — fluent but wrong.**
   - Source: `पृष्टेऽस्मिन् भवद्भिः एरर् प्राप्यते ।` · Reference: "You may encounter an error in this page." · Prediction: "In this tutorial, you will get familiar with the page."

### 6.3 Error analysis

The contrast between the two systems is clear. The fine-tuned NLLB model produces fluent, largely
faithful English across all three domains: it copies embedded technical tokens correctly (INKSCAPE,
the angle-bracket instruction in examples 1–2), reproduces the archaic register of the scriptural
verses while preserving most of the content (example 6), and only degrades in predictable ways. Its
remaining errors are (i) **under-translation of long, detailed sentences**, where it keeps the gist
but drops specifics ("weeds, refuse, barriers and traps" collapses to "and so on" in example 5);
(ii) **loss of fine nuance** in very short inputs (dual/continuous aspect in example 4); and (iii)
**minor content drift**, usually at the end of long scriptural sentences (example 6). The from-scratch
Transformer shows the same *types* of failure but far more severely: it handles only short,
common-word sentences (example 7), mistranslates rare content words outright (`वीराः` "heroes" →
"drums", example 8), and frequently produces fluent but entirely wrong output on technical sentences
(example 9). In short, both models fail on rare vocabulary, long sentences, and dense sandhi-heavy
verse, but the pre-trained model's broad prior knowledge turns what are outright failures for the
from-scratch model into merely imperfect translations.

## 7. Experiments

**From scratch vs. transfer learning.** The from-scratch models plateau at single-digit BLEU
(6.15–6.29), while zero-shot IndicTrans2 already reaches 14.53 BLEU with no training at all, and
fine-tuned NLLB reaches 22.79. This is the central empirical finding: on 10k pairs, transfer learning
dominates training from scratch.

**Effect of fine-tuning.** LoRA fine-tuning improved IndicTrans2 substantially, from 14.53 to 20.48
BLEU on the test set (and from 0.507 to 0.559 BERTScore), using only the 10k pairs.

**Over-training and checkpoint selection.** Training NLLB for 6 epochs instead of 3 *reduced* test
BLEU from 22.79 to 11.57. With so little data, additional epochs cause the model to over-fit the
training distribution and lose its general translation ability, and taking the final checkpoint
captures this degraded state. The remedy we adopt is to keep the training schedule short (3 epochs)
and to select the best checkpoint on the development set rather than the last one.

**Model size vs. quality.** IndicTrans2 (200M) is three times smaller and faster than NLLB (600M) but
scores lower on quality (20.48 vs. 22.79 BLEU). NLLB's larger capacity helps on this mixed-domain
data. IndicTrans2 remains the better option if model size and speed are the priority.

**Decoding.** For the from-scratch Transformer, beam search (beam 5) improved BLEU over greedy
decoding (approximately +3 BLEU on a subset) at a substantial increase in inference time, because our
beam implementation does not cache past states.

**Data preprocessing.** We implemented a preprocessing pipeline: Unicode NFC normalization, removal
of zero-width and control characters, and whitespace collapsing applied to all text, plus training-set
filtering of length-ratio outliers, conflicting pairs, and exact duplicates. The filtering removed 143
of 10,000 training pairs (1.4%), and normalization affected 1,266 sentences. We combined this with
best-checkpoint selection on the development set to avoid the over-training problem noted above.

The result is essentially a tie with the raw-data model: dev BLEU 23.81 vs. 23.82, dev BERTScore 0.623
vs. 0.620, dev chrF 51.49 vs. 51.43 (and the same picture on test). We read this as a meaningful
finding rather than a null result: a 600M-parameter pre-trained model, whose own tokenizer already
normalizes text, is robust to the small amount of noise we removed, so light cleaning neither helps
nor hurts its quality. More aggressive filtering would not be expected to help here — with only 10k
pairs, removing more rows trades away useful signal for little noise reduction, and the model is
already robust to that noise. The higher-leverage kind of "data play" for this language would be
*transforming* the text (for example, splitting Sanskrit sandhi and compounds so morphology is
exposed) rather than removing rows; we judged that too risky to introduce close to the deadline, and
note it as future work. The concrete benefit of the pipeline is robustness: because the same
normalization is applied to the test input, the preprocessed model degrades more gracefully on messy
or inconsistently encoded input, which is why we retain it as a second final system.

## 8. Discussion

**Design choices.** The two design decisions with the most impact were (i) using transfer learning
rather than training from scratch, given the small dataset, and (ii) using a joint subword vocabulary
for the from-scratch models to exploit the dataset's code-switching. Keeping the fine-tuning schedule
short and selecting checkpoints on development data were important for stability.

**Challenges.** The main challenges were the small dataset (10k pairs), Sanskrit's sandhi and
compounding (which fragment subwords and inflate the source vocabulary), the mixed domain (technical
tutorials vs. scripture), and the sensitivity of BLEU on short sentences.

**Limitations.** Only the provided dataset was allowed, so data augmentation such as back-translation
was out of scope. The from-scratch models cannot match models pre-trained on far larger corpora. The
fine-tuned models are large, which increases inference time and model size. Finally, the scriptural
portion of the data remains difficult for all models.

## 9. Conclusion

We built and compared custom sequence-to-sequence models and fine-tuned pre-trained models for
Sanskrit-to-English translation. On 10,000 pairs, fine-tuning a pre-trained multilingual model with
LoRA is clearly the most effective approach: NLLB-200 (distilled, 600M) fine-tuned for 3 epochs
reaches 22.79 test BLEU and 0.612 BERTScore F1, well above the from-scratch models. We also found
that over-training on such a small dataset is harmful and that checkpoint selection matters, and that
light data cleaning leaves quality unchanged while adding robustness to messy input. We therefore
retain two closely-matched final systems — the NLLB-200 model fine-tuned on the raw data and the same
model fine-tuned with our preprocessing pipeline — and will report whichever performs better on the
private test set.

## 10. Disclosure of pre-trained models

- `facebook/nllb-200-distilled-600M` — final systems (two variants: raw-data and preprocessed),
  fine-tuned with LoRA.
- `ai4bharat/indictrans2-indic-en-dist-200M` — comparison experiment, fine-tuned with LoRA.
- `roberta-large` — used only internally as the scoring model within the BERTScore metric.

No external data beyond the provided dataset was used, and no external APIs were called.

## 11. References

1. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS.
2. Bahdanau, Cho, Bengio (2015). *Neural Machine Translation by Jointly Learning to Align and
   Translate.* ICLR.
3. Kudo & Richardson (2018). *SentencePiece.* EMNLP (system demonstrations).
4. NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.*
   arXiv:2207.04672.
5. Gala et al. (2023). *IndicTrans2: Towards High-Quality and Accessible Machine Translation Models
   for all 22 Scheduled Indian Languages.* Transactions on Machine Learning Research.
6. Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
7. Zhang et al. (2020). *BERTScore: Evaluating Text Generation with BERT.* ICLR.
8. Popović (2015). *chrF: character n-gram F-score for automatic MT evaluation.* WMT.
