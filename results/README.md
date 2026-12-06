# fish: first full run (2026-12-04 to 12-05), H100 PCIe

Model: Llama-style, 137M parameters, 16 layers, vocabulary D (32k), trained from scratch on 10.0B tokens (38,146 steps, 11.6 h, 238k tokens/s), optimiser Muon (chosen by the preset rules after the ablations), WSD schedule. Data: Arabic web (quality-filtered) 3.54B tokens, English (FineWeb-Edu) 3.65B, Egyptian 0.41B, text_a 0.25B, text_c 0.01B, text_b 0.004B; groups were repeated 1.1-1.8 times, text_b and text_c 4 times. Total unique tokens 7.9B.

Final held-out bits per byte (lower is better): ar_web 0.696, arz 0.815, text_a 0.874, en_web 0.990, text_c 0.709, text_b 1.041. Held-out text is from the same sources as training; the overnight 110M run used different held-out documents, so its numbers cannot be compared directly.

## Zero-shot multiple choice (log-likelihood, same code for every model). n: hellaswag 10,042; arc_easy 2,376; arabicmmlu 14,455; alghafa_exams 557
| model | params | tokens trained | hellaswag acc_norm | arc_easy acc | arabicmmlu acc | alghafa_exams acc |
|---|---|---|---|---|---|---|
| **fish (ours)** | 137M | 10B | 0.311 | 0.466 | 0.318 | 0.259 |
| Pythia-160M | 162M | about 300B (public figure, not checked today) | 0.306 | 0.386 | 0.295 | 0.259 |
| SmolLM2-135M | 134M | about 2T (public figure, not checked today) | 0.444 | 0.647 | 0.303 | 0.257 |
| Qwen3-0.6B | 596M | not published here | 0.469 | 0.574 | 0.322 | 0.253 |
Chance: 0.25 for hellaswag, arc_easy and alghafa_exams; 0.293 for arabicmmlu (the questions have 3-5 choices). Standard error is about 1 point on arc_easy and about 2 points on alghafa_exams, about 0.4 on arabicmmlu.

Reading: on English, ours is about equal to Pythia-160M on HellaSwag and 8 points better on ARC-Easy while seeing 30 times fewer tokens, and clearly behind SmolLM2-135M (trained on far more data). On Arabic tests every model, ours included, is at or very near chance: ArabicMMLU 0.318 for ours is 2.5 points above chance, about the same as Qwen3-0.6B (0.322); AlGhafa exams is chance for all four. These Arabic tests do not separate models of this size, so they cannot support a claim that ours is better in Arabic. Bits per byte on Arabic text is the only Arabic signal so far, and there is no reference model measured on the same held-out text yet.

## Bug found and fixed in the evaluation
The first AlGhafa numbers (0.17-0.20 for all four models, below the 0.25 chance level) were wrong: the labels in that dataset start at 0 and the code subtracted 1. After the fix (scripts/lm2/eval_bench.py and fish/src/fish/evals/tasks.py) the four models were re-scored (evals_fix/). The original evals/*.json still hold the wrong AlGhafa numbers; use evals_fix for that task.

## Ablations on the 42M model (1.2B tokens each), final bits per byte
Noise (largest gap between two seeds, minimum 0.005): 0.0054. Muon beat the baseline on every group by 0.010-0.017 and was chosen. Cosine was worse; the Arabic-heavy mix improved Arabic by 0.019 but made English 0.041 worse (rejected); the final-phase mix helped Egyptian and text_a by about 0.01 but made text_b 0.042 worse (rejected by the rule). See runs/*/results.json and decision.json.

## Not done
Citation fine-tune and test (needs the 27B model running again), second seed for the main run, Arabic tasks that models of this size can score above chance, reference models measured on our held-out Arabic text.

## Reference models on our held-out text: bits per byte (lower is better), "norm" basis (every model reads the normalised text; bytes of normalised text)
| group | fish (137M) | Qwen3-0.6B | SmolLM2-135M | Pythia-160M |
|---|---|---|---|---|
| ar_web | 0.708 | 1.077 | 1.347 | 1.762 |
| arz (Egyptian) | 0.820 | 1.302 | 1.477 | 2.006 |
| text_a | 0.903 | 1.341 | 1.516 | 1.977 |
| text_c | 0.713 | 1.325 | 1.634 | 2.782 |
| text_b | 1.080 | 1.511 | 1.465 | 2.431 |
| en_web | 0.992 | 0.962 | 0.860 | 1.166 |
The "raw" basis (original text, original bytes) gives the same ordering; our numbers are 0.00-0.04 lower there because our model reads normalised Arabic (see bpb/*.json). Measured with `fish bpb`, 1,500 documents per group, each cut to 2,000 characters; Qwen, SmolLM2 and Pythia run with window 2,048 (a handful of documents cut, listed as cut_docs).

Reading, with caveats: on Arabic text our model is far ahead of models trained mostly on other data (ar_web 0.71 against 1.08 for Qwen3-0.6B). That is expected and is partly a home-ground effect: the held-out documents come from the same sources and the same quality filter as our training data, and for text_a, text_b and text_c (our own private collections) neighbouring chunks of the same text_a, artists and question styles are in the training set, so those three rows are the least trustworthy. The web rows are the fairer ones, though near-duplicate pages are possible. On English our model is better than Pythia-160M (0.99 against 1.17), a little behind Qwen3-0.6B (0.96) and behind SmolLM2 (0.86); SmolLM2 was trained on FineWeb-Edu, the source of our English held-out text, so it may have seen some of these documents. This measures how well each model predicts this kind of text, not whether it answers questions or reads passages well.
