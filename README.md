# Fish-135M

<p align="center"><img src="https://raw.githubusercontent.com/fr3on/fish-135m/main/assets/cover.png" alt="Fish-135M: Arabic Wikipedia 0.907 to 0.760 bits per byte, Arabic news 0.753 to 0.590" width="100%"></p>

[![license](https://img.shields.io/badge/license-MIT-blue)](https://github.com/fr3on/fish-135m/blob/main/LICENSE)
[![pypi](https://img.shields.io/pypi/v/fish-135m?color=blue)](https://pypi.org/project/fish-135m/)
![status](https://img.shields.io/badge/status-research-orange)
![params](https://img.shields.io/badge/params-137M-blue)
![languages](https://img.shields.io/badge/languages-Arabic%20%7C%20English-green)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![ci](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml/badge.svg)](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml)
[![paper](https://img.shields.io/badge/paper-Zenodo-1682D4)](https://doi.org/10.5281/zenodo.25012804)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-Fish--135M-yellow)](https://huggingface.co/fr3on/Fish-135M)

A 137.8M-parameter Arabic and English language model, trained from scratch on 100B tokens (45.9B Arabic, 53.7B English) in 20.7 hours on four H100 GPUs. It has a lower Arabic loss than models up to four times its size, and a higher English loss than the best of them.

This repo has the training and evaluation code, the 32k tokenizer and the configuration of the run. Weights (Apache-2.0): [fr3on/Fish-135M on Hugging Face](https://huggingface.co/fr3on/Fish-135M).

<p align="center"><img src="https://raw.githubusercontent.com/fr3on/fish-135m/main/assets/architecture.png" width="440" alt="Fish-135M architecture"></p>

The model is the standard Llama decoder from `transformers` (see [`src/fish/models/llama.py`](https://github.com/fr3on/fish-135m/blob/main/src/fish/models/llama.py)): 16 pre-norm blocks, 12-head attention with rotary positions, a SwiGLU MLP, and the output head tied to the embedding. The block matrices are trained with Muon, the embedding and the norms with AdamW.

## Results

Loss in bits per byte (lower is better) on test documents that share under 2% of their 13-token windows with the training data. Every model reads the same normalised text. News is 400 Arabic articles from 2026.

| Model | Params | Wikipedia ar | Wikipedia en | News ar |
|---|---|---|---|---|
| **Fish-135M** | 137M | **0.760** | 1.121 | **0.590** |
| Qwen2.5-0.5B | 494M | 0.907 | 0.895 | 0.753 |
| Qwen3-0.6B | 596M | 1.058 | 1.027 | 0.923 |
| SmolLM2-360M | 362M | 1.283 | 0.885 | 1.232 |
| SmolLM2-135M | 135M | 1.391 | 0.972 | 1.342 |
| OPT-125M | 125M | 1.578 | 1.012 | 1.526 |
| GPT-2 small | 124M | 1.721 | 1.090 | 1.674 |
| Pythia-160M | 162M | 1.843 | 1.174 | 1.768 |

On ArabicMMLU Fish scores 34.4%, the highest of the eight models (chance 29.3%). On HellaSwag and ARC-Easy it is level with GPT-2 and OPT, and SmolLM2 and Qwen are far above it. The 95% interval over documents is about 0.02 bits per byte; the results are from one run.

## Use the model

```python
import sys, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

path = snapshot_download("fr3on/Fish-135M")   # weights, tokenizer and fish_normalize.py
sys.path.insert(0, path)
from fish_normalize import normalize

tok = PreTrainedTokenizerFast(tokenizer_file=f"{path}/tokenizer.json")
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()

text = "القاهرة هي عاصمة"
ids = torch.tensor([[0] + tok(normalize(text))["input_ids"]])   # id 0 is the end-of-text token, used as the start token
out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=100, do_sample=False, repetition_penalty=1.15)
print(tok.decode(out[0][1:]))
```

Greedy decoding of a small base model repeats itself in long outputs, so the example uses `repetition_penalty=1.15`; without it the 100-token text above loops ("... وعنها حوالي 130 كم" again and again). Sampling (`do_sample=True, temperature=0.7, top_p=0.9`) is the other fix.

Arabic text must go through `normalize()` first, and the sequence starts with token id 0.

## Install

From PyPI: `pip install fish-135m` (the core: config, registry, text normalisation) or `pip install "fish-135m[train]"` (adds torch and the training, evaluation and fine-tuning commands; needs a GPU to be useful). From a clone:

```bash
pip install -e .[dev]                   # core only
python -m unittest discover -s tests    # unit tests, no GPU needed
pip install -e .[train]                 # training and evaluation need a GPU
```

## Train

Tokenise the corpus, train on four GPUs (the run resumes from its last checkpoint), then export a Hugging Face folder.

```bash
fish tokenize \
  --tokenizer tokenizer --corpus corpus --heldout heldout --out bin/main

torchrun --nproc_per_node=4 $(which fish) train configs/main100b.toml

fish export \
  --ckpt runs/main100b/model.pt --config configs/main100b.toml \
  --tokenizer tokenizer --out hf
```

## Evaluate

**1. Check the test text against the training data.** `fish overlap` hashes every window of 13 token ids of the test documents and looks them up in the tokenised training files. `--clean-out` keeps only the documents with under 2% overlap.

```bash
fish overlap \
  --heldout heldout --bins bin/main --tokenizer tokenizer \
  --out overlap.json --clean-out heldout_clean
```

**2. Measure the loss.** `fish bpb` reports bits per byte on the raw and on the normalised text, for this model and for any Hugging Face model, and saves the bits of every document.

```bash
fish bpb \
  --heldout heldout_clean --config configs/main100b.toml \
  --ckpt runs/main100b/model.pt --tokenizer tokenizer --out bpb_fish.json

fish bpb \
  --heldout heldout_clean --hf Qwen/Qwen2.5-0.5B --out bpb_qwen.json
```

**3. Get intervals.** `fish bootstrap` resamples the documents for 95% intervals and for the paired difference to the first file.

```bash
fish bootstrap --results bpb_fish.json bpb_qwen.json --group wiki_ar_clean
```

**4. Multiple-choice tests.**

```bash
fish eval \
  --config configs/main100b.toml --ckpt runs/main100b/model.pt \
  --tokenizer tokenizer --out downstream.json
```

`fish data news` (`select`, `urls`, `split`) builds the news test set from a scrape and splits it by site and by period. `configs/exp300_muon.toml` and `configs/exp300_adamw.toml` are the short Muon against AdamW comparison.

## Fine-tune

`fish sft` fine-tunes the model on prompt and response pairs (one GPU, loss on the response only, float32 weights with bfloat16 autocast; about 22k tokens per second on a 32 GB AMD R9700). As a test, it was run on the Arabic part of [TyDi QA GoldP](https://huggingface.co/datasets/google-research-datasets/tydiqa) (Apache-2.0): a passage and a question in, the answer span out. Training questions that share an article title or passage with the validation split were removed; the 921 validation questions were never trained on. The reference model went through the same data and the same scoring.

| Model | Exact match | F1 |
|---|---|---|
| Fish-135M, before | 0.1 | 15.6 |
| Qwen2.5-0.5B, before | 0.4 | 22.2 |
| **Fish-135M, after** | 43.1 [40.0, 46.3] | 64.8 [62.2, 67.4] |
| Qwen2.5-0.5B, after | 53.0 [49.7, 56.1] | 76.3 [74.0, 78.4] |

95% bootstrap intervals over the questions. Before fine-tuning both models only continue the text, so the low scores say that they do not know the answer format, not that they cannot read. Two examples in the prompt did not help the base Fish (F1 9.8). After fine-tuning Qwen is ahead by 11.5 F1 points (8.7 to 14.1), with 3.6 times the parameters and far more pre-training data. The two models used different learning rates (2e-5 and 1e-5) and neither was tuned; the passages come from Arabic Wikipedia, which Fish saw in pre-training, but the questions and answers it did not. One task, one seed. These fine-tuning results are not in the paper.

The questions above are in distribution: the validation set is TyDi like the training data, and the model gets one passage. The citation task of the earlier 10B-token Fish was harder and tested on questions it never trained on: choose the answer and the number of its source among six passages, or say NOT FOUND, on 200 Arabic XQuAD questions (`fish cite`, `fish finetune`). After fine-tuning on 17.7k TyDi examples that Fish had the right answer on 6 to 13% of them, and Qwen3-0.6B on 35 to 40%. So the table says that Fish can pick an answer out of one passage once it has been taught the format, not that it can cite sources. The next section runs the new fine-tune on XQuAD and on a citation test.

### More data, a second test, and the limits

TyDi alone does not carry over to another dataset. As an independent test we use the 1,190 Arabic XQuAD questions (no passage shares an 8-word run with the training data). Before fine-tuning Fish scores F1 5.5 there; after the TyDi fine-tune above, 22.4. Adding Arabic SQuAD (48k questions translated to Arabic, [Mozannar et al., 2019](https://arxiv.org/abs/1906.05394), built from SQuAD, CC BY-SA 4.0; `fish data squad-ar`) and putting the question before and after the passage raised it a lot more than the learning rate did:

| Fine-tune data and prompt | TyDi F1 (921) | XQuAD F1 (1,190) |
|---|---|---|
| TyDi, passage then question | 64.8 | 22.4 |
| TyDi, question before and after the passage | 68.5 | 21.7 |
| Arabic SQuAD only | 37.3 | 30.1 |
| TyDi + Arabic SQuAD | 62.4 | 31.4 |
| **TyDi + Arabic SQuAD, question before and after** | 62.7 | **34.7** [32.3, 37.2] |
| the same + 10k citation examples (`fish data cite-sft`) | 63.0 | 34.1 |

The error analysis of the TyDi-only model on XQuAD says why: 64% of the answers share no word with the gold answer, usually a wrong span or the wrong kind of answer, so what limits it is matching the question to the right span, and that is learned from more varied questions, not from a better learning rate. Same seed and setup in every row; the intervals are 95% bootstrap intervals, and the gap between the last two TyDi + SQuAD rows and the first is outside them on XQuAD.

The last row was also run on the citation test of `fish cite` (800 TyDi validation items; six passages, answer and source number, or NOT FOUND). With the gold passage among six it gets the right answer on 27.5% (Arabic) and 30.0% (English) of the easy items and 20.0% and 16.0% of the hard ones, and the right source on about half. Forced to answer, it is right on 48% of Arabic items when only the gold passage is shown and 23% with six, so about half of the answers are lost to finding the passage among distractors; the rest may come from the new answer format, which we did not separate. It tells NOT FOUND apart from answerable questions better than it acts on it (AUC 0.82 Arabic, 0.87 English; it still answers 64% of the Arabic questions whose answer is missing). We have not tuned this further; in our earlier runs Qwen3-0.6B was far ahead on this task.

Instruction following is a trade against reading. Starting from the best QA model and adding general instructions (Arabic and English, Alpaca-style, `fish data instruct`; sources [alpaca-gpt4-arabic](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-arabic) and [alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)) cost reading ability (more of it the more instruction data we added, but the runs differ in more than the amount) and gave a gain on a 42-prompt rule-checked test (`fish instruct-eval`: facts, formats, language, loops; replies are saved so you can read them):

| Model | TyDi F1 | XQuAD F1 | instruct test, pass |
|---|---|---|---|
| QA model above | 62.7 | 34.7 | 9% (3 of 32) |
| + all QA, short instructions (`i4`) | 60.9 | 32.4 | 22% |
| + QA 48%, instructions (`i3`) | 57.9 | 28.4 | 34% |
| from the base model, 2 epochs, QA 20% (`i1`) | 37.5 | 16.6 | 38% |

The instruct test has 32 scored prompts, so differences of a few prompts are noise. Replies have the right shape and often the wrong facts (one reply put Beijing in Azerbaijan): fine-tuning teaches the format, not knowledge, and a model trained on 100B tokens does not have much to teach from. These results are not in the paper.

```bash
fish data squad-ar --out data/squad_ar --format qctxq     # TyDi: fish data tydi-sft --format qctxq
fish data cite-sft --out data/cite_mix                    # citation examples
fish data instruct --out data/instruct --max-chars 400    # general instructions
fish instruct-eval --models runs/sft/best --out ie.json
```

Data: TyDi QA (Clark et al., 2020, *TACL* 8, [doi:10.1162/tacl_a_00317](https://doi.org/10.1162/tacl_a_00317)). Reference model: Qwen2.5 (Qwen Team, 2024, [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)).

```bash
fish data tydi-sft --out data/tydi_ar
fish sft --data data/tydi_ar_train.jsonl --out runs/sft_tydi --epochs 3 --lr 2e-5
fish qa --eval data/tydi_ar_eval.jsonl --models fr3on/Fish-135M runs/sft_tydi/best --out qa.json
```

`fish sft` fine-tunes any Hugging Face causal model (`--model Qwen/Qwen2.5-0.5B`) and keeps the checkpoint with the lowest holdout loss as `best`. `fish qa` reports exact match and F1 with bootstrap intervals, and the paired difference to the first model; `--shots N --train FILE` adds N solved examples in front of each question. Use the same prompt template when you generate from a fine-tuned model.

### Instruction-following tests

Two commands score a fine-tuned model on rules, with no judge model. `fish ifsuite` generates 530 Arabic and English prompts (`--suite main`: facts, one word, arithmetic, yes/no, sentiment, translation, lists of n, short descriptions, "start with the word", copy, answer in the other language) or 376 (`--suite ctx`: the same kinds of task, but every prompt carries the fact it needs, so only instruction following is tested). `fish ifeval` runs the 541 English prompts of IFEval with the official checker, which you download yourself (see the docstring of [`ifeval.py`](https://github.com/fr3on/fish-135m/blob/main/src/fish/evals/ifeval.py)), and with `--by-instruction` lists every instruction type.

```bash
fish ifsuite --models fr3on/Fish-135M-Instruct --suite main --out main.json
fish ifsuite --models fr3on/Fish-135M-Instruct --suite ctx --out ctx.json
fish ifeval  --models fr3on/Fish-135M-Instruct --scorer-dir DIR --prompts input_data.jsonl --by-instruction --out ifeval.json
```

With several models the report adds the paired difference to the first one, with a 95% bootstrap interval over the prompts. [`fr3on/Fish-135M-Instruct`](https://huggingface.co/fr3on/Fish-135M-Instruct) is a research-only checkpoint fine-tuned with `fish sft` on Arabic and English instructions plus reading data; its result files are in [`results/instruct/`](https://github.com/fr3on/fish-135m/tree/main/results/instruct).

| | main (530) | knowledge-given (376) | IFEval strict, prompt level |
|---|---|---|---|
| Fish-135M-Instruct | 26.4 [22.8, 30.2] | 40.2 [35.4, 44.9] | 13.1 [10.4, 16.1] |
| SmolLM2-135M-Instruct | 28.5 | 17.6 | 19.8 |
| SmolLM2-360M-Instruct | 33.0 | 29.5 | 27.2 |
| Qwen2.5-0.5B-Instruct | 60.0 | 67.3 | 22.7 |

The Fish row is reproduced with the commands above; the comparison rows come from the same test code run earlier, and their result files are not included. Limits of the tests: the suites are templates written for this work, and the knowledge-given suite shares task types with the fine-tuning data, so part of its score is learned templates. Repeating one recipe with another seed moved the main suite by 2.8 points and IFEval by 2.8 points in opposite directions, so treat differences under about 3 points as noise. The paired intervals cover the choice of prompts only.

A DPO run against rule checkers raised the pass rate on the constraint types it was trained on (IFEval strict 13.1 to 18.1) but not on three held-out types (title, postscript, forbidden words: 55.4% to 54.5% of instructions followed), and it lowered the share of answers that finish (91% to 77% within 256 tokens). By the rule fixed before the run that is no clear improvement, so that code is not in this repo.

## Limits

- A base model: it predicts text and does not follow instructions. It learns a task format from supervised data (see Fine-tune), but its knowledge stays that of a 137M model: fine-tuned on general Arabic instructions it answered in the right style and still got facts wrong.
- English is well behind Qwen and SmolLM2.
- One run, one seed; no ablation of the data mix or the tokenizer.
- The training data are web crawls. The dataset licences (ODC-By, CC0, CC-BY-4.0) cover the collections, not the copyright of the crawled pages.
- Weights and tokenizer are on Hugging Face, not in this repo. The training data and some scripts that read private collections are not included.

## License

Code: MIT, see [LICENSE](https://github.com/fr3on/fish-135m/blob/main/LICENSE). Weights and tokenizer: Apache-2.0.

## Paper

Mardi, A. (2026). *Fish-135M: A Small Arabic and English Language Model Trained from Scratch*. Zenodo. https://doi.org/10.5281/zenodo.25012804

```bibtex
@misc{mardi2026fish135m,
  author    = {Mardi, Ahmed},
  title     = {Fish-135M: A Small Arabic and English Language Model Trained from Scratch},
  year      = {2026},
  doi       = {10.5281/zenodo.25012804},
  url       = {https://doi.org/10.5281/zenodo.25012804},
  publisher = {Zenodo}
}
```
