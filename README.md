# Fish-135M

<p align="center"><img src="assets/cover.png" alt="Fish-135M: Arabic Wikipedia 0.907 to 0.760 bits per byte, Arabic news 0.753 to 0.590" width="100%"></p>

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![status](https://img.shields.io/badge/status-research-orange)
![params](https://img.shields.io/badge/params-137M-blue)
![languages](https://img.shields.io/badge/languages-Arabic%20%7C%20English-green)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![ci](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml/badge.svg)](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml)
[![paper](https://img.shields.io/badge/paper-Zenodo-1682D4)](https://doi.org/10.5281/zenodo.25012804)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-Fish--135M-yellow)](https://huggingface.co/fr3on/Fish-135M)

A 137.8M-parameter Arabic and English language model, trained from scratch on 100B tokens (45.9B Arabic, 53.7B English) in 20.7 hours on four H100 GPUs. It has a lower Arabic loss than models up to four times its size, and a higher English loss than the best of them.

This repo has the training and evaluation code, the 32k tokenizer and the configuration of the run. Weights (Apache-2.0): [fr3on/Fish-135M on Hugging Face](https://huggingface.co/fr3on/Fish-135M).

<p align="center"><img src="assets/architecture.png" width="440" alt="Fish-135M architecture"></p>

The model is the standard Llama decoder from `transformers` (see [`src/fish/models/llama.py`](src/fish/models/llama.py)): 16 pre-norm blocks, 12-head attention with rotary positions, a SwiGLU MLP, and the output head tied to the embedding. The block matrices are trained with Muon, the embedding and the norms with AdamW.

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
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from fish_normalize import normalize   # in the Hugging Face repo

tok = PreTrainedTokenizerFast(tokenizer_file="tokenizer.json")
model = AutoModelForCausalLM.from_pretrained("fr3on/Fish-135M").eval()
ids = torch.tensor([[0] + tok(normalize("القاهرة هي عاصمة"))["input_ids"]])
print(tok.decode(model.generate(ids, max_new_tokens=40, do_sample=False)[0][1:]))
```

Arabic text must go through `normalize()` first, and the sequence starts with token id 0.

## Install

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

`scripts/news_test_set.py` builds the news test set from a scrape and splits it by site and by period. `configs/exp300_muon.toml` and `configs/exp300_adamw.toml` are the short Muon against AdamW comparison.

## Limits

- A base model: it predicts text and does not follow instructions.
- English is well behind Qwen and SmolLM2.
- One run, one seed; no ablation of the data mix or the tokenizer.
- The training data are web crawls. The dataset licences (ODC-By, CC0, CC-BY-4.0) cover the collections, not the copyright of the crawled pages.
- Weights and tokenizer are on Hugging Face, not in this repo. The training data and some scripts that read private collections are not included.

## License

Code: MIT, see [LICENSE](LICENSE). Weights and tokenizer: Apache-2.0.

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
