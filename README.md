# Fish-135M

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![status](https://img.shields.io/badge/status-research-orange)
![params](https://img.shields.io/badge/params-137M-blue)
![languages](https://img.shields.io/badge/languages-Arabic%20%7C%20English-green)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![ci](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml/badge.svg)](https://github.com/fr3on/fish-135m/actions/workflows/ci.yml)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-Fish--135M-yellow)](https://huggingface.co/fr3on/Fish-135M)

A 137M-parameter Arabic + English base language model, trained from scratch on 10B tokens with one H100 in about 11.6 hours. Weights: [fr3on/Fish-135M on Hugging Face](https://huggingface.co/fr3on/Fish-135M). This repo has the training and evaluation code, the 32k tokenizer, and the results. The write-up is [Fish-135M.pdf](Fish-135M.pdf) (three pages).

## Architecture

![Fish-135M architecture](assets/architecture.svg)

The model is the standard Llama decoder from `transformers` (see [`src/fish/models/llama.py`](src/fish/models/llama.py)): 16 pre-norm blocks, 12-head attention with rotary positions, a SwiGLU MLP, and the output head tied to the embedding.

## Results

**Loss on clean Wikipedia text** (bits per byte, lower is better). Same normalised text for every model, with documents that overlap our training data removed.

| Model | Params | Arabic | English |
|---|---|---|---|
| **Fish-135M** | 137M | **0.83** | 1.17 |
| Qwen3-0.6B | 596M | 1.20 | 1.05 |
| SmolLM2-135M | 134M | 1.49 | 0.94 |
| Pythia-160M | 162M | 2.30 | 1.23 |

Fish has the lowest Arabic loss of the four. On English it is behind Qwen3-0.6B and SmolLM2-135M. Per-model numbers: `results/ood/ood_clean_res/`.

**Answering from a passage** (XQuAD, never trained on; 200 questions per language; share of replies containing the gold answer):

| Model | Arabic | English |
|---|---|---|
| Fish-135M, best fine-tune | 13% | 18% |
| SmolLM2-135M, same data | 5% | 38.5% |
| Qwen3-0.6B, same data | 35-40% | 61.5-67.5% |

Run-to-run noise is large (about 6 points between seeds). All runs: `results/citation_summary.md`.

## Quick start

```bash
pip install -e .[dev]                                   # core only
python -m unittest discover -s tests                    # 31 tests, no GPU needed
fish config configs/smoke.toml train.seed=1             # print the resolved config and its hash
fish train configs/s135.toml train.tokens=10e9 data.dir=bin/D   # GPU, resumes automatically
```

Training needs `pip install -e .[train]` and a GPU.

## Limits

- Base model only, not instruction-tuned.
- Reading a retrieved passage and giving an exact cited answer is weak. Work on it is paused.
- No Arabic speaker has reviewed the outputs.
- Licences of some training data are not checked yet, so no licence is chosen for the weights or this repo.
- Weights, training data and some pipeline scripts that read private collections are not in this repo.

## License

Code: MIT, see [LICENSE](LICENSE). The weights are released for research; the licences of some training data have not been checked yet.
