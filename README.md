# Script Hijacking in Continual Multilingual ASR and Its Mitigation by Prompt-Swap Distillation

Code for the paper. We adapt Whisper-small to Persian, Arabic and Hindi in sequence with parameter-efficient adapters (LoRA, LoKr and a C-LoRA-style routing adapter), on FLEURS, Common Voice and WorldSpeech. Adapting to one language makes Whisper write other languages in the wrong script ("script hijacking"). Prompt-swap distillation (PSD) prevents this without storing any audio from earlier languages.

## Repository layout

```
src/            the library (13 modules), identical to the code that produced the paper's numbers
experiments/    one Kaggle notebook per experiment round; each notebook writes the modules it needs and runs a session
analysis/       bootstrap confidence interval for the PSD vs replay gap
```

Every notebook is self-contained: its `%%writefile` cells contain the same modules as `src/`, so a notebook runs on its own on Kaggle. `src/` is there to read the code.

## Requirements

- Kaggle notebook with **GPU T4 x2** and **Internet on** (each session is planned for an ~11 h Kaggle session)
- Python 3.10+, `pip install -r requirements.txt` (pinned: transformers 4.45.0, peft 0.12.0, datasets 3.6.0, jiwer 3.0.5, accelerate 1.2.1)
- Common Voice sessions need a Mozilla Data Collective API key stored as the Kaggle secret `MDC_API_KEY`, and the release terms accepted on Mozilla Data Collective

## Data

| Corpus | Source | Subset |
|---|---|---|
| FLEURS | `google/fleurs` (Hugging Face, parquet conversion) | per language: 2,000 train / 100 validation / 150 test utterances, max 30 s, seed 42 |
| Common Voice | Mozilla Data Collective, release `cv-corpus-27.0-2026-09-11` | same sizes |
| WorldSpeech | `disco-eth/WorldSpeech`, revision `b76b85395039f50332fbc421f7c098ee2f2653d7` | same sizes (Hindi test: 146) |

Subsets are drawn by `src/main_subset_loader.py`; the manifests (utterance ids) are written into each results folder.

## Model and training

`openai/whisper-small`. Adapters on q and v projections of encoder self-attention, decoder self-attention and decoder cross-attention (72 modules). Ranks: LoRA 16, LoKr 32, C-LoRA-style 16. AdamW, lr 1e-4, weight decay 0.01, batch 2 x gradient accumulation 8, 10 epochs per stage, fp16. Decoding: greedy and beam 5, max 444 new tokens, repetition penalty 1.3, no-repeat n-gram 3. WER uses `norm_full` in `src/main_lib.py` (NFKC, lower case, punctuation and symbols removed, Arabic/Persian letter unification and diacritics removed).

## Running an experiment

1. Upload a notebook from `experiments/` to Kaggle, set GPU T4 x2 and Internet on (and the `MDC_API_KEY` secret where noted).
2. In the Settings cell set `SESSION` (and `RUN_MODE = "smoke"` for a short check first).
3. Save & Run All. The session writes `<round>_results_<session>_<time>.zip` with per-utterance predictions, metrics, logs and a report.

| Notebook | What it runs | Sessions |
|---|---|---|
| `01_adapter_benchmark.ipynb` | LoRA / LoKr / C-LoRA, 3 stages, replay 0 / 500, 3 corpora | F1-F7 (FLEURS), C1-C2 (Common Voice), W1-W3 (WorldSpeech) |
| `02_clora_diagnostic.ipynb` | C-LoRA implementation check | X1 |
| `03_hijack_diagnosis.ipynb` | script-constrained decoding, adapter scaling, held-out languages, KD / script-anchor baselines | B1-B6 (needs the stage checkpoints from notebook 01) |
| `04_hijack_mechanism.ipynb` | logit-shift and beam analyses of hijacking | S1v2 (needs the stage checkpoints from notebook 01) |
| `05_psd_first_test.ipynb` | PSD and masked-loss fix, stage 1, beam evaluation | C1, C2 |
| `06_psd_confirmation.ipynb` | PSD in every stage, Common Voice / WorldSpeech, LoKr / C-LoRA, whisper-medium | D1, D2, D3 |
| `07_psd_main.ipynb` | **main forward-order results**: PSD vs plain vs replay, 3 seeds, same-prompt control | E1-E9 |
| `08_reversed_order.ipynb` | Hindi -> Arabic -> Persian | F1, F2 |
| `09_baselines_and_seeds.ipynb` | EWC, weight averaging, five-prompt PSD, extra seeds / corpora / adapters, reversed order seeds 3 | G1-G7, H1-H7, F3, F4 |

Notebooks 05-09 train every adapter from the base model and need no checkpoints. Notebooks 03 and 04 load the stage adapters saved by notebook 01 from a Kaggle dataset; point the dataset path in their first cells at your own copy.

Notes:
- The code is kept exactly as it ran, so the paper's numbers trace back to it. Every results zip was checked against these notebooks module by module.
- `step1_report.py` (notebook 04, report step only) uses an f-string form that needs Python 3.12+. The experiment itself runs on older versions.

## Confidence interval for PSD vs replay

`analysis/bootstrap_psd_vs_replay.py`: paired bootstrap over test utterances (10,000 resamples), average final beam-5 WER over the three languages and three seeds. Run it in a folder containing the six `runs/<run>/predictions/study_beam_stage3_<lang>.jsonl` sets:

| Order | Runs | PSD | Replay-500 | Gap (95% CI) |
|---|---|---|---|---|
| Persian -> Arabic -> Hindi | PSD s1 (D2), s2-s3 (E1); replay s1 (C2), s2 (E3), s3 (E4) | 38.1 | 37.1 | 0.98 (0.39-1.56) |
| Hindi -> Arabic -> Persian | seeds 1-3 from sessions F1, F2, F3 | 38.0 | 37.4 | 0.63 (0.06-1.19) |
