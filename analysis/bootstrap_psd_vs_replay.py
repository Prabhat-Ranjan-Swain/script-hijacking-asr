"""Paired bootstrap of the PSD-minus-replay gap in average final beam-5 WER
(FLEURS, LoRA, seeds 1-3, average over the three study languages).

Run from a folder that holds runs/<run>/predictions/study_beam_stage3_<lang>.jsonl for
  fleurs_lora+f2_high_r0_s{1,2,3}_all_st3   (PSD, no replay)
  fleurs_lora_high_r500_s{1,2,3}_all_st3    (plain fine-tuning, replay 500)
(e.g. unzip those run folders from the session results zips into one folder).

Results (recomputed 8 Dec 2026):
  Persian -> Arabic -> Hindi: gap 0.98, 95% CI 0.39-1.56  (PSD 38.1 vs replay 37.1)
  Hindi -> Arabic -> Persian: gap 0.63, 95% CI 0.06-1.19  (PSD 38.0 vs replay 37.4)
Normaliser = norm_full from src/main_lib.py."""
import json, glob, re, unicodedata
import numpy as np

_AR_MAP = {ord("ي"): "ی", ord("ى"): "ی", ord("ك"): "ک", ord("ـ"): None}
_DIAC = re.compile("[ً-ٰٟ]")


def norm_full(t, lang):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] not in "PS")
    if lang in ("persian", "arabic"):
        t = t.translate(_AR_MAP); t = _DIAC.sub("", t)
    return " ".join(t.split())


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def per_utt(run, lang):
    f = glob.glob(f"**/{run}/predictions/study_beam_stage3_{lang}.jsonl", recursive=True)[0]
    out = {}
    for line in open(f, encoding="utf-8"):
        r = json.loads(line); a = norm_full(r["ref"], lang).split()
        if not a: continue
        out[r["id"]] = (ed(a, norm_full(r["hyp"], lang).split()), len(a))
    return out


LANGS = ["hindi", "arabic", "persian"]
SEEDS = (1, 2, 3)
psd = {s: {L: per_utt(f"fleurs_lora+f2_high_r0_s{s}_all_st3", L) for L in LANGS} for s in SEEDS}
rep = {s: {L: per_utt(f"fleurs_lora_high_r500_s{s}_all_st3", L) for L in LANGS} for s in SEEDS}
wer = lambda d: round(100 * sum(e for e, n in d.values()) / sum(n for e, n in d.values()), 1)
for s in SEEDS:
    print("seed", s, {L: (wer(psd[s][L]), wer(rep[s][L])) for L in LANGS}, "(PSD, replay)")
ids = {L: sorted(set.intersection(*[set(d[s][L]) for d in (psd, rep) for s in SEEDS])) for L in LANGS}
print("utterances", {L: len(v) for L, v in ids.items()})
A = {(k, s, L): np.array([d[s][L][i] for i in ids[L]]) for k, d in (("p", psd), ("r", rep)) for s in SEEDS for L in LANGS}


def gap(idx):
    g = []
    for s in SEEDS:
        w = []
        for L in LANGS:
            p = A["p", s, L][idx[L]]; r = A["r", s, L][idx[L]]
            w.append(100 * p[:, 0].sum() / p[:, 1].sum() - 100 * r[:, 0].sum() / r[:, 1].sum())
        g.append(np.mean(w))
    return np.mean(g), g


g0, per = gap({L: np.arange(len(ids[L])) for L in LANGS})
print("gap", round(g0, 2), "per seed", [round(float(x), 2) for x in per])
rng = np.random.default_rng(0); B = 10000
bs = np.array([gap({L: rng.integers(0, len(ids[L]), len(ids[L])) for L in LANGS})[0] for _ in range(B)])
lo, hi = np.percentile(bs, [2.5, 97.5])
print("95% CI", round(lo, 2), round(hi, 2), "| P(gap<=0)", (bs <= 0).mean(), "| P(gap<=1)", (bs <= 1).mean())
