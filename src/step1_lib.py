"""Step 1 library (inference only, saved adapters). Builds on main_lib.py and optb_lib.py, which stay unchanged.

Tests (pass/fail rules are fixed in RULES below, before any run):
  T1  teacher-forced logit analysis: where does probability mass go when Hindi is hijacked, and is it a uniform per-script offset?
      Gold NLL is split into a script part (-log P[tokens that keep the text in the target script]) and a within-script part.
  T2  one additive bias per token class (convex fit, ~10 numbers) as a soft replacement for script-constrained decoding (SCD);
      fitted on validation gold text (sup) or on base-model pseudo-labels (pl, no transcripts needed)
  T3  does the language token still control the output? LID distribution at position 0 and KL between <|hi|> and <|fa|>/<|ur|> prefixes
  T4  base model on Persian/Arabic audio with <|hi|>/<|mr|>/<|ur|> forced (gate for prompt-swap distillation)
  T5  script direction (Shim et al. 2026: mean Devanagari minus mean Latin decoder activations) vs the adapter-induced shift; steering
  T6  SCD with beam search; WorldSpeech re-decode of session B6 with the fixed test-id gate"""
import os, sys, gc, json, math, time, re, csv, unicodedata, contextlib
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import main_lib as L
import optb_lib as B

STUDY = B.STUDY
STAGE1_SEEDS = {"fleurs": (1, 2, 3), "common_voice": (1, 2), "worldspeech": (1, 2)}
TF_BS = 4

RULES = {
    "T1_uniform_offset": "hijack is a script-level shift if the gold-NLL increase on Hindi (adapter vs base) is >= 80% script NLL "
                         "and the within-script NLL rises by <= 0.05 nats/token",
    "T1_deva_down": "Devanagari has the most negative mean logit shift of all token classes (reference-free ordering; revised after the smoke run, "
                    "where centring on the vocabulary mean made Latin ~0 by construction)",
    "T1_byte_neighbour": "E0-lead non-Devanagari scripts (Tamil, Thai, Bengali...) gain more probability (log ratio) than CJK (control)",
    "T2_gap_closed": "the per-class bias (fit on validation) closes >= 80% of the teacher-forced NLL gap between adapter and base model on "
                     "Hindi test (FLEURS, every method): hijack = a constant per-script offset",
    "T2_matches_scd": "per-class bias reaches WER <= SCD WER + 1.0 and wrong-script <= 25% on Hindi test (FLEURS, mean of 3 seeds)",
    "T2_label_free": "the pseudo-label bias (no Hindi transcripts) meets the same rule",
    "T3_token_override": "adapter weakens the language token if KL(<|hi|> || <|fa|>) under the adapter is < 50% of the base value",
    "T4_psd_viable": ">= 80% of base outputs on Persian audio with <|hi|> are Devanagari (<= 20% foreign letters) and non-empty",
    "T5_direction": "adapter shift lies along the script direction if |cos| >= 3x the 95th percentile of 20 random directions at >= 1 layer",
    "T5_steer": "steering cuts Hindi wrong-script by >= 50% of the hijack (vs zero-shot) with WER <= SCD WER + 2.0",
    "T6_beam": "beam 5 improves SCD WER by >= 1.0 point (mean of seeds)",
}

# ----------------------------------------------------------------------------- token classes
CLASSES = ["deva", "arab", "latn", "e0nb", "d0nb", "cjk", "other", "neutral", "p_e0", "cont", "eot", "special"]
CI = {c: i for i, c in enumerate(CLASSES)}
BIAS_CLASSES = ["deva", "arab", "latn", "e0nb", "d0nb", "cjk", "other", "p_e0", "cont", "eot"]   # neutral (reference) and other specials stay at 0
# EOT has its own bias: in the smoke run, raising Devanagari with EOT fixed at 0 suppressed stopping and produced runaway outputs.


def letter_class(ch):
    o = ord(ch)
    if not unicodedata.category(ch).startswith("L") and not unicodedata.category(ch).startswith("M"): return None
    if 0x0900 <= o <= 0x097F: return "deva"
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF: return "arab"
    if ("a" <= ch.lower() <= "z") or 0x00C0 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF: return "latn"
    if 0x0980 <= o <= 0x0FFF: return "e0nb"          # Bengali ... Tibetan: UTF-8 lead E0 like Devanagari
    if 0x0370 <= o <= 0x05FF: return "d0nb"          # Greek, Cyrillic, Armenian, Hebrew: 2-byte leads CD-D7 next to Arabic D8-DB
    if 0x3040 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF: return "cjk"
    return "other"


def classify_bytes(tb):
    """Class of one BPE token given its bytes (None = special token)."""
    if tb is None: return "special"
    s = tb.decode("utf-8", errors="ignore")
    for ch in s:
        c = letter_class(ch)
        if c: return c
    i = 0                                             # no complete letter: look at the first non-ASCII byte
    while i < len(tb) and tb[i] < 0x80: i += 1
    if i == len(tb): return "neutral"                 # spaces, digits, punctuation
    b0 = tb[i]
    if 0x80 <= b0 <= 0xBF: return "cont"              # continuation bytes only (ambiguous)
    if b0 == 0xE0:
        if i + 1 >= len(tb): return "p_e0"            # bare E0: could start Devanagari or a neighbour
        b1 = tb[i + 1]
        return "deva" if b1 in (0xA4, 0xA5) else "e0nb"
    if 0xD8 <= b0 <= 0xDB: return "arab"
    if 0xCD <= b0 <= 0xD7: return "d0nb"
    if 0xE3 <= b0 <= 0xE9 or b0 == 0xEA or 0xEB <= b0 <= 0xED: return "cjk"
    if 0xC3 <= b0 <= 0xC9: return "latn"
    if b0 == 0xE2: return "neutral"                   # general punctuation, symbols
    return "other"


_CLS = None


def token_classes():
    """Class index per vocabulary id, and the one-hot matrix (V x K) on the device."""
    global _CLS
    if _CLS is None:
        tb = B.token_bytes(); tok = L.get_processor().tokenizer
        V = len(tok)
        cls = np.array([CI[classify_bytes(tb[i] if i < len(tb) else None)] for i in range(V)], np.int64)
        cls[tok.eos_token_id] = CI["eot"]
        _CLS = cls
    return _CLS


_OH = {}


def onehot(device, V):
    k = (str(device), V)
    if k not in _OH:
        cls = token_classes()
        if len(cls) < V: cls = np.concatenate([cls, np.full(V - len(cls), CI["special"])])
        m = torch.zeros(V, len(CLASSES), device=device); m[torch.arange(V), torch.as_tensor(cls[:V], device=device)] = 1.0
        _OH[k] = m
    return _OH[k]


def class_summary():
    cls = token_classes(); return {c: int((cls == i).sum()) for c, i in CI.items()}


# ----------------------------------------------------------------------------- helpers
def lang_id(code):
    tok = L.get_processor().tokenizer; i = tok.convert_tokens_to_ids(f"<|{code}|>")
    if i is None or i == tok.unk_token_id: raise KeyError(code)
    return i


LID_LANGS = ["hi", "fa", "ur", "ar", "mr", "en", "bn", "ne", "pa", "sa"]


def get_decoder_layers(model):
    for n, m in model.named_modules():
        if n.endswith("decoder.layers") and isinstance(m, torch.nn.ModuleList): return m
    raise RuntimeError("decoder layers not found")


@contextlib.contextmanager
def base_view(model):
    """Adapter switched off (scale 0): the base model, without loading a second copy."""
    with B.adapter_scale(model, 0.0): yield


def rows_with_text(rows, texts):
    return [dict(r, text=t) for r, t in zip(rows, texts)]


def loader(rows, lang, bs=TF_BS):
    ds = L.ClipDataset(rows, lang)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=L.NUM_WORKERS, collate_fn=L.collate, pin_memory=L.AMP_ON), ds


def kept_ids(rows, lang):
    """Ids that survive ClipDataset (references longer than 448 tokens are dropped) - what the stored predictions contain."""
    out = []
    for r in rows:
        try:
            if L.prep_labels(r["text"], r.get("_lang", lang)) is not None: out.append(str(r["id"]))
        except ValueError: pass
    return out


def forward_logits(model, b, labels=None, hidden=False):
    labels = b["labels"] if labels is None else labels
    with torch.inference_mode(), L.amp():
        o = model(input_features=b["input_features"].to(L.DEVICE), attention_mask=b["attention_mask"].to(L.DEVICE),
                  labels=labels.to(L.DEVICE), decoder_attention_mask=labels.ne(-100).long().to(L.DEVICE), use_cache=False,
                  output_hidden_states=hidden)
    return o


def script_states(labels, tab):
    """UTF-8 state (ScriptTable index) before each label position, following the gold prefix (labels already shifted: position t predicts labels[t])."""
    lab = labels.clone(); lab[lab < 0] = tab.eot
    ids = lab.cpu().numpy().clip(0, tab.V - 1)
    n, T = ids.shape; st = np.zeros((n, T), np.int64); cur = np.zeros(n, np.int64)
    for t in range(T):
        st[:, t] = cur
        nx = tab.nxt[cur, ids[:, t]]; nx[nx < 0] = 0; cur = nx
    return st


# ----------------------------------------------------------------------------- T1 / T3: teacher-forced statistics
@torch.no_grad()
def tf_stats(model, rows, lang, swap_codes=(), with_base=True, max_clips=None):
    """Per text position: class log-masses, in-script log-mass, gold log-prob (adapter and base), centred class logit shifts,
    and per clip: LID distribution at position 0, KL between the true and swapped language-token prefixes."""
    rows = rows[:max_clips] if max_clips else rows
    dl, ds = loader(rows, lang); tab = B.table(B.SCRIPT[lang]); tok = L.get_processor().tokenizer
    lid_ids = torch.tensor([lang_id(c) for c in LID_LANGS], device=L.DEVICE)
    pos = {k: [] for k in ("clip", "t", "complete", "gold_in", "gold_cls", "lp_gold", "lp_in", "lp_gold_b", "lp_in_b")}
    cmass, cmass_b, dz, r2, r2w = [], [], [], [], []
    per_clip = []; ci = 0
    swap_ids = {c: lang_id(c) for c in swap_codes}
    for b in dl:
        lab = b["labels"]; n, T = lab.shape
        st = script_states(lab, tab); allow = tab.allow_t(L.DEVICE)
        views = [("a", contextlib.nullcontext())] + ([("b", None)] if with_base else [])
        out = {}
        for tag, ctxm in views:
            with (ctxm if tag == "a" else base_view(model)):
                lg = forward_logits(model, b).logits.float()
                lp = F.log_softmax(lg, -1)
                kl_sw = {}
                for c, sid in swap_ids.items():
                    l2 = lab.clone(); l2[:, 0] = sid
                    lp2 = F.log_softmax(forward_logits(model, b, labels=l2).logits.float(), -1)
                    kl = (lp.exp() * (lp - lp2)).nan_to_num(0.0).sum(-1)   # KL(true || swapped) per position
                    p_in2 = torch.logsumexp(lp2.masked_fill(~allow[torch.as_tensor(st, device=L.DEVICE)], float("-inf")), -1)
                    kl_sw[c] = (kl, p_in2)
                out[tag] = (lg, lp, kl_sw)
        lg_a, lp_a, kl_a = out["a"]; V = lp_a.shape[-1]; OH = onehot(L.DEVICE, V)
        lab_d = lab.to(L.DEVICE); valid = lab_d.ne(-100); valid[:, :3] = False      # text positions + EOT only
        st_d = torch.as_tensor(st, device=L.DEVICE); am = allow[st_d]
        if am.shape[-1] < V: am = F.pad(am, (0, V - am.shape[-1]), value=False)
        gold = lab_d.clamp(min=0)
        def stats(lp):
            lpg = lp.gather(-1, gold[..., None])[..., 0]
            lpin = torch.logsumexp(lp.masked_fill(~am, float("-inf")), -1)
            cm = torch.log((lp.exp() @ OH).clamp_min(1e-30))
            return lpg, lpin, cm
        g_a, in_a, cm_a = stats(lp_a)
        if with_base:
            lg_b, lp_b, kl_b = out["b"]; g_b, in_b, cm_b = stats(lp_b)
            d = lg_a - lg_b; ns = OH[:, CI["special"]] < 0.5
            cnt = OH[ns].sum(0).clamp_min(1)
            mu_all = (d * ns).sum(-1, keepdim=True) / ns.sum()
            mu_k = (d * ns) @ OH / cnt - mu_all                          # centred mean shift per class
            tot = (((d - mu_all) ** 2) * ns).sum(-1)
            betw = ((mu_k ** 2) * cnt).sum(-1) - (mu_k[..., CI["special"]] ** 2) * cnt[CI["special"]]
            rr = betw / tot.clamp_min(1e-9)
            w = 0.5 * (lp_a.exp() + lp_b.exp()) * ns                     # probability-weighted version (plausible tokens only)
            wk = w @ OH; W = w.sum(-1, keepdim=True)
            muw_all = (w * d).sum(-1, keepdim=True) / W
            muw_k = ((w * d) @ OH) / wk.clamp_min(1e-12)
            totw = (w * (d - muw_all) ** 2).sum(-1)
            betww = (wk * (muw_k - muw_all) ** 2).sum(-1) - wk[..., CI["special"]] * (muw_k[..., CI["special"]] - muw_all[..., 0]) ** 2
            rrw = betww / totw.clamp_min(1e-12)
            del w
        cls_g = torch.as_tensor(token_classes(), device=L.DEVICE)[gold.clamp(max=len(token_classes()) - 1)]
        for i in range(n):
            m = valid[i]
            idx = m.nonzero()[:, 0]
            pos["clip"] += [ci] * len(idx); pos["t"] += idx.tolist()
            pos["complete"] += (st_d[i, idx] == 0).tolist(); pos["gold_cls"] += cls_g[i, idx].tolist()
            pos["gold_in"] += am[i, idx].gather(-1, gold[i, idx][:, None])[:, 0].tolist()
            pos["lp_gold"] += g_a[i, idx].tolist(); pos["lp_in"] += in_a[i, idx].tolist()
            cmass.append(cm_a[i, idx].cpu().numpy())
            rec = dict(clip=ci, id=b["ids"][i], n_pos=len(idx))
            lid = F.log_softmax(lg_a[i, 0, lid_ids], -1).exp().cpu().numpy()
            rec.update({f"lid_{c}": float(v) for c, v in zip(LID_LANGS, lid)})
            for c, (kl, pin2) in kl_a.items():
                rec[f"kl_{c}"] = float(kl[i, idx].mean()); rec[f"lp_in_{c}"] = float(pin2[i, idx].mean())
            if with_base:
                pos["lp_gold_b"] += g_b[i, idx].tolist(); pos["lp_in_b"] += in_b[i, idx].tolist()
                cmass_b.append(cm_b[i, idx].cpu().numpy()); dz.append(mu_k[i, idx].cpu().numpy()); r2.append(rr[i, idx].cpu().numpy()); r2w.append(rrw[i, idx].cpu().numpy())
                lidb = F.log_softmax(lg_b[i, 0, lid_ids], -1).exp().cpu().numpy()
                rec.update({f"lidb_{c}": float(v) for c, v in zip(LID_LANGS, lidb)})
                for c, (kl, pin2) in kl_b.items():
                    rec[f"klb_{c}"] = float(kl[i, idx].mean()); rec[f"lp_inb_{c}"] = float(pin2[i, idx].mean())
            per_clip.append(rec); ci += 1
        del out, lg_a, lp_a
        if with_base: del lg_b, lp_b
    arr = {k: np.asarray(v) for k, v in pos.items() if v}
    arr["cmass"] = np.concatenate(cmass) if cmass else np.zeros((0, len(CLASSES)))
    if with_base:
        arr["cmass_b"] = np.concatenate(cmass_b); arr["dz"] = np.concatenate(dz); arr["r2"] = np.concatenate(r2); arr["r2w"] = np.concatenate(r2w)
    return arr, per_clip


def summarize_tf(arr, per_clip, with_base=True):
    """Scalar summary of tf_stats (nats/token)."""
    s = {}
    g = arr["gold_in"].astype(bool)                  # NLL split only where the gold token is itself in-script (refs contain a few Latin words)
    c = arr["complete"].astype(bool) & g
    s["gold_in_frac"] = float(g.mean())
    nll = -arr["lp_gold"][g]; snll = -arr["lp_in"][g]; wnll = nll - snll
    s.update(nll=nll.mean(), script_nll=snll.mean(), within_nll=wnll.mean(), n_pos=len(nll), n_clips=len(per_clip))
    if with_base and "lp_gold_b" in arr:
        nb = -arr["lp_gold_b"][g]; sb = -arr["lp_in_b"][g]; wb = nb - sb
        s.update(nll_b=nb.mean(), script_nll_b=sb.mean(), within_nll_b=wb.mean())
        dn = nll.mean() - nb.mean(); ds_ = snll.mean() - sb.mean(); dw = wnll.mean() - wb.mean()
        s.update(d_nll=dn, d_script=ds_, d_within=dw, script_share=ds_ / dn if abs(dn) > 1e-6 else float("nan"))
        dz = arr["dz"][c]; s.update(r2_class_unw=float(np.nanmean(arr["r2"][c])), r2_class=float(np.nanmean(arr["r2w"][c])))
        for k in CLASSES:
            if k == "special": continue
            s[f"dz_{k}"] = float(dz[:, CI[k]].mean()); s[f"dzn_{k}"] = float((dz[:, CI[k]] - dz[:, CI["neutral"]]).mean())
            s[f"dlogmass_{k}"] = float((arr["cmass"][c][:, CI[k]] - arr["cmass_b"][c][:, CI[k]]).mean())
            s[f"mass_{k}"] = float(np.exp(arr["cmass"][c][:, CI[k]]).mean()); s[f"massb_{k}"] = float(np.exp(arr["cmass_b"][c][:, CI[k]]).mean())
    else:
        for k in CLASSES:
            if k != "special": s[f"mass_{k}"] = float(np.exp(arr["cmass"][c][:, CI[k]]).mean())
    pc = per_clip
    for key in [k for k in pc[0] if k.startswith(("lid_", "lidb_", "kl_", "klb_", "lp_in_", "lp_inb_"))] if pc else []:
        s[key] = float(np.mean([r[key] for r in pc]))
    return s


# ----------------------------------------------------------------------------- T2: per-class logit bias (convex fit) and biased decoding
@torch.no_grad()
def bias_fit_stats(model, rows, lang, max_clips=None):
    """Per position: log-sum-exp of the logits of each class, gold logit, gold class (everything the convex bias fit needs)."""
    rows = rows[:max_clips] if max_clips else rows
    dl, _ = loader(rows, lang); LSE, ZG, CG = [], [], []
    cls_all = torch.as_tensor(token_classes(), device=L.DEVICE)
    for b in dl:
        lg = forward_logits(model, b).logits.float(); V = lg.shape[-1]; OH = onehot(L.DEVICE, V)
        lab = b["labels"].to(L.DEVICE); valid = lab.ne(-100); valid[:, :3] = False
        gold = lab.clamp(min=0)
        mx = lg.max(-1, keepdim=True).values
        lse = torch.log(((lg - mx).exp() @ OH).clamp_min(1e-30)) + mx          # (n, T, K)
        zg = lg.gather(-1, gold[..., None])[..., 0]
        cg = cls_all[gold.clamp(max=len(cls_all) - 1)]
        LSE.append(lse[valid].cpu()); ZG.append(zg[valid].cpu()); CG.append(cg[valid].cpu())
    return torch.cat(LSE), torch.cat(ZG), torch.cat(CG)


def fit_bias(LSE, ZG, CG, l2=1e-3, iters=200):
    """argmax_b mean_t [ z_gold + b[c(gold)] - logsumexp_k(LSE_k + b_k) ] - l2 |b|^2 ; convex in b. Returns dict class -> bias."""
    free = torch.tensor([CI[c] for c in BIAS_CLASSES])
    theta = torch.zeros(len(free), dtype=torch.float64, requires_grad=True)
    LSE = LSE.double().clone(); ZG = ZG.double().clone(); CG = CG.clone()
    present = torch.isfinite(LSE).any(0)
    def full(th):
        bvec = torch.zeros(len(CLASSES), dtype=torch.float64); return bvec.index_put((free,), th)
    opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); bv = full(theta)
        ll = ZG + bv[CG] - torch.logsumexp(LSE + bv, -1)
        loss = -ll.mean() + l2 * (theta ** 2).sum(); loss.backward(); return loss
    l0 = closure().item(); opt.step(closure)
    with torch.no_grad():
        bv = full(theta); ll = (ZG + bv[CG] - torch.logsumexp(LSE + bv, -1)).mean()
    out = {c: float(bv[CI[c]]) for c in BIAS_CLASSES}
    out.update(_nll_before=l0, _nll_after=float(-ll), _absent=[CLASSES[i] for i in range(len(CLASSES)) if not bool(present[i])])
    return out


def bias_nll(LSE, ZG, CG, bias=None):
    """Mean gold NLL (nats/token) after adding a per-class bias (None = no bias)."""
    bv = torch.zeros(len(CLASSES), dtype=torch.float64)
    for c, v in (bias or {}).items():
        if c in CI: bv[CI[c]] = v
    return float(-(ZG.double() + bv[CG] - torch.logsumexp(LSE.double() + bv, -1)).mean())


from transformers import LogitsProcessor, LogitsProcessorList


class ClassBiasProcessor(LogitsProcessor):
    def __init__(self, bias, V):
        cls = token_classes()
        if len(cls) < V: cls = np.concatenate([cls, np.full(V - len(cls), CI["special"])])
        vec = np.zeros(len(CLASSES), np.float32)
        for c, v in bias.items():
            if c in CI: vec[CI[c]] = v
        self.add = torch.as_tensor(vec[cls[:V]])
        self._d = {}

    def __call__(self, input_ids, scores):
        k = str(scores.device)
        if k not in self._d: self._d[k] = self.add.to(scores.device, scores.dtype)
        a = self._d[k]
        return scores + (a if a.shape[0] == scores.shape[1] else F.pad(a, (0, scores.shape[1] - a.shape[0])))


class RecomputeScriptMask(B.ScriptMaskProcessor):
    """SCD that recomputes the UTF-8 state from the whole prefix at every step (safe with beam search, which reorders rows)."""
    def __call__(self, input_ids, scores):
        self.state = None
        return super().__call__(input_ids, scores)


def decode(model, rows, lang, out_jsonl, eval_bs, processors=(), gen_over=None, lang_code=None, meta=None, hooks=None):
    """Like optb_lib.decode_eval, with extra logits processors, generation overrides, a forced language code and forward hooks."""
    proc = L.get_processor(); eos = proc.tokenizer.eos_token_id
    dl, ds = loader(rows, lang, eval_bs); recs = []; t_dec = 0.0
    kw = dict(L.GEN_KW); kw.update(gen_over or {})
    handles = [layer.register_forward_hook(fn) for layer, fn in (hooks or [])]
    try:
        for b in dl:
            lp = LogitsProcessorList([p() if callable(p) and not isinstance(p, LogitsProcessor) else p for p in processors]) if processors else None
            L.sync(); t0 = time.perf_counter()
            with torch.inference_mode(), L.amp():
                out = model.generate(input_features=b["input_features"].to(L.DEVICE), attention_mask=b["attention_mask"].to(L.DEVICE),
                                     language=lang_code or L.LANG_CODES[lang], task="transcribe", use_cache=True, logits_processor=lp, **kw)
            L.sync(); t_dec += time.perf_counter() - t0
            hyps = [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]; lens = L.seq_lens(out, eos)
            for i, h in enumerate(hyps): recs.append({"id": b["ids"][i], "ref": b["refs"][i], "hyp": h, "hyp_len": lens[i]})
    finally:
        for h in handles: h.remove()
    B.write_jsonl(out_jsonl, recs)
    m = L.score([r["ref"] for r in recs], [r["hyp"] for r in recs], lang)
    m.update(n=len(recs), wsr=B.wrong_script_rate(recs, lang), decode_s_per_clip=t_dec / max(1, len(recs)),
             capped_frac=float(np.mean([r["hyp_len"] >= 444 for r in recs])) if recs else float("nan"),
             empty_frac=float(np.mean([not r["hyp"] for r in recs])) if recs else float("nan"),
             mean_hyp_len=float(np.mean([r["hyp_len"] for r in recs])) if recs else float("nan"))
    if meta: m.update(meta)
    return m


# ----------------------------------------------------------------------------- T5: script direction and steering
def romanize_all(texts):
    import uroman as ur
    u = ur.Uroman()
    out = []
    for t in texts:
        r = u.romanize_string(str(t)).lower()
        r = re.sub(r"[^a-z0-9 ,.?!'-]", "", r); out.append(" ".join(r.split()))
    return out


@torch.no_grad()
def layer_means(model, rows, lang, max_clips=None):
    """Mean decoder hidden state per layer over text positions (clip-averaged): tensor (n_layers+1, d), plus per-clip means."""
    rows = rows[:max_clips] if max_clips else rows
    dl, _ = loader(rows, lang); per = []
    for b in dl:
        o = forward_logits(model, b, hidden=True)
        hs = torch.stack([h.float() for h in o.decoder_hidden_states], 1)       # (n, L+1, T, d)
        lab = b["labels"].to(L.DEVICE); valid = lab.ne(-100); valid[:, :3] = False
        w = valid.float()[:, None, :, None]
        per.append(((hs * w).sum(2) / w.sum(2).clamp_min(1)).cpu())
    per = torch.cat(per)
    return per.mean(0), per


@torch.no_grad()
def paired_shift(model, rows, lang, max_clips=None):
    """Per layer, per text position: h_adapter - h_base on the same gold prefix. Returns the position-mean shift (L+1, d) and
    all position shifts (N, L+1, d) as float16 (for projections)."""
    rows = rows[:max_clips] if max_clips else rows
    dl, _ = loader(rows, lang); shifts = []
    for b in dl:
        ha = torch.stack([h.float() for h in forward_logits(model, b, hidden=True).decoder_hidden_states], 1)
        with base_view(model):
            hb = torch.stack([h.float() for h in forward_logits(model, b, hidden=True).decoder_hidden_states], 1)
        lab = b["labels"].to(L.DEVICE); valid = lab.ne(-100); valid[:, :3] = False
        d = (ha - hb).permute(0, 2, 1, 3)[valid]                                  # (N, L+1, d)
        shifts.append(d.half().cpu())
    S = torch.cat(shifts)
    return S.float().mean(0), S


def direction_stats(S, v, n_random=20, seed=0):
    """cos(mean shift, v) and mean projection per layer, with a random-direction null."""
    g = torch.Generator().manual_seed(seed)
    mean = S.float().mean(0); out = []
    for l in range(v.shape[0]):
        vu = v[l] / v[l].norm().clamp_min(1e-9)
        cos = float(F.cosine_similarity(mean[l], vu, 0))
        proj = float((S[:, l].float() @ vu).mean())
        rnd = []
        for _ in range(n_random):
            r = torch.randn(v.shape[1], generator=g); r = r / r.norm(); rnd.append(abs(float(F.cosine_similarity(mean[l], r, 0))))
        out.append(dict(layer=l, cos=cos, proj=proj, v_norm=float(v[l].norm()), frac_of_v=proj / float(v[l].norm()),
                        shift_norm=float(mean[l].norm()), rand_cos_p95=float(np.percentile(rnd, 95))))
    return out


def steer_hook(vec):
    vec = vec.to(L.DEVICE)
    def fn(module, inp, out):
        if isinstance(out, tuple): return (out[0] + vec.to(out[0].dtype),) + tuple(out[1:])
        return out + vec.to(out.dtype)
    return fn


# ----------------------------------------------------------------------------- P0 gate with the test-id check fixed (WorldSpeech Hindi 146)
def run_p0_fixed(job, ctx, d):
    """Same re-decode gate as optb_lib.run_p0, but the test-id check compares the ids that survive ClipDataset with the packaged
    list (the package stores only the kept ids, e.g. 146 WorldSpeech Hindi clips)."""
    cfg = ctx.cfg; corpus = job["corpus"]; data = ctx.data(corpus); items = []; ok = data is not None
    try:
        if data is not None:
            for lang in STUDY:
                f = ctx.ckpt.get("testids", {}).get(f"{corpus}_{lang}")
                pkg = [str(x) for x in json.loads(Path(f).read_text())] if f else []
                mine = kept_ids(data[lang]["test"][: cfg["test_n"]], lang)
                same = mine == pkg[: len(mine)] and len(mine) == len(pkg[: cfg["test_n"]])
                items.append(dict(check="test_ids", lang=lang, same=same, n_kept=len(mine), n_pkg=len(pkg)))
                if not same and cfg["mode"] != "smoke": ok = False
            for run, stage, lang in job["items"]:
                rd = Path(ctx.ckpt["runs"][run]); model, _ = B.build_from_ckpt(rd); B.load_stage(model, rd, stage)
                p = d / "predictions" / f"p0_{run}_stage{stage}_{lang}.jsonl"
                m = B.decode_eval(model, data[lang]["test"][: cfg["test_n"]], lang, p, cfg["eval_bs"])
                ref = {str(r["id"]): r for r in B.read_jsonl(Path(ctx.ckpt["p0_refs"][run]) / f"main_stage{stage}_{lang}.jsonl")}
                new = [r for r in B.read_jsonl(p) if str(r["id"]) in ref]
                exact = float(np.mean([r["hyp"] == ref[str(r["id"])]["hyp"] for r in new])) if new else 0.0
                w_old = L.score([r["ref"] for r in new], [ref[str(r["id"])]["hyp"] for r in new], lang)["wer_norm"] if new else float("nan")
                w_new = L.score([r["ref"] for r in new], [r["hyp"] for r in new], lang)["wer_norm"] if new else float("nan")
                tol, need = (1.5, 0.7) if cfg["mode"] == "full" else (10.0, 0.5)
                good = len(new) == len(B.read_jsonl(p)) and abs(w_new - w_old) * 100 <= tol and exact >= need
                ok = ok and good
                items.append(dict(check="redecode", run=run, stage=stage, lang=lang, n=len(new), exact_match=exact, wer_stored=w_old, wer_now=w_new, ok=good))
                print(f"[p0] {run} stage{stage} {lang}: exact {exact:.2f}, WER stored {w_old:.4f} now {w_new:.4f} -> {'ok' if good else 'MISMATCH'}", flush=True)
                del model; gc.collect()
    except Exception as exc:
        ok = False; items.append(dict(check="error", error=f"{type(exc).__name__}: {exc}")); raise
    finally:
        B._gate_path(ctx, corpus).parent.mkdir(parents=True, exist_ok=True)
        B._gate_path(ctx, corpus).write_text(json.dumps({"pass": bool(ok), "items": items}, indent=1))
        print(f"[p0] {corpus}: {'PASS' if ok else 'FAIL (no jobs will run for this corpus)'}", flush=True)
    return [dict(it, job=d.name, kind="p0", corpus=corpus) for it in items]


B.run_p0 = run_p0_fixed           # optb_lib.run_infer looks the gate up by module global: the B6 re-decode jobs use the fixed gate too


# ----------------------------------------------------------------------------- job list
def run_name(corpus, method, budget="high", replay=500, seed=1, scope="all"):
    return f"{corpus}_{method}_{budget}_r{replay}_s{seed}_{scope}"


def step1_jobs(corpus, runs, mode, with_b6=False):
    have = set(runs); J = []
    J.append({"kind": "p0", "corpus": corpus, "items": [it for it in B.P0_ITEMS[corpus] if it[0] in have]})
    s1 = [run_name(corpus, m, seed=s) for s in STAGE1_SEEDS[corpus] for m in ("lora", "lokr", "clora") if run_name(corpus, m, seed=s) in have]
    r0 = [run_name(corpus, m, replay=0) for m in ("lora", "lokr", "clora") if run_name(corpus, m, replay=0) in have]
    if corpus == "fleurs":
        J.append({"kind": "s1dir", "corpus": corpus})                              # base: script vectors + pseudo-labels (T2-pl, T5)
        J.append({"kind": "s1psd", "corpus": corpus, "run": run_name(corpus, "lora")})  # T4
    J += [{"kind": "s1tf", "corpus": corpus, "run": r, "stage": 1} for r in s1]               # T1 + T3
    J += [{"kind": "s1cal", "corpus": corpus, "run": r, "stage": 1} for r in s1]              # T2
    J += [{"kind": "s1tf", "corpus": corpus, "run": r, "stage": 3} for r in r0]               # forgetting (T1)
    J += [{"kind": "s1cal", "corpus": corpus, "run": r, "stage": 3} for r in r0]              # forgetting (T2)
    if corpus == "fleurs":
        J += [{"kind": "s1steer", "corpus": corpus, "run": run_name(corpus, m, seed=1)} for m in ("lora", "lokr", "clora")]   # T5
        J += [{"kind": "s1beam", "corpus": corpus, "run": r} for r in s1]                                                      # T6, all seeds
        extra = sorted(r for r in have if r.startswith("fleurs_") and ("_low_" in r) and "_r500_s1_" in r)
        J += [{"kind": "s1tf", "corpus": corpus, "run": r, "stage": 1} for r in extra]        # scope/budget variants (T1 only)
    if with_b6:
        J += [j for j in B.infer_jobs(corpus, runs, mode) if j["kind"] != "p0"]
    if mode == "smoke":
        keep = []
        for k in ("p0", "s1dir", "s1psd", "s1tf", "s1cal", "s1steer", "s1beam"):
            c = [j for j in J if j["kind"] == k]
            if k == "s1tf": c = [j for j in c if j.get("stage") == 1][:1] + [j for j in c if j.get("stage") == 3][:1]
            keep += c[:2] if k == "s1tf" else c[:1]
        if with_b6: keep += [j for j in J if j["kind"] == "scd"][:1]
        J = keep
    return J


def job_name(job):
    k = job["kind"]
    if k.startswith("s1"):
        return f"{k}_{job.get('run') or job['corpus'] + '_base'}" + (f"_st{job['stage']}" if "stage" in job and k in ("s1tf", "s1cal") else "")
    return B.job_name(job)


S_TF, S_DEC = 0.06, B.EV_DEC          # s/clip for one teacher-forced pass (estimate), decode (measured in Option B)


def projected_h(job, cfg):
    k = job["kind"]; c = job["corpus"]; t, h = cfg["test_n"], cfg["heldout_n"]; dec = S_DEC[c]
    if k == "p0": return t * len(job["items"]) * dec * 1.1 / 3600 + 0.05
    if k == "s1dir": return (cfg["val_tf"] * 3 * S_TF + (cfg["val_tf"] + t + h + 3 * t) * dec) / 3600 + 0.05
    if k == "s1psd": return (2 * 4 * t * dec + t * dec) / 3600 + 0.03
    if k == "s1tf": return ((t + h + t) * 6 * S_TF) / 3600 + 0.03
    if k == "s1cal": return (5 * cfg["val_tf"] * S_TF + cfg["val_tf"] * dec + (4 * t + 4 * h) * dec) / 3600 + 0.03
    if k == "s1steer": return (cfg["val_tf"] * 4 * S_TF + len(cfg["steer_grid"]) * t * dec) / 3600 + 0.03
    if k == "s1beam": return (2 * t * dec * 3.0) / 3600 + 0.03
    return B.projected_infer_h(job, cfg)


# ----------------------------------------------------------------------------- job runner
def _write(d, name, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(d / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]


def _wait_gate(ctx, corpus):
    gp = B._gate_path(ctx, corpus)
    while not gp.exists():
        if time.time() > ctx.deadline: raise TimeoutError("deadline reached waiting for the P0 gate")
        time.sleep(30)
    return json.loads(gp.read_text())["pass"]


def _wait_file(p, ctx, status=None):
    while not Path(p).exists():
        if status is not None and Path(status).exists() and json.loads(Path(status).read_text()).get("state") not in ("RUNNING", "DONE"):
            raise RuntimeError(f"{status} is {json.loads(Path(status).read_text()).get('state')}: {p} will not be produced")
        if time.time() > ctx.deadline: raise TimeoutError(f"deadline reached waiting for {p}")
        time.sleep(30)


def _base_check(model, rows, lang):
    """The adapter at scale 0 must reproduce the plain base model (guards the scale switch used for every base comparison)."""
    global _BASE
    if "_BASE" not in globals() or _BASE is None: _BASE = L.load_base().to(L.DEVICE).eval()
    dl, _ = loader(rows[:4], lang, 4); b = next(iter(dl))
    with base_view(model): a = forward_logits(model, b).logits.float()
    c = forward_logits(_BASE, b).logits.float()
    act = forward_logits(model, b).logits.float()
    diff = float((a - c).abs().max()); live = float((act - c).abs().max())
    if diff > 0.25: raise RuntimeError(f"scale-0 adapter differs from the base model (max |diff| {diff:.4f})")
    if live <= 0.25: raise RuntimeError(f"adapter has no effect on the logits (max |diff| {live:.4f}): checkpoint not loaded?")
    return diff


_BASE = None


def run_job(job, ctx):
    k = job["kind"]
    if not k.startswith("s1"): return B.run_infer(job, ctx)
    name = job_name(job); d = ctx.out / "step1" / name; d.mkdir(parents=True, exist_ok=True); sp = d / "status.json"
    if sp.exists() and json.loads(sp.read_text()).get("state") == "DONE": return "DONE"
    sp.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time(); cfg = ctx.cfg; corpus = job["corpus"]; model = None
    try:
        if not _wait_gate(ctx, corpus): sp.write_text(json.dumps({"state": "SKIPPED_GATE"})); return "SKIPPED_GATE"
        data = ctx.data(corpus)
        if data is None: sp.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
        test = lambda lang: data[lang]["test"][: cfg["test_n"]]
        val = lambda lang: data[lang]["validation"][: cfg["val_tf"]]
        held = ctx.held() if corpus == "fleurs" else {}
        run = job.get("run"); rd = Path(ctx.ckpt["runs"][run]) if run else None
        if run:
            model = B.build_from_ckpt(rd)[0]
            B.load_stage(model, rd, job.get("stage", 1))
        else:
            model = L.load_base().to(L.DEVICE).eval()
        meta = dict(job=name, run=run or "base", corpus=corpus, stage=job.get("stage", 1 if run else 0))
        rows = []

        if k == "s1dir":                                        # base model: Devanagari vs romanised (Latin) Hindi activations; pseudo-labels
            hv = val("hindi"); rom = romanize_all([r["text"] for r in hv])
            mu_d, per_d = layer_means(model, hv, "hindi"); mu_l, per_l = layer_means(model, rows_with_text(hv, rom), "hindi")
            v = mu_d - mu_l
            half = len(per_d) // 2                              # split-half reliability of the direction
            v1 = per_d[:half].mean(0) - per_l[:half].mean(0); v2 = per_d[half:].mean(0) - per_l[half:].mean(0)
            rel = [float(F.cosine_similarity(v1[l], v2[l], 0)) for l in range(v.shape[0])]
            torch.save(dict(v=v, mu_deva=mu_d, mu_latn=mu_l, split_half_cos=rel, n=len(hv)), d / "script_vectors.pt")
            rows += [dict(meta, layer=l, v_norm=float(v[l].norm()), split_half_cos=rel[l]) for l in range(v.shape[0])]
            pl = decode(model, hv, "hindi", d / "predictions" / "pseudo_val_hindi.jsonl", cfg["eval_bs"], meta=dict(meta, what="pseudo_labels_val_hindi"))
            rows.append(pl)
            zs = [("hindi", test("hindi"))] + ([("marathi", held["marathi"][: cfg["heldout_n"]])] if "marathi" in held else [])
            for el, rws in zs:                                  # zero-shot reference decodes in this session
                m = decode(model, rws, el, d / "predictions" / f"zeroshot_{el}.jsonl", cfg["eval_bs"], meta=dict(meta, what="zeroshot", eval_lang=el))
                rows.append(m); print(f"[s1dir] zero-shot {el}: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f}", flush=True)
            m = decode(model, test("hindi"), "hindi", d / "predictions" / "zeroshot_beam5_hindi.jsonl", max(1, cfg["eval_bs"] // 2),
                       gen_over=dict(num_beams=5), meta=dict(meta, what="zeroshot_beam5", eval_lang="hindi", beams=5))
            rows.append(m); print(f"[s1dir] zero-shot beam5 hindi: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f}", flush=True)
            _write(d, "metrics.csv", rows)

        elif k == "s1psd":                                      # T4: Persian / Arabic audio with other language tokens
            for who in ("base", "adapter"):
                ctxm = base_view(model) if who == "base" else contextlib.nullcontext()
                with ctxm:
                    for code in (["hi", "mr", "ur", "fa"] if who == "base" else ["hi", "fa"]):
                        m = decode(model, test("persian"), "persian", d / "predictions" / f"{who}_persian_as_{code}.jsonl", cfg["eval_bs"], lang_code=code,
                                   meta=dict(meta, model=who, audio="persian", forced=code))
                        recs = B.read_jsonl(d / "predictions" / f"{who}_persian_as_{code}.jsonl")
                        tgt = {"hi": "hindi", "mr": "marathi", "ur": "urdu", "fa": "persian"}[code]
                        m["in_forced_script"] = float(np.mean([bool(r["hyp"]) and B.foreign_frac(r["hyp"], tgt) <= 0.2 for r in recs]))
                        rows.append(m); print(f"[s1psd] {who} persian audio as <|{code}|>: in-script {m['in_forced_script']:.2f}", flush=True)
                if who == "base":
                    with base_view(model):
                        m = decode(model, test("arabic"), "arabic", d / "predictions" / "base_arabic_as_hi.jsonl", cfg["eval_bs"], lang_code="hi",
                                   meta=dict(meta, model="base", audio="arabic", forced="hi"))
                        recs = B.read_jsonl(d / "predictions" / "base_arabic_as_hi.jsonl")
                        m["in_forced_script"] = float(np.mean([bool(r["hyp"]) and B.foreign_frac(r["hyp"], "hindi") <= 0.2 for r in recs])); rows.append(m)
            _write(d, "metrics.csv", rows)

        elif k == "s1tf":                                        # T1 + T3
            diff = _base_check(model, test(STUDY[0]), STUDY[0]); meta["base_check_maxdiff"] = diff
            if job["stage"] == 1:
                sets = [("hindi", test("hindi"), ("fa", "ur")), ("persian", test("persian"), ())]
                if "marathi" in held: sets.append(("marathi", held["marathi"][: cfg["heldout_n"]], ("fa",)))
            else:
                sets = [("persian", test("persian"), ()), ("arabic", test("arabic"), ()), ("hindi", test("hindi"), ())]
                if "urdu" in held: sets.append(("urdu", held["urdu"][: cfg["heldout_n"]], ("hi",)))
            for lang, rws, swaps in sets:
                if time.time() > ctx.deadline: raise TimeoutError("deadline")
                arr, pc = tf_stats(model, rws, lang, swap_codes=swaps)
                np.savez_compressed(d / f"tf_{lang}.npz", **arr); _write(d, f"tf_{lang}_clips.csv", pc)
                s = summarize_tf(arr, pc); s.update(meta, eval_lang=lang); rows.append(s)
                print(f"[s1tf] {name} {lang}: dNLL {s['d_nll']:+.3f} = script {s['d_script']:+.3f} + within {s['d_within']:+.3f}; "
                      f"dz deva {s['dz_deva']:+.2f} latn {s['dz_latn']:+.2f} arab {s['dz_arab']:+.2f}; R2 {s['r2_class']:.2f}", flush=True)
            _write(d, "metrics.csv", rows)

        elif k == "s1cal":                                       # T2
            diff = _base_check(model, test(STUDY[0]), STUDY[0]); meta["base_check_maxdiff"] = diff
            tgt_langs = ["hindi"] if job["stage"] == 1 else ["persian", "arabic"]
            pl_path = ctx.out / "step1" / f"s1dir_{corpus}_base" / "predictions" / "pseudo_val_hindi.jsonl"
            for lang in tgt_langs:
                fits = {"sup": bias_fit_stats(model, val(lang), lang)}
                if lang == "hindi":
                    if pl_path.exists():
                        pls = {str(r["id"]): r["hyp"] for r in B.read_jsonl(pl_path)}
                        vv = [r for r in val(lang) if str(r["id"]) in pls and pls[str(r["id"])] and B.foreign_frac(pls[str(r["id"])], lang) <= 0.2]
                        fits["pl"] = bias_fit_stats(model, rows_with_text(vv, [pls[str(r["id"])] for r in vv]), lang)
                    else:                                         # CV / WorldSpeech: pseudo-labels from the base model on their own validation clips
                        with base_view(model):
                            pm = decode(model, val(lang), lang, d / "predictions" / f"pseudo_val_{lang}.jsonl", cfg["eval_bs"], meta=dict(meta, what="pseudo"))
                        pls = {str(r["id"]): r["hyp"] for r in B.read_jsonl(d / "predictions" / f"pseudo_val_{lang}.jsonl")}
                        vv = [r for r in val(lang) if pls.get(str(r["id"])) and B.foreign_frac(pls[str(r["id"])], lang) <= 0.2]
                        fits["pl"] = bias_fit_stats(model, rows_with_text(vv, [pls[str(r["id"])] for r in vv]), lang)
                biases = {tag: fit_bias(*st) for tag, st in fits.items()}
                (d / f"bias_{lang}.json").write_text(json.dumps(biases, indent=1))
                st_test = bias_fit_stats(model, test(lang), lang)            # held-out teacher-forced check: how much of the gap to base is closed
                with base_view(model):
                    st_bval = bias_fit_stats(model, val(lang), lang); st_btest = bias_fit_stats(model, test(lang), lang)
                gap = []
                for tag, bias in biases.items():
                    bb = {c: v for c, v in bias.items() if not c.startswith("_")}
                    for split, st_a, st_b in (("val", fits["sup"], st_bval), ("test", st_test, st_btest)):
                        na, nb_, nbias = bias_nll(*st_a), bias_nll(*st_b), bias_nll(*st_a, bb)
                        gap.append(dict(meta, eval_lang=lang, bias=tag, split=split, nll_adapter=na, nll_base=nb_, nll_biased=nbias,
                                        gap_closed=(na - nbias) / (na - nb_) if abs(na - nb_) > 1e-6 else float("nan")))
                        print(f"[s1cal] {name} {lang} {split} bias {tag}: NLL adapter {na:.3f} base {nb_:.3f} biased {nbias:.3f} "
                              f"-> gap closed {gap[-1]['gap_closed']:.2f}", flush=True)
                _write(d, f"gap_{lang}.csv", gap)
                for tag, bias in biases.items():
                    bb = {c: v for c, v in bias.items() if not c.startswith("_")}
                    targets = [(lang, test(lang))]
                    if lang == "hindi" and "marathi" in held: targets.append(("marathi", held["marathi"][: cfg["heldout_n"]]))
                    for el, rws in targets:
                        V = len(L.get_processor().tokenizer)
                        m = decode(model, rws, el, d / "predictions" / f"bias_{tag}_{el}.jsonl", cfg["eval_bs"], processors=[ClassBiasProcessor(bb, V)],
                                   meta=dict(meta, bias=tag, fit_lang=lang, eval_lang=el, **{f"b_{c}": v for c, v in bb.items()},
                                             fit_nll_before=bias["_nll_before"], fit_nll_after=bias["_nll_after"]))
                        rows.append(m); print(f"[s1cal] {name} bias {tag} fit {lang} -> {el}: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f} "
                                              f"(b_deva {bb['deva']:+.2f}, b_latn {bb['latn']:+.2f}, b_arab {bb['arab']:+.2f})", flush=True)
                base_t = [(lang, test(lang))] + ([("marathi", held["marathi"][: cfg["heldout_n"]])] if lang == "hindi" and "marathi" in held else [])
                for el, rws in base_t:                            # plain and SCD decodes of the same clips (same session, same settings)
                    for scd in (False, True):
                        m = decode(model, rws, el, d / "predictions" / f"{'scd' if scd else 'plain'}_{el}.jsonl", cfg["eval_bs"],
                                   processors=[(lambda t=B.table(B.SCRIPT[el]): B.ScriptMaskProcessor(t))] if scd else (), meta=dict(meta, bias="scd" if scd else "none", fit_lang=lang, eval_lang=el))
                        rows.append(m); print(f"[s1cal] {name} {'SCD' if scd else 'plain'} {el}: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f}", flush=True)
            _write(d, "metrics.csv", rows)

        elif k == "s1steer":                                     # T5
            vp = ctx.out / "step1" / f"s1dir_{corpus}_base" / "script_vectors.pt"; _wait_file(vp, ctx, vp.parent / "status.json")
            V5 = torch.load(vp, map_location="cpu"); v = V5["v"]
            hv = val("hindi"); _, S = paired_shift(model, hv, "hindi")
            ds_ = direction_stats(S, v); _write(d, "direction.csv", [dict(meta, **r) for r in ds_])
            layers = get_decoder_layers(model)
            for r in ds_: print(f"[s1steer] layer {r['layer']:2d}: cos {r['cos']:+.3f} (random p95 {r['rand_cos_p95']:.3f}), shift along v {r['frac_of_v']:+.3f} of |v|", flush=True)
            g = torch.Generator().manual_seed(1)
            for (layer, c, kind) in cfg["steer_grid"]:
                nl = len(layers)                                  # hidden state l = output of decoder layer l-1; index nl is after the final norm
                l = int(np.argmin([r["frac_of_v"] for r in ds_[1:nl]]) + 1) if layer == "best" else int(layer)
                vu = v[l] / v[l].norm(); proj = ds_[l]["proj"]
                if kind == "random":
                    rr = torch.randn(v.shape[1], generator=g); vu = rr / rr.norm()
                vec = -c * proj * vu if kind == "restore" else c * v[l] if kind == "add_v" else -c * proj * vu
                m = decode(model, test("hindi"), "hindi", d / "predictions" / f"steer_L{l}_c{c:g}_{kind}.jsonl", cfg["eval_bs"],
                           hooks=[(layers[l - 1], steer_hook(vec))], meta=dict(meta, layer=l, c=c, steer=kind, vec_norm=float(vec.norm())))
                rows.append(m); print(f"[s1steer] {name} L{l} c={c:g} {kind}: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f}", flush=True)
            _write(d, "metrics.csv", rows)

        elif k == "s1beam":                                      # T6
            tab = B.table(B.SCRIPT["hindi"])
            for scd in (False, True):
                m = decode(model, test("hindi"), "hindi", d / "predictions" / f"beam5_{'scd' if scd else 'plain'}_hindi.jsonl", max(1, cfg["eval_bs"] // 2),
                           processors=[(lambda: RecomputeScriptMask(tab))] if scd else (), gen_over=dict(num_beams=5), meta=dict(meta, beams=5, scd=scd))
                rows.append(m); print(f"[s1beam] {name} beam5 scd={scd}: WER {m['wer_norm']:.3f} wrong-script {m['wsr']:.3f}", flush=True)
            _write(d, "metrics.csv", rows)
        else:
            raise ValueError(k)
        sp.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0})); return "DONE"
    except BaseException as exc:
        import traceback
        sp.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    finally:
        del model; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()