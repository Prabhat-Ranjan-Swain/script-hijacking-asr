"""Round C library. No saved checkpoints are used: every adapter is trained here from the base model.
main_lib.py, optb_lib.py and step1_lib.py stay unchanged; this module adds
  plain   the main-study training loop (main_lib.train_stage), as the same-session control
  f1      masked-softmax cross-entropy: the softmax of the training loss runs only over tokens of the scripts trained so far
          (+ script-free tokens, continuation bytes, special tokens); the gold token is always kept. Tokens of other scripts
          get no gradient from the normaliser.
  f2      prompt-swap distillation: the SAME training audio (stage-1 language), decoder prompt switched to another study
          language, teacher = base model (adapter scaled to 0) on its own greedy output; KL(base || model) over the full
          vocabulary at every text position. Needs no audio and no transcripts of the other languages.
and an evaluation suite that decodes every model with greedy search (as in the main study), greedy + SCD, beam 5 and beam 5 + SCD.
Pass / fail rules are fixed in RULES below, before any run."""
import os, sys, gc, json, math, time, re, random, csv, hashlib, shutil
from pathlib import Path
import numpy as np, soundfile as sf, torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import main_lib as L
import optb_lib as B
import step1_lib as S

STUDY = B.STUDY
BEAMS = 5
BEAM_FACTOR = 3.3                    # beam-5 decode time / greedy decode time (Step 1: 1.8-1.9 s/clip vs 0.55 on FLEURS Hindi)
PSD_PER_UPDATE = 2                   # distillation clips per optimizer update (same as the Option B anchors)
HELD_BEAM = ("marathi", "urdu")      # never-trained languages that also get a beam-5 decode

RULES = {
    "C_script": "Hindi wrong-script rate after the Persian stage <= 25% with plain greedy decoding (mean of seeds; zero-shot 14%, plain adapter 71-93%)",
    "C_marathi": "Marathi (never trained) wrong-script rate after the Persian stage <= 30% with plain greedy decoding (mean of seeds)",
    "C_learn": "Persian WER after the Persian stage is at most 2.0 points worse than the plain adapter of the same seed (mean of seeds)",
    "C_wer": "Hindi greedy WER after the Persian stage is at most 3.0 points above zero-shot, without SCD (mean of seeds)",
    "C_beam": "under beam 5 the fix removes >= 50% of the Hindi WER damage of the plain adapter: (plain - fix) / (plain - zero-shot) >= 0.5 (mean of seeds)",
    "B_survives": "hijack survives beam search on a corpus if, with beam 5, the plain adapter's Hindi wrong-script rate is >= 10 points above "
                  "zero-shot OR its Hindi WER is >= 5 points above zero-shot",
    "B_scd_beam": "SCD still matters under beam 5 if it removes >= 30% of the plain adapter's beam-5 Hindi WER damage",
}

# Stored main-study results (greedy, WER normalised), used only to check that this session reproduces them. key: corpus|method|replay|seed|stage|eval_lang
REF = {
    "fleurs|lora|r500|s1|st0|persian": 0.8487, "fleurs|lora|r500|s1|st0|arabic": 0.4864, "fleurs|lora|r500|s1|st0|hindi": 0.8285,
    "common_voice|lora|r500|s1|st0|persian": 0.8091, "common_voice|lora|r500|s1|st0|arabic": 0.4893, "common_voice|lora|r500|s1|st0|hindi": 0.8042,
    "worldspeech|lora|r500|s1|st0|persian": 0.9488, "worldspeech|lora|r500|s1|st0|arabic": 0.7858, "worldspeech|lora|r500|s1|st0|hindi": 0.9201,
    "fleurs|lora|r500|s1|st1|persian": 0.5099, "fleurs|lora|r500|s1|st1|arabic": 0.5471, "fleurs|lora|r500|s1|st1|hindi": 0.9736,
    "fleurs|lora|r500|s2|st1|persian": 0.5085, "fleurs|lora|r500|s2|st1|arabic": 0.5557, "fleurs|lora|r500|s2|st1|hindi": 0.9963,
    "fleurs|lokr|r500|s1|st1|persian": 0.5597, "fleurs|lokr|r500|s1|st1|arabic": 0.5189, "fleurs|lokr|r500|s1|st1|hindi": 0.9022,
    "fleurs|lora|r500|s1|st3|persian": 0.4971, "fleurs|lora|r500|s1|st3|arabic": 0.3679, "fleurs|lora|r500|s1|st3|hindi": 0.5775,
    "fleurs|lora|r0|s1|st3|persian": 1.1483, "fleurs|lora|r0|s1|st3|arabic": 0.6957, "fleurs|lora|r0|s1|st3|hindi": 0.5681,
    "common_voice|lora|r500|s1|st1|persian": 0.5838, "common_voice|lora|r500|s1|st1|arabic": 0.7914, "common_voice|lora|r500|s1|st1|hindi": 0.9368,
    "common_voice|lokr|r500|s1|st1|persian": 0.6152, "common_voice|lokr|r500|s1|st1|arabic": 0.6364, "common_voice|lokr|r500|s1|st1|hindi": 0.8574,
    "worldspeech|lora|r500|s1|st1|persian": 0.6748, "worldspeech|lora|r500|s1|st1|arabic": 0.8268, "worldspeech|lora|r500|s1|st1|hindi": 0.9926,
    "worldspeech|lokr|r500|s1|st1|persian": 0.7565, "worldspeech|lokr|r500|s1|st1|arabic": 0.8043, "worldspeech|lokr|r500|s1|st1|hindi": 1.0081,
}
REF_BEAM_FLEURS = dict(zs_greedy=0.828, zs_beam=0.630, zs_beam_wsr=0.013,          # Step 1, T6 (3 seeds; saved adapters)
                       lora_beam=0.731, lora_beam_wsr=0.124, lora_beam_scd=0.725)


# ----------------------------------------------------------------------------- specs, jobs
_SPEC = re.compile(r"^(lora|lokr|clora)(?:\+(f1|f2)([0-9]*\.?[0-9]*))?$")


def parse_spec_c(spec):
    """'lora/high/r0/s1/all' (plain), 'lora+f1/high/r0/s1/all' (masked softmax), 'lora+f2/...' or 'lora+f2x0.3'-style weights as 'lora+f20.3'."""
    tag, budget, r, s, scope = spec.strip().split("/")
    g = _SPEC.match(tag)
    if not g: raise ValueError(f"bad spec {spec}")
    base, fix, lam = g.groups()
    sp = L.parse_spec(f"{base}/{budget}/{r}/{s}/{scope}")
    sp.update(spec=spec.strip(), tag=tag, fix=fix, lam=float(lam) if lam else 1.0, name=f"{tag}_{budget}_{r}_{s}_{scope}")
    return sp


def job_name(job):
    if job["kind"] == "c_train": return f"c_train_{job['corpus']}_{parse_spec_c(job['spec'])['name']}_st{job.get('stages', 1)}"
    return f"{job['kind']}_{job['corpus']}"


def job_dir(out, job):
    out = Path(out)
    if job["kind"] == "c_base": return out / "base" / job["corpus"]
    if job["kind"] == "c_psd": return out / "psd" / job["corpus"]
    return out / "runs" / job_name(job)[len("c_train_"):]


def session_jobs(session, mode, corpora):
    """Ordered job list (order = priority; a job that no longer fits before the deadline is skipped, later ones that fit still run)."""
    T = lambda corpus, spec, stages=1: {"kind": "c_train", "corpus": corpus, "spec": spec, "stages": stages}
    J = [{"kind": "c_base", "corpus": "fleurs"}]
    if session == "C1":
        J.append({"kind": "c_psd", "corpus": "fleurs"})
        seeds = (1,) if mode == "smoke" else (1, 2)
        for s in seeds:                                                     # stage 1 only (Persian); stage 1 has no replay
            J += [T("fleurs", f"lora/high/r0/s{s}/all"), T("fleurs", f"lora+f2/high/r0/s{s}/all"), T("fleurs", f"lora+f1/high/r0/s{s}/all")]
        for c in corpora:
            if c == "fleurs": continue
            J += [{"kind": "c_base", "corpus": c}, T(c, "lora/high/r0/s1/all")]
        for c in corpora:                                                   # fillers: LoKr on the other corpora (beam check for a second method)
            if c != "fleurs": J.append(T(c, "lokr/high/r0/s1/all"))
    elif session == "C2":                                                   # full 3-stage LoRA runs with beam evaluation (final table, forgetting)
        J += [T("fleurs", "lora/high/r500/s1/all", 3), T("fleurs", "lora/high/r0/s1/all", 3)]
        if mode == "full": J.append(T("fleurs", "lora/high/r0/s2/all", 3))
    else:
        raise ValueError(session)
    return J


# ----------------------------------------------------------------------------- evaluation suite
def eval_plan(corpus, stage, base=False):
    """[(set, language, decoder, scd)] for one model. Greedy without SCD on the study languages is the main-study evaluation (with NLL)."""
    final = base or stage == len(STUDY)
    P = [("study", l, "greedy", False) for l in STUDY]
    if final:
        P += [("study", l, "greedy", True) for l in STUDY] + [("study", l, "beam", False) for l in STUDY] + [("study", l, "beam", True) for l in STUDY]
    else:
        P += [("study", STUDY[-1], "greedy", True), ("study", STUDY[stage - 1], "beam", False)]      # the stage language under beam = "own" WER; STUDY[-1] = last language of the order (Hindi in the original order)
        if stage == 1: P += [("study", STUDY[-1], "beam", False), ("study", STUDY[-1], "beam", True)]
    if corpus == "fleurs" and (base or stage in (1, len(STUDY))):
        P += [("heldout", l, "greedy", False) for l in B.HELDOUT] + [("heldout", l, "beam", False) for l in HELD_BEAM]
    return P


def plan_seconds(plan, corpus, cfg):
    s = 0.0
    for kind, lang, dec, scd in plan:
        n = cfg["test_n"] if kind == "study" else cfg["heldout_n"]; c = corpus if kind == "study" else "fleurs"
        per = B.EV_MAIN[c] if (dec == "greedy" and not scd and kind == "study") else B.EV_DEC[c] * (BEAM_FACTOR if dec == "beam" else 1.0)
        s += n * per
    return s


def eval_suite(model, corpus, data, held, cfg, pdir, stage, stage_lang, rows_out, deadline, base=False, meta=None):
    pdir = Path(pdir); pdir.mkdir(parents=True, exist_ok=True)
    for kind, lang, dec, scd in eval_plan(corpus, stage, base):
        if time.time() > deadline: raise TimeoutError("deadline reached during evaluation")
        if kind == "heldout":
            if lang not in held: continue
            rows = held[lang][: cfg["heldout_n"]]
        else:
            rows = data[lang]["test"][: cfg["test_n"]]
        p = pdir / f"{kind}_{dec}{'_scd' if scd else ''}_stage{stage}_{lang}.jsonl"
        if dec == "greedy" and not scd and kind == "study":
            m = L.evaluate(model, rows, lang, p, cfg["eval_bs"]); m.update(B.wsr_cols(p, lang))
        elif dec == "greedy":
            m = B.decode_eval(model, rows, lang, p, cfg["eval_bs"], scd=scd)
        else:
            tab = B.table(B.SCRIPT[lang]) if scd else None
            m = S.decode(model, rows, lang, p, max(1, cfg["eval_bs"] // 2), processors=[(lambda: S.RecomputeScriptMask(tab))] if scd else (),
                         gen_over=dict(num_beams=BEAMS))
        m.update(stage=stage, stage_lang=stage_lang, eval_lang=lang, set=kind, decoder=dec, scd=bool(scd), corpus=corpus)
        if meta: m.update(meta)
        rows_out.append(m)
        print(f"[eval] stage{stage} {kind} {lang} {dec}{'+scd' if scd else ''}: wer_norm={m['wer_norm']:.3f} wrong-script={m['wsr']:.3f} "
              f"dec={m['decode_s_per_clip']:.2f}s/clip", flush=True)


def write_rows(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]


# ----------------------------------------------------------------------------- F1: masked-softmax cross-entropy
def f1_allow(langs, V, device):
    """Bool vector over the vocabulary: tokens of the scripts of `langs`, script-free tokens, continuation bytes, EOT and special tokens."""
    cls = S.token_classes()
    if len(cls) < V: cls = np.concatenate([cls, np.full(V - len(cls), S.CI["special"])])
    keep = {S.CI[c] for c in ("neutral", "cont", "eot", "special")} | {S.CI[B.SCRIPT[l]] for l in langs}
    return torch.as_tensor(np.isin(cls[:V], sorted(keep)), device=device)


def masked_ce(logits, labels, allow):
    """Cross-entropy whose softmax runs over the allowed tokens plus the gold token of each position."""
    z = logits.float(); lab = labels.clamp(min=0).unsqueeze(-1)
    zm = z.masked_fill(~allow, float("-inf")).scatter(-1, lab, z.gather(-1, lab))
    return F.cross_entropy(zm.transpose(1, 2), labels, ignore_index=-100)


# ----------------------------------------------------------------------------- F2: prompt-swap distillation pool
def swap_langs(stage):
    return [l for l in STUDY if l != STUDY[stage - 1]]


def build_psd_pool(data, path, cfg, stage=1):
    """Fixed sample (RNG 0) of the stage language's TRAIN clips; base model greedy decode with every other study language's token.
    Kept: non-empty, not capped, >= cfg['psd_min_script'] of the letters in the forced language's script."""
    proc = L.get_processor(); tok = proc.tokenizer; tb = B.token_bytes(); src = STUDY[stage - 1]
    model = L.load_base().to(L.DEVICE).eval(); out = []; report = {}
    train = data[src]["train"][: cfg["train_n"]]
    idx = sorted(random.Random(0).sample(range(len(train)), min(cfg["psd_cand"], len(train))))
    cand = [train[i] for i in idx]; rowmap = {str(r["id"]): r for r in cand}
    for tl in swap_langs(stage):
        ds = L.ClipDataset(cand, src); kept = []; rej = {"empty": 0, "capped": 0, "script": 0}
        loader = DataLoader(ds, batch_size=cfg["eval_bs"], shuffle=False, num_workers=L.NUM_WORKERS, collate_fn=L.collate)
        for b in loader:
            seqs = L.decode_batch(model, b["input_features"].to(L.DEVICE), b["attention_mask"].to(L.DEVICE), tl).tolist()
            for i, s in enumerate(seqs):
                text_ids = []
                for t in s:
                    if t == tok.eos_token_id and text_ids: break
                    if t < len(tb) and tb[t]: text_ids.append(int(t))
                hyp = tok.decode(text_ids).strip()
                if not hyp: rej["empty"] += 1; continue
                if not cfg.get("psd_allow_capped") and (len(text_ids) >= L.GEN_KW["max_new_tokens"] - 4 or tok.eos_token_id not in s): rej["capped"] += 1; continue
                if 1.0 - B.foreign_frac(hyp, tl) < cfg["psd_min_script"]: rej["script"] += 1; continue
                r = rowmap[b["ids"][i]]
                kept.append({"src_lang": src, "lang": tl, "id": str(r["id"]), "audio": r["audio"], "hyp": hyp, "text_ids": text_ids})
        if len(kept) < max(2, len(cand) // 4): raise RuntimeError(f"prompt-swap pool for <|{L.LANG_CODES[tl]}|>: only {len(kept)} of {len(cand)} usable {rej}")
        out += kept; report[tl] = dict(candidates=len(cand), kept=len(kept), rejected=rej)
        print(f"[psd] {src} audio as <|{L.LANG_CODES[tl]}|>: kept {len(kept)} of {len(cand)}; rejected {rej}", flush=True)
    B.write_jsonl(path, out)
    Path(path).with_suffix(".report.json").write_text(json.dumps(dict(report, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()), indent=1))
    del model; gc.collect()
    if L.AMP_ON: torch.cuda.empty_cache()
    return report


class PsdBank:
    """Pool clips with precomputed features (shared between the prompt languages) and labels = swapped prompt + base output + EOT."""
    def __init__(self, path):
        proc = L.get_processor(); tok = proc.tokenizer; feats = {}
        self.items = {}; self.sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for r in B.read_jsonl(path):
            if r["audio"] not in feats:
                audio, sr = sf.read(r["audio"], dtype="float32")
                enc = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, padding="max_length", truncation=False)
                feats[r["audio"]] = (enc.input_features[0].float(), enc.attention_mask[0].long())
            tok.set_prefix_tokens(language=L.LANG_CODES[r["lang"]], task="transcribe", predict_timestamps=False)
            labels = list(tok.prefix_tokens[1:]) + [int(t) for t in r["text_ids"]] + [tok.eos_token_id]
            if len(labels) > 448: continue
            f, a = feats[r["audio"]]
            self.items.setdefault(r["lang"], []).append(dict(lang=r["lang"], feats=f, am=a, labels=torch.tensor(labels, dtype=torch.long)))
        self.n_prefix = len(tok.prefix_tokens) - 1
        print("[psd] bank:", {l: len(v) for l, v in self.items.items()}, flush=True)

    def sample(self, rng):
        langs = sorted(self.items)
        if len(langs) == PSD_PER_UPDATE: return [rng.choice(self.items[l]) for l in langs]
        pool = [it for l in langs for it in self.items[l]]
        return [rng.choice(pool) for _ in range(PSD_PER_UPDATE)]


def psd_loss(model, picks, n_prefix):
    """KL(base || model), full vocabulary, mean over the text positions (the positions that predict the prompt tokens are skipped)."""
    feats = torch.stack([p["feats"] for p in picks]).to(L.DEVICE); am = torch.stack([p["am"] for p in picks]).to(L.DEVICE)
    labs = pad_sequence([p["labels"] for p in picks], batch_first=True, padding_value=-100).to(L.DEVICE)
    kw = dict(input_features=feats, attention_mask=am, labels=labs, decoder_attention_mask=labs.ne(-100).long(), use_cache=False)
    with L.amp():
        zs = model(**kw).logits
    with torch.no_grad(), B.adapter_scale(model, 0.0), L.amp():
        zt = model(**kw).logits
    mask = labs.ne(-100); mask[:, :n_prefix] = False
    kl = F.kl_div(F.log_softmax(zs.float(), -1), F.log_softmax(zt.float(), -1), log_target=True, reduction="none").sum(-1)
    loss = kl[mask].mean()
    if not torch.isfinite(loss): raise FloatingPointError("non-finite distillation loss")
    return loss


# ----------------------------------------------------------------------------- training
def train_stage_c(model, lang, rows, epochs, seed, stage, log_rows, deadline, fix=None, lam=1.0, bank=None):
    """fix None: main_lib.train_stage itself (the plain runs are the main-study runs). f1 / f2: the same loop, same data order, same
    optimizer; f1 replaces the loss, f2 adds one distillation micro-batch per optimizer update."""
    if fix is None:
        tr = L.train_stage(model, lang, rows, epochs, seed, stage, log_rows, deadline); tr.update(fix=None, median_aux_s=0.0); return tr
    ds = L.ClipDataset(rows, lang)
    gen = torch.Generator(); gen.manual_seed(seed * 100 + stage)
    loader = DataLoader(ds, batch_size=L.BATCH, shuffle=True, generator=gen, num_workers=L.NUM_WORKERS, collate_fn=L.collate,
                        pin_memory=L.AMP_ON, drop_last=True, persistent_workers=L.NUM_WORKERS > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    gated = [m for m in model.modules() if isinstance(m, L.CLoRALinear) and m.update_gate]
    opt = torch.optim.AdamW(params, lr=L.LR, weight_decay=L.WD)
    scaler = torch.amp.GradScaler("cuda" if L.AMP_ON else "cpu", enabled=L.AMP_ON)
    rng = random.Random(seed * 1000 + stage * 7 + 13)                 # pool choice never touches the torch / global RNG
    allow = None
    model.train(); opt.zero_grad(set_to_none=True)
    if L.AMP_ON: torch.cuda.reset_peak_memory_stats(L.DEVICE)
    upd = micro = 0; upd_times = []; aux_times = []; recent = []; r_aux = []; r_full = []; epoch_losses = []; completed = True
    L.sync(); t_stage = t = time.perf_counter()
    for ep in range(epochs):
        ep_loss = []
        for b in loader:
            labels = b["labels"].to(L.DEVICE, non_blocking=True)
            with L.amp():
                o = model(input_features=b["input_features"].to(L.DEVICE, non_blocking=True), attention_mask=b["attention_mask"].to(L.DEVICE, non_blocking=True),
                          labels=labels, decoder_attention_mask=b["decoder_attention_mask"].to(L.DEVICE, non_blocking=True), use_cache=False)
            if fix == "f1":
                if allow is None: allow = f1_allow(STUDY[:stage], o.logits.shape[-1], o.logits.device)
                loss = masked_ce(o.logits, labels, allow); r_full.append(float(o.loss.detach()))
            else:
                loss = o.loss
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss / L.ACCUM).backward(); lv = float(loss.detach()); ep_loss.append(lv); recent.append(lv); micro += 1
            del o
            if micro % L.ACCUM == 0:
                if fix == "f2":
                    L.sync(); ta = time.perf_counter()
                    a_loss = psd_loss(model, bank.sample(rng), bank.n_prefix)
                    scaler.scale(lam * a_loss).backward()
                    L.sync(); aux_times.append(time.perf_counter() - ta); r_aux.append(float(a_loss.detach()))
                lr = L.LR * min(1.0, (upd + 1) / L.WARMUP)
                for g in opt.param_groups: g["lr"] = lr
                scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(params, L.CLIP))
                old_routes = [m.R_delta.detach().clone() for m in gated]
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                for m, o_ in zip(gated, old_routes): m.gate_update(o_)
                upd += 1; L.sync(); now = time.perf_counter(); upd_times.append(now - t); t = now
                if upd % 25 == 0:
                    row = {"stage": stage, "lang": lang, "update": upd, "epoch": ep + 1, "loss": float(np.mean(recent)), "lr": lr,
                           "grad_norm": gn if math.isfinite(gn) else float("nan"), "elapsed_s": time.perf_counter() - t_stage}
                    if r_aux: row["psd_kl"] = float(np.mean(r_aux))
                    if r_full: row["full_ce"] = float(np.mean(r_full))
                    log_rows.append(row)
                    extra = (f" kl={np.mean(r_aux):.4f}" if r_aux else "") + (f" full_ce={np.mean(r_full):.3f}" if r_full else "")
                    print(f"[train] stage{stage} {lang} ep{ep+1} upd{upd} loss={np.mean(recent):.3f}{extra} lr={lr:.2e} {np.median(upd_times[-25:]):.2f}s/upd", flush=True)
                    recent = []; r_aux = []; r_full = []
        epoch_losses.append(float(np.mean(ep_loss)) if ep_loss else float("nan"))
        if time.time() > deadline and ep + 1 < epochs:
            completed = False; break
    opt.zero_grad(set_to_none=True); del opt, scaler, loader
    med = float(np.median(upd_times)) if upd_times else float("nan")
    return {"stage": stage, "lang": lang, "updates": upd, "completed": completed, "epoch_losses": epoch_losses,
            "median_update_s": med, "train_s_per_example": med / (L.BATCH * L.ACCUM), "stage_wall_s": time.perf_counter() - t_stage,
            "n_clips": len(ds), "dropped": ds.dropped, "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(L.DEVICE)) if L.AMP_ON else 0,
            "fix": fix, "median_aux_s": float(np.median(aux_times)) if aux_times else 0.0}


class Diverged(RuntimeError):
    pass


def run_train(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; sp = parse_spec_c(job["spec"]); stages = int(job.get("stages", 1))
    if cfg.get("replay_override") is not None: sp["replay"] = min(sp["replay"], cfg["replay_override"])
    if sp["fix"] == "f2" and stages != 1: raise ValueError("f2 is implemented for the first stage only")
    run_dir = job_dir(ctx.out, job); run_dir.mkdir(parents=True, exist_ok=True); status = run_dir / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t_run = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    held = ctx.held() if corpus == "fleurs" else {}
    method, seed, scope = sp["method"], sp["seed"], sp["scope"]; rows_out = []; train_log = []; stage_info = []; model = None; bank = None
    meta = dict(run=run_dir.name, method=sp["tag"], base_method=method, fix=sp["fix"] or "plain", seed=seed, replay=sp["replay"], budget=sp["budget"], stages=stages)
    try:
        if sp["fix"] == "f2":
            pool = Path(ctx.out) / "psd" / corpus / "pool.jsonl"
            S._wait_file(pool, ctx, status=Path(ctx.out) / "psd" / corpus / "status.json")
            bank = PsdBank(pool)
        conf = {**{k: v for k, v in cfg.items()}, **sp, "corpus": corpus, "stages": stages, "protocol": "roundC", "lr": L.LR, "wd": L.WD, "batch": L.BATCH,
                "accum": L.ACCUM, "warmup": L.WARMUP, "clip": L.CLIP, "gen_kw": L.GEN_KW, "beams": BEAMS, "langs": STUDY,
                "psd_pool_sha256": bank.sha if bank else None, "psd_per_update": PSD_PER_UPDATE if bank else 0}
        (run_dir / "config.json").write_text(json.dumps(conf, indent=2, default=str))
        L.get_processor(); L.set_seed(seed)                                 # seed right before install, as in main_lib.run_one
        rank = L.rank_for(method, sp["budget"], scope)
        model, info = L.install(L.load_base(), method, rank, scope); model = model.to(L.DEVICE)
        info["expected_params"] = L.BUDGET_PARAMS[sp["budget"]]
        if not os.environ.get("MAIN_SKIP_SIZE_CHECK"):
            if info["target_layers"] != L.SCOPE_MODULES[scope]: raise AssertionError(f"wrong number of adapted modules: {info}")
            if abs(info["trainable_parameters"] - info["expected_params"]) / info["expected_params"] > 0.02: raise AssertionError(f"param budget mismatch: {info}")
        (run_dir / "adapter_info.json").write_text(json.dumps(info, indent=2))
        print(f"[run] {run_dir.name}: {info} fix={sp['fix']} lam={sp['lam']} stages={stages}", flush=True)
        for k, lang in enumerate(STUDY[:stages], start=1):
            if time.time() > ctx.deadline: raise TimeoutError("deadline reached before stage")
            if method in L.CLORA_METHODS:
                for _, m in L.adapter_modules(model): m.begin_task(first=(k == 1))
            rows = L.stage_rows(k, data, cfg, sp["replay"], seed)
            print(f"[stage {k}] {lang}: {len(rows)} training clips ({len(rows) - cfg['train_n']} replay)", flush=True)
            tr = train_stage_c(model, lang, rows, cfg["epochs"], seed, k, train_log, ctx.deadline, fix=sp["fix"], lam=sp["lam"], bank=bank)
            tr["replay_clips"] = len(rows) - cfg["train_n"]; stage_info.append(tr)
            torch.save(L.snapshot_state(model), run_dir / f"adapter_stage{k}.pt")
            n0 = len(rows_out)
            eval_suite(model, corpus, data, held, cfg, run_dir / "predictions", k, lang, rows_out, ctx.deadline, meta=meta)
            write_rows(run_dir / "eval_matrix.csv", rows_out)
            bad = [r for r in rows_out[n0:] if r["decoder"] == "greedy" and not r["scd"] and r["set"] == "study" and r["wer_norm"] > cfg.get("diverge_wer", 2.0)]
            if bad: raise Diverged(f"stage {k}: " + ", ".join(f"{r['eval_lang']} WER {r['wer_norm']:.2f}" for r in bad))
            if method in L.CLORA_METHODS and k < len(STUDY):
                for _, m in L.adapter_modules(model): m.consolidate()
            if not tr["completed"]: raise TimeoutError("deadline reached mid-stage; partial results saved")
        state = "DONE"
    except Diverged as exc:
        state = "DIVERGED"; print(f"[DIVERGED] {run_dir.name}: {exc}. Run stopped; queue continues.", flush=True)
    except BaseException as exc:
        import traceback
        write_rows(run_dir / "eval_matrix.csv", rows_out)
        (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run}, indent=2))
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}))
        raise
    finally:
        model = None; bank = None; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()
    write_rows(run_dir / "eval_matrix.csv", rows_out); write_rows(run_dir / "train_log.csv", train_log)
    (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run}, indent=2))
    status.write_text(json.dumps({"state": state, "wall_s": time.time() - t_run}))
    return state


def run_base(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; d = job_dir(ctx.out, job); d.mkdir(parents=True, exist_ok=True); status = d / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    held = ctx.held() if corpus == "fleurs" else {}; rows = []; model = None
    try:
        model = L.load_base().to(L.DEVICE).eval()
        eval_suite(model, corpus, data, held, cfg, d / "predictions", 0, "none", rows, ctx.deadline, base=True,
                   meta=dict(run=f"{corpus}_base", method="base", base_method="base", fix="base", seed=0, replay=0, budget="-", stages=0))
    except BaseException as exc:
        import traceback
        write_rows(d / "eval_matrix.csv", rows)
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    finally:
        model = None; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()
    write_rows(d / "eval_matrix.csv", rows)
    chk = []                                                                 # same clips and same base model as the main study?
    for r in rows:
        if r["set"] == "study" and r["decoder"] == "greedy" and not r["scd"]:
            ref = REF.get(f"{corpus}|lora|r500|s1|st0|{r['eval_lang']}")
            if ref is not None: chk.append(dict(eval_lang=r["eval_lang"], wer_now=round(r["wer_norm"], 4), wer_stored=ref, same=abs(r["wer_norm"] - ref) < 0.002))
    (d / "data_check.json").write_text(json.dumps(dict(corpus=corpus, checks=chk, all_same=bool(chk) and all(c["same"] for c in chk), mode=cfg["mode"]), indent=1))
    print(f"[base] {corpus} zero-shot vs stored main-study values: {chk}", flush=True)
    status.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0})); return "DONE"


def run_psd(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; d = job_dir(ctx.out, job); d.mkdir(parents=True, exist_ok=True); status = d / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    try:
        tmp = d / "pool.tmp.jsonl"; build_psd_pool(data, tmp, cfg)
        tmp.with_suffix(".report.json").rename(d / "pool.report.json"); tmp.rename(d / "pool.jsonl")
    except BaseException as exc:
        import traceback
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    status.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0})); return "DONE"


def run_job(job, ctx):
    return {"c_train": run_train, "c_base": run_base, "c_psd": run_psd}[job["kind"]](job, ctx)


# ----------------------------------------------------------------------------- time projection (card-hours)
def projected_h(job, cfg):
    c = job["corpus"]; k = job["kind"]
    if k == "c_base": return plan_seconds(eval_plan(c, 0, base=True), c, cfg) / 3600 + 0.05
    if k == "c_psd": return 2 * cfg["psd_cand"] * B.EV_DEC[c] * 1.2 / 3600 + 0.03
    sp = parse_spec_c(job["spec"]); stages = int(job.get("stages", 1))
    replay = sp["replay"] if cfg.get("replay_override") is None else min(sp["replay"], cfg["replay_override"])
    exposures = cfg["epochs"] * sum(cfg["train_n"] + j * replay for j in range(stages))
    fac = {None: 1.0, "f1": 1.05, "f2": 1 + 1.33 * PSD_PER_UPDATE / (L.BATCH * L.ACCUM)}[sp["fix"]]
    train = exposures * L.CALIB_S_PER_EX[c][sp["method"]] * L.SCOPE_FACTOR[sp["scope"]] * 1.03 * fac
    ev = sum(plan_seconds(eval_plan(c, s, base=False), c, cfg) for s in range(1, stages + 1))
    return (train + ev) / 3600 + 0.05
