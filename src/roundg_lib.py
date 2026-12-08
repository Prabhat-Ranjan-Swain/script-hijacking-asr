"""Round G library (27 Nov 2026). Strengthens the claims of Rounds C-F; every adapter is trained here from the base model.
main_lib, optb_lib, step1_lib, roundc_lib and roundd_lib are unchanged. This module patches roundd_lib.parse_spec_d (new spec kinds) and
provides its own run_train; plain, f2 and lwf jobs go through exactly the Round E code path.

New spec kinds
  'lora+ewc<lam>'   Elastic Weight Consolidation (online, diagonal empirical Fisher). After each stage the Fisher of the adapter parameters
                    is estimated on EWC_FISHER_N training clips of the language just learned (that stage's own data, RNG 0) and added to the
                    running Fisher; the anchor is the adapter after that stage. Penalty in later stages, once per optimizer update:
                    (lam / 2) * sum_i Fhat_i * (theta_i - anchor_i)^2 with Fhat = running Fisher / its mean (so lam is scale-free).
                    No audio of earlier languages is kept after a stage ends.
  'lora+wa'         Weight averaging (Vander Eeckt & Van hamme 2023): after stage k >= 2 the adapter is set to ((k-1)/k) * previous + (1/k) * adapted,
                    in adapter-parameter space (the previous model is the one the stage started from). Stage 1 is not averaged (no earlier task
                    was learned; averaging with the base model would only halve the Persian adapter).
  'lora+f2@hi,ar,ur,mr,en'
                    f2 with prompts beyond the study languages. Stage 1 then builds its own pool with a frozen copy of the fresh model
                    (= base model, the LoRA update is zero at start) instead of the shared Round C pool. Two distillation clips per update as always,
                    drawn from the union of the prompts' pools.
Validation decode: runs with ewc / wa get a greedy decode of EWC_VAL_N validation clips per study language after the last stage
(rows with set = 'validation'), so the EWC strength is chosen without looking at the test set.
"""
import os, json, time, gc, math, random, re
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
import main_lib as L
import optb_lib as B
import step1_lib as S
import roundc_lib as C
import roundd_lib as D

STUDY = D.STUDY
EWC_FISHER_N = 200          # clips of the language just learned, for its Fisher (same sample rule as the f2 pool: RNG 0)
EWC_VAL_N = 100             # validation clips per study language for choosing the EWC strength
EWC_LAMBDAS = (0.03, 0.3, 3.0)   # sweep in G1 / G2 (seed 1). H1 runs the best one; set EWC_BEST in the notebook.
MULTI = "hi,ar,ur,mr,en"    # five protected prompts (Bengali left out: the base model writes it in the wrong script 99% of the time)

RULES = {
    "G_baseline": "PSD (lora+f2, replay 0) average final beam-5 WER at least 3.0 points better than the best of EWC and weight averaging (replay 0), mean of seeds 1-3, and better on every seed",
    "G_corpus": "Common Voice and WorldSpeech: PSD (replay 0) average final beam-5 WER within 3.0 points of plain replay-500, on every seed",
    "G_lokr": "LoKr: PSD (replay 0) average final beam-5 WER within 3.0 points of LoKr plain replay-500, on every seed",
    "G_multi": "five prompts (hi, ar, ur, mr, en) after the Persian stage: Hindi wrong-script rate <= 25% AND Persian greedy WER at most 2.0 points worse than two-prompt PSD (mean of seeds); report Urdu / Marathi / English held-out wrong-script rate and WER against two-prompt PSD",
    "G_swap3": "same-prompt control seed 3: final beam-5 WER of Persian and Arabic at least 3.0 points worse than PSD seed 3 (E_swap on a third seed)",
    "G_ewc_choice": "EWC strength = lowest mean validation greedy WER over the three languages after stage 3 (seed 1); if it is the smallest or largest value tried, say so (the optimum may lie outside the range)",
}

# ----------------------------------------------------------------------------- specs
_SPEC_G = re.compile(r"^(lora|lokr|clora)(\+(f2|lwf|ewc|wa)([0-9]*\.?[0-9]*)(?:@([a-z,]+))?)?$")
_orig_parse = D.parse_spec_d


def parse_spec_g(spec):
    tag = spec.strip().split("/")[0]
    g = _SPEC_G.match(tag)
    if not g: raise ValueError(f"bad spec {spec}")
    base, plus, kind, lam, only = g.groups()
    if kind in (None, "f2", "lwf"):
        sp = _orig_parse(spec); sp["reg"] = None; return sp
    if only: raise ValueError(f"bad spec {spec}: {kind} takes no prompt list")
    if base not in ("lora", "lokr"): raise ValueError(f"{kind} is set up for LoRA / LoKr only")
    _, budget, r, s, scope = spec.strip().split("/")
    sp = L.parse_spec(f"{base}/{budget}/{r}/{s}/{scope}")
    if kind == "ewc" and not lam: raise ValueError(f"bad spec {spec}: ewc needs a strength, e.g. lora+ewc1")
    sp.update(spec=spec.strip(), tag=tag, fix=None, own=False, variant=tag.split("+", 1)[1], lam=float(lam) if lam else 1.0, swap=None, reg=kind,
              name=f"{tag}_{budget}_{r}_{s}_{scope}")
    return sp


D.parse_spec_d = parse_spec_g          # roundd_lib.job_name / job_dir / projected_h look the name up at call time
job_name, job_dir = D.job_name, D.job_dir


def projected_h(job, cfg):
    h = D.projected_h(job, cfg)
    if job["kind"] != "d_train": return h
    sp = parse_spec_g(job["spec"]); stages = int(job.get("stages", 1)); c = job["corpus"]
    if sp["reg"] == "ewc": h += (stages - 1) * cfg.get("ewc_fisher_n", EWC_FISHER_N) * 0.6 / 3600 + 3 * cfg.get("ewc_val_n", EWC_VAL_N) * B.EV_DEC[c] / 3600
    if sp["reg"] == "wa": h += 3 * cfg.get("ewc_val_n", EWC_VAL_N) * B.EV_DEC[c] / 3600
    if sp["fix"] == "f2" and not sp["own"] and _own_stage1_pool(sp):       # stage-1 pool built by this run
        h += len(_want(sp, 1)) * cfg["psd_cand"] * B.EV_DEC[c] * 1.2 / 3600
    return h


def _want(sp, k):
    lang = STUDY[k - 1]
    return [lang] if sp["own"] else [l for l in (sp["swap"] or STUDY) if l != lang]


def _own_stage1_pool(sp):
    return bool(set(_want(sp, 1)) - set(C.swap_langs(1)))


# ----------------------------------------------------------------------------- EWC
def fisher_diag(model, rows, lang, n, seed=0):
    """Diagonal empirical Fisher of the trainable parameters: mean over n clips of (d CE / d theta)^2, one clip per backward, fp32, eval mode."""
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    ds = L.ClipDataset([rows[i] for i in idx], lang)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=L.NUM_WORKERS, collate_fn=L.collate)
    fis = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in params.items()}
    was = model.training; model.eval(); cnt = 0
    for b in loader:
        model.zero_grad(set_to_none=True)
        loss = model(input_features=b["input_features"].to(L.DEVICE), attention_mask=b["attention_mask"].to(L.DEVICE), labels=b["labels"].to(L.DEVICE),
                     decoder_attention_mask=b["decoder_attention_mask"].to(L.DEVICE), use_cache=False).loss
        if not torch.isfinite(loss): continue
        loss.backward(); cnt += 1
        for k, p in params.items():
            if p.grad is not None: fis[k] += p.grad.detach().float() ** 2
    model.zero_grad(set_to_none=True); model.train(was)
    if not cnt: raise FloatingPointError("Fisher: no finite loss")
    return {k: v / cnt for k, v in fis.items()}, cnt


class EWC:
    def __init__(self, lam):
        self.lam = lam; self.F = None; self.anchor = None; self.norm = None; self.last = float("nan")

    def add(self, model, fis):
        self.F = fis if self.F is None else {k: self.F[k] + fis[k] for k in self.F}
        m = float(torch.cat([v.flatten() for v in self.F.values()]).mean())
        self.norm = {k: (v / m).detach() for k, v in self.F.items()}
        self.anchor = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
        return m

    def penalty(self, model):
        tot = None
        for k, p in model.named_parameters():
            if k in self.anchor:
                t = (self.norm[k] * (p.float() - self.anchor[k].float()) ** 2).sum()
                tot = t if tot is None else tot + t
        loss = 0.5 * self.lam * tot
        self.last = float(loss.detach())
        return loss


# ----------------------------------------------------------------------------- training loop with an optional penalty
def train_stage_g(model, lang, rows, epochs, seed, stage, log_rows, deadline, lam=1.0, bank=None, penalty=None):
    """roundc_lib.train_stage_c with fix='f2' (same data order, optimizer, RNG use), plus an optional penalty added once per optimizer update.
    With bank None and penalty None this is the plain loop (Round C checked that the f2 loop with lambda 0 reproduces main_lib.train_stage)."""
    ds = L.ClipDataset(rows, lang)
    gen = torch.Generator(); gen.manual_seed(seed * 100 + stage)
    loader = DataLoader(ds, batch_size=L.BATCH, shuffle=True, generator=gen, num_workers=L.NUM_WORKERS, collate_fn=L.collate,
                        pin_memory=L.AMP_ON, drop_last=True, persistent_workers=L.NUM_WORKERS > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    gated = [m for m in model.modules() if isinstance(m, L.CLoRALinear) and m.update_gate]
    opt = torch.optim.AdamW(params, lr=L.LR, weight_decay=L.WD)
    scaler = torch.amp.GradScaler("cuda" if L.AMP_ON else "cpu", enabled=L.AMP_ON)
    rng = random.Random(seed * 1000 + stage * 7 + 13)
    model.train(); opt.zero_grad(set_to_none=True)
    if L.AMP_ON: torch.cuda.reset_peak_memory_stats(L.DEVICE)
    upd = micro = 0; upd_times = []; aux_times = []; recent = []; r_aux = []; r_pen = []; epoch_losses = []; completed = True
    L.sync(); t_stage = t = time.perf_counter()
    for ep in range(epochs):
        ep_loss = []
        for b in loader:
            with L.amp():
                o = model(input_features=b["input_features"].to(L.DEVICE, non_blocking=True), attention_mask=b["attention_mask"].to(L.DEVICE, non_blocking=True),
                          labels=b["labels"].to(L.DEVICE, non_blocking=True), decoder_attention_mask=b["decoder_attention_mask"].to(L.DEVICE, non_blocking=True), use_cache=False)
            loss = o.loss
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss / L.ACCUM).backward(); lv = float(loss.detach()); ep_loss.append(lv); recent.append(lv); micro += 1
            del o
            if micro % L.ACCUM == 0:
                if bank is not None:
                    L.sync(); ta = time.perf_counter()
                    a_loss = C.psd_loss(model, bank.sample(rng), bank.n_prefix)      # looked up at call time: roundd_lib.teacher_ctx may point it at a teacher
                    scaler.scale(lam * a_loss).backward()
                    L.sync(); aux_times.append(time.perf_counter() - ta); r_aux.append(float(a_loss.detach()))
                if penalty is not None:
                    p_loss = penalty(model)
                    if not torch.isfinite(p_loss): raise FloatingPointError("non-finite penalty")
                    scaler.scale(p_loss).backward(); r_pen.append(float(p_loss.detach()))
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
                    if r_pen: row["penalty"] = float(np.mean(r_pen))
                    log_rows.append(row)
                    extra = (f" kl={np.mean(r_aux):.4f}" if r_aux else "") + (f" pen={np.mean(r_pen):.4f}" if r_pen else "")
                    print(f"[train] stage{stage} {lang} ep{ep+1} upd{upd} loss={np.mean(recent):.3f}{extra} lr={lr:.2e} {np.median(upd_times[-25:]):.2f}s/upd", flush=True)
                    recent = []; r_aux = []; r_pen = []
        epoch_losses.append(float(np.mean(ep_loss)) if ep_loss else float("nan"))
        if time.time() > deadline and ep + 1 < epochs:
            completed = False; break
    opt.zero_grad(set_to_none=True); del opt, scaler, loader
    med = float(np.median(upd_times)) if upd_times else float("nan")
    return {"stage": stage, "lang": lang, "updates": upd, "completed": completed, "epoch_losses": epoch_losses,
            "median_update_s": med, "train_s_per_example": med / (L.BATCH * L.ACCUM), "stage_wall_s": time.perf_counter() - t_stage,
            "n_clips": len(ds), "dropped": ds.dropped, "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(L.DEVICE)) if L.AMP_ON else 0,
            "fix": "f2" if bank is not None else None, "median_aux_s": float(np.median(aux_times)) if aux_times else 0.0}


@torch.no_grad()
def average_into(model, prev, k):
    """Adapter <- ((k-1)/k) * prev + (1/k) * current, for every trainable tensor. Returns the relative change (sanity check)."""
    num = den = 0.0
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        q = prev[n].to(p.device, p.dtype); new = (k - 1) / k * q + p / k
        num += float((new - p).float().norm() ** 2); den += float(p.float().norm() ** 2)
        p.copy_(new)
    return math.sqrt(num / max(den, 1e-30))


def trainable_copy(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def validation_rows(model, corpus, data, cfg, pdir, stage, stage_lang, rows_out, deadline, meta):
    for lang in STUDY:
        if time.time() > deadline: return
        rows = data[lang].get("validation", [])[: cfg.get("ewc_val_n", EWC_VAL_N)]
        if not rows: continue
        p = Path(pdir) / f"validation_greedy_stage{stage}_{lang}.jsonl"
        m = B.decode_eval(model, rows, lang, p, cfg["eval_bs"], scd=False)
        m.update(stage=stage, stage_lang=stage_lang, eval_lang=lang, set="validation", decoder="greedy", scd=False, corpus=corpus, **meta)
        rows_out.append(m)
        print(f"[eval] stage{stage} validation {lang} greedy: wer_norm={m['wer_norm']:.3f}", flush=True)


# ----------------------------------------------------------------------------- run
def run_train(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; sp = parse_spec_g(job["spec"]); stages = int(job.get("stages", 1)); mname = job.get("model", "small")
    if cfg.get("replay_override") is not None: sp["replay"] = min(sp["replay"], cfg["replay_override"])
    if mname != "small" and sp["method"] != "lora": raise ValueError("other model sizes are set up for LoRA only")
    run_dir = job_dir(ctx.out, job); run_dir.mkdir(parents=True, exist_ok=True); status = run_dir / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t_run = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    held = ctx.held() if corpus == "fleurs" else {}
    method, seed, scope = sp["method"], sp["seed"], sp["scope"]; rows_out = []; train_log = []; stage_info = []; model = None; bank = None; teacher = None
    meta = dict(run=run_dir.name, method=sp["tag"], base_method=method, fix=sp["variant"], seed=seed, replay=sp["replay"], budget=sp["budget"], stages=stages, model=mname)
    psd_dir = Path(ctx.out) / "psd" / f"{corpus}{D._msuf(job)}"; pool_info = {}; reg_info = {}
    ewc = EWC(sp["lam"]) if sp["reg"] == "ewc" else None
    try:
        D.set_model(mname)
        shared = sp["fix"] == "f2" and not sp["own"] and not _own_stage1_pool(sp)
        if shared: S._wait_file(psd_dir / "pool.jsonl", ctx, status=psd_dir / "status.json")
        conf = {**{k: v for k, v in cfg.items()}, **sp, "corpus": corpus, "stages": stages, "protocol": "roundG", "model": mname, "model_id": L.MODEL_ID,
                "lr": L.LR, "wd": L.WD, "batch": D.TRAIN_OVERRIDE.get(mname, {}).get("batch", L.BATCH), "accum": D.TRAIN_OVERRIDE.get(mname, {}).get("accum", L.ACCUM),
                "warmup": L.WARMUP, "clip": L.CLIP, "gen_kw": L.GEN_KW, "beams": C.BEAMS, "langs": STUDY,
                "psd_per_update": (D.TRAIN_OVERRIDE.get(mname, {}).get("psd_per_update", C.PSD_PER_UPDATE) if sp["fix"] else 0),
                "teacher": ("stage 1: base model" + (" (frozen copy, own pool)" if sp["fix"] and not shared and not sp["own"] else "") + "; stage k > 1: model at the start of the stage") if sp["fix"] else None,
                "distillation_prompts": ("the stage language's own prompt (same-prompt control)" if sp["own"] else f"prompt switch to {sp['swap'] or 'the other study languages'}") if sp["fix"] else None,
                "regulariser": {"ewc": f"online EWC, diagonal empirical Fisher on {cfg.get('ewc_fisher_n', EWC_FISHER_N)} clips per stage, normalised to mean 1, lambda {sp['lam']}",
                                "wa": "weight averaging after stage k >= 2: ((k-1)/k) previous + (1/k) adapted (adapter parameters)"}.get(sp["reg"])}
        (run_dir / "config.json").write_text(json.dumps(conf, indent=2, default=str))
        L.set_seed(seed)
        rank = L.rank_for(method, sp["budget"], scope)
        model, info = L.install(L.load_base(), method, rank, scope); model = model.to(L.DEVICE)
        if mname == "small":
            info["expected_params"] = L.BUDGET_PARAMS[sp["budget"]]
            if not os.environ.get("MAIN_SKIP_SIZE_CHECK"):
                if info["target_layers"] != L.SCOPE_MODULES[scope]: raise AssertionError(f"wrong number of adapted modules: {info}")
                if abs(info["trainable_parameters"] - info["expected_params"]) / info["expected_params"] > 0.02: raise AssertionError(f"param budget mismatch: {info}")
        info["model"] = L.MODEL_ID
        (run_dir / "adapter_info.json").write_text(json.dumps(info, indent=2))
        print(f"[run] {run_dir.name}: {info} variant={sp['variant']} lam={sp['lam']} stages={stages}", flush=True)
        for k, lang in enumerate(STUDY[:stages], start=1):
            if time.time() > ctx.deadline: raise TimeoutError("deadline reached before stage")
            bank = None; teacher = None
            if sp["fix"] == "f2":
                want = _want(sp, k)
                if k == 1 and shared:
                    bank = D.Bank(psd_dir / "pool.jsonl", want); pool_info[k] = dict(teacher="base", prompts=bank.langs, sha256=bank.sha)
                elif want:
                    teacher = D.frozen_copy(model)
                    pool = run_dir / f"psd_stage{k}.jsonl"; rep = D.build_pool_from(teacher, data, pool, cfg, k, want)
                    use = [l for l in want if rep[l]["used"]]
                    if use: bank = D.Bank(pool, use)
                    else: teacher = None; print(f"[psd] stage {k}: no usable pool; this stage is trained without the distillation term", flush=True)
                    pool_info[k] = dict(teacher="previous stage" if k > 1 else "base model (frozen copy before training)", prompts=use, report=rep)
                (run_dir / "psd_info.json").write_text(json.dumps(pool_info, indent=1))
            if method in L.CLORA_METHODS:
                for _, m in L.adapter_modules(model): m.begin_task(first=(k == 1))
            rows = L.stage_rows(k, data, cfg, sp["replay"], seed)
            prev = trainable_copy(model) if sp["reg"] == "wa" and k >= 2 else None
            pen = ewc.penalty if (ewc is not None and ewc.anchor is not None) else None
            print(f"[stage {k}] {lang}: {len(rows)} training clips ({len(rows) - cfg['train_n']} replay)"
                  + (f"; distillation prompts {bank.langs}" if bank else "") + (f"; EWC penalty on (lambda {ewc.lam})" if pen else ""), flush=True)
            with D.teacher_ctx(teacher), D.train_cfg(mname):
                if bank is None and pen is None:
                    tr = C.train_stage_c(model, lang, rows, cfg["epochs"], seed, k, train_log, ctx.deadline)      # plain: main_lib.train_stage itself
                else:
                    tr = train_stage_g(model, lang, rows, cfg["epochs"], seed, k, train_log, ctx.deadline, lam=sp["lam"], bank=bank, penalty=pen)
            tr["replay_clips"] = len(rows) - cfg["train_n"]; tr["psd_prompts"] = bank.langs if bank else []
            if prev is not None:
                rel = average_into(model, prev, k); tr["wa_relative_change"] = rel; reg_info[f"stage{k}_wa_relative_change"] = rel
                print(f"[wa] stage {k}: adapter averaged with weight {(k - 1) / k:.3f} on the previous model (relative change {rel:.3f})", flush=True)
            prev = None
            if ewc is not None and k < stages:
                t0 = time.time(); fis, cnt = fisher_diag(model, data[lang]["train"][: cfg["train_n"]], lang, cfg.get("ewc_fisher_n", EWC_FISHER_N))
                m_ = ewc.add(model, fis); tr["fisher_clips"] = cnt; tr["fisher_s"] = time.time() - t0
                reg_info[f"stage{k}_fisher_mean"] = m_; reg_info[f"stage{k}_fisher_clips"] = cnt
                print(f"[ewc] stage {k}: Fisher on {cnt} {lang} clips in {time.time() - t0:.0f} s; running mean {m_:.3e}", flush=True)
            if reg_info: (run_dir / "reg_info.json").write_text(json.dumps(reg_info, indent=1))
            stage_info.append(tr)
            teacher = None; bank = None; gc.collect()
            if L.AMP_ON: torch.cuda.empty_cache()
            torch.save(L.snapshot_state(model), run_dir / f"adapter_stage{k}.pt")
            n0 = len(rows_out)
            C.eval_suite(model, corpus, data, held, cfg, run_dir / "predictions", k, lang, rows_out, ctx.deadline, meta=meta)
            if sp["reg"] and k == stages: validation_rows(model, corpus, data, cfg, run_dir / "predictions", k, lang, rows_out, ctx.deadline, meta)
            C.write_rows(run_dir / "eval_matrix.csv", rows_out)
            lim = cfg.get("diverge_wer", 2.0) if mname == "small" else 10.0
            bad = [r for r in rows_out[n0:] if r["decoder"] == "greedy" and not r["scd"] and r["set"] == "study" and r["wer_norm"] > lim]
            if bad: raise C.Diverged(f"stage {k}: " + ", ".join(f"{r['eval_lang']} WER {r['wer_norm']:.2f}" for r in bad))
            if method in L.CLORA_METHODS and k < len(STUDY):
                for _, m in L.adapter_modules(model): m.consolidate()
            if not tr["completed"]: raise TimeoutError("deadline reached mid-stage; partial results saved")
        state = "DONE"
    except C.Diverged as exc:
        state = "DIVERGED"; print(f"[DIVERGED] {run_dir.name}: {exc}. Run stopped; queue continues.", flush=True)
    except BaseException as exc:
        import traceback
        C.write_rows(run_dir / "eval_matrix.csv", rows_out); C.write_rows(run_dir / "train_log.csv", train_log)
        (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run}, indent=2))
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}))
        raise
    finally:
        model = None; bank = None; teacher = None; ewc = None; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()
    C.write_rows(run_dir / "eval_matrix.csv", rows_out); C.write_rows(run_dir / "train_log.csv", train_log)
    (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run}, indent=2))
    status.write_text(json.dumps({"state": state, "wall_s": time.time() - t_run}))
    return state


def run_job(job, ctx):
    return {"d_train": run_train, "d_base": D.run_base, "d_psd": D.run_psd}[job["kind"]](job, ctx)


# ----------------------------------------------------------------------------- sessions
# A job runs on one card (about 10.7 h usable). Three-stage jobs take 4.1 h (Common Voice, no replay) to 6.0 h (LoKr replay 500), so every list is
# ordered for two columns: both workers take the next job that still fits (worker fit check with the projected hours x 1.08).
G_DAY1 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "F3")
G_DAY2 = ("H1", "H2", "H3", "H4", "H5", "H6", "F4", "H7")
SESSIONS = G_DAY1 + G_DAY2 + ("GS",)
ORDER = {"F3": "hindi,arabic,persian", "F4": "hindi,arabic,persian"}           # every other session: the original order persian,arabic,hindi
EXTRA_CORPORA = {"G3": ["common_voice"], "G4": ["worldspeech"], "G5": ["worldspeech"], "G6": ["common_voice"], "G7": ["worldspeech"], "H6": ["common_voice", "worldspeech"], "H7": ["common_voice"]}
NEEDS_KEY = ("G3", "G6", "H6", "H7")


def session_jobs(session, mode, corpora, ewc_best=None):
    F = "fleurs"; smoke = mode == "smoke"
    T = lambda corpus, tag, rs, stages=3, model="small": dict({"kind": "d_train", "corpus": corpus, "spec": f"{tag}/high/{rs}/all", "stages": stages}, **({} if model == "small" else {"model": model}))
    X = lambda kind, corpus, model="small": dict({"kind": kind, "corpus": corpus}, **({} if model == "small" else {"model": model}))
    P, Z = X("d_psd", F), X("d_base", F)
    lam = lambda v: f"lora+ewc{v:g}"
    CV, WS = "common_voice", "worldspeech"
    has = lambda c: c in corpora
    if session == "GS":       # every new code path once, a few clips
        return [P, T(F, lam(EWC_LAMBDAS[1]), "r0/s1"), T(F, "lora+wa", "r0/s1"), T(F, f"lora+f2@{MULTI}", "r0/s1", 1), T(F, "clora+f2", "r0/s1"), T(F, "lokr", "r500/s1")]
    if session in ("F3", "F4") and smoke: raise ValueError("smoke the reversed order with the roundF notebook (F1 smoke), already done")
    if session == "F3":       # reversed order, seed 3: PSD | replay 500, then the two one-prompt stage-1 ablations (plain no-replay seed 3 is in F4)
        c2, c3 = L.LANG_CODES[L.LANGS[1]], L.LANG_CODES[L.LANGS[2]]
        return [P, T(F, "lora+f2", "r0/s3"), T(F, "lora", "r500/s3"), T(F, f"lora+f2@{c2}", "r0/s3", 1), T(F, f"lora+f2@{c3}", "r0/s3", 1), Z]
    if session == "F4":       # reversed order: plain no replay seed 3 + weight averaging seed 1 | same-prompt control seed 1
        return [P, T(F, "lora", "r0/s3"), T(F, "lora+lwf", "r0/s1"), T(F, "lora+wa", "r0/s1"), Z]
    if smoke: raise ValueError("smoke mode: use SESSION = 'GS' (Round G) or the roundF notebook (F1)")
    # ---- day 1
    if session == "G1":       # EWC sweep (two strengths, seed 1) + weight averaging seeds 1-2
        return [T(F, lam(EWC_LAMBDAS[0]), "r0/s1"), T(F, "lora+wa", "r0/s1"), T(F, "lora+wa", "r0/s2"), T(F, lam(EWC_LAMBDAS[1]), "r0/s1")]
    if session == "G2":       # third EWC strength + weight averaging seed 3 | same-prompt control seed 3 + five-prompt PSD seeds 1-2
        return [T(F, "lora+lwf", "r0/s3"), T(F, lam(EWC_LAMBDAS[2]), "r0/s1"), T(F, "lora+wa", "r0/s3"),
                T(F, f"lora+f2@{MULTI}", "r0/s1", 1), T(F, f"lora+f2@{MULTI}", "r0/s2", 1), Z]
    if session == "G3":       # Common Voice: PSD and replay 500, seeds 2-3 (needs MDC_API_KEY)
        if not has(CV): return []
        return [X("d_psd", CV), T(CV, "lora+f2", "r0/s2"), T(CV, "lora", "r500/s2"), T(CV, "lora+f2", "r0/s3"), T(CV, "lora", "r500/s3"), X("d_base", CV)]
    if session == "G4":       # WorldSpeech PSD seed 2 | replay 500 seed 2
        if not has(WS): return []
        return [X("d_psd", WS), T(WS, "lora+f2", "r0/s2"), T(WS, "lora", "r500/s2"), X("d_base", WS)]
    if session == "G5":       # WorldSpeech PSD seed 3 + five-prompt PSD seed 3 | WorldSpeech plain (no replay) seeds 2-3
        J = []
        if has(WS): J += [X("d_psd", WS), T(WS, "lora+f2", "r0/s3"), T(WS, "lora", "r0/s2"), T(WS, "lora", "r0/s3")]
        return J + [T(F, f"lora+f2@{MULTI}", "r0/s3", 1), Z]
    if session == "G6":       # LoKr PSD seeds 2-3, each followed by Common Voice plain (no replay) seeds 2-3 (needs MDC_API_KEY)
        J = [P, T(F, "lokr+f2", "r0/s2"), T(F, "lokr+f2", "r0/s3")]
        if has(CV): J += [T(CV, "lora", "r0/s2"), T(CV, "lora", "r0/s3")]
        return J
    if session == "G7":       # LoKr replay 500 seed 1 | WorldSpeech replay 500 seed 3; whisper-medium plain Persian stage seed 3 as the filler
        J = [T(F, "lokr", "r500/s1")]
        if has(WS): J += [T(WS, "lora", "r500/s3")]
        return J + [T(F, "lora", "r0/s3", 1, "medium"), Z]
    # ---- day 2
    if session == "H1":       # EWC at the chosen strength, seeds 2-3 | LoKr replay 500 seed 2
        if ewc_best is None: raise ValueError("set EWC_BEST in the Settings cell (the strength chosen from G1 / G2) before running H1")
        return [T(F, "lokr", "r500/s2"), T(F, lam(ewc_best), "r0/s2"), T(F, lam(ewc_best), "r0/s3"), Z]
    if session == "H7":       # added 29 Nov: Common Voice plain (no replay) seeds 2-3 (skipped in G6: no key) | LoKr plain (no replay) seeds 2-3
        J = [T(CV, "lora", "r0/s2"), T(CV, "lora", "r0/s3")] if has(CV) else []
        return J + [T(F, "lokr", "r0/s2"), T(F, "lokr", "r0/s3"), Z]
    if session == "H2":       # LoKr replay 500 seed 3 | PSD with replay 500, seed 3
        return [P, T(F, "lokr", "r500/s3"), T(F, "lora+f2", "r500/s3"), Z]
    if session in ("H3", "H4", "H5"):   # C-LoRA-style adapter through three stages: PSD | plain, one seed per session
        s = {"H3": 1, "H4": 2, "H5": 3}[session]
        if session == "H3":   # + whisper-medium PSD Persian stage seed 3, first on its card (it must start before 5.9 h)
            return [P, X("d_psd", F, "medium"), T(F, "lora+f2", "r0/s3", 1, "medium"), T(F, "clora+f2", "r0/s1"), T(F, "clora", "r0/s1")]
        return [P, T(F, "clora+f2", f"r0/s{s}"), T(F, "clora", f"r0/s{s}"), Z]
    if session == "H6":       # same-prompt control on Common Voice and WorldSpeech, seed 1 (needs MDC_API_KEY)
        J = []
        for c in (CV, WS):
            if has(c): J += [T(c, "lora+lwf", "r0/s1")]
        return J
    raise ValueError(session)
