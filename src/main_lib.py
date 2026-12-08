"""Main-study library (fork of the tested pilot library): adapters, sequential training with replay, validation curves,
test-set evaluation of all languages after every stage, placement scopes (all / encoder / decoder), splice test, checkpoints.
Imported by main_worker.py. No credentials."""
import os, sys, gc, json, math, time, re, unicodedata, random, csv, statistics
from pathlib import Path
import numpy as np, soundfile as sf, torch
import torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, get_peft_model
from peft.tuners.lokr.layer import Linear as PeftLoKrLinear
from peft.tuners.lora.layer import Linear as PeftLoraLinear

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")

# ----------------------------------------------------------------------------- constants
MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
LANGS = tuple(os.environ.get("STUDY_ORDER", "persian,arabic,hindi").split(","))   # sequential order = stage order (Round F: set by the notebook)
assert sorted(LANGS) == ["arabic", "hindi", "persian"], f"bad STUDY_ORDER {LANGS}"
LANG_CODES = {"persian": "fa", "arabic": "ar", "hindi": "hi"}
TARGETS = ("q_proj", "v_proj")
LR, WD, BATCH, ACCUM, WARMUP, CLIP = 1e-4, 0.01, 2, 8, 20, 1.0
LOKR_DECOMPOSE_FACTOR = 2
# ranks matched to the same total trainable-parameter budget (from the calibration run)
BUDGET_RANKS = {"high": {"lora": 16, "lokr": 32, "clora": 16, "clorafix": 16, "clorafixfz": 16},
                "low": {"lora": 8, "lokr": 16, "clora": 8, "clorafix": 8, "clorafixfz": 8}}
CLORA_METHODS = ("clora", "clorafix", "clorafixfz")   # clorafix: gate on the update + B=0/R=I start; clorafixfz: also freeze A, B after stage 1
BUDGET_PARAMS = {"high": 1769472, "low": 884736}
GEN_KW = dict(num_beams=1, do_sample=False, max_new_tokens=444, repetition_penalty=1.3,
              no_repeat_ngram_size=3, return_timestamps=False)
NUM_WORKERS = int(os.environ.get("PILOT_NUM_WORKERS", "2"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
AMP_ON = DEVICE.type == "cuda"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def amp():
    return torch.autocast(DEVICE.type, dtype=torch.float16 if AMP_ON else torch.bfloat16, enabled=AMP_ON)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- processor / model
_PROC = None


def get_processor():
    global _PROC
    if _PROC is None:
        from transformers import WhisperProcessor
        p = WhisperProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        p.feature_extractor.return_attention_mask = True
        _PROC = p
    return _PROC


def load_base():
    from transformers import WhisperForConditionalGeneration
    base = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float32, use_safetensors=True, attn_implementation="eager")
    # use_cache stays True for decoding; training/NLL forwards pass use_cache=False explicitly.
    base.config.use_cache = True
    base.generation_config.forced_decoder_ids = None; base.config.forced_decoder_ids = None
    return base


# ----------------------------------------------------------------------------- adapters (verbatim from calibration)
class ScaledLoKrLinear(PeftLoKrLinear):
    # PEFT v0.12.0 returns the Kronecker delta without alpha/r; apply it once here.
    def get_delta_weight(self, adapter_name):
        return super().get_delta_weight(adapter_name) * self.scaling[adapter_name]


class CLoRALinear(nn.Module):
    """ASR linear adaptation of C-LoRA v2, equations 8-17.
    variant 'clora'      : original port (gradient gating, zero start), unchanged.
    variant 'clorafix'   : gate applied to R_delta's optimizer UPDATE (= Eq. 16 under SGD, which AdamW otherwise cancels);
                           stage 1 starts from B = 0, R_delta = I (zero output, non-zero gradient to B, like LoRA).
    variant 'clorafixfz' : clorafix + A and B frozen from stage 2 on (only R_delta trains)."""
    def __init__(self, base, rank, alpha, variant="clora"):
        super().__init__(); self.base = base; self.base.requires_grad_(False)
        assert variant in CLORA_METHODS, variant
        self.variant = variant; self.update_gate = variant != "clora"; self.freeze_ab = variant == "clorafixfz"
        kw = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Parameter(torch.empty(base.in_features, rank, **kw))
        self.B = nn.Parameter(torch.empty(rank, base.out_features, **kw))
        nn.init.kaiming_uniform_(self.A.T, a=math.sqrt(5))
        if self.update_gate: nn.init.zeros_(self.B)          # zero adapter output at the start, like LoRA
        else: nn.init.kaiming_uniform_(self.B.T, a=math.sqrt(5))
        self.R_delta = nn.Parameter(torch.zeros(rank, rank, **kw))
        self.register_buffer("R_base", torch.zeros(rank, rank, **kw))
        self.register_buffer("Gamma", torch.ones(rank, rank, **kw))
        self.scale = float(alpha) / rank  # explicit common LoRA-style scale for this ASR adaptation

    @staticmethod
    def gated_route(route, gate):
        return gate * route + (1 - gate) * route.detach()  # forward unchanged; route gradient scaled by gate

    @torch.no_grad()
    def begin_task(self, first=False):
        if first or not torch.count_nonzero(self.R_base): self.Gamma.fill_(1.)
        else:
            imp = self.R_base.abs(); z = (imp - imp.mean()) / imp.std(unbiased=False).clamp_min(1e-8)
            self.Gamma.copy_(torch.sigmoid(-z))  # fixed beta=1 before each task
        self.R_delta.zero_()  # paper specifies near-zero initialization
        if self.update_gate and (first or not torch.count_nonzero(self.R_base)):
            self.R_delta.copy_(torch.eye(self.R_delta.shape[0], device=self.R_delta.device, dtype=self.R_delta.dtype))
        if self.freeze_ab and not first and torch.count_nonzero(self.R_base):
            self.A.requires_grad_(False); self.B.requires_grad_(False)

    @torch.no_grad()
    def gate_update(self, old):
        """Eq. 16 as SGD sees it: each element of R_delta moves by Gamma times its optimizer step."""
        self.R_delta.copy_(old + self.Gamma * (self.R_delta - old))

    def forward(self, x):
        z = x @ self.A
        prior = (z @ self.R_base @ self.B).detach()  # stop-gradient through full prior contribution
        route = self.R_delta if self.update_gate else self.gated_route(self.R_delta, self.Gamma)
        current = z @ route @ self.B
        return self.base(x) + self.scale * (prior + current)

    @torch.no_grad()
    def consolidate(self, optimizer=None):
        self.R_base.add_(self.R_delta); self.begin_task(first=False)
        if optimizer is not None: optimizer.state.pop(self.R_delta, None)

    @torch.no_grad()
    def delta_weight(self):  # diagnostics only: effective weight update, shape (out, in)
        return (self.scale * (self.A @ (self.R_base + self.R_delta) @ self.B)).T


def in_scope(name, scope):
    if scope == "all": return True
    if scope == "encoder": return ".encoder.layers." in name or name.startswith("encoder.layers.")
    if scope == "decoder": return ".decoder.layers." in name or name.startswith("decoder.layers.")
    raise ValueError(scope)


_SCOPE_REGEX = {"encoder": r".*encoder\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
                "decoder": r".*decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|v_proj)"}


def install(model, method, rank, scope="all"):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in TARGETS and in_scope(n, scope)]
    if not names: raise RuntimeError("No target q/v projections found")
    alpha = 2 * rank
    if method == "lora":
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0., target_modules=(list(TARGETS) if scope == "all" else _SCOPE_REGEX[scope]), bias="none"))  # no task_type: SEQ_2_SEQ_LM wrapper injects input_ids, which Whisper.forward rejects
    else:
        for name in names:
            pn, cn = name.rsplit(".", 1); parent = model.get_submodule(pn) if pn else model; old = getattr(parent, cn)
            if method == "lokr":
                new = ScaledLoKrLinear(old, adapter_name="default", r=rank, alpha=alpha, rank_dropout=0., module_dropout=0., init_weights=True, use_effective_conv2d=False, decompose_both=False, decompose_factor=LOKR_DECOMPOSE_FACTOR)
            elif method in CLORA_METHODS: new = CLoRALinear(old, rank, alpha, variant=method)
            else: raise ValueError(method)
            setattr(parent, cn, new)
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"method": method, "rank": rank, "alpha": alpha, "scope": scope, "target_layers": len(names), "trainable_parameters": ntrain}


SCOPE_MODULES = {"all": 72, "encoder": 24, "decoder": 48}     # q/v projections: 12 encoder self-attn, 12 decoder self-attn, 12 cross-attn
_RANK_CACHE = {}


def params_per_module(method, rank):
    if method == "lora": return 2 * 768 * rank
    base = nn.Linear(768, 768, bias=False); base.requires_grad_(False)
    layer = (ScaledLoKrLinear(base, adapter_name="default", r=rank, alpha=2 * rank, rank_dropout=0., module_dropout=0., init_weights=True,
                              use_effective_conv2d=False, decompose_both=False, decompose_factor=LOKR_DECOMPOSE_FACTOR)
             if method == "lokr" else CLoRALinear(base, rank, 2 * rank, variant=method if method in CLORA_METHODS else "clora"))
    return sum(p.numel() for p in layer.parameters() if p.requires_grad)


def rank_for(method, budget, scope):
    """Rank giving (nearly) the same TOTAL trainable parameters as the matched budget, whichever layers are adapted."""
    if scope == "all": return BUDGET_RANKS[budget][method]
    key = (method, budget, scope)
    if key not in _RANK_CACHE:
        target = BUDGET_PARAMS[budget]; n = SCOPE_MODULES[scope]
        best = min(range(1, 193), key=lambda r: (abs(params_per_module(method, r) * n - target), r))
        err = abs(params_per_module(method, best) * n - target) / target
        if err > 0.02: raise RuntimeError(f"{method} cannot match budget {target:,} on scope {scope} (best rank {best}, error {err:.1%})")
        _RANK_CACHE[key] = best
    return _RANK_CACHE[key]


def adapter_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (PeftLoraLinear, ScaledLoKrLinear, CLoRALinear))]


@torch.no_grad()
def module_delta(m):
    return m.delta_weight() if isinstance(m, CLoRALinear) else m.get_delta_weight("default")


def group_of(name):
    if ".encoder.layers." in name: return "encoder"
    if ".decoder.layers." in name: return "dec_cross" if "encoder_attn" in name else "dec_self"
    return "other"


def key_in_group(key, group):
    if group == "encoder": return ".encoder.layers." in key
    if group == "decoder": return ".decoder.layers." in key
    raise ValueError(group)


def snapshot_state(model):
    """Adapter-only state (trainable params + C-LoRA buffers), CPU copies."""
    st = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    for k, v in model.named_parameters():                     # C-LoRA A/B are kept even when frozen (clorafixfz), for splice + drift checks
        if (k.endswith(".A") or k.endswith(".B")) and k not in st: st[k] = v.detach().cpu().clone()
    for k, v in model.named_buffers():
        if k.endswith("R_base") or k.endswith("Gamma"):
            st[k] = v.detach().cpu().clone()
    return st


@torch.no_grad()
def load_state(model, state, pred):
    live = dict(model.named_parameters()); live.update(dict(model.named_buffers()))
    n = 0
    for k, v in state.items():
        if pred(k):
            live[k].copy_(v.to(live[k].device, dtype=live[k].dtype)); n += 1
    return n


@torch.no_grad()
def collect_deltas(model):
    return {n: module_delta(m).float().cpu() for n, m in adapter_modules(model)}


def group_norms(d):
    acc = {}
    for n, t in d.items():
        g = group_of(n); acc[g] = acc.get(g, 0.0) + float((t ** 2).sum())
    return {g: math.sqrt(v) for g, v in acc.items()}


def group_cos(a, b):
    num, na, nb = {}, {}, {}
    for n in a:
        g = group_of(n); x = a[n].flatten(); y = b[n].flatten()
        num[g] = num.get(g, 0.) + float(x @ y); na[g] = na.get(g, 0.) + float(x @ x); nb[g] = nb.get(g, 0.) + float(y @ y)
    return {g: num[g] / (math.sqrt(na[g] * nb[g]) + 1e-12) for g in num}


# ----------------------------------------------------------------------------- text normalisation + scoring
_AR_MAP = {ord("ي"): "ی", ord("ى"): "ی", ord("ك"): "ک", ord("ـ"): None}
_DIAC = re.compile("[ً-ٰٟ]")


def norm_raw(t):
    return " ".join(str(t).lower().split())


def norm_full(t, lang):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] not in "PS")  # keeps letters, marks (Hindi matras), digits
    if lang in ("persian", "arabic"):
        t = t.translate(_AR_MAP); t = _DIAC.sub("", t)
    return " ".join(t.split())


def score(refs, hyps, lang):
    import jiwer
    out = {}
    for tag, fn in (("raw", norm_raw), ("norm", lambda x: norm_full(x, lang))):
        pairs = [(fn(r), fn(h)) for r, h in zip(refs, hyps)]
        pairs = [p for p in pairs if p[0]]
        if not pairs:
            out[f"wer_{tag}"] = float("nan"); continue
        r = [p[0] for p in pairs]; h = [p[1] for p in pairs]
        o = jiwer.process_words(r, h)
        out[f"wer_{tag}"] = float(o.wer)
        if tag == "norm":
            out.update(sub=int(o.substitutions), dele=int(o.deletions), ins=int(o.insertions), hits=int(o.hits))
            out["cer_norm"] = float(jiwer.cer(r, h))
    return out


# ----------------------------------------------------------------------------- data
def prep_labels(text, lang):
    proc = get_processor()
    proc.tokenizer.set_prefix_tokens(language=LANG_CODES[lang], task="transcribe", predict_timestamps=False)
    ids = proc.tokenizer(str(text).strip().lower(), add_special_tokens=True, truncation=False).input_ids
    start = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    if not ids or ids[0] != start or ids[-1] != proc.tokenizer.eos_token_id: raise ValueError("Bad Whisper target tokens")
    return None if len(ids) > 448 else torch.tensor(ids[1:], dtype=torch.long)


class ClipDataset(Dataset):
    """Lazy features: audio is read and featurised on demand (no multi-GB feature cache)."""
    def __init__(self, rows, lang):
        self.lang = lang; self.rows = []; self.labels = []; self.dropped = 0
        for r in rows:
            lab = prep_labels(r["text"], r.get("_lang", lang))   # replay rows carry their own language
            if lab is None: self.dropped += 1; continue
            self.rows.append(r); self.labels.append(lab)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; audio, sr = sf.read(r["audio"], dtype="float32")
        if sr != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Unusable audio {r['audio']}")
        enc = get_processor().feature_extractor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, padding="max_length", truncation=False)
        if enc.input_features.shape[1:] != (80, 3000): raise ValueError("Unexpected Whisper feature shape")
        return {"input_features": enc.input_features[0].float(), "attention_mask": enc.attention_mask[0].long(),
                "labels": self.labels[i], "id": str(r["id"]), "ref": str(r["text"])}


def collate(items):
    labs = pad_sequence([x["labels"] for x in items], batch_first=True, padding_value=-100)
    return {"input_features": torch.stack([x["input_features"] for x in items]),
            "attention_mask": torch.stack([x["attention_mask"] for x in items]),
            "labels": labs, "decoder_attention_mask": labs.ne(-100).long(),
            "ids": [x["id"] for x in items], "refs": [x["ref"] for x in items]}


def load_rows(data_dir, lang, split):
    return [json.loads(l) for l in (Path(data_dir) / lang / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


# ----------------------------------------------------------------------------- evaluation
def seq_lens(out, eos):
    return [(row.index(eos) + 1 if eos in row else len(row)) for row in out.tolist()]


def decode_batch(model, feats, am, lang, use_cache=True):
    with torch.inference_mode(), amp():
        return model.generate(input_features=feats, attention_mask=am, language=LANG_CODES[lang], task="transcribe", use_cache=use_cache, **GEN_KW)


def nll_batch(model, b):
    with torch.inference_mode(), amp():
        logits = model(input_features=b["input_features"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE),
                       labels=b["labels"].to(DEVICE), decoder_attention_mask=b["decoder_attention_mask"].to(DEVICE), use_cache=False).logits
    labels = b["labels"].to(DEVICE)
    ce = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
    ntok = labels.ne(-100).sum(1)
    return ce.sum(1).cpu().tolist(), ntok.cpu().tolist()


def evaluate(model, rows, lang, out_jsonl, eval_bs):
    """Decode + teacher-forced NLL on `rows`; writes per-clip jsonl; returns metric dict."""
    proc = get_processor(); eos = proc.tokenizer.eos_token_id
    ds = ClipDataset(rows, lang)
    loader = DataLoader(ds, batch_size=eval_bs, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=AMP_ON)
    model.eval(); recs = []; t_dec = 0.0; t_nll = 0.0
    for b in loader:
        sync(); t0 = time.perf_counter()
        out = decode_batch(model, b["input_features"].to(DEVICE), b["attention_mask"].to(DEVICE), lang)
        sync(); t_dec += time.perf_counter() - t0
        hyps = [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]
        lens = seq_lens(out, eos)
        sync(); t0 = time.perf_counter()
        nll_sum, ntok = nll_batch(model, b)
        sync(); t_nll += time.perf_counter() - t0
        for i in range(len(hyps)):
            recs.append({"id": b["ids"][i], "ref": b["refs"][i], "hyp": hyps[i], "nll_sum": nll_sum[i], "ntok": ntok[i], "hyp_len": lens[i]})
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    m = score([r["ref"] for r in recs], [r["hyp"] for r in recs], lang)
    n = len(recs)
    m.update(n=n, nll=sum(r["nll_sum"] for r in recs) / max(1, sum(r["ntok"] for r in recs)),
             mean_hyp_len=float(np.mean([r["hyp_len"] for r in recs])),
             capped_frac=float(np.mean([r["hyp_len"] >= 448 for r in recs])),
             empty_frac=float(np.mean([not r["hyp"] for r in recs])),
             decode_s_per_clip=t_dec / max(1, n), nll_s_per_clip=t_nll / max(1, n))
    return m


def eval_all(model, data, split, n, out_dir, stage, stage_lang, variant, rows_out, deadline, eval_bs):
    for lang in LANGS:
        if time.time() > deadline: raise TimeoutError("deadline reached during evaluation")
        rows = data[lang][split][:n]
        m = evaluate(model, rows, lang, Path(out_dir) / "predictions" / f"{variant}_stage{stage}_{lang}.jsonl", eval_bs)
        m.update(stage=stage, stage_lang=stage_lang, eval_lang=lang, variant=variant, split=split)
        rows_out.append(m)
        print(f"[eval] {variant} stage{stage} {lang} ({split}, n={m['n']}): wer_norm={m['wer_norm']:.3f} wer_raw={m['wer_raw']:.3f} nll={m['nll']:.3f} "
              f"dec={m['decode_s_per_clip']:.2f}s/clip", flush=True)


def write_matrix(rows, path):
    if not rows: return
    keys = ["variant", "split", "epoch", "stage", "stage_lang", "eval_lang", "n", "wer_raw", "wer_norm", "cer_norm", "sub", "dele", "ins", "hits",
            "nll", "mean_hyp_len", "capped_frac", "empty_frac", "decode_s_per_clip", "nll_s_per_clip"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)


# ----------------------------------------------------------------------------- training
def train_stage(model, lang, rows, epochs, seed, stage, log_rows, deadline, epoch_cb=None):
    ds = ClipDataset(rows, lang)
    gen = torch.Generator(); gen.manual_seed(seed * 100 + stage)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, generator=gen, num_workers=NUM_WORKERS, collate_fn=collate,
                        pin_memory=AMP_ON, drop_last=True, persistent_workers=NUM_WORKERS > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    gated = [m for m in model.modules() if isinstance(m, CLoRALinear) and m.update_gate]   # clorafix*: gate the optimizer update of R_delta
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda" if AMP_ON else "cpu", enabled=AMP_ON)
    model.train(); opt.zero_grad(set_to_none=True)
    if AMP_ON: torch.cuda.reset_peak_memory_stats(DEVICE)
    upd = micro = 0; upd_times = []; recent = []; epoch_losses = []; completed = True
    sync(); t_stage = t = time.perf_counter()
    for ep in range(epochs):
        ep_loss = []
        for b in loader:
            with amp():
                loss = model(input_features=b["input_features"].to(DEVICE, non_blocking=True), attention_mask=b["attention_mask"].to(DEVICE, non_blocking=True),
                             labels=b["labels"].to(DEVICE, non_blocking=True), decoder_attention_mask=b["decoder_attention_mask"].to(DEVICE, non_blocking=True),
                             use_cache=False).loss
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss / ACCUM).backward(); lv = float(loss.detach()); ep_loss.append(lv); recent.append(lv); micro += 1
            if micro % ACCUM == 0:
                lr = LR * min(1.0, (upd + 1) / WARMUP)
                for g in opt.param_groups: g["lr"] = lr
                scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
                old_routes = [m.R_delta.detach().clone() for m in gated]
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                for m, o in zip(gated, old_routes): m.gate_update(o)
                upd += 1; sync(); now = time.perf_counter(); upd_times.append(now - t); t = now
                if upd % 25 == 0:
                    log_rows.append({"stage": stage, "lang": lang, "update": upd, "epoch": ep + 1, "loss": float(np.mean(recent)), "lr": lr,
                                     "grad_norm": gn if math.isfinite(gn) else float("nan"), "elapsed_s": time.perf_counter() - t_stage})
                    print(f"[train] stage{stage} {lang} ep{ep+1} upd{upd} loss={np.mean(recent):.3f} lr={lr:.2e} {np.median(upd_times[-25:]):.2f}s/upd", flush=True)
                    recent = []
        epoch_losses.append(float(np.mean(ep_loss)) if ep_loss else float("nan"))
        if epoch_cb is not None and time.time() <= deadline:
            epoch_cb(ep + 1, model); model.train(); sync(); t = time.perf_counter()   # validation time is not training time
        if time.time() > deadline and ep + 1 < epochs:
            completed = False; break
    opt.zero_grad(set_to_none=True); del opt, scaler, loader
    med = float(np.median(upd_times)) if upd_times else float("nan")
    return {"stage": stage, "lang": lang, "updates": upd, "completed": completed, "epoch_losses": epoch_losses,
            "median_update_s": med, "train_s_per_example": med / (BATCH * ACCUM), "stage_wall_s": time.perf_counter() - t_stage,
            "n_clips": len(ds), "dropped": ds.dropped, "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(DEVICE)) if AMP_ON else 0}


# ----------------------------------------------------------------------------- decode-cache equivalence check
def decode_cache_check(model, rows, lang, out_path, n=8):
    """Confirms that cached/batched decoding matches the uncached per-clip decoding used in calibration."""
    proc = get_processor(); ds = ClipDataset(rows[:n], lang); items = [ds[i] for i in range(len(ds))]
    def run(bs, cache):
        hyps = []; sync(); t0 = time.perf_counter()
        for i in range(0, len(items), bs):
            b = collate(items[i:i + bs])
            out = decode_batch(model, b["input_features"].to(DEVICE), b["attention_mask"].to(DEVICE), lang, use_cache=cache)
            hyps += [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]
        sync(); return hyps, (time.perf_counter() - t0) / len(items)
    a, ta = run(1, False); b_, tb = run(1, True); c, tc = run(len(items), True)
    res = {"n": len(items), "lang": lang, "s_per_clip_nocache_bs1": ta, "s_per_clip_cache_bs1": tb, "s_per_clip_cache_batched": tc,
           "same_cache_vs_nocache": float(np.mean([x == y for x, y in zip(a, b_)])),
           "same_batched_vs_nocache": float(np.mean([x == y for x, y in zip(a, c)]))}
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8"); print("[cache-check]", res, flush=True)
    return res




# ----------------------------------------------------------------------------- run specs, replay, time projection
class EarlyStop(RuntimeError):
    """Raised by the learning guard: the run is not learning, so the rest of the queue would waste GPU hours."""


# Single-card training seconds per example, high budget, from the three calibration runs
CALIB_S_PER_EX = {"fleurs": {"lora": 0.19307, "lokr": 0.21015, "clora": 0.19903},
                  "common_voice": {"lora": 0.19637, "lokr": 0.21226, "clora": 0.20052},
                  "worldspeech": {"lora": 0.19413, "lokr": 0.21030, "clora": 0.19883}}
for _d in CALIB_S_PER_EX.values():                    # C-LoRA variants: same cost as C-LoRA (the frozen variant is a little faster)
    _d["clorafix"] = _d["clorafixfz"] = _d["clora"]
EVAL_S_PER_CLIP = {"fleurs": 0.7, "common_voice": 0.5, "worldspeech": 0.8}   # decode + NLL, cached batched (assumption; pilot smoke measured 0.5-1.1)
PREP_HOURS = {"fleurs": 0.09, "common_voice": 0.21, "worldspeech": 0.24}      # data preparation measured in calibration
SCOPE_FACTOR = {"all": 1.0, "encoder": 1.0, "decoder": 0.53}                  # decoder-only adapters skip the encoder backward pass (smoke measured 0.100 vs 0.190 s/example)
MEASURED = None                                                               # set by apply_measured(): the pre-flight's measured timing model (see measured_timing.json)


def apply_measured(m):
    """Switch the time projection from the calibration constants to the pre-flight's measured numbers."""
    global MEASURED
    MEASURED = m


def parse_spec(spec):
    """'lora/high/r500/s1/all' -> dict. Same notation as gpu_plan_v3.csv."""
    method, budget, r, s, scope = spec.strip().split("/")
    assert method in ("lora", "lokr") + CLORA_METHODS and budget in BUDGET_PARAMS and r[0] == "r" and s[0] == "s" and scope in SCOPE_MODULES, spec
    return dict(spec=spec.strip(), method=method, budget=budget, replay=int(r[1:]), seed=int(s[1:]), scope=scope, name=spec.strip().replace("/", "_"))


def projected_breakdown(sp, cfg, with_baseline=False):
    """Seconds of training / evaluation / fixed overhead for one run at contention 1.0, from the measured model when available."""
    exposures = cfg["epochs"] * sum(cfg["train_n"] + k * sp["replay"] for k in range(3))
    n_eval = 3 * (cfg["epochs"] // cfg["val_every"]) * cfg["val_n"] + 3 * 3 * cfg["test_n"]
    if sp["scope"] == "all": n_eval += 4 * cfg["test_n"]                       # splice test
    ds = cfg.get("dataset", "fleurs"); m = MEASURED
    if m and f"{sp['method']}/{sp['budget']}/{sp['scope']}" in m.get("s_per_example", {}):
        s_ex = m["s_per_example"][f"{sp['method']}/{sp['budget']}/{sp['scope']}"]
    else:
        s_ex = CALIB_S_PER_EX[ds][sp["method"]] * SCOPE_FACTOR[sp["scope"]] * (m.get("contention", 1.0) if m else 1.0)
    eval_s = m["eval_s_per_clip"] if m else EVAL_S_PER_CLIP[ds]
    overhead = m.get("overhead_s_per_run", 0.0) if m else 0.0
    base = (3 * cfg["test_n"] * eval_s + (m.get("baseline_extra_s", 0.0) if m else 0.0)) if with_baseline else 0.0
    return dict(train_s=exposures * s_ex, eval_s=n_eval * eval_s, overhead_s=overhead, baseline_s=base)


def projected_hours(sp, cfg, contention=1.0, with_baseline=False):
    b = projected_breakdown(sp, cfg, with_baseline)
    return (b["train_s"] * contention + b["eval_s"] + b["overhead_s"] + b["baseline_s"]) / 3600


def stage_rows(k, data, cfg, replay, seed):
    """Training rows for stage k: the new language's train subset plus `replay` clips from EACH earlier language.
    The replay sample depends only on (seed, stage, old language), so every method sees identical replay clips for a given seed."""
    cur = LANGS[k - 1]
    rows = [dict(r, _lang=cur) for r in data[cur]["train"][: cfg["train_n"]]]
    for j in range(k - 1):
        old = LANGS[j]; pool = data[old]["train"][: cfg["train_n"]]
        pick = sorted(random.Random(seed * 1000 + k * 10 + j).sample(range(len(pool)), min(replay, len(pool))))
        rows += [dict(pool[i], _lang=old) for i in pick]
    return rows


def _val_callback(lang, data, cfg, run_dir, stage, rows_out, deadline):
    def cb(ep, model):
        if ep % cfg["val_every"] != 0: return
        rows = data[lang]["validation"][: cfg["val_n"]]
        m = evaluate(model, rows, lang, Path(run_dir) / "predictions" / f"val_stage{stage}_ep{ep}_{lang}.jsonl", cfg["eval_bs"])
        m.update(stage=stage, stage_lang=lang, eval_lang=lang, variant="val", split="validation", epoch=ep)
        rows_out.append(m); write_matrix(rows_out, Path(run_dir) / "eval_matrix.csv")
        print(f"[val] stage{stage} {lang} epoch {ep}: wer_norm={m['wer_norm']:.3f} nll={m['nll']:.3f}", flush=True)
    return cb


# ----------------------------------------------------------------------------- one full run
def run_one(spec, cfg, data, out_root, deadline, baseline_store, cache_check=False):
    sp = parse_spec(spec) if isinstance(spec, str) else spec
    method, seed, scope, replay = sp["method"], sp["seed"], sp["scope"], sp["replay"]
    sp = dict(sp, name=f"{cfg.get('dataset', 'fleurs')}_{sp['name']}")       # run folders are dataset-prefixed so sessions from different corpora never collide
    run_dir = Path(out_root) / sp["name"]; run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("state") == "DONE":
        print(f"[skip] {sp['name']} already DONE", flush=True); return "DONE"
    t_run = time.time(); rows_out = []; train_log = []; stage_info = []; base_info = {"baseline_computed": False, "baseline_s": 0.0}
    (run_dir / "config.json").write_text(json.dumps({**cfg, **sp, "lr": LR, "wd": WD, "batch": BATCH, "accum": ACCUM, "warmup": WARMUP,
                                                     "clip": CLIP, "gen_kw": GEN_KW, "langs": LANGS}, indent=2))
    status_path.write_text(json.dumps({"state": "RUNNING"}))
    try:
        get_processor()
        # stage 0: true base model (zero-shot reference), computed once per worker and reused
        if "rows" not in baseline_store:
            t_b0 = time.time(); base0 = load_base().to(DEVICE); br = []
            if cache_check:
                decode_cache_check(base0, data[LANGS[0]]["validation"], LANGS[0], Path(out_root) / "decode_cache_check.json")
            eval_all(base0, data, "test", cfg["test_n"], run_dir, 0, "none", "main", br, deadline, cfg["eval_bs"])
            baseline_store["rows"] = br; baseline_store["dir"] = run_dir / "predictions"
            rows_out += [dict(r) for r in br]
            del base0; gc.collect()
            if AMP_ON: torch.cuda.empty_cache()
            base_info = {"baseline_computed": True, "baseline_s": time.time() - t_b0}
        else:
            import shutil
            for f in baseline_store["dir"].glob("main_stage0_*.jsonl"):
                (run_dir / "predictions").mkdir(exist_ok=True); shutil.copy2(f, run_dir / "predictions" / f.name)
            rows_out += [dict(r) for r in baseline_store["rows"]]
        write_matrix(rows_out, run_dir / "eval_matrix.csv")
        zs = {r["eval_lang"]: r["wer_norm"] for r in rows_out if r["variant"] == "main" and r["stage"] == 0}

        set_seed(seed)
        rank = rank_for(method, sp["budget"], scope)
        model, info = install(load_base(), method, rank, scope); model = model.to(DEVICE)
        info["expected_params"] = BUDGET_PARAMS[sp["budget"]]
        if cfg["mode"] != "test" and not os.environ.get("MAIN_SKIP_SIZE_CHECK"):   # size checks only make sense for the real Whisper-small (env switch: offline tests)
            if info["target_layers"] != SCOPE_MODULES[scope]: raise AssertionError(f"wrong number of adapted modules: {info}")
            if abs(info["trainable_parameters"] - info["expected_params"]) / info["expected_params"] > 0.02:
                raise AssertionError(f"param budget mismatch: {info}")
        print(f"[run] {sp['name']}: {info}", flush=True)
        (run_dir / "adapter_info.json").write_text(json.dumps(info, indent=2))
        states = {}; deltas = {}
        for k, lang in enumerate(LANGS, start=1):
            if time.time() > deadline: raise TimeoutError("deadline reached before stage")
            if method in CLORA_METHODS:
                for _, m in adapter_modules(model): m.begin_task(first=(k == 1))
            rows = stage_rows(k, data, cfg, replay, seed)
            print(f"[stage {k}] {lang}: {len(rows)} training clips ({len(rows) - cfg['train_n']} replay)", flush=True)
            tr = train_stage(model, lang, rows, cfg["epochs"], seed, k, train_log, deadline,
                             epoch_cb=_val_callback(lang, data, cfg, run_dir, k, rows_out, deadline))
            tr["replay_clips"] = len(rows) - cfg["train_n"]; stage_info.append(tr)
            states[k] = snapshot_state(model); torch.save(states[k], run_dir / f"adapter_stage{k}.pt")
            deltas[k] = collect_deltas(model)
            eval_all(model, data, "test", cfg["test_n"], run_dir, k, lang, "main", rows_out, deadline, cfg["eval_bs"])
            write_matrix(rows_out, run_dir / "eval_matrix.csv")
            if k == 1 and cfg.get("guard_gain") is not None:     # learning guard: stop the queue if the adapter did not learn at all
                now = [r["wer_norm"] for r in rows_out if r["variant"] == "main" and r["stage"] == 1 and r["eval_lang"] == lang][0]
                gain = (zs[lang] - now) / zs[lang] if zs[lang] > 0 else 0.0
                print(f"[guard] stage-1 relative WER gain on {lang}: {gain*100:.1f}% (abort below {cfg['guard_gain']*100:.0f}%)", flush=True)
                if gain < cfg["guard_gain"]:
                    raise EarlyStop(f"{sp['name']}: relative WER gain {gain*100:.1f}% < {cfg['guard_gain']*100:.0f}% after stage 1")
            if method in CLORA_METHODS and k < len(LANGS):
                for _, m in adapter_modules(model): m.consolidate()
            if not tr["completed"]: raise TimeoutError("deadline reached mid-stage; partial results saved")
        # weight diagnostics
        diag = {"cumulative_norm": {k: group_norms(d) for k, d in deltas.items()}}
        inc = {1: deltas[1]}
        for k in (2, 3): inc[k] = {n: deltas[k][n] - deltas[k - 1][n] for n in deltas[k]}
        diag["increment_norm"] = {k: group_norms(d) for k, d in inc.items()}
        diag["increment_cosine"] = {f"{a}_{b}": group_cos(inc[a], inc[b]) for a, b in ((1, 2), (1, 3), (2, 3))}
        (run_dir / "delta_stats.json").write_text(json.dumps(diag, indent=2))
        del deltas, inc
        # splice test (only meaningful when both encoder and decoder carry adapters)
        if scope == "all":
            splice_rows = []
            for old, lang in ((1, LANGS[0]), (2, LANGS[1])):
                for grp in ("encoder", "decoder"):
                    n = load_state(model, states[old], lambda key, g=grp: key_in_group(key, g))
                    m = evaluate(model, data[lang]["test"][: cfg["test_n"]], lang, run_dir / "predictions" / f"splice_{grp}_old_{lang}.jsonl", cfg["eval_bs"])
                    m.update(stage=3, stage_lang=f"{grp}_from_stage{old}", eval_lang=lang, variant=f"splice_{grp}_old", split="test", tensors_swapped=n)
                    splice_rows.append(m)
                    load_state(model, states[3], lambda key, g=grp: key_in_group(key, g))
                    print(f"[splice] {grp} reverted to stage{old} -> {lang}: wer_norm={m['wer_norm']:.3f} (swapped {n} tensors)", flush=True)
            rows_out += splice_rows; write_matrix(rows_out, run_dir / "eval_matrix.csv")
        with open(run_dir / "train_log.csv", "w", newline="") as f:
            if train_log:
                w = csv.DictWriter(f, fieldnames=list(train_log[0].keys())); w.writeheader(); [w.writerow(r) for r in train_log]
        (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run, **base_info}, indent=2))
        status_path.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t_run}))
        return "DONE"
    except EarlyStop as exc:
        write_matrix(rows_out, run_dir / "eval_matrix.csv")
        (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run, **base_info}, indent=2))
        status_path.write_text(json.dumps({"state": "ABORTED_GUARD", "error": str(exc)}))
        (Path(out_root) / "ABORT_GUARD.txt").write_text(str(exc))
        print(f"[GUARD] {exc}. Queue stopped.", flush=True)
        return "ABORTED_GUARD"
    except BaseException as exc:
        import traceback
        write_matrix(rows_out, run_dir / "eval_matrix.csv")
        (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run, **base_info}, indent=2))
        status_path.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}))
        raise
    finally:
        try: del model
        except NameError: pass
        gc.collect()
        if AMP_ON: torch.cuda.empty_cache()
