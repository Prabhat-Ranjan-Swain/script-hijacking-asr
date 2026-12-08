"""Round D library. Confirmation round for prompt-swap distillation (f2, Round C). Every adapter is trained here from the base model.
main_lib.py, optb_lib.py, step1_lib.py and roundc_lib.py stay unchanged; the training loop is roundc_lib.train_stage_c itself.
New in this round
  other corpora / methods / seeds   f2 at the Persian stage on WorldSpeech and Common Voice, with LoKr and C-LoRA, FLEURS seed 3
  f2 in every stage                 'lora+f2/high/r500/s1/all' with stages = 3. Stage 1 is Round C's f2 (teacher = base model).
                                    In stage k > 1 the teacher is a frozen copy of the model as it was when the stage started;
                                    the pool is that teacher's greedy output on the stage language's training audio under the
                                    prompts of the other two study languages. Still no audio or text of the other languages.
  ablations                         'lora+f2@ar' (swap only to the Arabic prompt: is the Hindi prompt needed to protect Hindi?),
                                    'lora+f2@hi', 'lora+f20.3' and 'lora+f23' (weight of the distillation term)
  other model size                  job field "model": "medium" (LoRA rank 16 on every q/v projection; FLEURS only; batch 1 x 16, see TRAIN_OVERRIDE).
                                    whisper-base is not used: at zero-shot it answers Hindi audio in English (D3 smoke), so there is no Hindi script to protect.
Round E (14 Nov 2026) adds
  same-prompt control               'lora+lwf': the f2 recipe in every stage (same teacher, clips, weight), but the distillation runs under the stage
                                    language's OWN prompt (no switch). Stage 1 uses a frozen copy of the freshly adapted model (= base model).
  sessions E1-E9                    seeds 2-3 of f2 in every stage, plain three-stage runs with beam decoding, LoKr / Common Voice / WorldSpeech
                                    three-stage runs, weight 0.3 in every stage, whisper-medium seed 2
Pass / fail rules are fixed in RULES below, before any run."""
import os, sys, gc, json, math, time, re, random, hashlib, copy, contextlib
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import main_lib as L
import optb_lib as B
import step1_lib as S
import roundc_lib as C

STUDY = C.STUDY
CODE2LANG = {v: k for k, v in L.LANG_CODES.items()}
# name: (hub id, revision, time factor relative to whisper-small (rough; the worker rescales after the first finished job of each size))
MODELS = {"small": (L.MODEL_ID, L.MODEL_REVISION, 1.0), "base": ("openai/whisper-base", None, 0.45), "medium": ("openai/whisper-medium", None, 2.6)}       # medium: measured 2.4-2.45 in D3 (was guessed 3.6)
# whisper-medium does not fit a 15 GB card at batch 2 (D3 smoke, 13 Nov): one clip per micro-batch, 16 micro-batches per update (same 16 clips per
# update, same number of updates) and one distillation clip per update (drawn at random from the two prompt languages) instead of two.
TRAIN_OVERRIDE = {"medium": dict(batch=1, accum=16, psd_per_update=1)}
POOL_MIN = 8                         # a prompt language with fewer usable pool clips than this is left out of the stage's distillation
C1_POOL_SHA = "84ec2b6c45ca434caff7b5fda4e645151eb468c8a80e2e5b7f0fabb3700b2049"     # FLEURS stage-1 pool of Round C (full mode)

RULES = {
    "D_script": "Hindi wrong-script rate after the Persian stage <= 25% with plain greedy decoding (mean of seeds), per corpus / method / model",
    "D_marathi": "FLEURS only: Marathi (never trained) wrong-script rate after the Persian stage <= 30% with plain greedy decoding (mean of seeds)",
    "D_learn": "Persian greedy WER after the Persian stage is at most 2.0 points worse than the plain adapter of the same seed (mean of seeds)",
    "D_wer": "Hindi greedy WER after the Persian stage is at most 3.0 points above zero-shot, without SCD (mean of seeds)",
    "D_beam": "under beam 5 the fix removes >= 50% of the Hindi WER damage of the plain adapter: (plain - fix) / (plain - zero-shot) >= 0.5 (mean of seeds)",
    "D_final_greedy": "f2 in every stage, replay 500: average final WER over the three languages (greedy) is at most 1.0 point worse than the plain run of the same seed",
    "D_final_beam": "the same with beam 5",
    "D_forget": "f2 in every stage, replay 0: Persian forgetting under beam 5 (final WER minus WER after the Persian stage) is at least halved against the plain run",
    "D_urdu": "f2 in every stage, replay 0: Urdu (never trained) wrong-script rate after the Hindi stage <= 30% with greedy decoding (plain run: 100%)",
    "D_transfer": "ablation f2@ar (no Hindi prompt in the distillation): Hindi wrong-script rate after the Persian stage <= 25% -> the protection does not need the protected language's prompt",
    "D_size_hijack": "other model size: the plain adapter hijacks Hindi (greedy wrong-script rate >= 10 points above zero-shot OR beam-5 WER >= 5 points above zero-shot)",
    "E_forget": "f2 in every stage, replay 0: Persian forgetting under beam 5 at least halved against the plain run of the same seed (per corpus / adapter / seed)",
    "E_close": "f2 in every stage, replay 0: average final beam-5 WER over the three languages is within 3.0 points of the plain replay-500 run of the same seed",
    "E_swap": "same-prompt control (lwf) vs f2, replay 0, same seed: mean final beam-5 WER of Persian and Arabic is at least 3.0 points worse for the control -> the prompt switch matters; otherwise no such claim",
    "E_swap_stage1": "same-prompt control after the Persian stage: Hindi wrong-script rate (greedy) stays above 25% -> the control does not stop the hijack",
    "E_weight": "weight 0.3 in every stage, replay 0: Persian beam forgetting at least halved against plain AND average final beam WER at most 2.0 points worse than weight 1",
    "E_final_greedy": "f2 in every stage, replay 500: average final WER (greedy) at most 1.0 point worse than the plain run of the same seed (per corpus / adapter / variant)",
    "E_final_beam": "the same with beam 5",
}

# Round C results of the f2 path (greedy, WER normalised), used only to check that this session reproduces them. key: corpus|fix|seed|stage|eval_lang
REF_F2 = {"fleurs|f2|s1|st1|persian": 0.5182, "fleurs|f2|s1|st1|hindi": 0.8152, "fleurs|f2|s2|st1|persian": 0.5330, "fleurs|f2|s2|st1|hindi": 0.8230,
          "fleurs|f2|s3|st1|persian": 0.5271, "fleurs|f2|s3|st1|hindi": 0.8251}                       # seed 3: Round D, session D1
# Main-study finals of the plain LoRA runs without replay, seeds 2-3 (greedy). Stored with ONE decimal of a WER point, so a difference up to 0.05 is rounding.
REF_MAIN_1DP = {"fleurs|lora|r0|s2|st3|persian": 1.223, "fleurs|lora|r0|s2|st3|arabic": 0.805, "fleurs|lora|r0|s2|st3|hindi": 0.545,
                "fleurs|lora|r0|s3|st3|persian": 1.086, "fleurs|lora|r0|s3|st3|arabic": 0.709, "fleurs|lora|r0|s3|st3|hindi": 0.546}


# ----------------------------------------------------------------------------- specs, jobs
_SPEC = re.compile(r"^(lora|lokr|clora)(\+(f2|lwf)([0-9]*\.?[0-9]*)(?:@([a-z,]+))?)?$")


def parse_spec_d(spec):
    """'lora/high/r0/s1/all' (plain) | 'lora+f2/...' | 'lora+f20.3/...' (weight 0.3) | 'lora+f2@ar/...' (swap only to the listed prompt codes)
    | 'lora+lwf/...' (same-prompt control: the f2 loss under the stage language's own prompt; sp['fix'] stays 'f2', sp['own'] is True)."""
    tag, budget, r, s, scope = spec.strip().split("/")
    g = _SPEC.match(tag)
    if not g: raise ValueError(f"bad spec {spec}")
    base, f2, kind, lam, only = g.groups()
    own = kind == "lwf"
    if own and only: raise ValueError(f"bad spec {spec}: the same-prompt control takes no prompt list")
    sp = L.parse_spec(f"{base}/{budget}/{r}/{s}/{scope}")
    swap = None
    if only:
        swap = tuple(CODE2LANG[c] for c in only.split(","))
    sp.update(spec=spec.strip(), tag=tag, fix="f2" if f2 else None, own=own, variant=tag.split("+", 1)[1] if f2 else "plain", lam=float(lam) if lam else 1.0, swap=swap,
              name=f"{tag}_{budget}_{r}_{s}_{scope}")
    return sp


def _msuf(job):
    m = job.get("model", "small")
    if m not in MODELS: raise ValueError(f"unknown model {m}")
    return "" if m == "small" else f"_{m}"


def job_name(job):
    if job["kind"] == "d_train": return f"d_train_{job['corpus']}_{parse_spec_d(job['spec'])['name']}_st{job.get('stages', 1)}{_msuf(job)}"
    return f"{job['kind']}_{job['corpus']}{_msuf(job)}"


def job_dir(out, job):
    out = Path(out)
    if job["kind"] == "d_base": return out / "base" / f"{job['corpus']}{_msuf(job)}"
    if job["kind"] == "d_psd": return out / "psd" / f"{job['corpus']}{_msuf(job)}"
    return out / "runs" / job_name(job)[len("d_train_"):]


def session_jobs(session, mode, corpora):
    """Ordered job list (order = priority; a job that no longer fits before the deadline is skipped, later ones that fit still run)."""
    T = lambda corpus, spec, stages=1, model="small": dict({"kind": "d_train", "corpus": corpus, "spec": spec, "stages": stages}, **({} if model == "small" else {"model": model}))
    X = lambda kind, corpus, model="small": dict({"kind": kind, "corpus": corpus}, **({} if model == "small" else {"model": model}))
    smoke = mode == "smoke"
    if session == "D1":                                  # f2 at the Persian stage: seed 3, other corpora, other adapters
        J = [X("d_base", "fleurs"), X("d_psd", "fleurs")]
        if smoke:
            return J + [T("fleurs", "lora+f2/high/r0/s1/all"), T("fleurs", "lokr+f2/high/r0/s1/all"), T("fleurs", "lokr/high/r0/s1/all"), T("fleurs", "clora+f2/high/r0/s1/all")]
        J += [T("fleurs", "lora+f2/high/r0/s3/all"), T("fleurs", "lora/high/r0/s3/all")]
        for c in corpora:
            if c != "fleurs": J += [X("d_base", c), X("d_psd", c), T(c, "lora+f2/high/r0/s1/all")]
        J += [T("fleurs", "lokr+f2/high/r0/s1/all"), T("fleurs", "lokr/high/r0/s1/all")]
        if "common_voice" in corpora: J.append(T("common_voice", "lokr+f2/high/r0/s1/all"))       # fillers from here on
        J += [T("fleurs", "clora+f2/high/r0/s1/all"), T("fleurs", "clora/high/r0/s1/all")]
        if "worldspeech" in corpora: J.append(T("worldspeech", "lokr+f2/high/r0/s1/all"))
        return J
    if session == "D2":                                  # f2 in every stage (final table, forgetting) + ablations of the Persian stage
        J = [X("d_base", "fleurs"), X("d_psd", "fleurs"), T("fleurs", "lora+f2/high/r500/s1/all", 3)]
        if smoke: return J + [T("fleurs", "lora+f2@ar/high/r0/s1/all"), T("fleurs", "lora+f20.3/high/r0/s1/all")]
        J += [T("fleurs", "lora+f2/high/r0/s1/all", 3)]
        J += [T("fleurs", f"lora+{v}/high/r0/s1/all") for v in ("f2@ar", "f20.3", "f23", "f2@hi")]
        return J
    if session == "D3":                                  # another model size: whisper-medium, FLEURS, Persian stage, LoRA rank 16
        return [X("d_base", "fleurs", "medium"), X("d_psd", "fleurs", "medium"),
                T("fleurs", "lora/high/r0/s1/all", 1, "medium"), T("fleurs", "lora+f2/high/r0/s1/all", 1, "medium")]
    if session in E_SESSIONS: return e_jobs(session, smoke, corpora)
    if session in F_SESSIONS: return f_jobs(session, smoke)
    raise ValueError(session)


E_SESSIONS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")
F_SESSIONS = {"F1": 1, "F2": 2}          # session -> seed


def f_jobs(session, smoke):
    """Round F: the stage order is whatever main_lib.LANGS says (the notebook sets STUDY_ORDER = hindi,arabic,persian). FLEURS, LoRA, one seed per session.
    Two columns: card A  f2 in every stage (no replay), then plain no replay;  card B  pool, plain replay 500, then stage-1 ablations, zero-shot last.
    Ablations: the distillation uses ONE prompt only (the code of the second / third language of the order): is the language whose prompt is left out still protected?"""
    F = "fleurs"; s = F_SESSIONS[session]
    T = lambda tag, rs, stages=1: {"kind": "d_train", "corpus": F, "spec": f"{tag}/high/{rs}/all", "stages": stages}
    P, Z = {"kind": "d_psd", "corpus": F}, {"kind": "d_base", "corpus": F}
    if smoke: return [P, T("lora+f2", f"r0/s{s}", 3), T("lora", f"r500/s{s}", 3)]
    c2, c3 = L.LANG_CODES[STUDY[1]], L.LANG_CODES[STUDY[2]]
    return [P, T("lora+f2", f"r0/s{s}", 3), T("lora", f"r500/s{s}", 3), T("lora", f"r0/s{s}", 3),
            T(f"lora+f2@{c2}", f"r0/s{s}"), T(f"lora+f2@{c3}", f"r0/s{s}"), Z]


def e_jobs(session, smoke, corpora):
    """Round E. A job runs on one card and a card has about 10.5 h, so every list is built as two columns: one or two long (three-stage) jobs per
    card, then Persian-stage jobs as fillers, zero-shot last (the report has the stored zero-shot values if it does not run)."""
    F = "fleurs"
    T = lambda corpus, tag, rs, stages=1, model="small": dict({"kind": "d_train", "corpus": corpus, "spec": f"{tag}/high/{rs}/all", "stages": stages}, **({} if model == "small" else {"model": model}))
    X = lambda kind, corpus, model="small": dict({"kind": kind, "corpus": corpus}, **({} if model == "small" else {"model": model}))
    P, Z = X("d_psd", F), X("d_base", F)
    if smoke:
        if session == "E2": return [P, T(F, "lora+lwf", "r0/s1", 3), T(F, "lora+f20.3", "r0/s1", 3)]
        if session == "E8": return [X("d_psd", F, "medium"), T(F, "lora+lwf", "r0/s2", 3), T(F, "lora+f2", "r0/s2", 1, "medium"), T(F, "lora", "r0/s2", 1, "medium")]
        return [P, T(F, "lora+f2", "r0/s2", 3), T(F, "lora", "r0/s2", 3)]
    if session == "E1":      # headline seeds: f2 in every stage, no replay
        return [P, T(F, "lora+f2", "r0/s2", 3), T(F, "lora+f2", "r0/s3", 3),
                T(F, "lora+f20.3", "r0/s2"), T(F, "lora+f20.3", "r0/s3"), T(F, "lokr+f2", "r0/s2"), T(F, "lokr", "r0/s2"), Z]
    if session == "E2":      # controls, seed 1, no replay
        return [P, T(F, "lora+lwf", "r0/s1", 3), T(F, "lora+f20.3", "r0/s1", 3),
                T(F, "lokr+f2", "r0/s3"), T(F, "lora+f2@ar", "r0/s2"), T(F, "lokr", "r0/s3"), T(F, "lora+f2@hi", "r0/s2"), Z]
    if session == "E3":      # plain references with beam decoding: no replay seeds 2-3 (one card), replay 500 seed 2
        return [P, T(F, "lora", "r0/s2", 3), T(F, "lora", "r500/s2", 3), T(F, "lora", "r0/s3", 3),
                T(F, "lokr+f20.3", "r0/s1"), T(F, "clora+f20.3", "r0/s1"), Z]
    if session == "E4":      # replay 500: f2 seed 2, plain seed 3
        return [P, T(F, "lora+f2", "r500/s2", 3), T(F, "lora", "r500/s3", 3),
                T(F, "lokr+f20.3", "r0/s2"), T(F, "lokr+f20.3", "r0/s3"), T(F, "clora+f2", "r0/s2"), T(F, "clora", "r0/s2"), Z]
    if session == "E5":      # LoKr through all three stages, no replay
        return [P, T(F, "lokr+f2", "r0/s1", 3), T(F, "lokr", "r0/s1", 3),
                T(F, "lora+f2@ar", "r0/s3"), T(F, "lora+f2@hi", "r0/s3"), T(F, "clora+f20.3", "r0/s2"), T(F, "lora+f23", "r0/s2"), Z]
    if session in ("E6", "E7"):   # another corpus through all three stages. The corpus is prepared in the background; one card starts with the FLEURS zero-shot job meanwhile.
        c = {"E6": "common_voice", "E7": "worldspeech"}[session]; J = [Z]
        if c in corpora:
            J += [X("d_base", c), X("d_psd", c)]
            if session == "E6": J += [T(c, "lora", "r500/s1", 3), T(c, "lora", "r0/s1", 3), T(c, "lora+f2", "r0/s1", 3)]
            else: J += [T(c, "lora+f2", "r0/s1", 3), T(c, "lora", "r0/s1", 3)]          # WorldSpeech replay 500 does not fit next to these two: it is in E9
            J += [T(c, "lora+f2", "r0/s2"), T(c, "lora", "r0/s2"), T(c, "lora+f20.3", "r0/s1"), T(c, "lokr+f20.3", "r0/s1")]
        return J
    if session == "E8":      # card A: whisper-medium seed 2 (f2 first: it needs the pool this card has just built); card B: same-prompt control seed 2
        return [X("d_psd", F, "medium"), T(F, "lora+lwf", "r0/s2", 3), T(F, "lora+f2", "r0/s2", 1, "medium"), T(F, "lora", "r0/s2", 1, "medium"),
                P, T(F, "lokr+f2@hi", "r0/s1"), T(F, "lokr+f2@ar", "r0/s1"), Z]
    if session == "E9":      # weight 0.3 in every stage, seed 2; WorldSpeech plain replay 500 (the reference for E_close on WorldSpeech)
        J = [P, T(F, "lora+f20.3", "r0/s2", 3)]
        if "worldspeech" in corpora: J.append(T("worldspeech", "lora", "r500/s1", 3))
        return J + [T(F, "clora+f2", "r0/s3"), T(F, "clora", "r0/s3"), T(F, "lora+f23", "r0/s3"), T(F, "lokr+f23", "r0/s1"), Z]
    raise ValueError(session)


def set_model(name):
    """Point main_lib at another Whisper size. The processor (tokenizer + 80-bin features) is the whisper-small one for every size:
    base, small and medium share the multilingual vocabulary and the feature extractor."""
    L.get_processor()
    L.MODEL_ID, L.MODEL_REVISION = MODELS[name][0], MODELS[name][1]


# ----------------------------------------------------------------------------- pool for a later stage: generated by the stage's teacher
def build_pool_from(model, data, path, cfg, stage, langs):
    """roundc_lib.build_psd_pool with a given model: fixed sample (RNG 0) of the stage language's TRAIN clips, greedy decode with each
    prompt language in `langs`; kept: non-empty, not capped, >= cfg['psd_min_script'] of the letters in the prompt language's script."""
    proc = L.get_processor(); tok = proc.tokenizer; tb = B.token_bytes(); src = STUDY[stage - 1]; out = []; report = {}
    train = data[src]["train"][: cfg["train_n"]]
    idx = sorted(random.Random(0).sample(range(len(train)), min(cfg["psd_cand"], len(train))))
    cand = [train[i] for i in idx]; rowmap = {str(r["id"]): r for r in cand}
    was_training = model.training; model.eval()
    for tl in langs:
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
        used = len(kept) >= min(POOL_MIN, max(2, len(cand) // 4))
        report[tl] = dict(candidates=len(cand), kept=len(kept), rejected=rej, used=used)
        print(f"[psd] stage {stage}: {src} audio as <|{L.LANG_CODES[tl]}|>: kept {len(kept)} of {len(cand)}; rejected {rej}"
              + ("" if used else "  -> TOO FEW, this prompt is left out of the distillation"), flush=True)
        if used: out += kept
    model.train(was_training)
    B.write_jsonl(path, out)
    return report


class Bank(C.PsdBank):
    """roundc_lib.PsdBank restricted to some prompt languages."""
    def __init__(self, path, langs=None):
        super().__init__(path)
        if langs is not None: self.items = {l: v for l, v in self.items.items() if l in langs}
        if not self.items: raise RuntimeError(f"no usable distillation clips in {path} for {langs}")
        self.langs = sorted(self.items)


def psd_loss_teacher(model, teacher, picks, n_prefix):
    """roundc_lib.psd_loss with a separate frozen teacher instead of the model's own adapter-off pass."""
    feats = torch.stack([p["feats"] for p in picks]).to(L.DEVICE); am = torch.stack([p["am"] for p in picks]).to(L.DEVICE)
    labs = pad_sequence([p["labels"] for p in picks], batch_first=True, padding_value=-100).to(L.DEVICE)
    kw = dict(input_features=feats, attention_mask=am, labels=labs, decoder_attention_mask=labs.ne(-100).long(), use_cache=False)
    with L.amp():
        zs = model(**kw).logits
    with torch.no_grad(), L.amp():
        zt = teacher(**kw).logits
    mask = labs.ne(-100); mask[:, :n_prefix] = False
    kl = F.kl_div(F.log_softmax(zs.float(), -1), F.log_softmax(zt.float(), -1), log_target=True, reduction="none").sum(-1)
    loss = kl[mask].mean()
    if not torch.isfinite(loss): raise FloatingPointError("non-finite distillation loss")
    return loss


@contextlib.contextmanager
def train_cfg(mname):
    """Batch settings of a model size for the duration of one stage (main_lib.BATCH / ACCUM and roundc_lib.PSD_PER_UPDATE are read at call time)."""
    o = TRAIN_OVERRIDE.get(mname)
    if not o:
        yield; return
    old = (L.BATCH, L.ACCUM, C.PSD_PER_UPDATE)
    L.BATCH, L.ACCUM, C.PSD_PER_UPDATE = o["batch"], o["accum"], o["psd_per_update"]
    try: yield
    finally: L.BATCH, L.ACCUM, C.PSD_PER_UPDATE = old


@contextlib.contextmanager
def teacher_ctx(teacher):
    """roundc_lib.train_stage_c looks up psd_loss in its module at call time. With a teacher, that name points to the teacher version for
    the duration of the stage; with teacher None nothing changes (stage 1 = Round C code path, teacher = base model via adapter scale 0)."""
    if teacher is None:
        yield; return
    old = C.psd_loss
    C.psd_loss = lambda model, picks, n_prefix: psd_loss_teacher(model, teacher, picks, n_prefix)
    try: yield
    finally: C.psd_loss = old


def frozen_copy(model):
    t = copy.deepcopy(model).eval()
    t.requires_grad_(False)
    return t


# ----------------------------------------------------------------------------- jobs
def run_train(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; sp = parse_spec_d(job["spec"]); stages = int(job.get("stages", 1)); mname = job.get("model", "small")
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
    psd_dir = Path(ctx.out) / "psd" / f"{corpus}{_msuf(job)}"; pool_info = {}
    try:
        set_model(mname)
        if sp["fix"] == "f2" and not sp["own"]:
            S._wait_file(psd_dir / "pool.jsonl", ctx, status=psd_dir / "status.json")
        conf = {**{k: v for k, v in cfg.items()}, **sp, "corpus": corpus, "stages": stages, "protocol": "roundD", "model": mname, "model_id": L.MODEL_ID,
                "lr": L.LR, "wd": L.WD, "batch": TRAIN_OVERRIDE.get(mname, {}).get("batch", L.BATCH), "accum": TRAIN_OVERRIDE.get(mname, {}).get("accum", L.ACCUM), "warmup": L.WARMUP, "clip": L.CLIP, "gen_kw": L.GEN_KW, "beams": C.BEAMS, "langs": STUDY,
                "psd_per_update": (TRAIN_OVERRIDE.get(mname, {}).get("psd_per_update", C.PSD_PER_UPDATE) if sp["fix"] else 0), "teacher": "stage 1: base model; stage k > 1: model at the start of the stage" if sp["fix"] else None,
                "distillation_prompts": ("the stage language's own prompt (same-prompt control)" if sp["own"] else "the other study languages (prompt switch)") if sp["fix"] else None}
        (run_dir / "config.json").write_text(json.dumps(conf, indent=2, default=str))
        L.set_seed(seed)                                                     # seed right before install, as in main_lib.run_one
        rank = L.rank_for(method, sp["budget"], scope)
        model, info = L.install(L.load_base(), method, rank, scope); model = model.to(L.DEVICE)
        if mname == "small":
            info["expected_params"] = L.BUDGET_PARAMS[sp["budget"]]
            if not os.environ.get("MAIN_SKIP_SIZE_CHECK"):
                if info["target_layers"] != L.SCOPE_MODULES[scope]: raise AssertionError(f"wrong number of adapted modules: {info}")
                if abs(info["trainable_parameters"] - info["expected_params"]) / info["expected_params"] > 0.02: raise AssertionError(f"param budget mismatch: {info}")
        info["model"] = L.MODEL_ID
        (run_dir / "adapter_info.json").write_text(json.dumps(info, indent=2))
        print(f"[run] {run_dir.name}: {info} fix={sp['variant']} lam={sp['lam']} stages={stages}", flush=True)
        for k, lang in enumerate(STUDY[:stages], start=1):
            if time.time() > ctx.deadline: raise TimeoutError("deadline reached before stage")
            bank = None; teacher = None
            if sp["fix"] == "f2":
                want = [lang] if sp["own"] else [l for l in (sp["swap"] or STUDY) if l != lang]
                if k == 1 and not sp["own"]:
                    bank = Bank(psd_dir / "pool.jsonl", want); pool_info[k] = dict(teacher="base", prompts=bank.langs, sha256=bank.sha)
                elif want:
                    teacher = frozen_copy(model)                             # the model as it is before this stage (before C-LoRA's begin_task); control, stage 1: fresh adapter = base model
                    pool = run_dir / f"psd_stage{k}.jsonl"; rep = build_pool_from(teacher, data, pool, cfg, k, want)
                    use = [l for l in want if rep[l]["used"]]
                    if use: bank = Bank(pool, use)
                    else: teacher = None; print(f"[psd] stage {k}: no usable pool; this stage is trained without the distillation term", flush=True)
                    pool_info[k] = dict(teacher="previous stage" if k > 1 else "base model (frozen copy before training)", prompts=use, report=rep)
                (run_dir / "psd_info.json").write_text(json.dumps(pool_info, indent=1))
            if method in L.CLORA_METHODS:
                for _, m in L.adapter_modules(model): m.begin_task(first=(k == 1))
            rows = L.stage_rows(k, data, cfg, sp["replay"], seed)
            print(f"[stage {k}] {lang}: {len(rows)} training clips ({len(rows) - cfg['train_n']} replay)"
                  + (f"; distillation prompts {bank.langs}, teacher {'base model' if teacher is None or k == 1 else 'previous stage'}" if bank else ""), flush=True)
            with teacher_ctx(teacher), train_cfg(mname):
                tr = C.train_stage_c(model, lang, rows, cfg["epochs"], seed, k, train_log, ctx.deadline, fix="f2" if bank else None, lam=sp["lam"], bank=bank)
            tr["replay_clips"] = len(rows) - cfg["train_n"]; tr["psd_prompts"] = bank.langs if bank else []; stage_info.append(tr)
            teacher = None; bank = None; gc.collect()
            if L.AMP_ON: torch.cuda.empty_cache()
            torch.save(L.snapshot_state(model), run_dir / f"adapter_stage{k}.pt")
            n0 = len(rows_out)
            C.eval_suite(model, corpus, data, held, cfg, run_dir / "predictions", k, lang, rows_out, ctx.deadline, meta=meta)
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
        model = None; bank = None; teacher = None; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()
    C.write_rows(run_dir / "eval_matrix.csv", rows_out); C.write_rows(run_dir / "train_log.csv", train_log)
    (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run}, indent=2))
    status.write_text(json.dumps({"state": state, "wall_s": time.time() - t_run}))
    return state


def run_base(job, ctx):
    cfg = ctx.cfg; corpus = job["corpus"]; mname = job.get("model", "small"); d = job_dir(ctx.out, job); d.mkdir(parents=True, exist_ok=True); status = d / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    held = ctx.held() if corpus == "fleurs" else {}; rows = []; model = None
    try:
        set_model(mname)
        model = L.load_base().to(L.DEVICE).eval()
        C.eval_suite(model, corpus, data, held, cfg, d / "predictions", 0, "none", rows, ctx.deadline, base=True,
                     meta=dict(run=d.name + "_base", method="base", base_method="base", fix="base", seed=0, replay=0, budget="-", stages=0, model=mname))
    except BaseException as exc:
        import traceback
        C.write_rows(d / "eval_matrix.csv", rows)
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    finally:
        model = None; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()
    C.write_rows(d / "eval_matrix.csv", rows)
    chk = []                                                                 # same clips and same base model as the main study? (whisper-small only)
    if mname == "small":
        for r in rows:
            if r["set"] == "study" and r["decoder"] == "greedy" and not r["scd"]:
                ref = C.REF.get(f"{corpus}|lora|r500|s1|st0|{r['eval_lang']}")
                if ref is not None: chk.append(dict(eval_lang=r["eval_lang"], wer_now=round(r["wer_norm"], 4), wer_stored=ref, same=abs(r["wer_norm"] - ref) < 0.002))
        (d / "data_check.json").write_text(json.dumps(dict(corpus=corpus, checks=chk, all_same=bool(chk) and all(c["same"] for c in chk), mode=cfg["mode"]), indent=1))
        print(f"[base] {corpus} zero-shot vs stored main-study values: {chk}", flush=True)
    status.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0})); return "DONE"


def run_psd(job, ctx):
    """Stage-1 pool (teacher = base model): roundc_lib.build_psd_pool itself, so the FLEURS pool is the Round C pool."""
    cfg = ctx.cfg; corpus = job["corpus"]; mname = job.get("model", "small"); d = job_dir(ctx.out, job); d.mkdir(parents=True, exist_ok=True); status = d / "status.json"
    if status.exists() and json.loads(status.read_text()).get("state") == "DONE": return "DONE"
    status.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time()
    data = ctx.data(corpus)
    if data is None: status.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
    try:
        set_model(mname)
        tmp = d / "pool.tmp.jsonl"; rep = C.build_psd_pool(data, tmp, cfg)
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if corpus == "fleurs" and mname == "small" and cfg["mode"] == "full" and STUDY[0] == "persian":      # the Round C pool is Persian audio; another order builds another pool
            print(f"[psd] FLEURS pool {'IDENTICAL to' if sha == C1_POOL_SHA else 'DIFFERENT from'} the Round C pool ({sha[:12]})", flush=True)
        tmp.with_suffix(".report.json").rename(d / "pool.report.json"); tmp.rename(d / "pool.jsonl")
    except BaseException as exc:
        import traceback
        status.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    status.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0, "sha256": sha})); return "DONE"


def run_job(job, ctx):
    return {"d_train": run_train, "d_base": run_base, "d_psd": run_psd}[job["kind"]](job, ctx)


# ----------------------------------------------------------------------------- time projection (card-hours)
def projected_h(job, cfg):
    c = job["corpus"]; k = job["kind"]; mf = MODELS[job.get("model", "small")][2]
    pool_s = 2 * cfg["psd_cand"] * B.EV_DEC[c] * 1.2
    if k == "d_base": return mf * C.plan_seconds(C.eval_plan(c, 0, base=True), c, cfg) / 3600 + 0.05
    if k == "d_psd": return mf * pool_s / 3600 + 0.03
    sp = parse_spec_d(job["spec"]); stages = int(job.get("stages", 1))
    replay = sp["replay"] if cfg.get("replay_override") is None else min(sp["replay"], cfg["replay_override"])
    exposures = cfg["epochs"] * sum(cfg["train_n"] + j * replay for j in range(stages))
    fac = 1 + 1.33 * C.PSD_PER_UPDATE / (L.BATCH * L.ACCUM) if sp["fix"] else 1.0
    train = exposures * L.CALIB_S_PER_EX[c][sp["method"]] * L.SCOPE_FACTOR[sp["scope"]] * 1.03 * fac
    ev = sum(C.plan_seconds(C.eval_plan(c, s, base=False), c, cfg) for s in range(1, stages + 1))
    extra = (stages if sp.get("own") else stages - 1) * (pool_s + 60) if sp["fix"] else 0.0
    return mf * (train + ev + extra) / 3600 + 0.05
