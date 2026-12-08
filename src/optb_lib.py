"""Option B library. main_lib.py stays unchanged; this module adds:
script tables over Whisper's byte-level BPE, script-constrained decoding (SCD), adapter scaling (alpha), script anchoring (SA)
and distillation (KD) on a fixed unlabeled anchor pool, never-trained FLEURS languages, and the re-decode jobs for saved runs.
No credentials are read here (the Common Voice key arrives through the environment of the preparation process only)."""
import os, sys, gc, json, math, time, re, random, csv, hashlib, unicodedata, contextlib, shutil
from pathlib import Path
import numpy as np, soundfile as sf, torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import main_lib as L

if os.environ.get("OPTB_MODEL_DIR"):                      # offline tests only (tiny local model)
    L.MODEL_ID = os.environ["OPTB_MODEL_DIR"]; L.MODEL_REVISION = None
if os.environ.get("OPTB_MAX_NEW_TOKENS"):                 # offline tests only
    L.GEN_KW["max_new_tokens"] = int(os.environ["OPTB_MAX_NEW_TOKENS"])

STUDY = L.LANGS
HELDOUT_CONFIGS = {"urdu": "ur_pk", "marathi": "mr_in", "bengali": "bn_in", "english": "en_us"}
HELDOUT = tuple(HELDOUT_CONFIGS)
L.LANG_CODES.update({"urdu": "ur", "marathi": "mr", "bengali": "bn", "english": "en"})
SCRIPT = {"persian": "arab", "arabic": "arab", "urdu": "arab", "hindi": "deva", "marathi": "deva", "bengali": "beng", "english": "latn"}
_RANGES = {"arab": ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
           "deva": ((0x0900, 0x097F),), "beng": ((0x0980, 0x09FF),), "latn": ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F))}
EV_MAIN = {"fleurs": 0.65, "common_voice": 0.50, "worldspeech": 0.80}      # s/clip, decode + NLL (measured, two cards busy)
EV_DEC = {"fleurs": 0.55, "common_voice": 0.30, "worldspeech": 0.70}       # s/clip, decode only
HELDOUT_STAGES = {"fleurs": (1, 3), "worldspeech": (3,), "common_voice": (3,)}
ANCHORS_PER_UPDATE = 2
P0_ITEMS = {"fleurs": [["fleurs_lora_high_r500_s1_all", 1, "hindi"], ["fleurs_lokr_high_r500_s1_all", 1, "hindi"],
                       ["fleurs_clora_high_r500_s1_all", 1, "hindi"], ["fleurs_lora_high_r500_s1_all", 3, "persian"],
                       ["fleurs_lora_high_r500_s1_all", 3, "arabic"], ["fleurs_lora_high_r500_s1_all", 3, "hindi"]],
            "common_voice": [["common_voice_lora_high_r500_s1_all", 1, "hindi"]],
            "worldspeech": [["worldspeech_lora_high_r500_s1_all", 1, "hindi"]]}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- wrong-script metric (same rule as the 8 Nov audit, + Bengali)
def char_script(ch):
    o = ord(ch)
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF: return "arab"
    if 0x0900 <= o <= 0x097F: return "deva"
    if 0x0980 <= o <= 0x09FF: return "beng"
    if ("a" <= ch.lower() <= "z") or 0x00C0 <= o <= 0x024F: return "latn"
    if unicodedata.category(ch).startswith("L"): return "other"
    return None


def foreign_frac(text, lang):
    s = [z for z in (char_script(c) for c in str(text)) if z]
    return sum(z != SCRIPT[lang] for z in s) / len(s) if s else 0.0


def wrong_script_rate(records, lang, key="hyp"):
    """Share of utterances whose characters are > 20% outside the target script (utterances with an empty reference count as clean)."""
    cont = sum(1 for x in records if L.norm_full(x["ref"], lang).split() and foreign_frac(x[key], lang) > 0.2)
    return cont / max(len(records), 1)


def wsr_cols(path, lang):
    recs = read_jsonl(path)
    return {"wsr": wrong_script_rate(recs, lang), "ref_wsr": wrong_script_rate(recs, lang, key="ref")}


# ----------------------------------------------------------------------------- script tables over byte-level BPE
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_TOKB = None


def token_bytes():
    """Byte string of every BPE token; None for special tokens (they carry no text)."""
    global _TOKB
    if _TOKB is None:
        tok = L.get_processor().tokenizer
        dec = {v: k for k, v in _bytes_to_unicode().items()}
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        out = []
        for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
            if i in special or s is None or (s.startswith("<|") and s.endswith("|>")) or any(c not in dec for c in s): out.append(None)
            else: out.append(bytes(dec[c] for c in s))
        _TOKB = out
    return _TOKB


def allowed_codepoints(script):
    S = set()
    for a, b in _RANGES[script]: S.update(range(a, b + 1))
    S.update(o for o in range(0x20, 0x7F) if not chr(o).isalpha())     # space, ASCII digits, punctuation, symbols
    S.update((0x09, 0x0A, 0xD7, 0xF7)); S.update(range(0xA0, 0xC0))   # Latin-1 punctuation and symbols (« » are used in Persian)
    S.update(range(0x2000, 0x2070))                                    # General Punctuation: ZWNJ, ZWJ, LRM, RLM, quotes, dashes
    if script == "beng": S.update((0x0964, 0x0965))                    # Bengali writes the Devanagari danda
    return S


def _scan(buf, S, P):
    """Pending bytes after `buf` if every complete character is allowed and the unfinished tail can still become one, else None."""
    i, n = 0, len(buf)
    while i < n:
        b0 = buf[i]
        k = 1 if b0 < 0x80 else 2 if 0xC2 <= b0 <= 0xDF else 3 if 0xE0 <= b0 <= 0xEF else 4 if 0xF0 <= b0 <= 0xF4 else 0
        if k == 0: return None
        if i + k > n:
            tail = bytes(buf[i:])
            return tail if tail in P else None
        try: o = ord(bytes(buf[i:i + k]).decode("utf-8"))
        except UnicodeDecodeError: return None
        if o not in S: return None
        i += k
    return b""


def _pending(buf):
    """Unfinished UTF-8 sequence at the end of `buf` (b'' if the last character is complete or invalid)."""
    n = len(buf); p = n - 1; c = 0
    while p >= 0 and 0x80 <= buf[p] <= 0xBF and c < 3: p -= 1; c += 1
    if p < 0: return b""
    b0 = buf[p]
    k = 1 if b0 < 0x80 else 2 if 0xC2 <= b0 <= 0xDF else 3 if 0xE0 <= b0 <= 0xEF else 4 if 0xF0 <= b0 <= 0xF4 else 0
    return b"" if (k == 0 or n - p >= k) else bytes(buf[p:])


class ScriptTable:
    """allow[state, token]: the token keeps the text inside the script; nxt[state, token]: next UTF-8 state.
    A state is an unfinished UTF-8 prefix (byte-level BPE can split one character across tokens). EOT only in the complete state."""
    def __init__(self, script, tok_bytes, V, eot):
        S = allowed_codepoints(script); P = set()
        for o in S:
            b = chr(o).encode("utf-8"); P.update(b[:j] for j in range(1, len(b)))
        states = [b""] + sorted(P, key=lambda b: (len(b), b)); idx = {s: i for i, s in enumerate(states)}
        allow = np.zeros((len(states), V), bool); nxt = np.full((len(states), V), -1, np.int64)
        cont_start = [t for t, tb in enumerate(tok_bytes) if tb and 0x80 <= tb[0] <= 0xBF]
        for si, st in enumerate(states):
            for t in (range(len(tok_bytes)) if si == 0 else cont_start):
                tb = tok_bytes[t]
                if not tb: continue
                r = _scan(st + tb, S, P)
                if r is not None: allow[si, t] = True; nxt[si, t] = idx[r]
        special = np.array([t for t in range(V) if t >= len(tok_bytes) or not tok_bytes[t]])
        nxt[:, special] = np.arange(len(states))[:, None]
        allow[0, eot] = True
        self.script, self.states, self.idx, self.allow, self.nxt, self.eot, self.V = script, states, idx, allow, nxt, eot, V
        self._dev = {}

    def allow_t(self, device):
        k = str(device)
        if k not in self._dev: self._dev[k] = torch.as_tensor(self.allow, device=device)
        return self._dev[k]


_TABLES = {}


def table(script):
    if script not in _TABLES:
        tb = token_bytes(); tok = L.get_processor().tokenizer
        t0 = time.time(); _TABLES[script] = ScriptTable(script, tb, len(tb), tok.eos_token_id)
        print(f"[scd] {script} table: {len(_TABLES[script].states)} UTF-8 states, {int(_TABLES[script].allow[0].sum())} tokens allowed "
              f"from the complete state ({time.time() - t0:.1f} s)", flush=True)
    return _TABLES[script]


from transformers import LogitsProcessor, LogitsProcessorList


class ScriptMaskProcessor(LogitsProcessor):
    """Script-constrained decoding: tokens that would put letters of another script into the text get -inf."""
    def __init__(self, tab):
        self.tab = tab; self.state = None; self.len = -1

    def __call__(self, input_ids, scores):
        n, cur = input_ids.shape
        ids = input_ids.detach().cpu().numpy().clip(0, self.tab.V - 1)
        if self.state is None or cur != self.len + 1 or self.state.shape[0] != n:
            st = np.zeros(n, np.int64)
            for j in range(ids.shape[1]):
                st = self.tab.nxt[st, ids[:, j]]; st[st < 0] = 0
        else:
            st = self.tab.nxt[self.state, ids[:, -1]]; st[st < 0] = 0
        self.state, self.len = st, cur
        m = self.tab.allow_t(scores.device)[torch.as_tensor(st, device=scores.device)]
        if m.shape[1] < scores.shape[1]: m = F.pad(m, (0, scores.shape[1] - m.shape[1]), value=False)
        scores = scores.masked_fill(~m, float("-inf"))
        dead = torch.isneginf(scores).all(dim=-1)
        if bool(dead.any()): scores[dead, self.tab.eot] = 0.0
        return scores


# ----------------------------------------------------------------------------- adapter scaling (alpha), checkpoints
@contextlib.contextmanager
def adapter_scale(model, a):
    """Multiply every adapter's update by `a` (0 = base model, 1 = trained adapter)."""
    saved = []
    for _, m in L.adapter_modules(model):
        if isinstance(m, L.CLoRALinear): saved.append((m, m.scale)); m.scale = m.scale * a
        else: saved.append((m, dict(m.scaling))); m.scaling.update({k: v * a for k, v in m.scaling.items()})
    try: yield
    finally:
        for m, v in saved:
            if isinstance(m, L.CLoRALinear): m.scale = v
            else: m.scaling.update(v)


def build_from_ckpt(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text()); info = json.loads((run_dir / "adapter_info.json").read_text())
    model, _ = L.install(L.load_base(), cfg.get("base_method", cfg["method"]), int(info["rank"]), cfg.get("scope", "all"))
    return model.to(L.DEVICE).eval(), cfg


def load_stage(model, run_dir, k):
    st = torch.load(Path(run_dir) / f"adapter_stage{k}.pt", map_location="cpu", weights_only=True)
    need = {n for n, p in model.named_parameters() if p.requires_grad}
    if need - set(st): raise RuntimeError(f"{run_dir} stage {k}: {len(need - set(st))} adapter tensors missing from the checkpoint")
    n = L.load_state(model, st, lambda key: True)
    if n != len(st): raise RuntimeError(f"{run_dir} stage {k}: loaded {n} of {len(st)} tensors")
    return n


# ----------------------------------------------------------------------------- decode-only evaluation (optionally script-constrained)
def decode_eval(model, rows, lang, out_jsonl, eval_bs, scd=False, meta=None):
    proc = L.get_processor(); eos = proc.tokenizer.eos_token_id
    ds = L.ClipDataset(rows, lang)
    loader = DataLoader(ds, batch_size=eval_bs, shuffle=False, num_workers=L.NUM_WORKERS, collate_fn=L.collate, pin_memory=L.AMP_ON)
    tab = table(SCRIPT[lang]) if scd else None
    model.eval(); recs = []; t_dec = 0.0
    for b in loader:
        lp = LogitsProcessorList([ScriptMaskProcessor(tab)]) if scd else None
        L.sync(); t0 = time.perf_counter()
        with torch.inference_mode(), L.amp():
            out = model.generate(input_features=b["input_features"].to(L.DEVICE), attention_mask=b["attention_mask"].to(L.DEVICE),
                                 language=L.LANG_CODES[lang], task="transcribe", use_cache=True, logits_processor=lp, **L.GEN_KW)
        L.sync(); t_dec += time.perf_counter() - t0
        hyps = [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]; lens = L.seq_lens(out, eos)
        for i, h in enumerate(hyps): recs.append({"id": b["ids"][i], "ref": b["refs"][i], "hyp": h, "hyp_len": lens[i]})
    write_jsonl(out_jsonl, recs)
    m = L.score([r["ref"] for r in recs], [r["hyp"] for r in recs], lang)
    m.update(n=len(recs), wsr=wrong_script_rate(recs, lang), ref_wsr=wrong_script_rate(recs, lang, key="ref"), scd=bool(scd),
             mean_hyp_len=float(np.mean([r["hyp_len"] for r in recs])) if recs else float("nan"),
             capped_frac=float(np.mean([r["hyp_len"] >= 448 for r in recs])) if recs else float("nan"),
             empty_frac=float(np.mean([not r["hyp"] for r in recs])) if recs else float("nan"), decode_s_per_clip=t_dec / max(1, len(recs)))
    if meta: m.update(meta)
    return m


MATRIX_KEYS = ["variant", "split", "epoch", "stage", "stage_lang", "eval_lang", "n", "wer_raw", "wer_norm", "cer_norm", "sub", "dele", "ins", "hits",
               "nll", "wsr", "ref_wsr", "scd", "alpha", "mean_hyp_len", "capped_frac", "empty_frac", "decode_s_per_clip", "nll_s_per_clip",
               "job", "kind", "run_src", "corpus"]


def write_matrix(rows, path):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MATRIX_KEYS, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)


# ----------------------------------------------------------------------------- data: prepared corpora, never-trained FLEURS languages
def load_corpus(root, corpus, langs=STUDY):
    d = Path(root) / corpus
    return {lang: {s: L.load_rows(d, lang, s) for s in ("train", "validation", "test") if (d / lang / f"{s}.jsonl").exists()} for lang in langs}


def prepare_ready(corpus, ready_root, n_train, n_val, n_test, token=None):
    """Audited subset (same loader, seed 42, same sizes as the main study) moved to ready_root/<corpus>, audio paths rewritten."""
    import main_subset_loader as SL
    scratch = Path("/kaggle/temp/speech_subsets"); src = scratch / corpus; dst = Path(ready_root) / corpus
    if dst.exists() and str(dst.resolve()).startswith(str(Path(ready_root).resolve()) + os.sep): shutil.rmtree(dst)
    if scratch.exists():
        for p in scratch.iterdir():
            if p.is_dir() and (p / SL.MARKER).is_file(): SL.safe_cleanup(p)
    SL.prepare_subset(name=corpus, seed=42, n_train=n_train, n_validation=n_val, n_test=n_test, max_seconds=30, mdc_token=token, progress={})
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(src), str(dst))
    for f in dst.glob("*/*.jsonl"):
        rows = read_jsonl(f)
        for r in rows: r["audio"] = r["audio"].replace(str(src), str(dst), 1)
        write_jsonl(f, rows)
    (dst / "READY").write_text(corpus)
    return dst


def prepare_heldout(root, n=100, seed=42, max_seconds=30):
    """FLEURS test clips of never-trained languages; seeded shard order + bounded shuffle, so every session gets the same clips."""
    import main_subset_loader as SL
    from huggingface_hub import HfApi
    root = Path(root); done = [l for l in HELDOUT if (root / l / "test.jsonl").exists() and len(read_jsonl(root / l / "test.jsonl")) == n]
    if len(done) == len(HELDOUT): return root
    api = HfApi(); repo = "google/fleurs"
    revision = api.dataset_info(repo, revision="refs/convert/parquet").sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=revision)
    for lang, cfg in HELDOUT_CONFIGS.items():
        if lang in done: continue
        d = root / lang / "test"; d.mkdir(parents=True, exist_ok=True)
        matches = [f for f in files if f.startswith(f"{cfg}/test/") and f.endswith(".parquet")]
        if not matches: raise RuntimeError(f"no FLEURS test files for {cfg}")
        stream = SL.hf_stream(repo, revision, matches, root / "cache", seed); rows = []; seen = set()
        try:
            for i, r in enumerate(stream):
                text = str(r.get("transcription") or "").strip(); blob = r["audio"].get("bytes")
                if not text or not blob: continue
                dig = hashlib.sha256(blob).hexdigest()
                if dig in seen: continue
                sid = str(r["audio"].get("path") or f"test:{r.get('id')}:{i}")
                target = d / (hashlib.sha256(("test|" + sid).encode()).hexdigest() + ".flac")
                saved = SL.save_audio(blob, target, max_seconds)
                if saved is None: continue
                seen.add(dig); rows.append({"id": sid, "audio": str(target), "text": text, "duration": saved[0], "language": lang, "fleurs_config": cfg})
                if len(rows) == n: break
        finally:
            del stream; gc.collect()
        if len(rows) < n: raise RuntimeError(f"{cfg}: only {len(rows)} usable test clips")
        write_jsonl(root / lang / "test.jsonl", rows)
        print(f"[heldout] {lang} ({cfg}): {len(rows)} test clips", flush=True)
    (root / "manifest.json").write_text(json.dumps({"repo": repo, "revision": revision, "n": n, "seed": seed,
                                                    "ids": {l: [r["id"] for r in read_jsonl(root / l / "test.jsonl")] for l in HELDOUT}}, indent=1))
    return root


def load_heldout(root):
    return {l: read_jsonl(Path(root) / l / "test.jsonl") for l in HELDOUT if (Path(root) / l / "test.jsonl").exists()}


# ----------------------------------------------------------------------------- anchor pool (fixed, unlabeled, base-model pseudo-labels)
def build_anchor_pool(data, path, cfg):
    """Per study language: cfg['anchor_cand'] train clips (fixed RNG 0, same for every run), base greedy decode, keep clips whose
    pseudo-label is >= 90% target-script characters, non-empty and not capped; first cfg['anchor_keep'] in candidate order."""
    proc = L.get_processor(); tok = proc.tokenizer; tb = token_bytes()
    model = L.load_base().to(L.DEVICE).eval(); out = []; report = {}
    min_script = cfg.get("anchor_min_script", 0.9)
    for lang in STUDY:
        train = data[lang]["train"][: cfg["train_n"]]
        idx = sorted(random.Random(0).sample(range(len(train)), min(cfg["anchor_cand"], len(train))))
        cand = [train[i] for i in idx]; ds = L.ClipDataset(cand, lang); kept = []; rej = {"empty": 0, "capped": 0, "script": 0}
        loader = DataLoader(ds, batch_size=cfg["eval_bs"], shuffle=False, num_workers=L.NUM_WORKERS, collate_fn=L.collate)
        rowmap = {str(r["id"]): r for r in cand}
        for b in loader:
            seqs = L.decode_batch(model, b["input_features"].to(L.DEVICE), b["attention_mask"].to(L.DEVICE), lang).tolist()
            for i, s in enumerate(seqs):
                text_ids = []
                for t in s:
                    if t == tok.eos_token_id and text_ids: break
                    if t < len(tb) and tb[t]: text_ids.append(int(t))
                hyp = tok.decode(text_ids).strip()
                if not hyp: rej["empty"] += 1; continue
                if not cfg.get("anchor_allow_capped") and (len(text_ids) >= L.GEN_KW["max_new_tokens"] - 4 or tok.eos_token_id not in s): rej["capped"] += 1; continue
                if 1.0 - foreign_frac(hyp, lang) < min_script: rej["script"] += 1; continue
                r = rowmap[b["ids"][i]]
                kept.append({"lang": lang, "id": str(r["id"]), "audio": r["audio"], "hyp": hyp, "text_ids": text_ids})
        kept = kept[: cfg["anchor_keep"]]
        if len(kept) < max(2, cfg["anchor_keep"] // 4): raise RuntimeError(f"anchor pool for {lang}: only {len(kept)} usable clips {rej}")
        out += kept; report[lang] = dict(candidates=len(cand), kept=len(kept), rejected=rej)
        print(f"[anchors] {lang}: kept {len(kept)} of {len(cand)} candidates; rejected {rej}", flush=True)
    write_jsonl(path, out)
    Path(path).with_suffix(".report.json").write_text(json.dumps(dict(report, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()), indent=1))
    del model; gc.collect()
    if L.AMP_ON: torch.cuda.empty_cache()
    return report


class AnchorBank:
    """Anchor clips with precomputed features, labels (= pseudo-label in training format) and, per position, the UTF-8 state
    and whether the base token itself stays in the script (only those positions enter SA / KD)."""
    def __init__(self, path):
        proc = L.get_processor(); tok = proc.tokenizer; tb = token_bytes()
        self.items = {l: [] for l in STUDY}; self.sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for r in read_jsonl(path):
            lang = r["lang"]; tab = table(SCRIPT[lang])
            tok.set_prefix_tokens(language=L.LANG_CODES[lang], task="transcribe", predict_timestamps=False)
            labels = list(tok.prefix_tokens[1:]) + [int(t) for t in r["text_ids"]] + [tok.eos_token_id]
            pos, sts, pend = [], [], b""
            for j in range(3, len(labels)):
                si = tab.idx.get(pend); t = labels[j]
                if si is not None and tab.allow[si, t]: pos.append(j); sts.append(si)
                if t < len(tb) and tb[t]: pend = _pending(pend + tb[t])
            if not pos: continue
            audio, sr = sf.read(r["audio"], dtype="float32")
            enc = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, padding="max_length", truncation=False)
            self.items[lang].append(dict(lang=lang, script=SCRIPT[lang], feats=enc.input_features[0].float(), am=enc.attention_mask[0].long(),
                                         labels=torch.tensor(labels, dtype=torch.long), pos=torch.tensor(pos), st=torch.tensor(sts)))
        print("[anchors] bank:", {l: len(v) for l, v in self.items.items()}, flush=True)

    def sample(self, rng, langs):
        if len(langs) == ANCHORS_PER_UPDATE: return [rng.choice(self.items[l]) for l in langs]      # one clip from each other language
        pool = [it for l in langs for it in self.items[l]]
        return [rng.choice(pool) for _ in range(ANCHORS_PER_UPDATE)]


def aux_langs(stage, aux):
    if aux.get("seen_only"): return list(STUDY[: stage - 1])
    return [l for l in STUDY if l != STUDY[stage - 1]]


def aux_loss(model, picks, aux):
    """SA: -log(probability mass the model keeps on the anchor language's script), per position.
    KD: KL(base || model) over the full vocabulary at the same positions. Mean over positions. Also returns the mean in-script mass."""
    feats = torch.stack([p["feats"] for p in picks]).to(L.DEVICE); am = torch.stack([p["am"] for p in picks]).to(L.DEVICE)
    labs = pad_sequence([p["labels"] for p in picks], batch_first=True, padding_value=-100).to(L.DEVICE)
    kw = dict(input_features=feats, attention_mask=am, labels=labs, decoder_attention_mask=labs.ne(-100).long(), use_cache=False)
    with L.amp():
        zs_all = model(**kw).logits
    if aux["kind"] == "kd":
        with torch.no_grad(), adapter_scale(model, 0.0), L.amp():
            zt_all = model(**kw).logits
    losses, ps = [], []
    for i, p in enumerate(picks):
        pos = p["pos"].to(L.DEVICE); zs = zs_all[i, pos].float()
        m = table(p["script"]).allow_t(L.DEVICE)[p["st"].to(L.DEVICE)]
        if m.shape[1] < zs.shape[1]: m = F.pad(m, (0, zs.shape[1] - m.shape[1]), value=False)
        sa = torch.logsumexp(zs, -1) - torch.logsumexp(zs.masked_fill(~m, float("-inf")), -1)
        ps.append(torch.exp(-sa.detach()))
        if aux["kind"] == "sa": losses.append(sa)
        else:
            zt = zt_all[i, pos].float()
            losses.append(F.kl_div(F.log_softmax(zs, -1), F.log_softmax(zt, -1), log_target=True, reduction="none").sum(-1))
    loss = torch.cat(losses).mean()
    if not torch.isfinite(loss): raise FloatingPointError(f"non-finite {aux['kind']} loss")
    return loss, float(torch.cat(ps).mean())


# ----------------------------------------------------------------------------- training with the auxiliary loss
def train_stage_b(model, lang, rows, epochs, seed, stage, log_rows, deadline, aux=None, bank=None):
    """main_lib.train_stage plus one anchor micro-batch per optimizer update (loss weight lambda). Without aux, or when there is no
    anchor language yet (seen-only, stage 1), this IS main_lib.train_stage, so the plain runs match the main study exactly."""
    langs = aux_langs(stage, aux) if aux and aux["lam"] > 0 else []
    if not langs:
        tr = L.train_stage(model, lang, rows, epochs, seed, stage, log_rows, deadline)
        tr.update(aux_langs=[], median_aux_s=0.0); return tr
    ds = L.ClipDataset(rows, lang)
    gen = torch.Generator(); gen.manual_seed(seed * 100 + stage)
    loader = DataLoader(ds, batch_size=L.BATCH, shuffle=True, generator=gen, num_workers=L.NUM_WORKERS, collate_fn=L.collate,
                        pin_memory=L.AMP_ON, drop_last=True, persistent_workers=L.NUM_WORKERS > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    gated = [m for m in model.modules() if isinstance(m, L.CLoRALinear) and m.update_gate]
    opt = torch.optim.AdamW(params, lr=L.LR, weight_decay=L.WD)
    scaler = torch.amp.GradScaler("cuda" if L.AMP_ON else "cpu", enabled=L.AMP_ON)
    rng = random.Random(seed * 1000 + stage * 7 + 13)                 # anchor choice never touches the torch / global RNG
    model.train(); opt.zero_grad(set_to_none=True)
    if L.AMP_ON: torch.cuda.reset_peak_memory_stats(L.DEVICE)
    upd = micro = 0; upd_times = []; aux_times = []; recent = []; r_aux = []; r_ps = []; epoch_losses = []; completed = True
    L.sync(); t_stage = t = time.perf_counter()
    for ep in range(epochs):
        ep_loss = []
        for b in loader:
            with L.amp():
                loss = model(input_features=b["input_features"].to(L.DEVICE, non_blocking=True), attention_mask=b["attention_mask"].to(L.DEVICE, non_blocking=True),
                             labels=b["labels"].to(L.DEVICE, non_blocking=True), decoder_attention_mask=b["decoder_attention_mask"].to(L.DEVICE, non_blocking=True),
                             use_cache=False).loss
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss / L.ACCUM).backward(); lv = float(loss.detach()); ep_loss.append(lv); recent.append(lv); micro += 1
            if micro % L.ACCUM == 0:
                L.sync(); ta = time.perf_counter()
                a_loss, a_ps = aux_loss(model, bank.sample(rng, langs), aux)
                scaler.scale(aux["lam"] * a_loss).backward()
                L.sync(); aux_times.append(time.perf_counter() - ta); r_aux.append(float(a_loss.detach())); r_ps.append(a_ps)
                lr = L.LR * min(1.0, (upd + 1) / L.WARMUP)
                for g in opt.param_groups: g["lr"] = lr
                scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(params, L.CLIP))
                old_routes = [m.R_delta.detach().clone() for m in gated]
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                for m, o in zip(gated, old_routes): m.gate_update(o)
                upd += 1; L.sync(); now = time.perf_counter(); upd_times.append(now - t); t = now
                if upd % 25 == 0:
                    log_rows.append({"stage": stage, "lang": lang, "update": upd, "epoch": ep + 1, "loss": float(np.mean(recent)), "lr": lr,
                                     "grad_norm": gn if math.isfinite(gn) else float("nan"), "elapsed_s": time.perf_counter() - t_stage,
                                     "aux": float(np.mean(r_aux)), "anchor_inscript_mass": float(np.mean(r_ps))})
                    print(f"[train] stage{stage} {lang} ep{ep+1} upd{upd} loss={np.mean(recent):.3f} {aux['kind']}={np.mean(r_aux):.4f} "
                          f"in-script={np.mean(r_ps):.3f} lr={lr:.2e} {np.median(upd_times[-25:]):.2f}s/upd", flush=True)
                    recent = []; r_aux = []; r_ps = []
        epoch_losses.append(float(np.mean(ep_loss)) if ep_loss else float("nan"))
        if time.time() > deadline and ep + 1 < epochs:
            completed = False; break
    opt.zero_grad(set_to_none=True); del opt, scaler, loader
    med = float(np.median(upd_times)) if upd_times else float("nan")
    return {"stage": stage, "lang": lang, "updates": upd, "completed": completed, "epoch_losses": epoch_losses,
            "median_update_s": med, "train_s_per_example": med / (L.BATCH * L.ACCUM), "stage_wall_s": time.perf_counter() - t_stage,
            "n_clips": len(ds), "dropped": ds.dropped, "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(L.DEVICE)) if L.AMP_ON else 0,
            "aux_langs": langs, "median_aux_s": float(np.median(aux_times)) if aux_times else 0.0}


# ----------------------------------------------------------------------------- one new training run
_SPEC = re.compile(r"^(lora|lokr|clora|clorafix|clorafixfz)(?:\+(sa|kd)([0-9]*\.?[0-9]+)(s?))?$")


def parse_spec_b(spec):
    """'lora+sa1/high/r0/s1/all' (SA, lambda 1), 'lora+kd0.3/...' (KD), 'lora+sa1s/...' (SA, anchors only from languages already
    trained), 'lora/...' (plain, identical to the main study)."""
    tag, budget, r, s, scope = spec.strip().split("/")
    g = _SPEC.match(tag)
    if not g: raise ValueError(f"bad spec {spec}")
    base, kind, lam, seen = g.groups()
    sp = L.parse_spec(f"{base}/{budget}/{r}/{s}/{scope}")
    aux = None if kind is None else dict(kind=kind, lam=float(lam), seen_only=(seen == "s"))
    sp.update(spec=spec.strip(), tag=tag, aux=aux, name=f"{tag}_{budget}_{r}_{s}_{scope}")
    return sp


class Diverged(RuntimeError):
    pass


def _eval_study(model, data, cfg, run_dir, stage, stage_lang, rows_out, deadline, langs, variant):
    for lang in langs:
        if time.time() > deadline: raise TimeoutError("deadline reached during evaluation")
        rows = data[lang]["test"][: cfg["test_n"]]; p = Path(run_dir) / "predictions" / f"{variant}_stage{stage}_{lang}.jsonl"
        if variant == "main":
            m = L.evaluate(model, rows, lang, p, cfg["eval_bs"]); m.update(wsr_cols(p, lang), scd=False)
        else:
            m = decode_eval(model, rows, lang, p, cfg["eval_bs"], scd=True)
        m.update(stage=stage, stage_lang=stage_lang, eval_lang=lang, variant=variant, split="test")
        rows_out.append(m)
        print(f"[eval] {variant} stage{stage} {lang}: wer_norm={m['wer_norm']:.3f} wrong-script={m['wsr']:.3f} dec={m['decode_s_per_clip']:.2f}s/clip", flush=True)


def _eval_heldout(model, held, cfg, run_dir, stage, stage_lang, rows_out, deadline):
    for lang in HELDOUT:
        if lang not in held: continue
        if time.time() > deadline: raise TimeoutError("deadline reached during evaluation")
        m = decode_eval(model, held[lang][: cfg["heldout_n"]], lang, Path(run_dir) / "predictions" / f"heldout_stage{stage}_{lang}.jsonl", cfg["eval_bs"])
        m.update(stage=stage, stage_lang=stage_lang, eval_lang=lang, variant="heldout", split="heldout_test"); rows_out.append(m)
        print(f"[heldout] stage{stage} {lang}: wer_norm={m['wer_norm']:.3f} wrong-script={m['wsr']:.3f}", flush=True)


def run_one_b(sp, cfg, data, held, out_root, deadline, store, bank=None, cache_check=False):
    method, seed, scope, replay, aux = sp["method"], sp["seed"], sp["scope"], sp["replay"], sp["aux"]
    name = f"{cfg['dataset']}_{sp['name']}"; run_dir = Path(out_root) / name; run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("state") == "DONE":
        print(f"[skip] {name} already DONE", flush=True); return "DONE"
    t_run = time.time(); rows_out = []; train_log = []; stage_info = []; base_info = {"baseline_computed": False, "baseline_s": 0.0}
    conf = {**cfg, **{k: v for k, v in sp.items() if k != "aux"}, "method": sp["tag"], "base_method": method,
            "aux_kind": aux["kind"] if aux else None, "aux_lambda": aux["lam"] if aux else 0.0, "aux_seen_only": bool(aux and aux["seen_only"]),
            "anchors_per_update": ANCHORS_PER_UPDATE if aux else 0, "anchor_pool_sha256": bank.sha if (aux and bank) else None,
            "protocol": "optionB", "lr": L.LR, "wd": L.WD, "batch": L.BATCH, "accum": L.ACCUM, "warmup": L.WARMUP, "clip": L.CLIP,
            "gen_kw": L.GEN_KW, "langs": STUDY, "heldout_langs": list(held)}
    (run_dir / "config.json").write_text(json.dumps(conf, indent=2))
    status_path.write_text(json.dumps({"state": "RUNNING"}))
    model = None
    try:
        L.get_processor()
        if "rows" not in store:                                          # stage 0 (base model), once per worker
            t_b0 = time.time(); base0 = L.load_base().to(L.DEVICE); br = []
            if cache_check: L.decode_cache_check(base0, data[STUDY[0]]["validation"], STUDY[0], Path(out_root) / "decode_cache_check.json")
            _eval_study(base0, data, cfg, run_dir, 0, "none", br, deadline, STUDY, "main")
            if held: _eval_heldout(base0, held, cfg, run_dir, 0, "none", br, deadline)
            store["rows"] = br; store["dir"] = run_dir / "predictions"
            del base0; gc.collect()
            if L.AMP_ON: torch.cuda.empty_cache()
            base_info = {"baseline_computed": True, "baseline_s": time.time() - t_b0}
        else:
            (run_dir / "predictions").mkdir(exist_ok=True)
            for f in list(store["dir"].glob("main_stage0_*.jsonl")) + list(store["dir"].glob("heldout_stage0_*.jsonl")):
                shutil.copy2(f, run_dir / "predictions" / f.name)
        rows_out += [dict(r) for r in store["rows"]]
        write_matrix(rows_out, run_dir / "eval_matrix.csv")
        zs = {r["eval_lang"]: r["wer_norm"] for r in rows_out if r["variant"] == "main" and r["stage"] == 0}

        L.set_seed(seed)                                                 # right before install, as in main_lib.run_one
        rank = L.rank_for(method, sp["budget"], scope)
        model, info = L.install(L.load_base(), method, rank, scope); model = model.to(L.DEVICE)
        info["expected_params"] = L.BUDGET_PARAMS[sp["budget"]]
        if cfg["mode"] != "test" and not os.environ.get("MAIN_SKIP_SIZE_CHECK"):
            if info["target_layers"] != L.SCOPE_MODULES[scope]: raise AssertionError(f"wrong number of adapted modules: {info}")
            if abs(info["trainable_parameters"] - info["expected_params"]) / info["expected_params"] > 0.02: raise AssertionError(f"param budget mismatch: {info}")
        print(f"[run] {name}: {info} aux={aux}", flush=True)
        (run_dir / "adapter_info.json").write_text(json.dumps(info, indent=2))
        deltas = {}
        for k, lang in enumerate(STUDY, start=1):
            if time.time() > deadline: raise TimeoutError("deadline reached before stage")
            if method in L.CLORA_METHODS:
                for _, m in L.adapter_modules(model): m.begin_task(first=(k == 1))
            rows = L.stage_rows(k, data, cfg, replay, seed)
            print(f"[stage {k}] {lang}: {len(rows)} training clips ({len(rows) - cfg['train_n']} replay); anchors {aux_langs(k, aux) if aux else []}", flush=True)
            tr = train_stage_b(model, lang, rows, cfg["epochs"], seed, k, train_log, deadline, aux=aux, bank=bank)
            tr["replay_clips"] = len(rows) - cfg["train_n"]; stage_info.append(tr)
            torch.save(L.snapshot_state(model), run_dir / f"adapter_stage{k}.pt"); deltas[k] = L.collect_deltas(model)
            n0 = len(rows_out)
            _eval_study(model, data, cfg, run_dir, k, lang, rows_out, deadline, STUDY, "main")
            _eval_study(model, data, cfg, run_dir, k, lang, rows_out, deadline, STUDY if k == 3 else ("hindi",), "scd")
            if held and k in cfg["heldout_stages"]: _eval_heldout(model, held, cfg, run_dir, k, lang, rows_out, deadline)
            write_matrix(rows_out, run_dir / "eval_matrix.csv")
            bad = [r for r in rows_out[n0:] if r["variant"] == "main" and r["wer_norm"] > cfg.get("diverge_wer", 2.0)]
            if bad: raise Diverged(f"stage {k}: " + ", ".join(f"{r['eval_lang']} WER {r['wer_norm']:.2f}" for r in bad))
            if k == 1 and cfg.get("guard_gain") is not None:
                now = [r["wer_norm"] for r in rows_out[n0:] if r["variant"] == "main" and r["eval_lang"] == lang][0]
                gain = (zs[lang] - now) / zs[lang] if zs[lang] > 0 else 0.0
                print(f"[guard] stage-1 relative WER gain on {lang}: {gain*100:.1f}% (abort below {cfg['guard_gain']*100:.0f}%)", flush=True)
                if gain < cfg["guard_gain"]: raise L.EarlyStop(f"{name}: relative WER gain {gain*100:.1f}% < {cfg['guard_gain']*100:.0f}% after stage 1")
            if method in L.CLORA_METHODS and k < len(STUDY):
                for _, m in L.adapter_modules(model): m.consolidate()
            if not tr["completed"]: raise TimeoutError("deadline reached mid-stage; partial results saved")
        diag = {"cumulative_norm": {k: L.group_norms(d) for k, d in deltas.items()}}
        inc = {1: deltas[1]}
        for k in (2, 3): inc[k] = {n: deltas[k][n] - deltas[k - 1][n] for n in deltas[k]}
        diag["increment_norm"] = {k: L.group_norms(d) for k, d in inc.items()}
        diag["increment_cosine"] = {f"{a}_{b}": L.group_cos(inc[a], inc[b]) for a, b in ((1, 2), (1, 3), (2, 3))}
        (run_dir / "delta_stats.json").write_text(json.dumps(diag, indent=2)); del deltas, inc
        state = "DONE"
    except L.EarlyStop as exc:
        state = "ABORTED_GUARD"; (Path(out_root) / "ABORT_GUARD.txt").write_text(str(exc)); print(f"[GUARD] {exc}. No further training jobs.", flush=True)
    except Diverged as exc:
        state = "DIVERGED"; print(f"[DIVERGED] {name}: {exc}. Run stopped; queue continues.", flush=True)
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
        if L.AMP_ON: torch.cuda.empty_cache()
    write_matrix(rows_out, run_dir / "eval_matrix.csv")
    with open(run_dir / "train_log.csv", "w", newline="") as f:
        if train_log:
            keys = list(dict.fromkeys(k for r in train_log for k in r))
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in train_log]
    (run_dir / "timing.json").write_text(json.dumps({"stages": stage_info, "run_wall_s": time.time() - t_run, **base_info}, indent=2))
    status_path.write_text(json.dumps({"state": state, "wall_s": time.time() - t_run}))
    return state


def projected_train_h(sp, cfg, first):
    ds = cfg["dataset"]; exposures = cfg["epochs"] * sum(cfg["train_n"] + k * sp["replay"] for k in range(3))
    s_ex = L.CALIB_S_PER_EX[ds][sp["method"]] * L.SCOPE_FACTOR[sp["scope"]] * 1.03
    aux = sp["aux"]; fac = 1.0 if not aux else (1 + 1.0 / L.ACCUM) if aux["kind"] == "sa" else (1 + 1.33 / L.ACCUM)
    n_main = 9 * cfg["test_n"] + (3 * cfg["test_n"] if first else 0)
    n_dec = 5 * cfg["test_n"] + 4 * cfg["heldout_n"] * (len(cfg["heldout_stages"]) + (1 if first else 0))
    return (exposures * s_ex * fac + n_main * EV_MAIN[ds] + n_dec * EV_DEC[ds]) / 3600 + 0.05


# ----------------------------------------------------------------------------- re-decode jobs on saved runs (sessions B1, B6)
def job_name(job, dataset=None):
    if job["kind"] == "train": return f"{dataset}_{parse_spec_b(job['spec'])['name']}"
    return f"{job['kind']}_{job.get('run') or job['corpus'] + '_base'}"


def infer_clips(job, cfg):
    t, h = cfg["test_n"], cfg["heldout_n"]; k = job["kind"]
    if k == "p0": return t * len(job["items"])
    if k == "scd": return 5 * t if job.get("run") else 3 * t
    if k == "alpha": return len(job["alphas"]) * len(job["langs"]) * t
    if k == "heldout": return len(job["stages"]) * 2 * len(HELDOUT) * h
    if k == "wise": return len(job["alphas"]) * 3 * t
    raise ValueError(k)


def projected_infer_h(job, cfg):
    return infer_clips(job, cfg) * EV_DEC[job["corpus"]] * 1.1 / 3600 + 0.02


def infer_jobs(corpus, runs, mode):
    """Re-decode jobs for one corpus, most important first. `runs` = saved run names available in the checkpoint package."""
    have = set(r for r in runs if r.startswith(corpus + "_"))
    nm = lambda m, b, rp, s, sc="all": f"{corpus}_{m}_{b}_r{rp}_s{s}_{sc}"
    r500 = [nm(m, "high", 500, s) for s in (1, 2, 3) for m in ("lora", "lokr", "clora") if nm(m, "high", 500, s) in have]
    r0 = [nm(m, "high", 0, 1) for m in ("lora", "lokr", "clora") if nm(m, "high", 0, 1) in have]
    fz = sorted(r for r in have if "_clorafixfz_" in r)
    rest = sorted(have - set(r500) - set(r0) - set(fz))
    stage1 = {}
    for r in r500 + r0 + fz + rest:                                    # one stage-1 adapter per method/budget/seed/scope (stage 1 has no replay)
        g = re.match(rf"^{corpus}_([a-z]+)_(high|low)_r(\d+)_s(\d+)_([a-z]+)$", r).groups()
        key = (g[0], g[1], g[3], g[4])
        if key not in stage1 or (stage1[key][1] == "0" and g[2] != "0"): stage1[key] = (r, g[2])
    s1 = [v[0] for v in stage1.values()]; s1_main = [r for r in s1 if "_high_" in r and r.endswith("_all") and "_clorafixfz_" not in r]
    jobs = [{"kind": "p0", "corpus": corpus, "items": [it for it in P0_ITEMS[corpus] if it[0] in have]}]
    jobs.append({"kind": "scd", "corpus": corpus, "run": None})
    jobs += [{"kind": "scd", "corpus": corpus, "run": r} for r in r500[:3] + r0 + r500[3:]]
    if corpus == "fleurs":
        jobs.append({"kind": "heldout", "corpus": corpus, "run": None, "stages": [0]})
        jobs += [{"kind": "heldout", "corpus": corpus, "run": r, "stages": [3] if "_r0_" in r else [1, 3]} for r in r500 + r0 + fz]
    jobs += [{"kind": "alpha", "corpus": corpus, "run": r, "stage": 1, "alphas": [0.25, 0.5, 0.75] + ([1.25] if corpus == "fleurs" else []),
              "langs": ["persian", "hindi"]} for r in s1_main]
    if corpus == "fleurs":
        jobs += [{"kind": "wise", "corpus": corpus, "run": r, "stage": 3, "alphas": [0.5, 0.75]} for r in r500 + r0]
    jobs += [{"kind": "scd", "corpus": corpus, "run": r} for r in fz + rest]
    jobs += [{"kind": "alpha", "corpus": corpus, "run": r, "stage": 1, "alphas": [0.25, 0.5, 0.75], "langs": ["persian", "hindi"]}
             for r in s1 if r not in s1_main]
    if mode == "smoke":
        pick = lambda k, n=1: [j for j in jobs if j["kind"] == k][:n]
        sm = [dict(jobs[0], items=jobs[0]["items"][:2])] + pick("scd", 2) + pick("heldout", 2)
        sm += [dict(j, alphas=[0.5]) for j in pick("alpha")] + [dict(j, alphas=[0.5]) for j in pick("wise")]
        sm = [dict(j, stages=[1]) if (j["kind"] == "heldout" and j.get("run")) else j for j in sm]
        return sm
    return jobs


class Context:
    """Lazily loaded data shared by the jobs of one worker."""
    def __init__(self, data_root, heldout_root, ckpt_index, out, cfg, deadline):
        self.data_root, self.heldout_root, self.out, self.cfg, self.deadline = Path(data_root), heldout_root, Path(out), cfg, deadline
        self.ckpt = json.loads(Path(ckpt_index).read_text()) if ckpt_index else {}
        self._data = {}; self._held = None; self.bank = None

    def data(self, corpus, wait=True):
        if corpus in self._data: return self._data[corpus]
        d = self.data_root / corpus
        while wait and not (d / "READY").exists():
            if (d.parent / f"{corpus}.FAILED").exists() or time.time() > self.deadline: return None
            print(f"[worker] waiting for {corpus} data ...", flush=True); time.sleep(60)
        self._data[corpus] = load_corpus(self.data_root, corpus); return self._data[corpus]

    def held(self):
        if self._held is None: self._held = load_heldout(self.heldout_root) if self.heldout_root else {}
        return self._held


def _gate_path(ctx, corpus):
    return ctx.out / "infer" / f"P0_GATE_{corpus}.json"


def run_p0(job, ctx, d):
    """Re-decode stored predictions with the packaged adapters: same batching and order, must reproduce WER (<= 1.5 pts) and most
    transcripts exactly, and the prepared test clips must be the packaged ones. Inference jobs of the corpus start only if it passes."""
    cfg = ctx.cfg; corpus = job["corpus"]; data = ctx.data(corpus); items = []; ok = data is not None
    try:
        if data is not None:
            for lang in STUDY:
                f = ctx.ckpt.get("testids", {}).get(f"{corpus}_{lang}")
                pkg = json.loads(Path(f).read_text())[: cfg["test_n"]] if f else []
                mine = [str(r["id"]) for r in data[lang]["test"][: cfg["test_n"]]]
                same = mine == pkg
                items.append(dict(check="test_ids", lang=lang, same=same, n=len(mine)))
                if not same and cfg["mode"] != "smoke": ok = False
            for run, stage, lang in job["items"]:
                rd = Path(ctx.ckpt["runs"][run]); model, _ = build_from_ckpt(rd); load_stage(model, rd, stage)
                p = d / "predictions" / f"p0_{run}_stage{stage}_{lang}.jsonl"
                m = decode_eval(model, data[lang]["test"][: cfg["test_n"]], lang, p, cfg["eval_bs"])
                ref = {str(r["id"]): r for r in read_jsonl(Path(ctx.ckpt["p0_refs"][run]) / f"main_stage{stage}_{lang}.jsonl")}
                new = [r for r in read_jsonl(p) if str(r["id"]) in ref]
                exact = float(np.mean([r["hyp"] == ref[str(r["id"])]["hyp"] for r in new])) if new else 0.0
                w_old = L.score([r["ref"] for r in new], [ref[str(r["id"])]["hyp"] for r in new], lang)["wer_norm"] if new else float("nan")
                w_new = L.score([r["ref"] for r in new], [r["hyp"] for r in new], lang)["wer_norm"] if new else float("nan")
                tol, need = (1.5, 0.7) if cfg["mode"] == "full" else (10.0, 0.5)   # smoke: 8 clips, other batch size
                good = len(new) == len(read_jsonl(p)) and abs(w_new - w_old) * 100 <= tol and exact >= need
                ok = ok and good
                items.append(dict(check="redecode", run=run, stage=stage, lang=lang, n=len(new), exact_match=exact, wer_stored=w_old, wer_now=w_new, ok=good))
                print(f"[p0] {run} stage{stage} {lang}: exact {exact:.2f}, WER stored {w_old:.4f} now {w_new:.4f} -> {'ok' if good else 'MISMATCH'}", flush=True)
                del model; gc.collect()
    except Exception as exc:
        ok = False; items.append(dict(check="error", error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        _gate_path(ctx, corpus).parent.mkdir(parents=True, exist_ok=True)
        _gate_path(ctx, corpus).write_text(json.dumps({"pass": bool(ok), "items": items}, indent=1))
        print(f"[p0] {corpus}: {'PASS' if ok else 'FAIL (no re-decode jobs will run for this corpus)'}", flush=True)
    return [dict(it, job=d.name, kind="p0", corpus=corpus) for it in items]


def run_infer(job, ctx):
    name = job_name(job); d = ctx.out / "infer" / name; d.mkdir(parents=True, exist_ok=True); sp = d / "status.json"
    if sp.exists() and json.loads(sp.read_text()).get("state") == "DONE": return "DONE"
    sp.write_text(json.dumps({"state": "RUNNING"})); t0 = time.time(); cfg = ctx.cfg; rows = []; model = None
    try:
        if job["kind"] == "p0":
            rows = run_p0(job, ctx, d)
        else:
            gp = _gate_path(ctx, job["corpus"])
            while not gp.exists():
                if time.time() > ctx.deadline: raise TimeoutError("deadline reached waiting for the P0 gate")
                time.sleep(30)
            if not json.loads(gp.read_text())["pass"]:
                sp.write_text(json.dumps({"state": "SKIPPED_GATE"})); return "SKIPPED_GATE"
            data = ctx.data(job["corpus"])
            if data is None: sp.write_text(json.dumps({"state": "SKIPPED_NO_DATA"})); return "SKIPPED_NO_DATA"
            run = job.get("run"); rd = Path(ctx.ckpt["runs"][run]) if run else None
            model = build_from_ckpt(rd)[0] if run else L.load_base().to(L.DEVICE).eval()
            meta = dict(job=name, kind=job["kind"], run_src=run or "base", corpus=job["corpus"])

            def ev(rows_, lang, stage, variant, scd=False, alpha=1.0):
                if time.time() > ctx.deadline: raise TimeoutError("deadline reached during re-decoding")
                tag = f"{variant}_stage{stage}_{lang}" + (f"_a{alpha:g}" if alpha != 1.0 else "") + ("_scd" if scd else "")
                m = decode_eval(model, rows_, lang, d / "predictions" / f"{tag}.jsonl", cfg["eval_bs"], scd=scd,
                                meta=dict(meta, stage=stage, variant=variant, eval_lang=lang, alpha=alpha))
                rows.append(m); print(f"[{job['kind']}] {name} {tag}: wer_norm={m['wer_norm']:.3f} wrong-script={m['wsr']:.3f}", flush=True)
            test = lambda lang: data[lang]["test"][: cfg["test_n"]]
            k = job["kind"]
            if k == "scd":
                plan = ((1, ("hindi",)), (2, ("hindi",)), (3, STUDY)) if run else ((0, STUDY),)
                for stage, langs in plan:
                    if stage: load_stage(model, rd, stage)
                    for lang in langs: ev(test(lang), lang, stage, "scd", scd=True)
            elif k in ("alpha", "wise"):
                load_stage(model, rd, job["stage"])
                for a in job["alphas"]:
                    with adapter_scale(model, a):
                        for lang in job.get("langs", STUDY): ev(test(lang), lang, job["stage"], k, alpha=a)
            elif k == "heldout":
                held = ctx.held()
                for stage in job["stages"]:
                    if stage: load_stage(model, rd, stage)
                    for scd in (False, True):
                        for lang in HELDOUT:
                            if lang in held: ev(held[lang][: cfg["heldout_n"]], lang, stage, "heldout", scd=scd)
            else: raise ValueError(k)
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(d / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
        sp.write_text(json.dumps({"state": "DONE", "wall_s": time.time() - t0})); return "DONE"
    except BaseException as exc:
        import traceback
        sp.write_text(json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})); raise
    finally:
        del model; gc.collect()
        if L.AMP_ON: torch.cuda.empty_cache()


def ckpt_index(search_root, out_path, extract_to="/kaggle/temp/optb_ckpt"):
    """Finds the checkpoint package under /kaggle/input (Kaggle unzips uploads; plain zips are extracted here) and writes an index."""
    root = Path(search_root)
    if not list(root.rglob("MANIFEST_optionB_ckpt_part*.json")):
        import zipfile
        for z in sorted(root.rglob("optionB_ckpt_part*.zip")):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.startswith("optionB_ckpt/") and ".." not in n: zf.extract(n, extract_to)
        root = Path(extract_to)
    runs, refs, tids, mans = {}, {}, {}, []
    for f in root.rglob("MANIFEST_optionB_ckpt_part*.json"): mans.append(json.loads(f.read_text()))
    for f in root.rglob("adapter_stage3.pt"):
        d = f.parent
        if all((d / x).exists() for x in ("adapter_stage1.pt", "adapter_stage2.pt", "config.json", "adapter_info.json")): runs[d.name] = str(d)
    for f in root.rglob("p0_refs/*/*.jsonl"): refs[f.parent.name] = str(f.parent)
    for f in root.rglob("testids/*.json"): tids[f.stem] = str(f)
    want = sum(m["n_runs"] for m in mans)
    idx = dict(runs=runs, p0_refs=refs, testids=tids, manifests=len(mans), expected_runs=want)
    Path(out_path).write_text(json.dumps(idx, indent=1))
    return idx


# ----------------------------------------------------------------------------- session summary
def summarize(out):
    import pandas as pd
    out = Path(out); lines = []
    P = lambda s="": (lines.append(s), print(s))
    runs = []
    for st in sorted(out.glob("*/status.json")):
        d = st.parent
        if not (d / "eval_matrix.csv").exists(): continue
        c = json.loads((d / "config.json").read_text()); m = pd.read_csv(d / "eval_matrix.csv")
        def g(variant, stage, lang, col="wer_norm"):
            q = m[(m.variant == variant) & (m.stage == stage) & (m.eval_lang == lang)]
            return float(q[col].iloc[0]) * 100 if len(q) and col in q else float("nan")
        r = dict(run=d.name, state=json.loads(st.read_text()).get("state"), aux=c.get("aux_kind"), lam=c.get("aux_lambda"), seen_only=c.get("aux_seen_only"),
                 fa_own=g("main", 1, "persian"), fa_final=g("main", 3, "persian"), ar_own=g("main", 2, "arabic"), ar_final=g("main", 3, "arabic"),
                 hi_final=g("main", 3, "hindi"), hi_wsr_st1=g("main", 1, "hindi", "wsr"), hi_wsr_st1_scd=g("scd", 1, "hindi", "wsr"),
                 hi_wer_st1=g("main", 1, "hindi"), hi_wer_st1_scd=g("scd", 1, "hindi"), fa_wsr_final=g("main", 3, "persian", "wsr"),
                 ar_wsr_final=g("main", 3, "arabic", "wsr"), fa_final_scd=g("scd", 3, "persian"), ar_final_scd=g("scd", 3, "arabic"))
        r["forgetting"] = np.nanmean([r["fa_final"] - r["fa_own"], r["ar_final"] - r["ar_own"]])
        r["avg_final_wer"] = np.nanmean([r["fa_final"], r["ar_final"], r["hi_final"]])
        for l in HELDOUT: r[f"{l}_wsr_final"] = g("heldout", 3, l, "wsr")
        runs.append(r)
    if runs:
        R = pd.DataFrame(runs); R.to_csv(out / "optb_runs_summary.csv", index=False)
        P("## New training runs (WER and wrong-script in %)")
        P(R.round(2).to_markdown(index=False)); P()
    mets = [pd.read_csv(f) for f in sorted(out.glob("infer/*/metrics.csv"))]
    if mets:
        M = pd.concat(mets, ignore_index=True); M.to_csv(out / "optb_infer_metrics.csv", index=False)
        cols = [c for c in ("job", "kind", "run_src", "stage", "eval_lang", "alpha", "scd", "n", "wer_norm", "wsr", "exact_match", "wer_stored", "wer_now", "ok", "same") if c in M]
        P("## Re-decode jobs (first 60 rows; full table in optb_infer_metrics.csv)")
        P(M[cols].head(60).round(4).to_markdown(index=False)); P()
    states = {}
    for st in sorted(out.glob("infer/*/status.json")): states[st.parent.name] = json.loads(st.read_text()).get("state")
    if states:
        P("## Re-decode job states"); P(pd.Series(states).value_counts().to_frame("jobs").to_markdown()); P()
    (out / "optb_report.md").write_text("\n".join(lines), encoding="utf-8")
