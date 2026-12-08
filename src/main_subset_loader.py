"""Kaggle subset preparation. Imported without triggering downloads or cleanup."""
import csv
import sys
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import tarfile
from pathlib import Path

# WorldSpeech ar_eg alone has only ~3.3k segments (too few for a 200-clip group-disjoint validation split).
# For WorldSpeech, Arabic pools these configs. Shard order is seeded-shuffled across configs, so mixing is roughly
# proportional to shard count (ar_eg is a tiny share). FLEURS keeps its own ar_eg config.
WS_ARABIC_CONFIGS = ("ar_eg", "ar_iq", "ar_kw")
LANGUAGES = {"persian": ("fa_ir", "fa"), "arabic": ("ar_eg", "ar"), "hindi": ("hi_in", "hi")}
CV_IDS = {"fa": "cmu5xazgy00finq074vaqo1b3", "ar": "cmu5wom3z00ceo107guxtg4xa", "hi": "cmu5vlext009to107ev1s9lk8"}
MDC_API = "https://mozilladatacollective.com/api"
WS_REVISION = "b76b85395039f50332fbc421f7c098ee2f2653d7"
MARKER = ".speech-subset-owned"
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
TEXT_ACCEPT = None  # Optional caller-supplied tokenizer eligibility check.


def stable_number(value):
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def recording_group(row):
    """Recording separation, not a claim of speaker-disjoint evaluation."""
    source = str(row.get("source") or "")
    url = str(row.get("source_url") or "").strip()
    if url:
        return source + "|" + url
    segment = str(row.get("segment_id") or "")
    match = re.match(r"^(voa_fa_\d+)_seg\d+$", segment)
    if match:
        return source + "|" + match.group(1)
    date = str(row.get("session_date") or "").strip()
    if source and date:  # coarse fallback (whole source/day is one group): conservative against recording leakage
        return source + "|date:" + date
    raise ValueError(f"Cannot identify recording for {segment!r}; define its grouping before splitting.")


def check_space(root, minimum_gib=2):
    free = shutil.disk_usage(root).free / 2**30
    if free < minimum_gib:
        raise RuntimeError(f"Only {free:.2f} GiB free; stopped to preserve {minimum_gib} GiB headroom.")


def safe_cleanup(root):
    """Delete only a marked, direct child of the designated Kaggle scratch folder."""
    root = Path(root)
    base = Path("/kaggle/temp/speech_subsets").resolve()
    if root.is_symlink() or root.resolve().parent != base or not (root / MARKER).is_file():
        raise ValueError("Refusing cleanup: unexpected directory or missing ownership marker.")
    gc.collect()
    shutil.rmtree(root)
    print(f"Deleted temporary data: {root}")


def save_audio(blob, destination, max_seconds=30):
    """Validate, resample, and write one clip; return None for unusable clips."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    try:
        handle = io.BytesIO(blob)
        info = sf.info(handle)
        if info.samplerate <= 0 or not 0 < info.frames / info.samplerate <= max_seconds:
            return None
        handle.seek(0)
        samples, rate = sf.read(handle, dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if not samples.size or not np.isfinite(samples).all():
            return None
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            samples = resample_poly(samples, 16000 // divisor, rate // divisor)
        samples = np.clip(samples, -1, 1)
    except (RuntimeError, ValueError, OSError):
        return None
    # Disk/write failures propagate; they must not be mistaken for bad input audio.
    sf.write(destination, samples, 16000, format="FLAC", subtype="PCM_16")
    canonical, _ = sf.read(destination, dtype="int16", always_2d=False)
    return len(samples) / 16000, hashlib.sha256(canonical.astype("<i2").tobytes()).hexdigest()


class Selection:
    def __init__(self, root, language, counts, seed, max_seconds, shared_hashes=None):
        self.root, self.language = root, language
        self.counts, self.seed, self.max_seconds = counts, seed, max_seconds
        self.rows = {split: [] for split in counts}
        self.hashes = set()
        self.canonical_hashes = shared_hashes if shared_hashes is not None else set()
        self.rejected = 0
        for split in counts:
            (root / language / split).mkdir(parents=True)

    def full(self, split=None):
        return (len(self.rows[split]) == self.counts[split]) if split else all(self.full(s) for s in self.counts)

    def offer(self, split, sample_id, text, blob, group="", source="", priority=None):
        if not str(text or "").strip() or (TEXT_ACCEPT is not None and not TEXT_ACCEPT(str(text).strip(), self.language)):
            self.rejected += 1
            return
        existing = self.rows[split]
        worst = max(existing, key=lambda r: r["priority"]) if existing else None
        if self.full(split) and (priority is None or priority >= worst["priority"]):
            return
        digest = hashlib.sha256(blob).hexdigest()
        if digest in self.hashes:
            return
        check_space(self.root)
        filename = hashlib.sha256((split + "|" + sample_id).encode()).hexdigest() + ".flac"
        target = self.root / self.language / split / filename
        if target.exists():
            return
        saved = save_audio(blob, target, self.max_seconds)
        if saved is None:
            self.rejected += 1
            return
        duration, canonical_hash = saved
        if canonical_hash in self.canonical_hashes:
            target.unlink()
            self.rejected += 1
            return
        row = {"id": sample_id, "audio": str(target), "text": str(text).strip(),
               "transcription": str(text).strip(), "language": self.language,
               "split": split, "duration": duration, "sampling_rate": 16000,
               "recording_group": group, "source": source, "original_sha256": digest,
               "canonical_audio_sha256": canonical_hash,
               "priority": priority if priority is not None else len(existing)}
        if self.full(split):
            Path(worst["audio"]).unlink()
            self.hashes.remove(worst["original_sha256"])
            self.canonical_hashes.remove(worst["canonical_audio_sha256"])
            existing.remove(worst)
        existing.append(row)
        self.hashes.add(digest)
        self.canonical_hashes.add(canonical_hash)

    def finish(self):
        actual = {s: len(v) for s, v in self.rows.items()}
        if actual != self.counts:
            raise RuntimeError(f"{self.language}: wanted {self.counts}, found {actual}. "
                               "No complete subset was declared; inspect filtering/grouping or choose another seed.")
        groups = [{r["recording_group"] for r in self.rows[s] if r["recording_group"]} for s in self.counts]
        if groups[0] & groups[1]:
            raise RuntimeError("A recording/speaker group occurs in both splits.")
        for split, rows in self.rows.items():
            rows.sort(key=lambda r: (r["priority"], r["id"]))
            path = self.root / self.language / f"{split}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{self.language}: {actual}; rejected {self.rejected} unusable clips", flush=True)
        return self.rows


def hf_stream(repo, revision, files, cache, seed):
    from datasets import Audio, load_dataset
    from huggingface_hub import hf_hub_url
    files = sorted(files)
    random.Random(seed).shuffle(files)
    urls = [hf_hub_url(repo, f, repo_type="dataset", revision=revision) for f in files]
    stream = load_dataset("parquet", data_files={"train": urls}, split="train",
                          streaming=True, cache_dir=str(cache))
    stream = stream.cast_column("audio", Audio(decode=False))
    # Bounded shuffle, not a globally uniform sample. Avoid keeping thousands of audio blobs in RAM.
    return stream.shuffle(seed=seed, buffer_size=16)


def prepare_hf(name, root, counts, seed, max_seconds, progress):
    from huggingface_hub import HfApi
    api = HfApi()
    repo = "google/fleurs" if name == "fleurs" else "disco-eth/WorldSpeech"
    requested = "refs/convert/parquet" if name == "fleurs" else WS_REVISION
    revision = api.dataset_info(repo, revision=requested).sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=revision)
    selections = {}
    shared_hashes = set()
    for language, (config, _) in LANGUAGES.items():
        pick = Selection(root, language, counts, seed, max_seconds, shared_hashes)
        train_groups, val_groups = set(), set()     # WorldSpeech: each recording group goes to exactly one of train / validation
        splits = counts if name == "fleurs" else (["test", "train"] if "test" in counts else ["train"])
        ws_configs = WS_ARABIC_CONFIGS if (name == "worldspeech" and language == "arabic") else (config,)
        for original_split in splits:
            if name == "fleurs":
                matches = [f for f in files if f.startswith(f"{config}/{original_split}/") and f.endswith(".parquet")]
            else:
                matches = [f for f in files if any(f.startswith(f"data/{c}/") for c in ws_configs) and original_split in Path(f).name and f.endswith(".parquet")]
            if not matches:
                raise RuntimeError(f"No files found: {repo}/{config}/{original_split}")
            # Leakage guard (WorldSpeech): the original train shards can contain recordings that are also in the selected test set.
            # Skip any train-shard row whose recording group is already in the selected test split.
            test_groups = {r["recording_group"] for r in pick.rows.get("test", []) if r["recording_group"]} if original_split == "train" else set()
            stream = hf_stream(repo, revision, matches, root / "cache", seed)
            try:
                for index, row in enumerate(stream):
                    if name == "worldspeech":
                        group = recording_group(row)
                        if group in test_groups: continue
                        if original_split == "test": split = "test"
                        elif group in val_groups: split = "validation"
                        elif group in train_groups: split = "train"
                        # a new group goes to validation by its hash, or whenever train is already full (languages with few, large
                        # recording groups, e.g. WorldSpeech Hindi, otherwise never fill validation); groups stay disjoint either way
                        elif stable_number(f"{seed}|{group}") % 10 == 0 or pick.full("train"): split = "validation"; val_groups.add(group)
                        else: split = "train"; train_groups.add(group)
                        text, sample_id = row.get("human_transcript"), str(row["segment_id"])
                    else:
                        group, split, text = "", original_split, row.get("transcription")
                        sample_id = str(row["audio"].get("path") or f"{original_split}:{row.get('id')}:{index}")
                    if not pick.full(split):
                        blob = row["audio"].get("bytes")
                        if not blob:
                            raise RuntimeError("Expected embedded Parquet audio bytes; source format changed.")
                        pick.offer(split, sample_id, text, blob, group, str(row.get("source") or repo))
                    if (index + 1) % 250 == 0:
                        print(language, {s: len(v) for s, v in pick.rows.items()}, flush=True)
                    if ((name == "fleurs" or original_split == "test") and pick.full(original_split)) or pick.full():
                        break
            finally:
                del stream
                gc.collect()
        selections[language] = pick.finish()
        progress[language] = selections[language]
    return selections, {"repo": repo, "revision": revision, "selection": "seeded shard order and bounded shuffle; not globally uniform",
                        "worldspeech_arabic_configs": list(WS_ARABIC_CONFIGS) if name == "worldspeech" else None}


# >>> MDC_RATE_LIMIT_PATCH (added by the pre-flight notebook) >>>
# Why: the original asked Mozilla for a fresh download link on EVERY archive pass (2 per language, again for the
# full-size data) with no retry, so ~12 back-to-back calls ended in HTTP 429 and the whole data phase died.
# Now: one link per language, cached and reused across passes and phases; 429/5xx wait (honouring Retry-After)
# and retry; an expired link is refreshed once. The cache lives in /tmp (never in /kaggle/working outputs).
import time as _mdc_time
_MDC_CACHE = Path("/tmp/mdc_url_cache.json")
_MDC_URL_TTL = 40 * 60       # reuse a link for up to 40 min; an expired link is refreshed automatically anyway
_MDC_MIN_GAP = 20            # seconds between authorization calls
_MDC_MAX_WAIT = 45 * 60      # give up after 45 min of rate limiting on one language


def _mdc_cache():
    try:
        return json.loads(_MDC_CACHE.read_text())
    except Exception:
        return {}


def _mdc_save(cache):
    try:
        _MDC_CACHE.write_text(json.dumps(cache))
    except Exception:
        pass


def mdc_url(dataset_id, token, refresh=False):
    import requests
    cache = _mdc_cache()
    hit = cache.get(dataset_id)
    if hit and not refresh and _mdc_time.time() - hit["t"] < _MDC_URL_TTL:
        return hit["url"]
    start, delay, attempt = _mdc_time.time(), 60, 0
    while True:
        gap = _MDC_MIN_GAP - (_mdc_time.time() - cache.get("_last_call", 0))
        if gap > 0:
            _mdc_time.sleep(gap)
        attempt += 1
        status, body, retry_after = None, "", None
        try:
            response = requests.post(f"{MDC_API}/datasets/{dataset_id}/download",
                                     headers={"Authorization": f"Bearer {token}"}, timeout=60)
            status, body, retry_after = response.status_code, response.text[:300], response.headers.get("Retry-After")
        except requests.RequestException as error:
            body = str(error)[:300]
        cache["_last_call"] = _mdc_time.time()
        if status == 200:
            url = response.json()["downloadUrl"]
            cache[dataset_id] = {"url": url, "t": _mdc_time.time()}
            _mdc_save(cache)
            print(f"[mdc] {dataset_id}: download link OK (attempt {attempt})", flush=True)
            return url
        _mdc_save(cache)
        if status is None or status == 429 or status >= 500:
            wait = int(retry_after) if (retry_after or "").strip().isdigit() else delay
            wait = max(30, min(wait, 15 * 60))
            waited = _mdc_time.time() - start
            if waited + wait > _MDC_MAX_WAIT:
                raise RuntimeError(f"Mozilla still answering HTTP {status} for {dataset_id} after {attempt} attempts over "
                                   f"{waited / 60:.0f} min. Server said: {body!r}. This looks like a quota on your account, "
                                   "not a code problem: wait a few hours (or until tomorrow) and run the notebook again.")
            print(f"[mdc] {dataset_id}: HTTP {status} (Retry-After={retry_after}); waiting {wait} s, then retrying "
                  f"[attempt {attempt}, {waited / 60:.1f} min so far]. Server said: {body!r}", flush=True)
            _mdc_time.sleep(wait)
            delay = min(delay * 2, 600)
            continue
        raise RuntimeError(f"Mozilla download authorization failed ({status}). Server said: {body!r}. "
                           "Check MDC_API_KEY and accept the selected release's terms on Mozilla Data Collective.")


def cv_members(dataset_id, token):
    """Sequential gzip stream: no full archive written and no tar paths extracted."""
    import requests
    response = None
    for attempt in range(5):
        url = mdc_url(dataset_id, token, refresh=attempt > 0 and response is not None and response.status_code in (400, 401, 403, 404))
        response = requests.get(url, stream=True, timeout=(30, 180))
        if response.status_code == 200:
            break
        code = response.status_code
        response.close()
        if code in (400, 401, 403, 404):
            print(f"[mdc] {dataset_id}: download link rejected (HTTP {code}); requesting a fresh one", flush=True)
            continue
        if code == 429 or code >= 500:
            wait = 60 * (2 ** attempt)
            print(f"[mdc] {dataset_id}: archive server HTTP {code}; waiting {wait} s", flush=True)
            _mdc_time.sleep(wait)
            continue
        break
    with response:
        if response.status_code != 200:
            raise RuntimeError(f"Archive transfer failed (HTTP {response.status_code}); retry preparation.")
        response.raw.decode_content = True
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                if member.isfile():
                    yield archive, member
# <<< MDC_RATE_LIMIT_PATCH <<<


def prepare_cv(root, counts, seed, max_seconds, token, progress):
    selections = {}
    shared_hashes = set()
    for language, (_, locale) in LANGUAGES.items():
        dataset_id = CV_IDS[locale]
        split_files = {"train.tsv": "train", "dev.tsv": "validation"}
        if "test" in counts:
            split_files["test.tsv"] = "test"
        print(f"{language}: scanning archive for {list(split_files)} (no archive stored)", flush=True)
        metadata = {}
        members = cv_members(dataset_id, token)
        try:
            for archive, member in members:
                basename = Path(member.name).name
                if basename in split_files and locale in Path(member.name).parts:
                    with archive.extractfile(member) as handle:
                        text = handle.read().decode("utf-8-sig")
                        metadata[basename] = list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))   # CV TSVs are unquoted; a stray " must not swallow lines
                if len(metadata) == len(split_files):
                    break
        finally:
            members.close()
        if len(metadata) != len(split_files):
            raise RuntimeError(f"Missing official splits in {dataset_id}")
        speakers = [{r.get("client_id") for r in metadata[f] if r.get("client_id")} for f in split_files]
        if any(a & b for i, a in enumerate(speakers) for b in speakers[i + 1:]):
            raise RuntimeError("Official CV split speakers overlap; resolve the split before training.")
        candidates = {}
        for filename, split in split_files.items():
            rows = metadata[filename]
            random.Random(seed).shuffle(rows)
            for rank, row in enumerate(rows):
                clip = Path(row["path"]).name
                if clip in candidates:
                    raise RuntimeError(f"Duplicate or cross-split clip: {clip}")
                candidates[clip] = (split, rank, row)
        pick = Selection(root, language, counts, seed, max_seconds, shared_hashes)
        print(f"{language}: second archive pass; retaining only {sum(counts.values())} clips", flush=True)
        for archive, member in cv_members(dataset_id, token):
            candidate = candidates.get(Path(member.name).name)
            if not candidate or "clips" not in Path(member.name).parts:
                continue
            split, rank, row = candidate
            if pick.full(split) and rank >= max(r["priority"] for r in pick.rows[split]):
                continue
            with archive.extractfile(member) as handle:
                blob = handle.read()
            pick.offer(split, row["path"], row.get("sentence"), blob,
                       str(row.get("client_id") or ""), dataset_id, priority=rank)
        selections[language] = pick.finish()
        progress[language] = selections[language]
    return selections, {"release": "cv-corpus-27.0-2026-09-11", "dataset_ids": CV_IDS,
                        "selection": "seeded random ranking of official split metadata; best eligible ranks retained"}


def prepare_subset(name="fleurs", seed=42, n_train=2000, n_validation=200, max_seconds=30,
                   mdc_token=None, progress=None, n_test=0, text_accept=None):
    global TEXT_ACCEPT
    TEXT_ACCEPT = text_accept
    if name not in ("fleurs", "worldspeech", "common_voice"):
        raise ValueError("Choose fleurs, worldspeech, or common_voice")
    if min(n_train, n_validation) < 1 or not 0 < max_seconds <= 30:
        raise ValueError("Positive counts and 0 < max_seconds <= 30 are required")
    root = Path("/kaggle/temp/speech_subsets") / name
    if root.parent.exists():
        active = [p for p in root.parent.iterdir() if p.is_dir() and (p / MARKER).is_file()]
        if active:
            raise RuntimeError(f"A prepared or partial dataset already exists: {active}. "
                               "Reuse it, or call safe_cleanup on that marked directory before switching datasets.")
    if root.exists():
        raise RuntimeError(f"{root} already exists. Reuse your loaded subset or run cleanup before preparing again.")
    if name == "common_voice" and not mdc_token:
        raise ValueError("Common Voice requires the MDC_API_KEY Kaggle secret and accepted release terms")
    root.mkdir(parents=True)
    (root / MARKER).write_text(name, encoding="utf-8")
    counts = {"train": n_train, "validation": n_validation}
    if n_test:
        if n_test < 0:
            raise ValueError("n_test cannot be negative")
        counts["test"] = n_test
    progress = progress if progress is not None else {}
    if name == "common_voice":
        data, provenance = prepare_cv(root, counts, seed, max_seconds, mdc_token, progress)
    else:
        data, provenance = prepare_hf(name, root, counts, seed, max_seconds, progress)
    # Persist only selection IDs/hashes and provenance; audio/text stay in scratch storage.
    report = {"dataset": name, "seed": seed, "counts_per_language": counts,
              "max_seconds": max_seconds, "audio_format": "16 kHz mono FLAC PCM_16",
              "provenance": provenance, "samples": {lang: {split: [
                  {k: r[k] for k in ("id", "original_sha256", "canonical_audio_sha256", "duration")} for r in rows]
                  for split, rows in splits.items()} for lang, splits in data.items()}}
    report_dir = Path("/kaggle/working") / "subset_manifests"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{name}_seed{seed}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(f"Complete: {size / 2**30:.2f} GiB temporary files; manifest: {report_path}")
    return data, root


def as_huggingface(data):
    """Lazy audio decoding. Does not materialize feature arrays or duplicate audio."""
    from datasets import Audio, Dataset, DatasetDict
    return {language: DatasetDict({split: Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16000))
            for split, rows in splits.items()}) for language, splits in data.items()}
