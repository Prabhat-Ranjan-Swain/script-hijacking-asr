"""One worker process = one GPU. All workers of a session pull from ONE ordered job list (atomic claim files), so the card that is
free first takes the next job that still fits before the deadline. Jobs: {"kind": "train", "spec": ...} or a re-decode job.
Usage:
  python optb_worker.py --jobs JOBS.json --data_root DIR --heldout_root DIR --out DIR --mode smoke|full --deadline EPOCH [--ckpt_index F]
  python optb_worker.py --build_anchors --jobs JOBS.json --data_root DIR --out DIR --mode M      (anchor pool, before the workers)
  python optb_worker.py --prepare CORPUS --data_root DIR --mode M                                 (data preparation, key via env MDC_API_KEY)"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

MODES = {
    "smoke": dict(epochs=2, train_n=48, val_n=8, test_n=8, eval_bs=4, guard_gain=None, replay_override=8, fit_check=False, heldout_n=8,
                  anchor_keep=8, anchor_cand=12),
    "full": dict(epochs=10, train_n=2000, val_n=100, test_n=150, eval_bs=8, guard_gain=0.10, replay_override=None, fit_check=True, heldout_n=100,
                 anchor_keep=100, anchor_cand=150),
}
SIZES = {"smoke": (48, 16, 8), "full": (2000, 200, 150)}


def claim(out, name, who):
    d = Path(out) / "claims"; d.mkdir(parents=True, exist_ok=True)
    try: fd = os.open(str(d / f"{name}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: return False
    os.write(fd, f"{who} {time.time()}".encode()); os.close(fd); return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=""); ap.add_argument("--data_root", required=True); ap.add_argument("--heldout_root", default="")
    ap.add_argument("--out", default=""); ap.add_argument("--mode", default="full", choices=list(MODES)); ap.add_argument("--ckpt_index", default="")
    ap.add_argument("--deadline", type=float, default=time.time() + 10.3 * 3600); ap.add_argument("--margin", type=float, default=1.04)
    ap.add_argument("--contention", type=float, default=1.0); ap.add_argument("--worker_id", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--cache_check", action="store_true"); ap.add_argument("--cfg_override", default="")
    ap.add_argument("--build_anchors", action="store_true"); ap.add_argument("--prepare", default="")
    ap.add_argument("--lib_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    sys.path.insert(0, a.lib_dir)
    import main_lib as L, optb_lib as B

    if a.prepare:                                                    # background preparation of a second corpus (B1: Common Voice)
        n_train, n_val, n_test = SIZES[a.mode]; ready = Path(a.data_root)
        try:
            B.prepare_ready(a.prepare, ready, n_train, n_val, n_test, token=os.environ.get("MDC_API_KEY") or None)
            print(f"[prepare] {a.prepare} ready", flush=True)
        except BaseException as exc:
            (ready / f"{a.prepare}.FAILED").write_text(f"{type(exc).__name__}: {exc}"); traceback.print_exc(); sys.exit(1)
        return

    spec = json.loads(Path(a.jobs).read_text()); dataset = spec["dataset"]
    cfg = dict(MODES[a.mode], mode=a.mode, dataset=dataset, heldout_stages=B.HELDOUT_STAGES[dataset])
    if a.cfg_override: cfg.update(json.loads(a.cfg_override))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.build_anchors:
        data = B.load_corpus(a.data_root, dataset); B.build_anchor_pool(data, out / "anchors.jsonl", cfg); return

    ctx = B.Context(a.data_root, a.heldout_root or None, a.ckpt_index or None, out, cfg, a.deadline)
    jobs = []
    for j in spec["jobs"]:
        if j["kind"] == "train":
            sp = B.parse_spec_b(j["spec"])
            if cfg["replay_override"] is not None: sp["replay"] = min(sp["replay"], cfg["replay_override"])
            jobs.append(dict(j, _sp=sp, _name=B.job_name(j, dataset)))
        else: jobs.append(dict(j, _name=B.job_name(j)))
    store = {}; failed = 0; first = True; scale = {"train": a.contention, "infer": 1.0}; pending = list(jobs)
    while pending:
        left_h = (a.deadline - time.time()) / 3600
        if left_h <= 0: print("[worker] deadline reached; stopping", flush=True); break
        chosen = None
        for j in list(pending):
            kind = "train" if j["kind"] == "train" else "infer"
            if kind == "train" and (out / "ABORT_GUARD.txt").exists(): pending.remove(j); continue
            if kind == "train": proj = B.projected_train_h(j["_sp"], cfg, first="rows" not in store)
            else: proj = B.projected_infer_h(j, cfg)
            need = proj * scale[kind] * a.margin
            if cfg["fit_check"] and need > left_h:
                print(f"[worker] {j['_name']}: needs {need:.2f} h, only {left_h:.2f} h left -> not now", flush=True); continue
            if not claim(out, j["_name"], a.worker_id): pending.remove(j); continue
            chosen = (j, kind, proj, need); break
        if chosen is None: break
        j, kind, proj, need = chosen; pending.remove(j)
        print(f"[worker {a.worker_id}] {j['_name']}: projected {proj:.2f} h (x{scale[kind]:.2f} x{a.margin} = {need:.2f} h), {left_h:.2f} h left", flush=True)
        t0 = time.time()
        try:
            if kind == "train":
                bank = None
                if j["_sp"]["aux"]:
                    if ctx.bank is None: ctx.bank = B.AnchorBank(out / "anchors.jsonl")
                    bank = ctx.bank
                data = ctx.data(dataset)
                state = B.run_one_b(j["_sp"], cfg, data, ctx.held(), out, a.deadline, store, bank=bank, cache_check=(a.cache_check and first))
                first = False
            else:
                state = B.run_infer(j, ctx)
            act = (time.time() - t0) / 3600
            if state == "DONE" and act * 3600 > 60:
                ratio = act / proj; scale[kind] = min(1.6, max(0.9, ratio))
                rec = out / "infer" / j["_name"] if kind == "infer" else out / j["_name"]
                rec.mkdir(parents=True, exist_ok=True)
                (rec / "projection.json").write_text(json.dumps(dict(projected_h=proj, used_h=need, actual_h=act, ratio=ratio, kind=kind), indent=2))
                print(f"[worker {a.worker_id}] {j['_name']} done in {act:.2f} h (projected {proj:.2f}, ratio {ratio:.3f}); {kind} scale now {scale[kind]:.3f}", flush=True)
            if state not in ("DONE", "SKIPPED_GATE", "SKIPPED_NO_DATA"): failed += 1
        except BaseException:
            failed += 1; traceback.print_exc(); sys.stdout.flush()
            if isinstance(sys.exc_info()[1], KeyboardInterrupt): break
    print(f"[worker {a.worker_id}] finished; problem jobs: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
