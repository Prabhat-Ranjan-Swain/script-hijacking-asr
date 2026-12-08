"""Round G worker (= roundd_worker.py with roundg_lib instead of roundd_lib). Round D worker: one process per GPU; all workers pull from one ordered job list via atomic claim files (as in roundc_worker.py).
Usage: python roundd_worker.py --jobs JOBS.json --data_root DIR --heldout_root DIR --out DIR --mode smoke|full --deadline EPOCH"""
import argparse, json, os, sys, time, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")     # less fragmentation (whisper-medium is close to the card limit)
from pathlib import Path

MODES = {
    "smoke": dict(epochs=2, train_n=48, test_n=8, heldout_n=8, eval_bs=4, fit_check=False, replay_override=8, psd_cand=12, psd_min_script=0.9, ewc_fisher_n=8, ewc_val_n=8),
    "full": dict(epochs=10, train_n=2000, test_n=150, heldout_n=100, eval_bs=8, fit_check=True, replay_override=None, psd_cand=200, psd_min_script=0.9, ewc_fisher_n=200, ewc_val_n=100),
}


def claim(out, name, who):
    d = Path(out) / "claims"; d.mkdir(parents=True, exist_ok=True)
    try: fd = os.open(str(d / f"{name}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: return False
    os.write(fd, f"{who} {time.time()}".encode()); os.close(fd); return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True); ap.add_argument("--data_root", required=True); ap.add_argument("--heldout_root", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--mode", default="full", choices=list(MODES))
    ap.add_argument("--deadline", type=float, required=True); ap.add_argument("--margin", type=float, default=1.08)
    ap.add_argument("--worker_id", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0")); ap.add_argument("--cfg_override", default="")
    ap.add_argument("--lib_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    sys.path.insert(0, a.lib_dir)
    import optb_lib as B, roundg_lib as D

    spec = json.loads(Path(a.jobs).read_text())
    cfg = dict(MODES[a.mode], mode=a.mode)
    if a.cfg_override: cfg.update(json.loads(a.cfg_override))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ctx = B.Context(a.data_root, a.heldout_root or None, None, out, cfg, a.deadline)
    jobs = [dict(j, _name=D.job_name(j)) for j in spec["jobs"]]
    pending = list(jobs); failed = 0; scale = {}                 # time scale per (job kind, model size), learned from finished jobs
    while pending:
        left_h = (a.deadline - time.time()) / 3600
        if left_h <= 0: print("[worker] deadline reached; stopping", flush=True); break
        chosen = None
        for j in list(pending):
            kind = ("d_train" if j["kind"] == "d_train" else "other", j.get("model", "small"))
            proj = D.projected_h(j, cfg); need = proj * scale.get(kind, 1.0) * a.margin
            if cfg["fit_check"] and need > left_h:
                print(f"[worker] {j['_name']}: needs {need:.2f} h, only {left_h:.2f} h left -> not now", flush=True); continue
            if not claim(out, j["_name"], a.worker_id): pending.remove(j); continue
            chosen = (j, kind, proj, need); break
        if chosen is None: break
        j, kind, proj, need = chosen; pending.remove(j)
        print(f"[worker {a.worker_id}] {j['_name']}: projected {proj:.2f} h ({need:.2f} h with margin), {left_h:.2f} h left", flush=True)
        t0 = time.time()
        try:
            state = D.run_job({k: v for k, v in j.items() if k != "_name"}, ctx)
            act = (time.time() - t0) / 3600
            if state == "DONE" and act * 3600 > 120: scale[kind] = min(2.5, max(0.5, 0.5 * scale.get(kind, 1.0) + 0.5 * act / proj))
            print(f"[worker {a.worker_id}] {j['_name']} -> {state} in {act:.2f} h (projected {proj:.2f}); {kind} scale {scale.get(kind, 1.0):.2f}", flush=True)
            if state not in ("DONE", "SKIPPED_NO_DATA"): failed += 1
        except BaseException:
            failed += 1; traceback.print_exc(); sys.stdout.flush()
            if isinstance(sys.exc_info()[1], KeyboardInterrupt): break
    print(f"[worker {a.worker_id}] finished; problem jobs: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
