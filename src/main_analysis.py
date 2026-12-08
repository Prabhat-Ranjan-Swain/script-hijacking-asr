"""Analysis of main-study runs. Works on one session's output folder or on several extracted result ZIPs merged into one folder.
Usage: python main_analysis.py RESULTS_DIR [mode]   (RESULTS_DIR contains run folders such as lora_high_r500_s1_all/)
Writes: run_summary.csv, group_summary.csv, splice_summary.csv, timing_summary.csv, report.md  (no plotting libraries needed)"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd

LANGS = ("persian", "arabic", "hindi")


def _w(mat, variant, stage, lang, col="wer_norm"):
    q = mat[(mat.variant == variant) & (mat.stage == stage) & (mat.eval_lang == lang)]
    return float(q[col].iloc[0]) * 100 if len(q) else float("nan")


def load_runs(root):
    runs = {}
    for d in sorted(Path(root).rglob("status.json")):
        d = d.parent
        if not (d / "config.json").exists() and not (d / "eval_matrix.csv").exists(): continue
        st = json.loads((d / "status.json").read_text())
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        mat = pd.read_csv(d / "eval_matrix.csv") if (d / "eval_matrix.csv").exists() else pd.DataFrame()
        tim = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
        runs[d.name] = dict(dir=d, status=st, cfg=cfg, mat=mat, timing=tim)
    return runs


def run_metrics(name, r):
    mat, c = r["mat"], r["cfg"]; out = dict(run=name, dataset=c.get("dataset", "fleurs"), method=c.get("method"), budget=c.get("budget"), replay=c.get("replay"), scope=c.get("scope"),
                                          seed=c.get("seed"), state=r["status"].get("state"))
    zs = {l: _w(mat, "main", 0, l) for l in LANGS}
    own = {l: _w(mat, "main", i + 1, l) for i, l in enumerate(LANGS)}
    fin = {l: _w(mat, "main", 3, l) for l in LANGS}
    for l in LANGS:
        out[f"zs_{l}"] = zs[l]; out[f"own_{l}"] = own[l]; out[f"final_{l}"] = fin[l]
        out[f"plasticity_{l}"] = zs[l] - own[l]                         # WER points gained by learning the language
        out[f"gain_rel_{l}"] = (zs[l] - own[l]) / zs[l] if zs[l] else float("nan")
    out["forget_persian"] = fin["persian"] - own["persian"]               # positive = forgetting
    out["forget_arabic"] = fin["arabic"] - own["arabic"]
    out["forget_persian_after2"] = _w(mat, "main", 2, "persian") - own["persian"]
    out["avg_forgetting"] = np.nanmean([out["forget_persian"], out["forget_arabic"]])
    out["bwt"] = -out["avg_forgetting"]
    out["avg_final_wer"] = np.nanmean(list(fin.values()))
    out["avg_final_wer_raw"] = np.nanmean([_w(mat, "main", 3, l, "wer_raw") for l in LANGS])
    out["avg_final_cer"] = np.nanmean([_w(mat, "main", 3, l, "cer_norm") for l in LANGS])
    out["nll_persian_own"] = _w(mat, "main", 1, "persian", "nll") / 100; out["nll_persian_final"] = _w(mat, "main", 3, "persian", "nll") / 100
    t = r["timing"].get("stages", [])
    out["train_s_per_example"] = float(np.mean([x["train_s_per_example"] for x in t])) if t else float("nan")
    out["run_wall_h"] = r["timing"].get("run_wall_s", float("nan")) / 3600
    return out


def splice_rows(name, r):
    mat, c = r["mat"], r["cfg"]; rows = []
    if c.get("scope") != "all": return rows
    for old, lang in ((1, "persian"), (2, "arabic")):
        final = _w(mat, "main", 3, lang); learned = _w(mat, "main", old, lang); f = final - learned
        enc = _w(mat, "splice_encoder_old", 3, lang); dec = _w(mat, "splice_decoder_old", 3, lang)
        rows.append(dict(run=name, dataset=c.get("dataset", "fleurs"), method=c.get("method"), budget=c.get("budget"), seed=c.get("seed"), lang=lang, forgetting=f,
                         restore_encoder=(final - enc) / f if f >= 2.0 else float("nan"), restore_decoder=(final - dec) / f if f >= 2.0 else float("nan"),
                         wer_enc_reverted=enc, wer_dec_reverted=dec))
    return rows


def main(root, mode="full"):
    root = Path(root); runs = load_runs(root); L = []
    def P(s=""): L.append(s); print(s)
    P(f"# Main-study report ({mode})"); P()
    if not runs: P("No runs found."); return
    states = pd.Series({n: r["status"].get("state") for n, r in runs.items()})
    P("## Run states"); P(states.value_counts().to_frame("runs").to_markdown()); P()
    bad = states[~states.isin(["DONE"])]
    if len(bad): P("Not DONE: " + ", ".join(f"{n} ({s})" for n, s in bad.items())); P()
    done = {n: r for n, r in runs.items() if r["status"].get("state") == "DONE"}
    if not done: (root / "report.md").write_text("\n".join(L), encoding="utf-8"); return
    R = pd.DataFrame([run_metrics(n, r) for n, r in done.items()]); R.to_csv(root / "run_summary.csv", index=False)
    key = ["dataset", "method", "budget", "replay", "scope"]
    agg = {c: ["mean", "std"] for c in ("avg_final_wer", "avg_forgetting", "forget_persian", "forget_arabic", "plasticity_persian", "plasticity_arabic", "plasticity_hindi", "avg_final_cer")}
    G = R.groupby(key).agg({**agg, "seed": "count"}); G.columns = ["_".join(c).rstrip("_") for c in G.columns]; G = G.rename(columns={"seed_count": "n_seeds"}).reset_index()
    G.to_csv(root / "group_summary.csv", index=False)
    P("## Headline: mean (std over seeds) of normalised WER %, forgetting in WER points (positive = forgetting)")
    show = G[key + ["n_seeds", "avg_final_wer_mean", "avg_final_wer_std", "avg_forgetting_mean", "avg_forgetting_std", "forget_persian_mean", "forget_arabic_mean"]]
    P(show.round(2).to_markdown(index=False)); P()
    P("## Learning (WER points gained on each language right after its own stage) and zero-shot references")
    P(R.groupby(key)[["zs_persian", "zs_arabic", "zs_hindi", "plasticity_persian", "plasticity_arabic", "plasticity_hindi"]].mean().round(2).reset_index().to_markdown(index=False)); P()
    # seed noise vs method spread, per (budget, replay, scope='all')
    P("## Is the method difference larger than seed noise? (average forgetting, WER points)")
    for (ds, b, rp), g in R[R.scope == "all"].groupby(["dataset", "budget", "replay"]):
        pm = g.groupby("method").avg_forgetting.agg(["mean", "std", "count"])
        if len(pm) < 2: continue
        spread = pm["mean"].max() - pm["mean"].min(); noise = pm["std"].mean()
        P(f"- {ds}, budget {b}, replay {rp}: spread between methods {spread:.2f} pts; mean within-method seed std {noise:.2f} pts; seeds per method {dict(pm['count'].astype(int))}"
          + ("  -> difference exceeds 2x seed noise" if noise == noise and spread > 2 * noise else "  -> not clearly above seed noise (or <2 seeds)"))
    P()
    # paired comparisons vs LoRA by seed
    P("## Paired difference to LoRA (same seed, same budget/replay): avg_forgetting and avg_final_wer, WER points")
    rows = []
    for (ds, b, rp, sc), g in R.groupby(["dataset", "budget", "replay", "scope"]):
        lo = g[g.method == "lora"].set_index("seed")
        for m in ("lokr", "clora"):
            o = g[g.method == m].set_index("seed"); common = lo.index.intersection(o.index)
            if len(common):
                d1 = (o.loc[common, "avg_forgetting"] - lo.loc[common, "avg_forgetting"]); d2 = (o.loc[common, "avg_final_wer"] - lo.loc[common, "avg_final_wer"])
                rows.append(dict(dataset=ds, budget=b, replay=rp, scope=sc, method=m, n_pairs=len(common), d_forgetting_mean=d1.mean(), d_forgetting_std=d1.std(), d_final_wer_mean=d2.mean(), d_final_wer_std=d2.std()))
    if rows: P(pd.DataFrame(rows).round(2).to_markdown(index=False))
    P()
    S = pd.DataFrame([x for n, r in done.items() for x in splice_rows(n, r)])
    if len(S):
        S.to_csv(root / "splice_summary.csv", index=False)
        P("## Splice test: fraction of forgetting undone by reverting ONLY the encoder / ONLY the decoder adapter weights (nan = forgetting < 2 pts)")
        P(S.groupby(["dataset", "method", "budget", "lang"])[["forgetting", "restore_encoder", "restore_decoder"]].mean().round(2).reset_index().to_markdown(index=False)); P()
    # placement runs (side aim)
    pl = R[R.scope != "all"]
    if len(pl):
        P("## Side aim: where the adapter sits (encoder-only / decoder-only vs all layers), same total parameters")
        P(R[R.budget.isin(pl.budget.unique()) & R.replay.isin(pl.replay.unique())].groupby(["dataset", "budget", "replay", "method", "scope"])[["avg_final_wer", "avg_forgetting", "plasticity_persian", "plasticity_arabic", "plasticity_hindi"]].mean().round(2).reset_index().to_markdown(index=False)); P()
    # cross-dataset view (is the ranking of methods the same on every corpus?)
    if R.dataset.nunique() > 1:
        P("## Across datasets (scope=all): mean over seeds of average forgetting (WER points) and average final WER (%)")
        X = R[R.scope == "all"].groupby(["budget", "replay", "method", "dataset"])[["avg_forgetting", "avg_final_wer"]].mean().unstack("dataset").round(2)
        X.columns = [f"{a}|{b}" for a, b in X.columns]; P(X.reset_index().to_markdown(index=False)); P()
        X.reset_index().to_csv(root / "cross_dataset_summary.csv", index=False)
    # weight movement
    P("## Where the adapter weights moved (norm of cumulative update after stage 3)")
    wr = []
    for n, r in done.items():
        p = r["dir"] / "delta_stats.json"
        if p.exists():
            cn = json.loads(p.read_text())["cumulative_norm"]["3"]; wr.append(dict(run=n, **{k: round(v, 3) for k, v in cn.items()}))
    if wr: P(pd.DataFrame(wr).to_markdown(index=False)); P()
    # timing
    T = R[["run", "dataset", "method", "scope", "train_s_per_example", "run_wall_h"]]; T.to_csv(root / "timing_summary.csv", index=False)
    P("## Timing (measured)"); P(T.round(3).to_markdown(index=False)); P()
    cal = {"lora": 0.19307, "lokr": 0.21015, "clora": 0.19903}
    calib = {"fleurs": cal, "common_voice": {"lora": 0.19637, "lokr": 0.21226, "clora": 0.20052}, "worldspeech": {"lora": 0.19413, "lokr": 0.21030, "clora": 0.19883}}
    ratios = [r.train_s_per_example / calib[r.dataset].get(r.method, calib[r.dataset]["clora"]) for r in R.itertuples() if r.scope == "all" and r.budget == "high" and r.train_s_per_example == r.train_s_per_example]
    if ratios: P(f"Measured / single-card calibration training time (high budget): mean {np.mean(ratios):.2f}x, max {np.max(ratios):.2f}x (plan assumed 1.10x).")
    # validation curves
    vc = []
    for n, r in done.items():
        v = r["mat"][r["mat"].variant == "val"] if len(r["mat"]) else pd.DataFrame()
        for x in v.itertuples(): vc.append(dict(run=n, stage=x.stage, lang=x.eval_lang, epoch=x.epoch, wer_norm=x.wer_norm * 100, nll=x.nll))
    if vc: pd.DataFrame(vc).to_csv(root / "validation_curves.csv", index=False)
    (root / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "full")
