"""Round F summary (reversed language order). Order-agnostic: the stage order is read from each run's config.json ("langs").
Collects every job's evaluation rows, writes roundf_all_metrics.csv, roundf_final_table.csv, roundf_stage1_table.csv,
roundf_verdicts.json and roundf_report.md. Needs pandas only. Rows of runs that did not finish are kept (column `state`)."""
import json
from pathlib import Path
import pandas as pd

# zero-shot whisper-small on the FLEURS test subset (Rounds C-E, identical in all nine E sessions); used only if this session's zero-shot job did not run
ZS = {("persian", "greedy"): (0.8487, 0.033), ("arabic", "greedy"): (0.4864, 0.007), ("hindi", "greedy"): (0.8285, 0.140),
      ("persian", "beam"): (0.581, 0.000), ("arabic", "beam"): (0.289, 0.007), ("hindi", "beam"): (0.630, 0.013)}
# original order Persian -> Arabic -> Hindi, FLEURS LoRA, average final WER over the three languages (Round E, per seed 1 / 2 / 3)
ORIGINAL = ("Original order (Persian -> Arabic -> Hindi), FLEURS LoRA, avg final WER beam / greedy: plain no replay 67.6, 69.8, 69.8 / 80.4, 85.8, 78.0; "
            "f2 no replay 38.5, 38.3, 37.4 / 54.1, 55.4, 54.1; plain replay 500 37.3, 37.1, 36.9 / 48.1, 49.3, 46.7. "
            "First-language (Persian) beam forgetting: plain 71.5, 71.6, 75.1; f2 6.2, 5.5, 5.3.")
RULES = {
    "F_hijack": "plain adapter after stage 1: the last language of the order (not yet trained) has a greedy wrong-script rate >= 10 points above zero-shot OR a beam-5 WER >= 5 points above zero-shot -> the hijack exists in this order too",
    "F_fix": "f2 after stage 1 removes >= 50% of that beam-5 WER damage: (plain - f2) / (plain - zero-shot) >= 0.5 (same seed); reported only if F_hijack holds",
    "F_forget": "f2 in every stage, replay 0: beam-5 forgetting of the first language (final WER minus WER after its own stage) at least halved against the plain run of the same seed",
    "F_close": "f2 in every stage, replay 0: average final beam-5 WER over the three languages within 3.0 points of the plain replay-500 run of the same seed",
}


def _truthy(v):
    return str(v).strip().lower() in ("true", "1", "1.0")


def collect(out):
    out = Path(out); frames = []
    for em in sorted(out.glob("runs/*/eval_matrix.csv")) + sorted(out.glob("base/*/eval_matrix.csv")):
        d = em.parent
        try: df = pd.read_csv(em)
        except Exception as e:
            print(f"[report] unreadable {em}: {e!r}"); continue
        if df.empty: continue
        st = d / "status.json"; cf = d / "config.json"
        df["state"] = json.loads(st.read_text()).get("state", "?") if st.exists() else "?"
        langs = None
        if cf.exists():
            try: langs = json.loads(cf.read_text()).get("langs")
            except Exception: langs = None
        df["order"] = ">".join(langs) if langs else ""
        frames.append(df)
    if not frames: return pd.DataFrame()
    a = pd.concat(frames, ignore_index=True)
    a["scd"] = a["scd"].map(_truthy)
    a["dec"] = a["decoder"].astype(str) + a["scd"].map(lambda s: "+scd" if s else "")
    return a


def _get(g, **kw):
    m = pd.Series(True, index=g.index)
    for k, v in kw.items(): m &= g[k] == v
    return g[m]


def _val(g, col="wer_norm", **kw):
    r = _get(g, **kw)
    return float(r[col].iloc[0]) if len(r) else float("nan")


def zero_shot(a):
    z = {}
    b = a[(a["method"] == "base") & (a["set"] == "study") & (a["model"] == "small")] if len(a) else a
    for (lang, dec), (w, s) in ZS.items():
        r = _get(b, eval_lang=lang, dec=dec, corpus="fleurs") if len(b) else b
        z[(lang, dec)] = (float(r["wer_norm"].iloc[0]), float(r["wsr"].iloc[0]), "this session") if len(r) else (w, s, "stored")
    return z


def final_table(a):
    rows = []
    t = a[(a["method"] != "base") & (a["set"] == "study")]
    for run, g in t.groupby("run"):
        order = [l for l in str(g["order"].iloc[0]).split(">") if l]
        if len(order) != 3 or int(g["stages"].iloc[0]) != 3: continue
        last = int(g["stage"].max())
        for dec in ("greedy", "beam", "greedy+scd", "beam+scd"):
            r = dict(run=run, method=g["method"].iloc[0], replay=int(g["replay"].iloc[0]), seed=int(g["seed"].iloc[0]), state=g["state"].iloc[0], dec=dec, last_stage=last)
            fin = []
            for i, lang in enumerate(order, start=1):
                own = _val(g, stage=i, eval_lang=lang, dec=dec); f = _val(g, stage=3, eval_lang=lang, dec=dec)
                r[f"{lang}_own"] = round(100 * own, 1); r[f"{lang}_final"] = round(100 * f, 1); r[f"{lang}_forgetting"] = round(100 * (f - own), 1); fin.append(f)
            r["avg_final"] = round(100 * sum(fin) / 3, 1)
            if all(x == x for x in fin): rows.append(r)
    return pd.DataFrame(rows).sort_values(["dec", "seed", "replay", "method"]) if rows else pd.DataFrame()


def stage1_table(a, z):
    rows = []
    t = a[(a["method"] != "base") & (a["stage"] == 1)]
    for run, g in t.groupby("run"):
        order = [l for l in str(g["order"].iloc[0]).split(">") if l]
        if len(order) != 3: continue
        r = dict(run=run, method=g["method"].iloc[0], replay=int(g["replay"].iloc[0]), seed=int(g["seed"].iloc[0]), state=g["state"].iloc[0], trained=order[0])
        s = g[g["set"] == "study"]
        r[f"{order[0]}_wer_greedy"] = round(100 * _val(s, eval_lang=order[0], dec="greedy"), 1)
        r[f"{order[0]}_wer_beam"] = round(100 * _val(s, eval_lang=order[0], dec="beam"), 1)
        for lang in order[1:]:
            r[f"{lang}_wsr_greedy"] = round(100 * _val(s, col="wsr", eval_lang=lang, dec="greedy"), 1); r[f"{lang}_wsr_zs"] = round(100 * z[(lang, "greedy")][1], 1)
            r[f"{lang}_wer_greedy"] = round(100 * _val(s, eval_lang=lang, dec="greedy"), 1); r[f"{lang}_wer_greedy_zs"] = round(100 * z[(lang, "greedy")][0], 1)
        p = order[-1]
        r[f"{p}_wer_beam"] = round(100 * _val(s, eval_lang=p, dec="beam"), 1); r[f"{p}_wer_beam_zs"] = round(100 * z[(p, "beam")][0], 1)
        h = g[g["set"] == "heldout"]
        for lang in sorted(h["eval_lang"].unique()) if len(h) else []:
            r[f"heldout_{lang}_wsr"] = round(100 * _val(h, col="wsr", eval_lang=lang, dec="greedy"), 1)
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["seed", "method", "replay"]) if rows else pd.DataFrame()


def heldout_final(a):
    h = a[(a["set"] == "heldout") & (a["dec"] == "greedy") & (a["stage"].isin([0, 3]))]
    if h.empty: return pd.DataFrame()
    p = h.assign(wsr=(100 * h["wsr"]).round(1), wer=(100 * h["wer_norm"]).round(1))
    return p.pivot_table(index=["run", "stage"], columns="eval_lang", values="wsr", aggfunc="first").reset_index()


def verdicts(ft, s1, z):
    v = {}
    if len(s1):
        for _, r in s1[(s1["method"] == "lora") ].drop_duplicates("seed").iterrows():
            p = [c[:-len("_wer_beam")] for c in s1.columns if c.endswith("_wer_beam") and not c.startswith(r["trained"])][0]
            dw = r[f"{p}_wsr_greedy"] - r[f"{p}_wsr_zs"]; db = r[f"{p}_wer_beam"] - r[f"{p}_wer_beam_zs"]
            hij = bool(dw >= 10 or db >= 5); k = f"s{r['seed']}"
            v[f"F_hijack_{p}_{k}"] = hij; v[f"{p}_wsr_gain_{k}"] = round(dw, 1); v[f"{p}_beam_damage_{k}"] = round(db, 1)
            f = s1[(s1["method"] == "lora+f2") & (s1["seed"] == r["seed"])]
            if len(f) and db == db and db > 0:
                rem = (r[f"{p}_wer_beam"] - f[f"{p}_wer_beam"].iloc[0]) / db
                v[f"beam_damage_removed_{p}_{k}"] = round(float(rem), 2)
                if hij: v[f"F_fix_{p}_{k}"] = bool(rem >= 0.5)
    if len(ft):
        b = ft[ft["dec"] == "beam"]
        for seed, g in b.groupby("seed"):
            first = [c[:-len("_forgetting")] for c in g.columns if c.endswith("_forgetting")][0]
            pl = g[(g["method"] == "lora") & (g["replay"] == 0)]; f2 = g[(g["method"] == "lora+f2") & (g["replay"] == 0)]; rp = g[(g["method"] == "lora") & (g["replay"] == 500)]
            if len(pl) and len(f2):
                a_, b_ = float(pl[f"{first}_forgetting"].iloc[0]), float(f2[f"{first}_forgetting"].iloc[0])
                v[f"forgetting_{first}_beam_plain_vs_f2_s{seed}"] = [a_, b_]; v[f"F_forget_s{seed}"] = bool(b_ <= 0.5 * a_)
            if len(f2) and len(rp):
                d = float(f2["avg_final"].iloc[0]) - float(rp["avg_final"].iloc[0])
                v[f"f2_r0_minus_plain_r500_beam_s{seed}"] = round(d, 2); v[f"F_close_s{seed}"] = bool(d <= 3.0)
    return v


def main(out, mode="full"):
    out = Path(out); a = collect(out)
    if a.empty:
        print("[report] no evaluation rows found"); return {}
    a.to_csv(out / "roundf_all_metrics.csv", index=False)
    z = zero_shot(a); ft = final_table(a); s1 = stage1_table(a, z); hf = heldout_final(a); v = verdicts(ft, s1, z)
    if len(ft): ft.to_csv(out / "roundf_final_table.csv", index=False)
    if len(s1): s1.to_csv(out / "roundf_stage1_table.csv", index=False)
    (out / "roundf_verdicts.json").write_text(json.dumps(v, indent=1, default=str))
    md = ["# Round F report (reversed order)" + (" - SMOKE: numbers are meaningless, only the code path is checked" if mode != "full" else ""), "",
          "Orders in this session: " + ", ".join(sorted(x for x in a["order"].unique() if x)), "",
          "Zero-shot (WER, wrong-script rate; source): " + "; ".join(f"{l} {d} {100 * w:.1f} / {100 * s:.1f} ({src})" for (l, d), (w, s, src) in z.items()), "",
          "## Rules (fixed before the run)"] + [f"- **{k}**: {t}" for k, t in RULES.items()]
    md += ["", "## Verdicts", "```", json.dumps(v, indent=1, default=str), "```", "", "## After all three stages (WER %, own = right after the language's own stage)"]
    md += [ft.to_string(index=False) if len(ft) else "(no finished three-stage run)"]
    md += ["", "## After stage 1 (first language trained; the other two not yet trained)", s1.to_string(index=False) if len(s1) else "(none)"]
    md += ["", "## Never-trained languages, greedy wrong-script rate % (stage 0 = zero-shot, 3 = final)", hf.to_string(index=False) if len(hf) else "(none)"]
    md += ["", "## Reference", ORIGINAL, ""]
    states = a.drop_duplicates("run")[["run", "state"]]
    md += ["## Run states", states.to_string(index=False)]
    text = "\n".join(md); (out / "roundf_report.md").write_text(text, encoding="utf-8"); print(text)
    return v


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "full")
