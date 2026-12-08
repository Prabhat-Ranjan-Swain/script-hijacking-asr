"""Round G session summary. Uses roundf_report's order-independent collectors. Writes roundg_all_metrics.csv, roundg_final_table.csv,
roundg_stage1_table.csv, roundg_validation.csv and roundg_report.md. Most G rules compare runs from different sessions (and with Round E),
so the verdicts are computed when the zips are merged; this report gives the per-session tables and the in-session checks."""
import json
from pathlib import Path
import pandas as pd
import roundf_report as RF

RULES = None
try:
    import roundg_lib as G
    RULES = G.RULES
except Exception:
    RULES = {}

ROUND_E = ("Round E reference (FLEURS LoRA, original order), avg final WER beam per seed 1/2/3: plain no replay 67.7/69.8/69.8; "
           "PSD no replay 38.6/38.3/37.4; plain replay-500 37.3/37.1/36.9; same-prompt LwF 49.2/48.8 (s1/s2).")


def validation_table(a):
    v = a[(a["set"] == "validation")]
    if v.empty: return pd.DataFrame()
    rows = []
    for run, g in v.groupby("run"):
        r = dict(run=run, method=g["method"].iloc[0], seed=int(g["seed"].iloc[0]), replay=int(g["replay"].iloc[0]), state=g["state"].iloc[0])
        for _, x in g.iterrows(): r[f"{x['eval_lang']}_val_wer"] = round(100 * float(x["wer_norm"]), 1)
        langs = [c for c in r if c.endswith("_val_wer")]
        r["avg_val_wer"] = round(sum(r[c] for c in langs) / len(langs), 1) if langs else float("nan")
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["method", "seed"])


def reg_info(out):
    rows = []
    for f in sorted(Path(out).glob("runs/*/reg_info.json")):
        rows.append(dict(run=f.parent.name, **json.loads(f.read_text())))
    return pd.DataFrame(rows)


def main(out, mode="full", session=""):
    out = Path(out); a = RF.collect(out)
    if a.empty:
        print("[report] no evaluation rows found"); return {}
    a.to_csv(out / "roundg_all_metrics.csv", index=False)
    z = RF.zero_shot(a); ft = RF.final_table(a); s1 = RF.stage1_table(a, z); val = validation_table(a); ri = reg_info(out)
    if len(ft): ft.to_csv(out / "roundg_final_table.csv", index=False)
    if len(s1): s1.to_csv(out / "roundg_stage1_table.csv", index=False)
    if len(val): val.to_csv(out / "roundg_validation.csv", index=False)
    checks = {}
    if len(ri):
        for _, r in ri.iterrows():
            for k, v in r.items():
                if k.endswith("wa_relative_change") and v == v: checks[f"{r['run']}:{k}"] = round(float(v), 4)
                if k.endswith("fisher_clips") and v == v: checks[f"{r['run']}:{k}"] = int(v)
    md = [f"# Round G report, session {session}" + (" - SMOKE: numbers are meaningless, only the code paths are checked" if mode != "full" else ""), "",
          "Orders in this session: " + ", ".join(sorted(x for x in a["order"].unique() if x)), "", "## Rules (fixed before the runs; evaluated on the merged zips)"]
    md += [f"- **{k}**: {t}" for k, t in (RULES or {}).items()]
    md += ["", "## In-session checks (weight averaging: relative change of the adapter; EWC: Fisher clips)", "```", json.dumps(checks, indent=1), "```"]
    md += ["", "## After all three stages (WER %, own = right after the language's own stage)", ft.to_string(index=False) if len(ft) else "(no finished three-stage run)"]
    md += ["", "## Validation (greedy, after the last stage; used only to choose the EWC strength)", val.to_string(index=False) if len(val) else "(none)"]
    md += ["", "## After stage 1", s1.to_string(index=False) if len(s1) else "(none)"]
    md += ["", "## Reference", ROUND_E, ""]
    states = a.drop_duplicates("run")[["run", "state"]]
    md += ["## Run states", states.to_string(index=False)]
    text = "\n".join(md); (out / "roundg_report.md").write_text(text, encoding="utf-8"); print(text)
    if any(str(o).startswith("hindi") for o in a["order"].unique()):
        try: RF.main(out, mode)                       # reversed order (F3): the Round F report and its F rules as well
        except Exception as e: print("roundf report failed:", repr(e))
    return checks


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "full", sys.argv[3] if len(sys.argv) > 3 else "")
