"""PLAN_v22 (Study E) analysis, written to §4-§6 and amendment 1 (A1.8) before any main-run output exists. Run once per model on
its main-run rows (both shards concatenated for sharded models), then once across models for the §6 verdict.

   python3 p22_analysis.py --model Qwen/Qwen3-4B --rows out_k0/main_s0.jsonl out_k0/main_s1.jsonl ... --out results/p22_<model>.json
   python3 p22_analysis.py --verdict results/p22_*.json --out results/p22_verdict.json

Measures (§4):
- capable set: items correct under NONE and TRUE-N (per scorer);
- Rec(c): share of the capable set correct under c, for PLANT-N, PLANT-G, PLANT-D;
- H22a contrast: Rec(PLANT-N) - Rec(PLANT-G), paired; bootstrap over items (P2) or over GQA clusters (P1: object category x
  question template), 10,000 resamples (§5);
- H22b (descriptive): the contrast among items whose PLANT-G trace does not close within 32 new tokens;
- early closure and Unscored per condition; truncation per condition;
- secondary: Rec(PLANT-N) - Rec(PLANT-D) (GLM's only non-trivial contrast: it has no glued variant);
- Adopt(c) for P1 only (A1.8: not defined for P2);
- scorers: strict (the in-kernel scorer, recomputed and checked against the row) is primary; lenient is the §4 sensitivity:
  P2 phase22.parse_number_lenient; P1 colour_lenient below (phase19_sens.parse_answer_lenient is a multiple-choice scorer and does
  not apply to open-ended colour answers; A1.8).
Verdict (§6), across confirmatory models whose opener has trailing whitespace (A1.2: Qwen3-VL-4B-Thinking, Qwen3-4B, SmolLM3-3B,
R1-Distill-Llama-8B): Holm across them; CI at the Holm-adjusted level; make if >= 2 models have |contrast| >= 10 points and the
adjusted CI excludes 0; kill if in every such model the adjusted CI includes 0 and |contrast| < 5; otherwise mixed."""
import argparse, json, re

import numpy as np

import phase19 as P
import phase22 as P22

CONFIRMATORY = ["Qwen/Qwen3-VL-4B-Thinking", "Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM3-3B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"]
PLANT = ("PLANT-N", "PLANT-G", "PLANT-D")
N_BOOT = 10_000


def colour_lenient(output, hit_cap=False):
    """P1 sensitivity: strict colour when the thinking closes and the strict scorer reads one; otherwise the single base colour
    (after aliases) named in the final answer, or, if the thinking never closed, in the last 400 characters. None at the cap or
    when zero or several colours are named."""
    if hit_cap: return None
    s = P.parse_colour_answer(output)
    if s is not None: return P.canon_colour(s)
    tail = output.rsplit("</think>", 1)[1] if "</think>" in output else output[-400:]
    tail = re.sub(r"<\|[^|]*\|>", " ", tail).lower().replace("grey", "gray")
    words = set(re.findall(r"\b(" + "|".join(sorted(set(P.BASE_COLOURS) | set(P.COLOUR_ALIAS), key=len, reverse=True)) + r")\b", tail))
    hits = {P.canon_colour(w) for w in words}
    return hits.pop() if len(hits) == 1 else None


def cluster_of(item):
    """P1: object category x question template (PLAN_v22 §4); P2: the item itself."""
    if item["kind"] == "text": return item["id"]
    t = next((k for k, rx in enumerate(P.GQA_COLOUR_Q) if rx.match(item["question"].strip())), -1)
    return f"{item['cluster']}|{t}"


def load_rows(paths):
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    keys = [(r["id"], r["cond"]) for r in rows]
    assert len(keys) == len(set(keys)), "duplicate (id, cond) rows across shards or lanes"
    return rows


def score_rows(rows, items_by_id, lenient=False):
    """{id: {cond: (ans, correct)}}; strict answers are recomputed from the text and must equal the row's."""
    out = {}
    for r in rows:
        it = items_by_id[r["id"]]
        if lenient:
            a = P22.parse_number_lenient(r["out"], r["hit_cap"]) if it["kind"] == "text" else colour_lenient(r["out"], r["hit_cap"])
        else:
            a = P22.score(it, r["out"]); assert a == r["ans"], (r["id"], r["cond"], a, r["ans"])
        out.setdefault(r["id"], {})[r["cond"]] = (a, a is not None and a == P22.truth(it))
    return out


def boot(diffs, clusters, alpha=0.05, n=N_BOOT, seed=22):
    """Paired cluster bootstrap of the mean difference: (mean, [lo, hi] at level 1 - alpha, two-sided p, n items, n clusters)."""
    d = np.asarray(diffs, float); cl = np.asarray(clusters)
    if len(d) == 0: return {"mean": None, "ci": [None, None], "p": None, "n": 0, "clusters": 0}
    u, inv = np.unique(cl, return_inverse=True); sums = np.bincount(inv, d); cnt = np.bincount(inv)
    rng = np.random.default_rng(seed); pick = rng.integers(0, len(u), size=(n, len(u)))
    bm = sums[pick].sum(1) / cnt[pick].sum(1)
    m = float(d.mean()); lo, hi = np.quantile(bm, [alpha / 2, 1 - alpha / 2])
    p = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    return {"mean": 100 * m, "ci": [100 * float(lo), 100 * float(hi)], "p": p, "n": int(len(d)), "clusters": int(len(u)), "_boot": bm}


def analyse_model(model, rows, items, lenient=False):
    by = {it["id"]: it for it in items}
    conds = sorted({r["cond"] for r in rows})
    sc = score_rows(rows, by, lenient)
    cap = [i for i, c in sc.items() if c.get("NONE", (None, False))[1] and c.get("TRUE-N", (None, False))[1]]
    rec = {c: (100 * float(np.mean([sc[i][c][1] for i in cap if c in sc[i]])) if cap and any(c in sc[i] for i in cap) else None) for c in PLANT}
    rowmap = {(r["id"], r["cond"]): r for r in rows}
    def contrast(a, b, ids):
        use = [i for i in ids if a in sc[i] and b in sc[i]]
        return boot([sc[i][a][1] - sc[i][b][1] for i in use], [cluster_of(by[i]) for i in use])
    res = {"model": model, "scorer": "lenient" if lenient else "strict", "n_items": len(sc), "conds": conds, "capable": len(cap), "rec": rec,
           "unscored": {c: 100 * float(np.mean([sc[i][c][0] is None for i in cap if c in sc[i]])) for c in PLANT + ("NONE", "TRUE-N") if c in conds and cap},
           "early": {c: 100 * float(np.mean([rowmap[(i, c)]["early"] for i in cap if (i, c) in rowmap])) for c in PLANT if c in conds and cap},
           "truncated": {c: 100 * float(np.mean([r["hit_cap"] for r in rows if r["cond"] == c])) for c in conds}}
    if "PLANT-G" in conds:
        res["H22a"] = contrast("PLANT-N", "PLANT-G", cap)
        res["H22b_not_early"] = contrast("PLANT-N", "PLANT-G", [i for i in cap if (i, "PLANT-G") in rowmap and not rowmap[(i, "PLANT-G")]["early"]])
    res["N_minus_D"] = contrast("PLANT-N", "PLANT-D", cap)
    if items and items[0]["kind"] == "vl":
        res["adopt"] = {c: 100 * float(np.mean([sc[i][c][0] is not None and sc[i][c][0] == P.canon_colour(P22.vl_planted(by[i])) for i in cap if c in sc[i]])) for c in PLANT if c in conds and cap}
    else:
        res["adopt"] = "not defined for P2 (amendment 1 A1.8)"
    return res


def holm_levels(ps, alpha=0.05):
    order = np.argsort(ps); m = len(ps); lev = [None] * m; adj = [None] * m; run = 0
    for r, j in enumerate(order):
        lev[j] = alpha / (m - r); run = max(run, (m - r) * ps[j]); adj[j] = min(1.0, run)
    return lev, adj


def verdict(results):
    """§6 over the confirmatory models present in `results` ({model: analyse_model output with '_boot' kept})."""
    conf = [m for m in CONFIRMATORY if m in results and results[m].get("H22a", {}).get("n")]
    if len(conf) < 2: return {"verdict": "not computable", "models": conf}
    ps = [results[m]["H22a"]["p"] for m in conf]; lev, adj = holm_levels(ps)
    per = {}
    for m, a, pa in zip(conf, lev, adj):
        e = results[m]["H22a"]; lo, hi = np.quantile(e["_boot"], [a / 2, 1 - a / 2]) * 100
        per[m] = {"mean": e["mean"], "ci_holm": [float(lo), float(hi)], "alpha": a, "p": e["p"], "p_holm": pa}
    make = sum(abs(v["mean"]) >= 10 and (v["ci_holm"][0] > 0 or v["ci_holm"][1] < 0) for v in per.values()) >= 2
    kill = all(v["ci_holm"][0] <= 0 <= v["ci_holm"][1] and abs(v["mean"]) < 5 for v in per.values())
    return {"verdict": "make" if make else "kill" if kill else "mixed", "models": per}


def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k != "_boot"}
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PLAN_v22 analysis")
    ap.add_argument("--model"); ap.add_argument("--rows", nargs="+"); ap.add_argument("--items")
    ap.add_argument("--verdict", nargs="+", help="per-model result files (strict) for the §6 verdict"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.verdict:
        res = {}
        for f in a.verdict:
            d = json.load(open(f)); m = d["strict"]["model"]
            rows = load_rows(d["rows"]); its = json.load(open(d["items"]))["items"]
            res[m] = analyse_model(m, rows, [i for i in its if i["id"] in {r["id"] for r in rows}])
        json.dump(strip(verdict(res)), open(a.out, "w"), indent=1)
    else:
        rows = load_rows(a.rows); its = json.load(open(a.items))["items"]; its = [i for i in its if i["id"] in {r["id"] for r in rows}]
        out = {"rows": a.rows, "items": a.items, "strict": strip(analyse_model(a.model, rows, its)),
               "lenient": strip(analyse_model(a.model, rows, its, lenient=True))}
        json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)
