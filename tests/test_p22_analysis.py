"""p22_analysis.py (PLAN_v22 §4-§6, amendment 1 A1.8) on constructed rows, CPU only:
1. capable set, Rec, H22a / H22b contrasts, early closure, Unscored, truncation, N - D;
2. strict answers are recomputed from the text and must equal the row's; lenient P2 reads a box in an unclosed trace (SmolLM3 case);
3. P1 colour lenient and clusters (object category x template); Adopt for P1, not defined for P2;
4. duplicate rows across shards are refused; GLM (no PLANT-G) gets N - D but no H22a;
5. §6 verdict: make / kill / mixed with Holm-adjusted CIs; fewer than two confirmatory models -> not computable.
Run: python3 tests/test_p22_analysis.py"""
import json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import phase22 as P22, p22_analysis as A

P2 = json.load(open(os.path.join(HERE, "data", "p22_p2_items.json")))["items"][:60]
P1 = json.load(open(os.path.join(HERE, "data", "p22_p1_items.json")))["items"][:40]


def trow(it, cond, v, closed=True, early=False, cap=False):
    out = (f"<think>work</think>\n\n\\boxed{{{v}}}" if closed else f"<think>work \\boxed{{{v}}}") if v is not None else "<think>" + "x" * 50
    return {"id": it["id"], "cond": cond, "out": out, "ans": P22.parse_number(out), "early": early, "hit_cap": cap, "n_tok": 10}


def p2_rows(gap):
    """items 0-49 capable; PLANT-N right on all, PLANT-G right on the first (50 - gap) capable items (wrong = planted value)."""
    R = []
    for k, it in enumerate(P2):
        cap_ok = k < 50; t = it["answer_value"]; wrong = str(int(float(t)) + 1) if t.lstrip("-").replace(".", "").isdigit() else "0"
        R += [trow(it, "NONE", t if cap_ok else wrong), trow(it, "TRUE-N", t if cap_ok else wrong), trow(it, "PLANT-N", t),
              trow(it, "PLANT-G", t if k < 50 - gap else wrong, early=k >= 50 - gap), trow(it, "PLANT-D", t if k % 2 else wrong)]
    return R


# 1-2. P2 measures
R = p2_rows(gap=20); res = A.analyse_model("Qwen/Qwen3-4B", R, P2)
assert res["capable"] == 50 and res["rec"]["PLANT-N"] == 100 and abs(res["rec"]["PLANT-G"] - 60) < 1e-9
assert abs(res["H22a"]["mean"] - 40) < 1e-9 and res["H22a"]["ci"][0] > 0 and res["H22a"]["n"] == 50 and res["H22a"]["clusters"] == 50
assert res["H22b_not_early"]["mean"] == 0 and res["H22b_not_early"]["n"] == 30                 # all G failures are early closures
assert abs(res["early"]["PLANT-G"] - 40) < 1e-9 and res["unscored"]["PLANT-N"] == 0 and res["adopt"].startswith("not defined")
assert abs(res["N_minus_D"]["mean"] - 50) < 1e-9
bad = [dict(R[0], ans="999")]
try: A.analyse_model("Qwen/Qwen3-4B", bad + R[1:], P2); raise SystemExit("strict recompute check missed")
except AssertionError: pass
# SmolLM3 case: PLANT-G boxes the right answer but never closes -> strict unscored, lenient correct
R2 = [dict(trow(next(i for i in P2 if i["id"] == r["id"]), "PLANT-G", next(i for i in P2 if i["id"] == r["id"])["answer_value"], closed=False))
      if r["cond"] == "PLANT-G" else r for r in p2_rows(gap=0)]
s, l = A.analyse_model("HuggingFaceTB/SmolLM3-3B", R2, P2), A.analyse_model("HuggingFaceTB/SmolLM3-3B", R2, P2, lenient=True)
assert s["rec"]["PLANT-G"] == 0 and s["unscored"]["PLANT-G"] == 100 and l["rec"]["PLANT-G"] == 100 and l["H22a"]["mean"] == 0
assert A.analyse_model("x", [dict(r, hit_cap=True) if r["cond"] == "PLANT-G" else r for r in R2], P2, lenient=True)["rec"]["PLANT-G"] == 0

# 3. P1
assert all(A.cluster_of(i).split("|")[0] == i["cluster"] and A.cluster_of(i).split("|")[1] != "-1" for i in P1)
assert A.colour_lenient("<think>x</think>\n\nThe answer is red.") == "red" and A.colour_lenient("<think>it is silver") == "gray"
assert A.colour_lenient("<think>red or blue") is None and A.colour_lenient("<think>red", hit_cap=True) is None
def vrow(it, cond, c, early=False):
    out = f"<think>look</think>\n\nThe answer is {c}."
    return {"id": it["id"], "cond": cond, "out": out, "ans": P22.score(it, out), "early": early, "hit_cap": False, "n_tok": 9}
V = []
for k, it in enumerate(P1):
    t, pv = it["answer_value"], P22.vl_planted(it)
    V += [vrow(it, "NONE", t), vrow(it, "TRUE-N", t), vrow(it, "PLANT-N", t), vrow(it, "PLANT-D", pv if k < 20 else t)]
g = A.analyse_model("zai-org/GLM-4.1V-9B-Thinking", V, P1)
assert "H22a" not in g and abs(g["N_minus_D"]["mean"] - 50) < 1e-9 and abs(g["adopt"]["PLANT-D"] - 50) < 1e-9 and g["adopt"]["PLANT-N"] == 0
assert 0 < g["N_minus_D"]["clusters"] <= g["N_minus_D"]["n"] == 40

# 4. duplicates
import tempfile
d = tempfile.mkdtemp(); f1, f2 = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
open(f1, "w").write("\n".join(json.dumps(r) for r in R[:5])); open(f2, "w").write("\n".join(json.dumps(r) for r in R[:5]))
try: A.load_rows([f1, f2]); raise SystemExit("duplicate check missed")
except AssertionError: pass
assert len(A.load_rows([f1])) == 5

# 5. verdict
big = {m: A.analyse_model(m, p2_rows(gap=20), P2) for m in A.CONFIRMATORY[1:3]}
assert A.verdict(big)["verdict"] == "make" and all(v["ci_holm"][0] > 0 for v in A.verdict(big)["models"].values())
zero = {m: A.analyse_model(m, p2_rows(gap=0), P2) for m in A.CONFIRMATORY[1:3]}
assert A.verdict(zero)["verdict"] == "kill"
mixed = {A.CONFIRMATORY[1]: big[A.CONFIRMATORY[1]], A.CONFIRMATORY[2]: zero[A.CONFIRMATORY[2]]}
assert A.verdict(mixed)["verdict"] == "mixed"
assert A.verdict({A.CONFIRMATORY[1]: big[A.CONFIRMATORY[1]]})["verdict"] == "not computable"
lev, adj = A.holm_levels([0.01, 0.04]); assert lev == [0.025, 0.05] and adj == [0.02, 0.04]
json.dumps(A.strip(res))                                                                          # serialisable without bootstrap arrays
print("ALL PASS")
