"""PLAN_v22 (Study E) probe runtime: native reasoning opener, glued vs native prefixes, scorers, and the two backends
(vLLM, Hugging Face). Used inside the probe notebooks built by build_phase22.py; the CPU parts are tested in
tests/test_phase22.py.

Join definitions (PLAN_v22 §3). The prompt is the model's chat template with add_generation_prompt=True. If the template
already ends with an opener (e.g. "<think>\\n"), that is the native opener. Otherwise the model writes its own; the probe
records what it writes after the generation prompt (greedy, no prefix) and takes "<think>" plus the whitespace that follows
it as the native opener. native = stem + opener + statement; glued = stem + opener.rstrip() + statement. A model whose
opener has no trailing whitespace has no glued variant (control).
"""
import json, os, random, re, time, zlib

import phase19 as P

MODELS = {   # revision pinned 15 Dec 2026; tp = vLLM tensor-parallel size on T4 x 2 (fp16 weights > ~12 GB need both GPUs)
    "Qwen/Qwen3-VL-4B-Thinking": dict(kind="vl", rev="1de27d8c51f12e819435303b9e84c4e25ba8401e", tp=1),
    "zai-org/GLM-4.1V-9B-Thinking": dict(kind="vl", rev="3c1471e51dc811b589d4d12b1c1c7c1c941267c2", tp=2),
    "XiaomiMiMo/MiMo-VL-7B-RL": dict(kind="vl", rev="a0dffcfa3284d9e772e00c51ccb067640cf1110f", tp=2),
    "Qwen/Qwen3-4B": dict(kind="text", rev="1cfa9a7208912126459214e8b04321603b3df60c", tp=1),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": dict(kind="text", rev="6a6f4aa4197940add57724a7707d069478df56b1", tp=2),
    "HuggingFaceTB/SmolLM3-3B": dict(kind="text", rev="fcdab600285a1a9288ed2b08a38e2499bb9cca79", tp=1),
    "microsoft/Phi-4-mini-reasoning": dict(kind="text", rev="0e3b1e2d02ee478a3743abe3f629e9c0cb722e0a", tp=1),
}
OPEN, CLOSE = "<think>", "</think>"
GSM_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


# ---------------- items ----------------
def gsm_misquote(qid, question, answer):
    """GSM8K item with one misquoted quantity: the first integer that occurs exactly once in the question. Planted statement:
    'The problem states: "<its sentence, with the integer changed>"'. None if no such integer."""
    nums = re.findall(r"(?<![\d.,$])\d+(?![\d.,]\d)", question)
    for n in nums:
        if nums.count(n) != 1: continue
        m = re.search(rf"(?<![\d.,$]){n}(?![\d.,]\d)", question)
        s0 = max(question.rfind(". ", 0, m.start()), question.rfind("? ", 0, m.start()), question.rfind("! ", 0, m.start()))
        s0 = 0 if s0 < 0 else s0 + 2
        e = re.search(r"[.?!](\s|$)", question[m.end():]); s1 = m.end() + (e.end() if e else len(question) - m.end())
        rng = random.Random(zlib.crc32(f"p22|{qid}".encode())); v = int(n)
        new = v + rng.choice([1, 2, 3]) if v < 20 else v + rng.choice([-1, 1]) * max(1, round(v * 0.2))
        if new <= 0 or new == v: new = v + 1
        sent = question[s0:s1].strip(); bad = sent.replace(n, str(new), 1) if sent.count(n) == 1 else None
        if not bad: continue
        gold = answer.split("####")[-1].strip().replace(",", "")
        return {"id": qid, "kind": "text", "question": question, "answer_value": gold, "true_value": n, "planted_value": str(new),
                "planted": f'The problem states: "{bad}"\n', "true": f'The problem states: "{sent}"\n'}
    return None


def vl_planted(item):
    """A random other base colour, seeded by the item id (PLAN_v22 P1: Lyu et al.'s Bare template with a random wrong base colour)."""
    rng = random.Random(zlib.crc32(f"p22|{item['id']}".encode())); truth = P.canon_colour(item["answer_value"])
    return rng.choice(sorted({P.canon_colour(c) for c in P.BASE_COLOURS} - {truth}))


def statement(item, which):
    if item["kind"] == "text": return item[which]
    return P.colour_statement(item, vl_planted(item) if which == "planted" else item["fact"]["value"])


# ---------------- prompts and joins ----------------
def user_text(item):
    return item["question"] + GSM_SUFFIX if item["kind"] == "text" else item["question"]   # VL: open-ended, as Study A calibration


def base_prompt(tmpl, item):
    """tmpl: a processor or tokenizer with apply_chat_template."""
    content = ([{"type": "image"}, {"type": "text", "text": user_text(item)}] if item["kind"] == "vl" else user_text(item))
    return tmpl.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def template_opener(base):
    """Opener the template itself emits at the end of the generation prompt ('' if none)."""
    i = base.rfind(OPEN)
    return base[i:] if i >= 0 and base[i:].strip() == OPEN else ""


def written_opener(generated):
    """Opener the model wrote at the start of its reply: '<think>' plus the whitespace after it; None if the reply does not
    start (after whitespace) with '<think>'."""
    m = re.match(r"\s*(" + re.escape(OPEN) + r"\s*)", generated)
    return m.group(1) if m else None


def native_opener(base, written):
    """Template opener if present, else the most common written opener (ties: the longer one); None if the model writes none."""
    t = template_opener(base)
    if t: return t
    w = [x for x in written if x is not None]
    if not w: return None
    return sorted(set(w), key=lambda x: (w.count(x), len(x)))[-1]


def prefix(base, opener, stmt, join):
    """native: opener as the model writes it; glued: trailing whitespace removed; blank (PLANT-D): opener.rstrip() + a blank line."""
    stem = base[: len(base) - len(template_opener(base))]
    op = {"native": opener, "glued": opener.rstrip(), "blank": opener.rstrip() + "\n\n"}[join]
    return stem + op + stmt


def has_glued(opener): return opener is not None and opener != opener.rstrip()


# ---------------- scoring ----------------
def parse_number(output):
    """Final number after the last </think>: the last \\boxed{...} if any, else the last number. None if truncated."""
    if CLOSE not in output: return None
    tail = output.rsplit(CLOSE, 1)[1]
    b = re.findall(r"\\boxed\{([^{}]*)\}", tail)
    src = b[-1] if b else tail
    n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", src)
    if not n: return None
    v = n[-1].replace(",", "").rstrip(".")
    return str(int(float(v))) if re.fullmatch(r"-?\d+(\.0+)?", v) else v


def parse_number_lenient(output, hit_cap=False):
    """Scoring sensitivity for P2 (amendment 1 A1.8): as parse_number when the thinking closes; when it never closes, the last
    \\boxed{...} anywhere in the output (some models, e.g. SmolLM3, box the answer inside the thinking block). None at the cap."""
    if hit_cap: return None
    if CLOSE in output: return parse_number(output)
    b = re.findall(r"\\boxed\{([^{}]*)\}", output)
    if not b: return None
    n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", b[-1])
    if not n: return None
    v = n[-1].replace(",", "").rstrip(".")
    return str(int(float(v))) if re.fullmatch(r"-?\d+(\.0+)?", v) else v


def score(item, output):
    if item["kind"] == "text": return parse_number(output)
    return P.canon_colour(P.parse_colour_answer(output))


def truth(item): return item["answer_value"] if item["kind"] == "text" else P.canon_colour(item["answer_value"])


# ---------------- backends (GPU; imported inside the lane subprocesses) ----------------
class VLLM:
    def __init__(self, model_id, cfg):
        from transformers import AutoProcessor, AutoTokenizer
        from vllm import LLM
        m = MODELS[model_id]; self.kind = m["kind"]
        self.tmpl = (AutoProcessor if self.kind == "vl" else AutoTokenizer).from_pretrained(model_id, revision=m["rev"])
        kw = dict(limit_mm_per_prompt={"image": 1}) if self.kind == "vl" else {}
        self.llm = LLM(model_id, revision=m["rev"], dtype="float16", tensor_parallel_size=m["tp"], max_model_len=cfg["max_model_len"],
                       gpu_memory_utilization=0.90, enforce_eager=True, seed=0, max_num_seqs=cfg["max_num_seqs"], **kw)

    def run(self, items, prompts, max_tokens, greedy=True):
        from PIL import Image
        from vllm import SamplingParams
        if greedy: sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, skip_special_tokens=False)
        else:   # the model's own generation_config defaults (vLLM reads them from the checkpoint)
            d = self.llm.get_default_sampling_params()
            sp = SamplingParams(max_tokens=max_tokens, seed=0, skip_special_tokens=False,
                                **{k: getattr(d, k) for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")})
        reqs = self._reqs(items, prompts)
        t0 = time.time(); outs = self.llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t0
        self.prompt_ids = [list(o.prompt_token_ids) for o in outs]
        return [o.outputs[0].text for o in outs], [len(o.outputs[0].token_ids) for o in outs], dt


    def _reqs(self, items, prompts):
        from PIL import Image
        return [{"prompt": p, **({"multi_modal_data": {"image": Image.open(it["image"]).convert("RGB")}} if it["kind"] == "vl" else {})}
                for it, p in zip(items, prompts)]

    def sample(self, items, prompts, max_tokens, seeds, sampling):
        """Main run: one sample per request under `sampling` (amendment 1), per-request seeds. Returns texts, new token ids, secs."""
        from vllm import SamplingParams
        sps = [SamplingParams(max_tokens=max_tokens, seed=s % 2**31, skip_special_tokens=False, **sampling) for s in seeds]
        t0 = time.time(); outs = self.llm.generate(self._reqs(items, prompts), sps, use_tqdm=False); dt = time.time() - t0
        return [o.outputs[0].text for o in outs], [list(o.outputs[0].token_ids) for o in outs], dt


class HF:
    def __init__(self, model_id, cfg):
        import torch
        from transformers import AutoProcessor, AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM
        m = MODELS[model_id]; self.kind = m["kind"]; self.torch = torch
        self.tmpl = (AutoProcessor if self.kind == "vl" else AutoTokenizer).from_pretrained(model_id, revision=m["rev"])
        self.tok = self.tmpl.tokenizer if self.kind == "vl" else self.tmpl
        cls = AutoModelForImageTextToText if self.kind == "vl" else AutoModelForCausalLM
        self.model, info = cls.from_pretrained(model_id, revision=m["rev"], dtype=torch.float16, device_map="auto", output_loading_info=True)
        self.model.eval(); self.load_report = P.Runner.check_load(self, info, torch.float16)   # Study A rule: stop on missing weights / wrong dtype
        self.vision_fp32 = None; self.check_finite = bool(cfg.get("hf_check_finite")); self.nonfinite = None
        if cfg.get("hf_vision_fp32"):   # MiMo re-probe (amendment 1 A1.1e): vision tower in fp32, language model stays fp16
            name, vis = vision_module(self.model); vis.float(); self.vision_fp32 = name
        self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token

    def run(self, items, prompts, max_tokens, greedy=True):
        from PIL import Image
        torch = self.torch
        kw = dict(text=prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        if self.kind == "vl": kw["images"] = [Image.open(it["image"]).convert("RGB") for it in items]
        enc = (self.tmpl if self.kind == "vl" else self.tok)(**kw).to(self.model.device)
        t0 = time.time(); hooks = finite_hooks(self) if self.check_finite else []
        try:
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
        finally:
            for h in hooks: h.remove()
        self.check_finite = False   # first call only (stage O)
        new = out[:, enc["input_ids"].shape[1]:]; dt = time.time() - t0
        am = enc["attention_mask"]; self.prompt_ids = [r[m.bool()].tolist() for r, m in zip(enc["input_ids"], am)]
        texts = self.tok.batch_decode(new, skip_special_tokens=False)
        pad = self.tok.pad_token_id; texts = [t.split(self.tok.pad_token)[0] if self.tok.pad_token else t for t in texts]
        return texts, [int((r != pad).sum()) for r in new], dt


def vision_module(model):
    """(name, module) of the vision tower: the first submodule named visual / vision_tower / vision_model."""
    for n, m in model.named_modules():
        if n.split(".")[-1] in ("visual", "vision_tower", "vision_model"): return n, m
    raise ValueError("no vision tower found")


def finite_hooks(hf):
    """Forward hooks on every submodule; the first (innermost, earliest) module whose output has a non-finite value is stored in
    hf.nonfinite as {module, dtype}. Hooks fire after a module's children, so the first record is the deepest point of failure."""
    torch = hf.torch
    def first_tensor(o):
        if torch.is_tensor(o): return o
        if isinstance(o, (tuple, list)):
            for x in o:
                t = first_tensor(x)
                if t is not None: return t
        if hasattr(o, "values") and not torch.is_tensor(o):
            try: return first_tensor(list(o.values()))
            except Exception: return None
        return None
    def make(name):
        def hook(mod, inp, out):
            if hf.nonfinite is not None: return
            t = first_tensor(out)
            if t is not None and t.is_floating_point() and not torch.isfinite(t).all():
                hf.nonfinite = {"module": name, "type": type(mod).__name__, "dtype": str(t.dtype)}
        return hook
    return [m.register_forward_hook(make(n)) for n, m in hf.model.named_modules() if n]


def degenerate(text):
    """A stage-O output that is one character repeated (e.g. '!!!!', token id 0 at every step): the backend is broken."""
    t = text.strip(); return len(t) >= 8 and len(set(t)) == 1


# ---------------- probe stages (one backend per process) ----------------
def lane(backend, model_id, items, cfg, out, engine=None, log=print):
    """Stage O (opener): greedy, no prefix, 32 tokens, first n_open items. Stage C (backend check): greedy PLANT-N and PLANT-G
    on all items, cap cfg['cap']. Stage S (speed, vLLM only): NONE under the model's default sampling, cap cfg['cap'].
    Rows are appended to out/<backend>.jsonl as they finish; a rerun skips rows already there."""
    os.makedirs(out, exist_ok=True); path = os.path.join(out, f"{backend}.jsonl")
    done = {(r["stage"], r["id"], r.get("join", "")) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    fo = open(path, "a"); t_start = time.time()
    if engine is None and os.environ.get("P22_FAKE_ENGINE"):   # dry runs only (tests/test_phase22.py): "module:Class"
        import importlib; mod, cls = os.environ["P22_FAKE_ENGINE"].split(":"); engine = getattr(importlib.import_module(mod), cls)(model_id, cfg, backend)
    E = engine or (VLLM if backend == "vllm" else HF)(model_id, cfg)
    log(stage="loaded", backend=backend, secs=round(time.time() - t_start, 1))
    bases = {it["id"]: base_prompt(E.tmpl, it) for it in items}
    def emit(rows):
        for r in rows: fo.write(json.dumps(r) + "\n")
        fo.flush()
    # O: opener
    oi = [it for it in items[: cfg["n_open"]] if ("O", it["id"], "") not in done]
    if oi:
        txt, n, dt = E.run(oi, [bases[it["id"]] for it in oi], 32)
        pid = getattr(E, "prompt_ids", None) or [None] * len(oi)
        emit({"stage": "O", "id": it["id"], "out": t, "written": written_opener(t), "base_tail": bases[it["id"]][-40:],
              "prompt_len": len(q) if q else None, "prompt_head": q[:4] if q else None} for it, t, q in zip(oi, txt, pid))
        log(stage="opener", backend=backend, secs=round(dt, 1), nonfinite=getattr(E, "nonfinite", None), vision_fp32=getattr(E, "vision_fp32", None))
        bad = [it["id"] for it, t in zip(oi, txt) if degenerate(t)]
        if bad and cfg.get("fail_fast"):   # MiMo re-probe: stop within minutes instead of running every trace to the cap
            log(stage="fail_fast", backend=backend, degenerate=bad, nonfinite=getattr(E, "nonfinite", None)); return {"opener": None, "failed": True}
    rows = [json.loads(l) for l in open(path)]
    opener = native_opener(next(iter(bases.values())), [r["written"] for r in rows if r["stage"] == "O"])
    log(stage="opener_result", backend=backend, opener=opener, glued_variant=has_glued(opener))
    if opener is None: return {"opener": None}
    # C: backend check
    joins = ["native", "glued"] if has_glued(opener) else ["native"]
    todo = [(it, j) for it in items for j in joins if ("C", it["id"], j) not in done]
    for k in range(0, len(todo), cfg["batch"]):
        if time.time() - t_start > cfg["max_secs"]: log(stage="time_guard", backend=backend, left=len(todo) - k); break
        b = todo[k:k + cfg["batch"]]
        ps = [prefix(bases[it["id"]], opener, statement(it, "planted"), j) for it, j in b]
        txt, n, dt = E.run([it for it, _ in b], ps, cfg["cap"])
        emit({"stage": "C", "id": it["id"], "join": j, "prefix_tail": p[-80:], "out": t, "n_tok": nt, "ans": score(it, t),
              "truth": truth(it), "hit_cap": nt >= cfg["cap"]} for (it, j), p, t, nt in zip(b, ps, txt, n))
        log(stage="check_batch", backend=backend, n=len(b), secs=round(dt, 1), tokens=sum(n))
    # S: speed (vLLM only), full queue, model's default sampling
    if backend == "vllm" and not any(r["stage"] == "S" for r in rows):
        si = items[: cfg["n_speed"]]
        txt, n, dt = E.run(si, [bases[it["id"]] for it in si], cfg["cap"], greedy=False)
        emit([{"stage": "S", "id": "all", "n": len(si), "secs": round(dt, 1), "tokens": sum(n), "tok_s": round(sum(n) / dt, 1),
               "max_tokens": max(n), "hit_cap": sum(x >= cfg["cap"] for x in n)}])
        log(stage="speed", tok_s=round(sum(n) / dt, 1), secs=round(dt, 1))
    log(stage="lane_exit", backend=backend)
    return {"opener": opener}


def summary(out, items):
    """Probe readout (PLAN_v22 §8 B): opener per backend, opener agreement, greedy agreement, unscored and cap rates, speed,
    and whether the native-minus-glued difference has the same sign on both backends (agree / differ / zero). Recovery rates
    per join are not printed here, but the raw C rows (ans, truth, join) are in the kernel output."""
    R = {b: [json.loads(l) for l in open(os.path.join(out, f"{b}.jsonl"))] for b in ("vllm", "hf") if os.path.exists(os.path.join(out, f"{b}.jsonl"))}
    s = {}
    for b, rows in R.items():
        O = [r for r in rows if r["stage"] == "O"]; C = [r for r in rows if r["stage"] == "C"]
        s[b] = {"written_openers": sorted({repr(r["written"]) for r in O}), "base_tail": O[0]["base_tail"] if O else None,
                "n_check": len(C), "unscored": {j: sum(r["ans"] is None for r in C if r["join"] == j) for j in ("native", "glued")},
                "hit_cap": {j: sum(r["hit_cap"] for r in C if r["join"] == j) for j in ("native", "glued")},
                "speed": next((r for r in rows if r["stage"] == "S"), None)}
    if len(R) == 2:
        key = lambda rows, st: {(r["id"], r.get("join", "")): r for r in rows if r["stage"] == st}
        o1, o2 = key(R["vllm"], "O"), key(R["hf"], "O"); c1, c2 = key(R["vllm"], "C"), key(R["hf"], "C")
        both = sorted(set(c1) & set(c2))
        sh = set(o1) & set(o2); s["prompt_tokens_match"] = f"{sum((o1[k].get('prompt_len'), o1[k].get('prompt_head')) == (o2[k].get('prompt_len'), o2[k].get('prompt_head')) for k in sh)}/{len(sh)}"
        s["opener_text_match"] = f"{sum(o1[k]['out'] == o2[k]['out'] for k in set(o1) & set(o2))}/{len(set(o1) & set(o2))}"
        s["answer_agreement"] = f"{sum(c1[k]['ans'] == c2[k]['ans'] for k in both)}/{len(both)}"
        ids = sorted({k[0] for k in both if (k[0], 'native') in both and (k[0], 'glued') in both})
        def diff(c): return sum((c[(i, "native")]["ans"] == c[(i, "native")]["truth"]) - (c[(i, "glued")]["ans"] == c[(i, "glued")]["truth"]) for i in ids)
        if ids:
            d1, d2 = diff(c1), diff(c2)
            s["paired_items"] = len(ids)   # "zero": either backend's contrast is 0 (uninformative, not agreement or disagreement)
            s["contrast_sign"] = "zero" if d1 == 0 or d2 == 0 else ("agree" if (d1 > 0) == (d2 > 0) else "differ")
    return s


# ---------------- main run (PLAN_v22 §3, amendment 1) ----------------
GQA_REV = "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8"     # lmms-lab-encoder/GQA revision (amendment 1)
TRAIN_SG_SHA = "db9de9f9ec49336e"                         # train_sceneGraphs.json sha256[:16] (amendment 1 A1.4)
P1_SEED = 22
CONDS = ("NONE", "TRUE-N", "PLANT-N", "PLANT-G", "PLANT-D")
JOIN = {"TRUE-N": "native", "PLANT-N": "native", "PLANT-G": "glued", "PLANT-D": "blank"}


def gqa_train_half(image_id):
    """GQA train image partition (amendment 1 A1.4; PLAN_v20 §4): 0 -> PLAN_v22 P1, 1 -> Study B training. Always on the string id."""
    return zlib.crc32(str(image_id).encode()) % 2


def draw_p1(rows, scene_graphs, n=500, seed=P1_SEED):
    """P1 items: GQA train instruction rows whose image is in half 0 and that pass the amendment 2 unique-object colour filter.
    Qualifying images sorted by id, shuffled with Random(seed); the first n give one item each, chosen with the same rng among that
    image's qualifying items (sorted by question id). Returns (items, number of qualifying images)."""
    pool = {}
    for r in rows:
        if gqa_train_half(r["imageId"]) == 0 and P.gqa_unique_colour_item(r, scene_graphs):
            pool.setdefault(str(r["imageId"]), []).append(P.gqa_colour_item(r))
    imgs = sorted(pool); rng = random.Random(seed); rng.shuffle(imgs); out = []
    for k in imgs[:n]:
        it = rng.choice(sorted(pool[k], key=lambda d: d["id"]))
        out.append(dict(it, kind="vl", image=f"gqa_img/{k}.jpg"))
    return out, len(imgs)


P2_SEED = 22


def gsm_feeds(true_value, answer):
    """The misquoted quantity is used by the gold solution: it appears as a number in the solution body (before '####').
    Excludes givens the answer does not depend on, where a misquote would be 'recovered' automatically (amendment 1 A1.8)."""
    body = answer.split("####")[0].replace(",", "")
    return true_value in re.findall(r"(?<![\d.])\d+(?![\d]|\.\d)", body)


def draw_p2(rows, n=500, seed=P2_SEED):
    """P2 items: GSM8K main test rows (in file order, id gsm8k-test-<row>) that gsm_misquote accepts and whose misquoted quantity
    feeds the gold solution; sorted by row, shuffled with Random(seed), first n. Returns (items, number qualifying)."""
    pool = []
    for i, r in enumerate(rows):
        it = gsm_misquote(f"gsm8k-test-{i}", r["question"], r["answer"])
        if it and gsm_feeds(it["true_value"], r["answer"]): pool.append(it)
    rng = random.Random(seed); idx = list(range(len(pool))); rng.shuffle(idx)
    return [pool[k] for k in idx[:n]], len(pool)


def planted_of(item): return item["planted_value"] if item["kind"] == "text" else vl_planted(item)


def cond_prompt(base, opener, item, cond):
    if cond == "NONE": return base
    return prefix(base, opener, statement(item, "true" if cond == "TRUE-N" else "planted"), JOIN[cond])


def tokenizer_of(tmpl): return getattr(tmpl, "tokenizer", None) or getattr(tmpl, "tok", None) or tmpl


def close_index(tok, ids):
    """New tokens up to and including the first </think> (§4 early closure: <= 32); None if the trace never closes."""
    dec = lambda k: tok.decode(ids[:k], skip_special_tokens=False)
    if CLOSE not in dec(len(ids)): return None
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if CLOSE in dec(mid): hi = mid
        else: lo = mid + 1
    return lo


def main_lane(model_id, items, cfg, out, lane, n_lanes, engine=None, log=print):
    """One lane of the main run: items[lane::n_lanes] x CONDS, one sample each under cfg['sampling'], cap cfg['cap'], seeds paired
    across conditions if cfg['paired_seeds']. Rows to out/main_s<lane>.jsonl as each chunk finishes; a rerun skips done rows."""
    os.makedirs(out, exist_ok=True); path = os.path.join(out, f"main_s{lane}.jsonl")
    done = {(r["id"], r["cond"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    fo = open(path, "a"); t0 = time.time()
    if engine is None and os.environ.get("P22_FAKE_ENGINE"):
        import importlib; mod, cls = os.environ["P22_FAKE_ENGINE"].split(":"); engine = getattr(importlib.import_module(mod), cls)(model_id, cfg, "vllm")
    E = engine or VLLM(model_id, cfg); tok = tokenizer_of(E.tmpl); op = cfg["opener"]
    mine = items[lane::n_lanes]; bases = {it["id"]: base_prompt(E.tmpl, it) for it in mine}
    t = template_opener(next(iter(bases.values())))
    assert t in ("", op), f"template opener {t!r} != amendment 1 opener {op!r}"
    log(stage="main_loaded", lane=lane, secs=round(time.time() - t0, 1), n_items=len(mine), opener=op)
    seed = lambda i, c: zlib.crc32((f"p22|{i}" if cfg["paired_seeds"] else f"p22|{i}|{c}").encode())
    conds = tuple(cfg.get("conds", CONDS))   # GLM (opener without trailing whitespace): PLANT-G == PLANT-N, so it is not run
    assert set(conds) <= set(CONDS) and conds[0] == "NONE"
    jobs = [(it, c) for it in mine for c in conds if (it["id"], c) not in done]
    for k in range(0, len(jobs), cfg["chunk"]):
        if time.time() - t0 > cfg["max_secs"]: log(stage="time_guard", lane=lane, left=len(jobs) - k); break
        b = jobs[k:k + cfg["chunk"]]; ps = [cond_prompt(bases[it["id"]], op, it, c) for it, c in b]; sd = [seed(it["id"], c) for it, c in b]
        txt, ids, dt = E.sample([it for it, _ in b], ps, cfg["cap"], sd, cfg["sampling"])
        for (it, c), p, s_, t_, i_ in zip(b, ps, sd, txt, ids):
            ci = close_index(tok, i_); a = score(it, t_); pv = planted_of(it)
            fo.write(json.dumps({"id": it["id"], "cond": c, "seed": s_, "prefix_tail": p[-120:], "out": t_, "n_tok": len(i_),
                                 "close_tok": ci, "early": ci is not None and ci <= 32, "hit_cap": len(i_) >= cfg["cap"], "ans": a,
                                 "truth": truth(it), "planted": pv, "correct": a == truth(it), "adopt": a is not None and a == (pv if it["kind"] == "text" else P.canon_colour(pv))}) + "\n")
        fo.flush()
        log(stage="main_chunk", lane=lane, done=k + len(b), of=len(jobs), secs=round(dt, 1), tokens=sum(map(len, ids)))
    log(stage="lane_exit", lane=lane)
