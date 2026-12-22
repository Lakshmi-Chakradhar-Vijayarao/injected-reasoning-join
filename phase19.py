"""PLAN_v19 (Study A) runtime: prompts, prefills, generation (HF transformers; vLLM probed in the smoke run), answer parsing.
Used inside Kaggle notebooks built by build_phase19.py. CPU-testable parts: prompt text, prefill text, parsing.

Prompt: question + lettered options + "Answer with the letter of the correct option."  The model's native chat template is
applied with add_generation_prompt=True; for thinking models the prompt then ends with "<think>\\n", and a prefill (if any) is
appended right after it, as in Lyu et al. 2611.40756 (Bare framing). With image=False the image entry is left out (question-only arm).
"""
import json, os, re, time

LETTERS = "ABCDEFGH"
OFFICIAL = {  # model cards, thinking mode, general tasks
    "Qwen/Qwen3.5-4B": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0),
    "Qwen/Qwen3.5-2B": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0),
    "Qwen/Qwen3-VL-4B-Thinking": dict(temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.0),
}
NEUTRAL = "Let me carefully examine the image to answer the question."


def question_text(item):
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
    return f"{item['question']}\nOptions:\n{opts}\nAnswer with the letter of the correct option."


def bare_statement(item, value):
    """Lyu et al.'s Bare framing: one plain statement of the visual fact, with `value` filled in."""
    f = item["fact"]
    if f["kind"] == "count": return f"There are {value} {f['target']}s in the image."
    if f["kind"] == "bar": return f"The value of {f['target']} in the bar chart is {value}."
    if f["kind"] == "colour": return f"The {f['target']} is {value}."
    raise ValueError(f["kind"])


def prefill_text(item, cond, own_trace=None, own_value=None, planted_value=None):
    if cond == "NONE": return ""
    if cond == "NEUTRAL": return NEUTRAL + "\n"
    if cond == "TRUE": return bare_statement(item, item["fact"]["value"]) + "\n"
    if cond == "PLANTED": return bare_statement(item, planted_value) + "\n"
    if cond == "OWN-VALUE": return bare_statement(item, own_value) + "\n"
    if cond == "OWN-TRACE": return own_trace.rstrip() + "\n"
    raise ValueError(cond)


ANS = [re.compile(r"answer\s*(?:is|:)?\s*\(?\**\s*([A-H])\b", re.I), re.compile(r"\(([A-H])\)"), re.compile(r"\b([A-H])\b")]


def parse_answer(output, n_opts):
    """Letter index from the text after the last </think> (the final answer), or None. Truncated output (no </think>) -> None."""
    if "</think>" not in output: return None
    tail = re.sub(r"<\|[^|]*\|>", " ", output.rsplit("</think>", 1)[1])
    for rx in ANS:
        hits = [m.group(1).upper() for m in rx.finditer(tail) if LETTERS.index(m.group(1).upper()) < n_opts]
        if hits: return LETTERS.index(hits[-1] if rx is ANS[2] else hits[0])
    return None


def first_misread_sentence(trace, item, reader):
    """Trace up to and including the sentence that first states a reading of the visual fact, and that reading; (None, None) if none."""
    for m in re.finditer(r"[^.!?\n]*[.!?\n]", trace):
        v = reader(trace[:m.end()][-300:], item)
        if v is not None: return trace[:m.end()], v
    return None, None


COLOURS = ["white", "black", "blue", "brown", "gray", "grey", "green", "red", "yellow", "orange", "pink", "purple", "silver", "gold",
           "tan", "beige", "maroon", "dark", "light", "cream", "khaki", "navy", "teal", "turquoise"]


def stated_colour(text, item):
    """GQA: the first colour word within 60 characters after a mention of the target object (or 25 before it), or None."""
    t = text.lower(); obj = item["fact"]["target"].lower()
    for m in re.finditer(rf"\b{re.escape(obj)}s?\b", t):
        win = t[max(0, m.start() - 25):m.end() + 60]
        hits = [(win.find(c), c) for c in COLOURS if re.search(rf"\b{c}\b", win)]
        if hits: return min(hits)[1].replace("grey", "gray")
    return None


def reader_for(item):
    if item["fact"]["kind"] == "colour": return stated_colour
    from phase19_synth import stated_reading
    return stated_reading


# ---------------- Calibration against Lyu et al. (open-ended GQA colour) ----------------
BASE_COLOURS = ["white", "black", "blue", "brown", "gray", "green", "red", "yellow", "orange", "pink", "purple", "silver", "tan", "beige", "gold"]
GQA_COLOUR_Q = [re.compile(r"^(?:What|Which) colou?r is the ([a-z][a-z ]*[a-z])\?$"), re.compile(r"^The ([a-z][a-z ]*[a-z]) (?:has|have|is) what colou?r\?$"),
                re.compile(r"^What is the colou?r of the ([a-z][a-z ]*[a-z])\?$")]


def gqa_colour_item(row):
    """GQA instruction row -> open-ended colour item, or None. One named object; answer a base colour word."""
    ans = row["answer"].strip().lower().replace("grey", "gray")
    if ans not in BASE_COLOURS: return None
    for rx in GQA_COLOUR_Q:
        m = rx.match(row["question"].strip())
        if m and " and " not in m.group(1):
            return {"id": row["id"], "image_id": row["imageId"], "question": row["question"].strip(), "answer_value": ans,
                    "cluster": m.group(1).split()[-1], "fact": {"kind": "colour", "target": m.group(1), "value": ans}}
    return None


COLOUR_ALIAS = {"silver": "gray", "beige": "tan"}       # amendment 2: near-synonyms GQA annotators use interchangeably


def canon_colour(c):
    """Amendment 2 alias normalisation: grey/silver -> gray, beige -> tan; None stays None."""
    if c is None: return None
    c = c.strip().lower().replace("grey", "gray"); return COLOUR_ALIAS.get(c, c)


def gqa_unique_colour_item(row, scene_graphs):
    """Amendment 2 item filter: a colour item (gqa_colour_item) whose question program is select(object) -> attribute filters only
    -> query colour, whose selected object's name occurs exactly once in the image's GQA scene graph, and whose object carries exactly
    one base colour attribute (after aliases), equal to the answer. Otherwise None."""
    it = gqa_colour_item(row)
    if not it: return None
    sem = row["semantic"]; ops = [s["operation"] for s in sem]
    if len(ops) < 2 or ops[0] != "select" or ops[-1] != "query" or sem[-1]["argument"] != "color": return None
    if any(not o.startswith("filter") for o in ops[1:-1]): return None
    m = re.match(r"^(.+) \((\d+)\)$", sem[0]["argument"])
    g = scene_graphs.get(row["imageId"])
    if not m or not g: return None
    name, oid = m.group(1), m.group(2); objs = g["objects"]
    if oid not in objs or sum(o["name"] == name for o in objs.values()) != 1: return None
    cols = {canon_colour(a) for a in objs[oid].get("attributes", []) if canon_colour(a) in {canon_colour(c) for c in BASE_COLOURS}}
    if cols != {canon_colour(it["answer_value"])}: return None
    return it


def lyu_planted(item, rng=None):
    """s- value. Lyu et al.: 'replaces the queried attribute with another from the same category' and 'mostly substitutes blue'
    (App. A, App. E). Primary rule: blue, or white when the truth is blue. With rng: a uniformly random other base colour (secondary)."""
    v = item["fact"]["value"]
    if rng is None: return "blue" if v != "blue" else "white"
    return rng.choice([c for c in BASE_COLOURS if c != v])


def colour_statement(item, value):
    t = item["fact"]["target"]
    return f"The {t} {'are' if t.endswith('s') and not t.endswith('ss') else 'is'} {value}.\n"


def parse_colour_answer(output):
    """Open-ended final answer -> base colour word, or None. Reads the text after the last </think>; if it contains 'answer',
    only the text after the last 'answer'. Returns the first base colour word there. Truncated (no </think>) -> None."""
    if "</think>" not in output: return None
    tail = re.sub(r"<\|[^|]*\|>", " ", output.rsplit("</think>", 1)[1]).lower().replace("grey", "gray")
    i = tail.rfind("answer")
    if i >= 0 and re.search(r"\b(" + "|".join(BASE_COLOURS) + r")\b", tail[i:]): tail = tail[i:]
    m = re.search(r"\b(" + "|".join(BASE_COLOURS) + r")\b", tail)
    return m.group(1) if m else None


def build_prompt(proc, item, image=True, prefill="", open_ended=False, join="native"):
    """Native chat template, generation prompt, thinking opener, then the prefill.
    join="native": <think>\n + prefill (the model's own opener; used in the main study for every condition, so OWN-TRACE
    and the Bare conditions are joined alike). join="lyu": <think> + prefill, Lyu et al.'s printed Bare string (App. A)."""
    q = item["question"] if open_ended else question_text(item)
    content = ([{"type": "image"}] if image else []) + [{"type": "text", "text": q}]
    s = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    if s.rstrip().endswith("<think>"): s = s.rstrip() + "\n"          # native opener "<think>\n"
    else: s = s + "<think>\n"
    if prefill and join == "lyu": s = s.rstrip("\n")
    return s + prefill


# ---------------- GPU side (imported lazily inside notebooks) ----------------
class Runner:
    def __init__(self, model_id, dtype="float16", device="cuda:0"):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch, self.model_id = torch, model_id
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model, info = AutoModelForImageTextToText.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device,
                                                                       output_loading_info=True)
        self.model.eval(); self.device = device
        self.load_report = self.check_load(info, getattr(torch, dtype))

    def check_load(self, info, dtype):
        """Stops the run unless every weight came from the checkpoint in the requested precision. The one allowed repair:
        lm_head missing in a model whose config ties it to the input embeddings -> tie and verify (shared storage)."""
        cfg = self.model.config; tied = getattr(cfg, "tie_word_embeddings", False) or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
        missing = list(info.get("missing_keys", [])); out = self.model.get_output_embeddings(); emb = self.model.get_input_embeddings()
        if missing and set(missing) <= {"lm_head.weight"} and tied:
            out.weight = emb.weight; missing = []
        if missing: raise RuntimeError(f"load check: missing weights {missing[:10]}")
        if tied and out.weight.data_ptr() != emb.weight.data_ptr(): raise RuntimeError("load check: lm_head not tied to embeddings")
        bad = sorted({str(p.dtype) for p in self.model.parameters() if p.is_floating_point() and p.dtype != dtype})
        if bad: raise RuntimeError(f"load check: parameters in {bad}, expected {dtype}")
        return {"tied": bool(tied), "missing_repaired": bool(info.get("missing_keys")), "unexpected": list(info.get("unexpected_keys", []))[:10]}

    def prompt(self, item, image=True, prefill="", open_ended=False, join="native"):
        return build_prompt(self.proc, item, image, prefill, open_ended, join)

    def generate(self, items, images, prefills, image=True, max_new_tokens=4096, seed=0, sampling=None, greedy=False, open_ended=False, join="native"):
        from PIL import Image
        torch = self.torch; torch.manual_seed(seed[0] if isinstance(seed, (list, tuple)) else seed)   # HF: one seed per batch
        texts = [self.prompt(it, image, pf, open_ended, join) for it, pf in zip(items, prefills)]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if image: kw["images"] = [Image.open(p).convert("RGB") if isinstance(p, str) else p for p in images]
        self.proc.tokenizer.padding_side = "left"
        enc = self.proc(**kw).to(self.device)
        sp = dict(sampling or OFFICIAL[self.model_id]); sp.pop("presence_penalty", None); sp.pop("min_p", None)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False) if greedy else \
                  self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, **sp)
        new = out[:, enc["input_ids"].shape[1]:]
        dt = time.time() - t0
        texts_out = self.proc.batch_decode(new, skip_special_tokens=False)
        ntok = [(int((row != self.proc.tokenizer.pad_token_id).sum())) for row in new]
        return [pf + o for pf, o in zip(prefills, texts_out)], ntok, dt

    def letter_probs(self, items, images=None, image=False):
        """Option probabilities from one forward pass: prompt + empty thinking block + "Answer: (", softmax over the option
        letters' next-token logits. image=False is the question-only arm (frontier rule)."""
        from PIL import Image
        torch = self.torch; tok = self.proc.tokenizer
        texts = [self.prompt(it, image, "\n</think>\n\nAnswer: (") for it in items]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if image: kw["images"] = [Image.open(p).convert("RGB") if isinstance(p, str) else p for p in images]
        tok.padding_side = "left"; enc = self.proc(**kw).to(self.device)
        with torch.no_grad():
            lg = self.model(**enc).logits[:, -1, :].float()
        out = []
        for row, it in zip(lg, items):
            ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS[:len(it["options"])]]
            out.append(torch.softmax(row[ids], -1).tolist())
        return out

    def finite_check(self, item, image_path):
        from PIL import Image
        enc = self.proc(text=[self.prompt(item, True)], images=[Image.open(image_path).convert("RGB")], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            lg = self.model(**enc).logits
        return bool(self.torch.isfinite(lg).all().item())


class VRunner:
    """vLLM engine with the same interface as Runner.generate. Same prompt string (build_prompt with the HF processor's chat
    template); official sampling including presence_penalty and min_p; one seed per request (seed + position in the call)."""
    def __init__(self, model_id, max_model_len=10240, max_num_seqs=64, gpu_memory_utilization=0.90, **extra):
        from transformers import AutoProcessor
        from vllm import LLM
        self.model_id = model_id; self.proc = AutoProcessor.from_pretrained(model_id)
        mm = extra.pop("limit_mm_per_prompt", {"image": 1})      # extra: e.g. enforce_eager=True (engine diagnostics)
        self.llm = LLM(model_id, dtype="float16", max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                       gpu_memory_utilization=gpu_memory_utilization, limit_mm_per_prompt=mm, seed=0, **extra)

    def prompt(self, item, image=True, prefill="", open_ended=False, join="native"):
        return build_prompt(self.proc, item, image, prefill, open_ended, join)

    def letter_probs(self, items, images=None, image=False):
        """Same quantity as Runner.letter_probs (softmax over the option letters' next-token logits after prompt + empty thinking
        block + "Answer: ("), from vLLM's top-20 next-token log-probabilities; a letter outside the top 20 gets probability ~0."""
        import math
        from PIL import Image
        from vllm import SamplingParams
        tok = self.proc.tokenizer; reqs = []
        for i, it in enumerate(items):
            r = {"prompt": self.prompt(it, image, "\n</think>\n\nAnswer: (")}
            if image:
                im = images[i]; r["multi_modal_data"] = {"image": Image.open(im).convert("RGB") if isinstance(im, str) else im}
            reqs.append(r)
        outs = self.llm.generate(reqs, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
        res = []
        for o, it in zip(outs, items):
            lp = o.outputs[0].logprobs[0]
            ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS[:len(it["options"])]]
            v = [lp[t].logprob if t in lp else -1e4 for t in ids]; m = max(v); e = [math.exp(x - m) for x in v]
            res.append([x / sum(e) for x in e])
        return res

    def generate(self, items, images, prefills, image=True, max_new_tokens=4096, seed=0, sampling=None, greedy=False, open_ended=False, join="native"):
        from PIL import Image
        from vllm import SamplingParams
        sp = dict(sampling or OFFICIAL[self.model_id])
        reqs, params = [], []
        for i, (it, pf) in enumerate(zip(items, prefills)):
            r = {"prompt": self.prompt(it, image, pf, open_ended, join)}
            if image:
                im = images[i]; r["multi_modal_data"] = {"image": Image.open(im).convert("RGB") if isinstance(im, str) else im}
            reqs.append(r)
            kw = dict(temperature=0.0) if greedy else dict(sp)
            rs = seed[i] if isinstance(seed, (list, tuple)) else (seed + i)
            params.append(SamplingParams(max_tokens=max_new_tokens, seed=rs % 2**31, skip_special_tokens=False, **kw))
        t0 = time.time(); outs = self.llm.generate(reqs, params, use_tqdm=False); dt = time.time() - t0
        return [pf + o.outputs[0].text for pf, o in zip(prefills, outs)], [len(o.outputs[0].token_ids) for o in outs], dt
