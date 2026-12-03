#!/usr/bin/env python3
"""Benchmark thinking-ON performance (prefill & decode) across short & long contexts."""
import json, os, sys, time, urllib.request

URL, MODEL, OUT_JSON = sys.argv[1:4]
WIKI_PATH = os.environ.get("WIKITEXT_PATH")
if not WIKI_PATH or not os.path.exists(WIKI_PATH):
    sys.exit("Error: set WIKITEXT_PATH=/path/to/wiki.train.raw (plain-text corpus >= 600 KB) before running.")
wiki = open(WIKI_PATH).read()

SHORT_CASES = [
    ("think_ja_prose", 512, "日本の四季が食文化に与えた影響について、具体例を交えて詳しく解説してください。"),
    ("think_ja_tech",  512, "GPU推論におけるKVキャッシュのint8量子化とページドアテンションの利点・課題を技術的に詳しく説明してください。"),
    ("think_en_tech",  512, "Explain how speculative decoding with a block-diffusion drafter works and why it accelerates memory-bandwidth-bound LLM inference."),
    ("think_code_py",  512, "Write a Python implementation of an LRU cache with O(1) get/put using a doubly linked list and hash map, including unit tests."),
    ("think_math",     512, "Prove that there are infinitely many prime numbers congruent to 3 modulo 4, step by step."),
]

LONG_CASES = [
    ("think_ctx8k",  8000,  100000, 512, "Analyze the passages above and provide a structured 5-point summary of the key historical and cultural themes."),
    ("think_ctx32k", 32000, 200000, 512, "Analyze the passages above and provide a structured 5-point summary of the key historical and cultural themes."),
    ("think_ctx64k", 64000, 340000, 512, "Analyze the passages above and provide a structured 5-point summary of the key historical and cultural themes."),
]


def read_draft_metrics(base_url: str):
    try:
        murl = base_url.split("/v1/")[0] + "/metrics"
        txt = urllib.request.urlopen(murl, timeout=5).read().decode("utf-8", errors="replace")
        dec = acc = 0
        for line in txt.splitlines():
            if 'field="decode_tokens"' in line and not line.startswith("#"):
                dec = int(float(line.rsplit(" ", 1)[-1]))
            elif 'field="draft_accepted_inputs"' in line and not line.startswith("#"):
                acc = int(float(line.rsplit(" ", 1)[-1]))
        return dec, acc
    except Exception:
        return 0, 0


def run_one(name: str, prompt: str, max_tokens: int):
    d0, a0 = read_draft_metrics(URL)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    reason_chunks = []
    content_chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                if rc or cc:
                    if t_first is None:
                        t_first = time.monotonic()
                    if rc:
                        reason_chunks.append(rc)
                    if cc:
                        content_chunks.append(cc)
    t1 = time.monotonic()
    ptok = usage.get("prompt_tokens", 0)
    gtok = usage.get("completion_tokens", len(reason_chunks) + len(content_chunks))
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = (t1 - t_first) if t_first else (t1 - t0)
    tok_s = (gtok - 1) / gen_s if (gtok > 1 and gen_s > 0) else 0.0
    prefill_s = ptok / ttft if ttft > 0 else 0.0
    rtxt = "".join(reason_chunks)
    ctxt = "".join(content_chunks)
    d1, a1 = read_draft_metrics(URL)
    dd, da = d1 - d0, a1 - a0
    tau = round(dd / (dd - da), 2) if (dd > 0 and dd > da) else 0.0
    rec = {
        "test": name,
        "prompt_tokens": ptok,
        "gen": gtok,
        "reason_chars": len(rtxt),
        "content_chars": len(ctxt),
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(prefill_s, 1),
        "tok_s": round(tok_s, 2),
        "tau": tau,
        "text": rtxt + "\n---\n" + ctxt,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "text"}, ensure_ascii=False), flush=True)
    return rec


results = []
for name, mt, prompt in SHORT_CASES:
    results.append(run_one(name, prompt, mt))

for name, target_toks, off, mt, instr in LONG_CASES:
    body = wiki[off : off + int(target_toks * 4.1)]
    results.append(run_one(name, body + "\n\n" + instr, mt))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("THINK_BENCH_DONE", flush=True)
