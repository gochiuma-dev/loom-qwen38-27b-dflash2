import json, os, sys, time, urllib.request

URL, MODEL, OUT_JSON = sys.argv[1:4]
WANT = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"ctx32k_summary", "ctx64k_summary", "ctx110k_summary"}
WIKI_PATH = os.environ.get("WIKITEXT_PATH")
if not WIKI_PATH or not os.path.exists(WIKI_PATH):
    sys.exit("Error: set WIKITEXT_PATH=/path/to/wiki.train.raw (plain-text corpus >= 1.2 MB) before running.")
wiki = open(WIKI_PATH).read()

CASES = [
    ("ctx32k_summary",  32000,  200000, "Summarize the main topics and historical events covered in the passages above in 6 bullet points in English."),
    ("ctx64k_summary",  64000,  340000, "Summarize the main topics and historical events covered in the passages above in 6 bullet points in English."),
    ("ctx110k_summary", 110000, 620000, "Summarize the main topics and historical events covered in the passages above in 6 bullet points in English."),
]

results = []
for name, target_toks, off, instr in CASES:
    if name not in WANT:
        continue
    body = wiki[off : off + int(target_toks * 4.1)]
    prompt = body + "\n\n" + instr
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    chunks = []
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
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks.append(txt)
    t1 = time.monotonic()
    ptok = usage.get("prompt_tokens", 0)
    gtok = usage.get("completion_tokens", len(chunks))
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = (t1 - t_first) if t_first else (t1 - t0)
    tok_s = (gtok - 1) / gen_s if (gtok > 1 and gen_s > 0) else 0.0
    prefill_s = ptok / ttft if ttft > 0 else 0.0
    rec = {
        "test": name,
        "prompt_tokens": ptok,
        "gen": gtok,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(prefill_s, 1),
        "tok_s": round(tok_s, 2),
        "text": "".join(chunks),
    }
    results.append(rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "text"}, ensure_ascii=False), flush=True)

with open(OUT_JSON, "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("LONG_DECODE_DONE", flush=True)
