#!/usr/bin/env python3
"""Streaming benchmark for Loom and llama-server (TTFT, decode tok/s, exact outputs, acceptance stats)."""
import json, os, sys, time, urllib.request

URL = sys.argv[1]       # e.g. http://127.0.0.1:8080/v1/chat/completions
MODEL = sys.argv[2]
OUT = sys.argv[3]
MODE = sys.argv[4] if len(sys.argv) > 4 else "loom"  # "loom" or "lcpp"
BASE = URL.rsplit("/v1/", 1)[0]

def get_metrics():
    if MODE != "loom":
        return None
    try:
        txt = urllib.request.urlopen(BASE + "/metrics", timeout=5).read().decode()
        keep = {}
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if any(k in line for k in ("spec", "draft", "accept", "token", "epoch", "verify")):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        keep[parts[0]] = float(parts[1])
                    except ValueError:
                        pass
        return keep
    except Exception:
        return None

def call_stream(content, max_tokens, thinking=False, temperature=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if MODE == "lcpp":
        body["cache_prompt"] = False
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    m_before = get_metrics()
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    reasoning = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    chunks.append(c)
                if r:
                    reasoning.append(r)
    t1 = time.perf_counter()
    m_after = get_metrics()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_time = (t1 - t_first) if t_first else 0.0
    n_comp = usage.get("completion_tokens", 0)
    tok_s = ((n_comp - 1) / gen_time) if (n_comp > 1 and gen_time > 0) else None
    if not tok_s and timings.get("predicted_per_second"):
        tok_s = timings["predicted_per_second"]
    delta_m = {}
    if m_before and m_after:
        for k, v in m_after.items():
            dv = v - m_before.get(k, 0.0)
            if abs(dv) > 1e-9:
                delta_m[k] = dv
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n_comp,
        "ttft_s": round(ttft, 3),
        "gen_s": round(gen_time, 3),
        "wall_s": round(t1 - t0, 3),
        "tok_s": round(tok_s, 2) if tok_s else None,
        "timings": timings,
        "metrics_delta": delta_m,
        "text": "".join(chunks),
        "reasoning": "".join(reasoning),
    }

PROMPTS = [
    ("prose_ja", "雨の日の過ごし方について、日本語で長めの随筆を書いてください。", 256, False, 0.0),
    ("count_ja", "1から300までの整数を、カンマ区切りで順に書いてください。", 256, False, 0.0),
    ("code_py", "Write a clean Python implementation of a Red-Black Tree with insert, delete, search, and in-order traversal, with brief docstrings.", 256, False, 0.0),
    ("think_math", "A store sells apples for 120 yen and oranges for 45 yen. You buy 20 fruits in total for 1800 yen. How many apples did you buy? Show your reasoning step by step.", 256, True, 0.0),
]

results = []
# Warmup
_ = call_stream("Say OK.", 8, False, 0.0)

for name, prompt, mt, think, temp in PROMPTS:
    for rep in range(2):
        r = call_stream(prompt, mt, thinking=think, temperature=temp)
        rec = {
            "test": name,
            "rep": rep,
            "thinking": think,
            "prompt_tokens": r["prompt_tokens"],
            "gen": r["completion_tokens"],
            "ttft_s": r["ttft_s"],
            "gen_s": r["gen_s"],
            "wall_s": r["wall_s"],
            "tok_s": r["tok_s"],
            "timings": r["timings"],
            "metrics_delta": r["metrics_delta"],
            "text_head": (r["reasoning"][:120] + " || " + r["text"][:120]) if think else r["text"][:200],
            "text_full": (r["reasoning"] + "\n---\n" + r["text"]) if think else r["text"],
        }
        results.append(rec)
        summary = {k: rec[k] for k in ("test", "rep", "prompt_tokens", "gen", "ttft_s", "tok_s")}
        if rec["timings"]:
            for tk in ("predicted_per_second", "draft_n", "draft_n_accepted"):
                if tk in rec["timings"]:
                    summary[tk] = rec["timings"][tk]
        print(json.dumps(summary, ensure_ascii=False), flush=True)

# 8k context test (optional: requires WIKITEXT_PATH pointing to a plain-text corpus such as wiki.test.raw)
wiki_path = os.environ.get("WIKITEXT_PATH")
if wiki_path and os.path.exists(wiki_path):
    raw = open(wiki_path).read()
    doc8k = raw[:32000] + "\n\nSummarize the main topics in the text above in a detailed paragraph."
    r8 = call_stream(doc8k, 160, thinking=False, temperature=0.0)
    rec8 = {
        "test": "ctx8k_summary",
        "rep": 0,
        "thinking": False,
        "prompt_tokens": r8["prompt_tokens"],
        "gen": r8["completion_tokens"],
        "ttft_s": r8["ttft_s"],
        "gen_s": r8["gen_s"],
        "wall_s": r8["wall_s"],
        "tok_s": r8["tok_s"],
        "prefill_tok_s": round(r8["prompt_tokens"] / r8["ttft_s"], 1) if r8["prompt_tokens"] and r8["ttft_s"] > 0 else None,
        "timings": r8["timings"],
        "metrics_delta": r8["metrics_delta"],
        "text_head": r8["text"][:200],
        "text_full": r8["text"],
    }
    results.append(rec8)
    print(json.dumps({k: rec8[k] for k in ("test", "prompt_tokens", "gen", "ttft_s", "prefill_tok_s", "tok_s")}, ensure_ascii=False), flush=True)
else:
    print("Note: Skipping ctx8k_summary (set WIKITEXT_PATH=/path/to/wiki.test.raw to enable).", file=sys.stderr)

with open(OUT, "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("BENCH_COMPARE_DONE", flush=True)
