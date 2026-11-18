"""Closed-loop streaming load generator for vLLM's OpenAI-compatible /v1/completions.

"Batch size b" = at most b conversations in flight (one worker thread each), as in
specdec-bench/specdec/sglang_client.py. Each worker takes the next question, runs all its turns
in order (feeding each answer back), then takes another question.

Prompts are sent as token ids built by specdec.data.encode_messages, so the target sees exactly
the ids of the SGLang and EAGLE-repo runs. Responses are streamed so that every turn records:
  ttft             seconds to the first token
  chunk_times      arrival time of each streamed chunk (seconds after the request was sent);
                   with speculative decoding one chunk ~ the tokens accepted in one engine step
  chunk_tokens     tokens per chunk (needs `return_token_ids`; None when the server omits them)
  output_ids       generated token ids (for the losslessness check), when returned
  spec_metrics     vLLM's per-request `metrics.speculative_decoding` block (final usage chunk)
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Sequence

from specdec.data import encode_messages, initial_messages
from specdec.metrics import full_occupancy_window, overlap_throughput


def iter_sse(resp):
    """Yield the JSON payload of every `data:` line of a server-sent-event stream."""
    for raw in resp.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


def find_spec_metrics(chunk: Dict) -> Optional[Dict]:
    """The per-request acceptance block, wherever this vLLM version puts it."""
    for holder in (chunk, chunk.get("usage") or {}):
        m = holder.get("metrics") if isinstance(holder, dict) else None
        if isinstance(m, dict) and isinstance(m.get("speculative_decoding"), dict):
            return m["speculative_decoding"]
    return None


def stream_completion(session, url: str, payload: Dict, timeout: float) -> Dict:
    """One streamed completion -> text, ids, chunk timings, usage and spec metrics."""
    t0 = time.perf_counter()
    times, ntoks, ids, text = [], [], [], []
    have_ids = True
    usage, spec, finish = None, None, None
    with session.post(url, json=payload, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        for d in iter_sse(resp):
            now = time.perf_counter() - t0
            if d.get("usage"):
                usage = d["usage"]
            sm = find_spec_metrics(d)
            if sm is not None:
                spec = sm
            for ch in d.get("choices") or []:
                piece = ch.get("text") or ""
                tids = ch.get("token_ids")
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if not piece and not tids:
                    continue
                times.append(now)
                text.append(piece)
                if tids is None:
                    have_ids = False
                    ntoks.append(None)
                else:
                    ids.extend(int(t) for t in tids)
                    ntoks.append(len(tids))
    wall = time.perf_counter() - t0
    return {"text": "".join(text), "output_ids": ids if have_ids and times else None,
            "chunk_times": times, "chunk_tokens": ntoks, "usage": usage or {},
            "spec_metrics": spec, "finish_reason": finish, "wall_time": wall,
            "ttft": times[0] if times else None}


def run_load(base_url: str, tokenizer, questions: Sequence[Dict], concurrency: int, *,
             model: str, max_new_tokens: int = 1024, temperature: float = 0.0,
             max_turns: int = 0, timeout: float = 1800.0, session_factory=None,
             keep_ids: bool = True) -> Dict:
    """Send every question (all turns) with at most `concurrency` conversations in flight.

    Returns {"rows": per-turn records, "spans": per-conversation spans, "summary": {...}}.
    summary["window_wall"] = (time.time() at start, at end), used to cut plugin timings.
    """
    import requests

    session_factory = session_factory or requests.Session
    work: "queue.Queue[Dict]" = queue.Queue()
    for q in questions:
        work.put(dict(q, turns=q["turns"][:max_turns]) if max_turns else q)
    url = base_url.rstrip("/") + "/v1/completions"
    rows: List[Dict] = []
    spans: List[Dict] = []
    errors: List[str] = []
    lock = threading.Lock()

    def worker():
        sess = session_factory()
        while True:
            try:
                q = work.get_nowait()
            except queue.Empty:
                return
            messages = initial_messages()
            c0, ctok = time.perf_counter(), 0
            for j, turn in enumerate(q["turns"]):
                messages.append({"role": "user", "content": turn})
                ids = encode_messages(tokenizer, messages)
                payload = {"model": model, "prompt": ids, "max_tokens": int(max_new_tokens),
                           "temperature": float(temperature), "stream": True,
                           "stream_options": {"include_usage": True}, "return_token_ids": True,
                           "seed": 0}
                start = time.perf_counter()
                try:
                    r = stream_completion(sess, url, payload, timeout)
                except Exception as e:  # keep going; report at the end
                    with lock:
                        errors.append(f'{q["bench"]}:{q["question_id"]}:{j}: {e!r}')
                    break
                n_out = int(r["usage"].get("completion_tokens") or
                            (len(r["output_ids"]) if r["output_ids"] is not None else 0))
                ctok += n_out
                messages.append({"role": "assistant", "content": r["text"].strip()})
                times = r["chunk_times"]
                rec = {"bench": q["bench"], "question_id": q["question_id"], "turn": j,
                       "qid_turn": f'{q["bench"]}:{q["question_id"]}:{j}',
                       "text": r["text"], "output_tokens": n_out, "prompt_tokens": len(ids),
                       "finish_reason": r["finish_reason"], "wall_time": r["wall_time"],
                       "ttft": r["ttft"], "start": start, "end": start + r["wall_time"],
                       "chunk_intervals": [b - a for a, b in zip(times, times[1:])],
                       "chunk_tokens": r["chunk_tokens"], "spec_metrics": r["spec_metrics"]}
                if keep_ids and r["output_ids"] is not None:
                    rec["output_ids"] = r["output_ids"]
                with lock:
                    rows.append(rec)
            with lock:
                spans.append({"start": c0, "end": time.perf_counter(), "output_tokens": ctok})

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    w0, p0 = time.time(), time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    w1, p1 = time.time(), time.perf_counter()
    total = sum(r["output_tokens"] for r in rows)
    window = full_occupancy_window(spans, concurrency)
    summary = {"concurrency": concurrency, "n_turns": len(rows), "n_errors": len(errors),
               "errors": errors[:20], "total_output_tokens": total, "elapsed_s": p1 - p0,
               "throughput_all": total / (p1 - p0) if p1 > p0 else float("nan"),
               "throughput_full_occupancy": overlap_throughput(spans, *window) if window else None,
               "full_occupancy_window_s": (window[1] - window[0]) if window else None,
               "window_wall": [w0, w1]}
    return {"rows": rows, "spans": spans, "summary": summary}


def get_metrics_text(base_url: str, timeout: float = 30.0) -> str:
    import requests
    r = requests.get(base_url.rstrip("/") + "/metrics", timeout=timeout)
    r.raise_for_status()
    return r.text


def write_run(out_path: str, meta: Dict, result: Dict) -> None:
    """One JSON line of _meta/_summary, then one line per turn; renamed into place at the end."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".partial"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta, "_summary": result["summary"]}) + "\n")
        for r in result["rows"]:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, out_path)


def read_run(path: str):
    meta = summary = None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if "_meta" in d:
                meta, summary = d["_meta"], d.get("_summary", {})
            else:
                rows.append(d)
    return meta, summary, rows
