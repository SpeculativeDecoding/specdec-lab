"""Metric definitions for the DFlash vs EAGLE-3 study (pure Python + numpy; no torch, no vLLM).

Acceptance (from vLLM's Prometheus counters, diffed over the timed window):
  drafts      vllm:spec_decode_num_drafts            verification steps that carried drafts
  drafted     vllm:spec_decode_num_draft_tokens      = drafts * k
  accepted    vllm:spec_decode_num_accepted_tokens
  per_pos[i]  vllm:spec_decode_num_accepted_tokens_per_pos{position=i}
  tau                 = 1 + accepted / drafts       (accepted length incl. the bonus token;
                                                     the paper's tau and vLLM's convention)
  acceptance_rate     = accepted / drafted
  pos_rate[i]         = per_pos[i] / drafts          P(draft i is accepted)
  cond_rate[i]        = per_pos[i] / per_pos[i-1]    P(draft i accepted | draft i-1 accepted)
  vLLM accepts a prefix of each chain, so pos_rate is non-increasing and
  tau = 1 + sum(pos_rate).

Latency (paper eq. 1): per-token latency L = (T_draft + T_verify + T_other) / tau, and
  speedup = L_AR / L. T_draft and T_verify come from the timing plugin (GPU time of the drafter's
  propose() and of the target forward on pure-decode steps); T_other is the rest of a step
  (rejection sampling, scheduling, sampling, host overhead), taken as the measured step interval
  minus the two.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------- prometheus
_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+(\S+)(\s+\d+)?$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

SPEC_COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts",
    "drafted": "vllm:spec_decode_num_draft_tokens",
    "accepted": "vllm:spec_decode_num_accepted_tokens",
}
PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
GEN_TOKENS = "vllm:generation_tokens"
PROMPT_TOKENS = "vllm:prompt_tokens"


def parse_prometheus(text: str) -> Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float]:
    """Prometheus text exposition -> {(metric name, sorted label pairs): value}."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(3) or "", m.group(4)
        try:
            v = float(value)
        except ValueError:
            continue
        pairs = tuple(sorted(_LABEL.findall(labels)))
        out[(name, pairs)] = v
    return out


def _sum(samples: Dict, name: str, where: Optional[Dict[str, str]] = None) -> float:
    """Sum a counter over every label set (engines, model names); `_total` suffix optional."""
    total, found = 0.0, False
    for (n, pairs), v in samples.items():
        if n not in (name, name + "_total"):
            continue
        labels = dict(pairs)
        if where and any(labels.get(k) != str(x) for k, x in where.items()):
            continue
        total += v
        found = True
    return total if found else float("nan")


def prom_diff(before: Dict, after: Dict) -> Dict:
    """after - before for every series present in `after` (missing in before = 0)."""
    return {k: v - before.get(k, 0.0) for k, v in after.items()}


def spec_summary(diff: Dict, k: int) -> Dict:
    """Acceptance metrics from a counter diff over the timed window."""
    d = {key: _sum(diff, name) for key, name in SPEC_COUNTERS.items()}
    d["generation_tokens"] = _sum(diff, GEN_TOKENS)
    d["prompt_tokens"] = _sum(diff, PROMPT_TOKENS)
    per_pos = [_sum(diff, PER_POS, {"position": i}) for i in range(k)] if k else []
    d["per_pos"] = per_pos
    drafts = d["drafts"]
    if k and drafts and not math.isnan(drafts) and drafts > 0:
        d["tau"] = 1.0 + d["accepted"] / drafts
        d["acceptance_rate"] = d["accepted"] / d["drafted"] if d["drafted"] else float("nan")
        d["pos_rate"] = [p / drafts for p in per_pos]
        d["cond_rate"] = conditional_rates(per_pos, drafts)
    else:
        d["tau"] = d["acceptance_rate"] = float("nan")
        d["pos_rate"] = d["cond_rate"] = []
    return d


def conditional_rates(per_pos: Sequence[float], drafts: float) -> List[float]:
    """P(position i accepted | position i-1 accepted); position 0 is conditioned on a draft."""
    out, prev = [], drafts
    for p in per_pos:
        out.append(p / prev if prev and prev > 0 else float("nan"))
        prev = p
    return out


# ----------------------------------------------------------------------------- per-request
def aggregate_request_metrics(rows: Iterable[Dict], k: int) -> Dict:
    """Sum the per-request `metrics.speculative_decoding` blocks (vLLM --per-request-spec-
    decode-metrics) into one acceptance summary and histogram of accepted drafts per step."""
    steps = acc = drafted = 0
    hist = np.zeros(k + 1) if k else None
    n = 0
    for r in rows:
        s = r.get("spec_metrics")
        if not s:
            continue
        n += 1
        steps += int(s.get("num_spec_steps", 0))
        acc += int(s.get("num_accepted_draft_tokens", 0))
        drafted += int(s.get("num_draft_tokens", 0))
        h = s.get("acceptance_histogram")
        if hist is not None and h:
            h = list(h)[: k + 1] + [0] * max(0, k + 1 - len(h))
            hist += np.asarray(h, dtype=float)
    if not n or not steps:
        return {"n_requests": n}
    out = {"n_requests": n, "num_spec_steps": steps, "accepted": acc, "drafted": drafted,
           "tau": 1.0 + acc / steps, "acceptance_rate": acc / drafted if drafted else float("nan")}
    if hist is not None:
        out["acceptance_histogram"] = hist.tolist()
        tot = hist.sum()
        out["full_accept_frac"] = float(hist[-1] / tot) if tot else float("nan")
    return out


# ----------------------------------------------------------------------------- latency
def pct(xs: Sequence[float], q: float) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.percentile(xs, q)) if xs else float("nan")


def latency_summary(rows: Sequence[Dict]) -> Dict:
    """Client-side latencies over turns (seconds -> milliseconds).

    ttft   time to first streamed token
    tpot   (e2e - ttft) / (output_tokens - 1): mean time per output token after the first
    step   intervals between streamed chunks; with speculative decoding each chunk carries the
           tokens accepted in one engine step, so this approximates the wall time of one step
    """
    ttft = [r["ttft"] * 1e3 for r in rows if r.get("ttft") is not None]
    e2e = [r["wall_time"] * 1e3 for r in rows]
    tpot = [(r["wall_time"] - r["ttft"]) * 1e3 / (r["output_tokens"] - 1)
            for r in rows if r.get("ttft") is not None and r["output_tokens"] > 1]
    steps = [x * 1e3 for r in rows for x in r.get("chunk_intervals", [])]
    toks_per_chunk = [t for r in rows for t in r.get("chunk_tokens", [])[1:]]
    return {"ttft_p50_ms": pct(ttft, 50), "ttft_p90_ms": pct(ttft, 90),
            "tpot_p50_ms": pct(tpot, 50), "tpot_mean_ms": float(np.mean(tpot)) if tpot else float("nan"),
            "step_p50_ms": pct(steps, 50), "step_mean_ms": float(np.mean(steps)) if steps else float("nan"),
            "e2e_p50_ms": pct(e2e, 50), "e2e_p90_ms": pct(e2e, 90),
            "tokens_per_chunk_mean": float(np.mean(toks_per_chunk)) if toks_per_chunk else float("nan")}


def timing_summary(events: Sequence[Dict], t0: float, t1: float, pure_decode_only: bool = True) -> Dict:
    """Plugin events inside [t0, t1] -> mean and median GPU ms per kind, per step.

    kinds: draft (drafter propose), target_forward (target model forward), rejection
    (rejection sampler). Only pure-decode steps (no prefill, every request verifying its drafts)
    count by default, so prefill never inflates the verify time.
    """
    by = {}
    for e in events:
        if not (t0 <= e["t"] <= t1):
            continue
        if pure_decode_only and e.get("pure_decode") is False:
            continue
        by.setdefault(e["kind"], []).append(e["gpu_ms"])
    out = {}
    for kind, xs in by.items():
        out[f"{kind}_ms_mean"] = float(np.mean(xs))
        out[f"{kind}_ms_p50"] = float(np.median(xs))
        out[f"{kind}_n"] = len(xs)
    return out


def decompose(draft_ms: float, verify_ms: float, step_ms: float, tau: float,
              ar_token_ms: float) -> Dict:
    """Paper eq. 1 with the measured parts. step_ms is the wall time of one decode step;
    other = step - draft - verify (rejection, sampling, scheduling, host gaps)."""
    other = step_ms - draft_ms - verify_ms
    per_token = step_ms / tau if tau and tau > 0 else float("nan")
    return {"draft_ms": draft_ms, "verify_ms": verify_ms, "other_ms": other, "step_ms": step_ms,
            "draft_frac": draft_ms / step_ms if step_ms else float("nan"),
            "verify_frac": verify_ms / step_ms if step_ms else float("nan"),
            "per_token_ms": per_token,
            "predicted_speedup": ar_token_ms / per_token if per_token and per_token > 0 else float("nan"),
            "verify_vs_ar_forward": verify_ms / ar_token_ms if ar_token_ms else float("nan"),
            "draft_vs_ar_forward": draft_ms / ar_token_ms if ar_token_ms else float("nan")}


def throughput(rows: Sequence[Dict], t0: float, t1: float) -> float:
    tok = sum(r["output_tokens"] for r in rows)
    return tok / (t1 - t0) if t1 > t0 else float("nan")
