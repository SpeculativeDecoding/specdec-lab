"""What one vLLM server runs: plain decoding, EAGLE-3 or DFlash, with k draft tokens per step.

vLLM (>= 0.29; pinned 0.34.0) speculative-config keys used here:
  method                   "eagle3" | "dflash"
  model                    draft checkpoint
  num_speculative_tokens   k: tokens proposed per step; the target verifies k + 1 positions
                           (k drafts + the bonus position) per sequence per step
  attention_backend        drafter's attention backend; DFlash needs a non-causal-capable one

How k maps onto each method:
  EAGLE-3 in vLLM drafts a CHAIN of k tokens with k sequential draft forward passes (no tree in
  vLLM, unlike the EAGLE repo / SGLang runs in specdec-bench, which verify 60-node trees).
  DFlash drafts a block of k tokens in ONE forward pass (block size = k + 1 including the anchor,
  the bonus token from the previous step). The Llama-3.1 DFlash drafter was trained with block
  size 10, so k <= 9; the paper (Table 8) shows a drafter trained at a larger block works at a
  smaller one, not the reverse.
So at equal k both methods verify the same number of tokens and differ only in how the drafts are
produced. That is the matched comparison this package is built around.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

TARGET = "meta-llama/Llama-3.1-8B-Instruct"
EAGLE3_DRAFT = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"           # same drafter as specdec-bench Path B
DFLASH_DRAFT = "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat"   # trained on the EAGLE-3 data mix
DFLASH_BLOCK = 10                                              # training block size of DFLASH_DRAFT

METHODS = ("ar", "eagle3", "dflash")


@dataclass(frozen=True)
class MethodSpec:
    method: str                     # "ar" | "eagle3" | "dflash"
    k: int = 0                      # num_speculative_tokens (0 for ar)
    draft_model: str = ""           # default per method when empty
    block_size: int = DFLASH_BLOCK  # DFlash training block size (k <= block_size - 1)
    draft_attention_backend: str = ""   # "" = vLLM picks (DFlash: a non-causal one)
    label: str = ""

    @property
    def draft(self) -> str:
        if self.draft_model:
            return self.draft_model
        return {"eagle3": EAGLE3_DRAFT, "dflash": DFLASH_DRAFT}.get(self.method, "")

    @property
    def is_spec(self) -> bool:
        return self.method != "ar"

    @property
    def name(self) -> str:
        base = "ar" if self.method == "ar" else f"{self.method}_k{self.k}"
        return f"{base}_{self.label}" if self.label else base

    @property
    def verified_per_seq(self) -> int:
        """Target positions scored per sequence per step (k drafts + 1)."""
        return self.k + 1

    def problems(self) -> List[str]:
        out = []
        if self.method not in METHODS:
            out.append(f"method must be one of {METHODS}")
            return out
        if self.method == "ar":
            if self.k:
                out.append("ar takes no draft tokens (k must be 0)")
            return out
        if self.k < 1:
            out.append("speculative methods need k >= 1")
        if self.method == "dflash" and self.k > self.block_size - 1:
            out.append(f"dflash k={self.k} exceeds the drafter's block size {self.block_size} - 1")
        return out

    def validate(self) -> "MethodSpec":
        p = self.problems()
        if p:
            raise ValueError(f"invalid method {self.name}: " + "; ".join(p))
        return self

    def speculative_config(self) -> Optional[Dict]:
        if not self.is_spec:
            return None
        cfg = {"method": self.method, "model": self.draft, "num_speculative_tokens": self.k}
        if self.draft_attention_backend:
            cfg["attention_backend"] = self.draft_attention_backend
        return cfg

    def to_dict(self) -> Dict:
        return {"method": self.method, "k": self.k, "draft_model": self.draft, "name": self.name,
                "block_size": self.block_size if self.method == "dflash" else None,
                "verified_per_seq": self.verified_per_seq,
                "speculative_config": self.speculative_config()}


def method_from_dict(d: Dict) -> MethodSpec:
    return MethodSpec(method=str(d["method"]), k=int(d.get("k", 0)),
                      draft_model=str(d.get("draft_model", "")),
                      block_size=int(d.get("block_size", DFLASH_BLOCK)),
                      draft_attention_backend=str(d.get("draft_attention_backend", "")),
                      label=str(d.get("label", ""))).validate()


def expand_methods(entries: List[Dict]) -> List[MethodSpec]:
    """Config entries -> MethodSpecs. An entry may list `ks: [..]` instead of one `k`."""
    out = []
    for e in entries:
        ks = e.get("ks")
        if ks is None:
            out.append(method_from_dict(e))
        else:
            for k in ks:
                out.append(method_from_dict(dict(e, k=k)))
    names = [m.name for m in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate method names in config: {names}")
    return out


@dataclass
class ServerSpec:
    """One `vllm serve` process. Everything except `method` is identical across a sweep, so the
    target model, its attention backend, dtype and memory settings never differ between methods."""
    method: MethodSpec
    model: str = TARGET
    port: int = 8000
    dtype: str = "bfloat16"            # DFlash drafters are released in bf16
    attention_backend: str = "FLASH_ATTN"   # target backend; DFlash's drafter needs non-causal support
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 32768
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = False    # repeated prompts must not hit the prefix cache
    per_request_metrics: str = "detailed"  # --per-request-spec-decode-metrics
    seed: int = 0
    timing: bool = True                    # load the CUDA-event timing plugin (timing_plugin.py)
    extra_args: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.method.name

    def command(self, vllm_bin: Optional[str] = None) -> List[str]:
        exe = vllm_bin or shutil.which("vllm")
        cmd = [exe, "serve"] if exe else [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
        cmd += [self.model,
                "--port", str(self.port),
                "--dtype", self.dtype,
                "--seed", str(self.seed),
                "--max-num-seqs", str(self.max_num_seqs),
                "--max-num-batched-tokens", str(self.max_num_batched_tokens),
                "--max-model-len", str(self.max_model_len),
                "--gpu-memory-utilization", str(self.gpu_memory_utilization)]
        if self.attention_backend:
            cmd += ["--attention-backend", self.attention_backend]
        cmd.append("--enable-prefix-caching" if self.enable_prefix_caching else "--no-enable-prefix-caching")
        sc = self.method.validate().speculative_config()
        if sc is not None:
            cmd += ["--speculative-config", json.dumps(sc, separators=(",", ":"))]
            if self.per_request_metrics and self.per_request_metrics != "none":
                cmd += ["--per-request-spec-decode-metrics", self.per_request_metrics]
        return cmd + list(self.extra_args)

    def env(self, timing_dir: str) -> Dict[str, str]:
        if not self.timing:
            return {}
        return {"SPECDEC_VLLM_TIMING": "1", "SPECDEC_VLLM_TIMING_DIR": timing_dir,
                "SPECDEC_VLLM_METHOD": self.method.method, "SPECDEC_VLLM_K": str(self.method.k)}

    def to_dict(self) -> Dict:
        return {"name": self.name, "method": self.method.to_dict(), "model": self.model,
                "dtype": self.dtype, "attention_backend": self.attention_backend,
                "max_num_seqs": self.max_num_seqs,
                "max_num_batched_tokens": self.max_num_batched_tokens,
                "max_model_len": self.max_model_len,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "enable_prefix_caching": self.enable_prefix_caching,
                "per_request_metrics": self.per_request_metrics, "seed": self.seed,
                "timing": self.timing, "extra_args": list(self.extra_args)}


SERVER_KEYS = {"model", "port", "dtype", "attention_backend", "max_num_seqs",
               "max_num_batched_tokens", "max_model_len", "gpu_memory_utilization",
               "enable_prefix_caching", "per_request_metrics", "seed", "timing", "extra_args"}


def expand_servers(cfg: Dict) -> List[ServerSpec]:
    common = dict(cfg.get("server", {}))
    bad = set(common) - SERVER_KEYS
    if bad:
        raise ValueError(f"unknown server keys {sorted(bad)}")
    return [ServerSpec(method=m, **common) for m in expand_methods(cfg["methods"])]
