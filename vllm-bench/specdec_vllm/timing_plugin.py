"""Draft / verify latency inside vLLM, with CUDA events (vLLM general plugin, opt-in).

vLLM reports acceptance (Prometheus counters, per-request metrics) but not where the time of one
speculative step goes. This plugin wraps a few vLLM methods and records the GPU time between a
CUDA event before and after each call:

  kind            wrapped method (vLLM 0.34 names; see HOOKS)        what it measures
  draft           <Proposer>.propose                                 T_draft: EAGLE-3's k sequential
                                                                     draft passes, or DFlash's one
                                                                     parallel block pass, incl. input prep
  target_forward  GPUModelRunner._model_forward                      T_verify on decode steps: one
                                                                     target forward over k + 1 positions
                                                                     per sequence (1 for plain decoding)
  rejection       RejectionSampler.forward                           accept / reject of the drafts
  step            GPUModelRunner.execute_model (no timing)           sets the step context below

Every timed event also carries the step context taken from the SchedulerOutput of the current
execute_model call: pure_decode (no prefill or chunked prefill in the batch and every request
is scoring exactly 1 + its drafts), n_reqs and n_tokens. Analysis keeps pure-decode steps only,
so prefill never inflates verify time.

Safety:
  * Off unless SPECDEC_VLLM_TIMING=1 (ServerSpec.env sets it).
  * Calls made while a CUDA graph is being captured are not timed (events cannot be recorded
    into a capture), and nested calls (a subclass propose calling the base propose) count once.
  * Events are resolved by a background thread with Event.query(), so the hot path never
    synchronises the GPU. Records are written to <SPECDEC_VLLM_TIMING_DIR>/timing_<pid>.jsonl.
  * Hooks are applied when vLLM imports the module (a post-import finder), in whichever
    process imports it, so the engine-core / worker process gets them without any vLLM change.
  * Every process writes timing_marker.jsonl lines: which hooks were found ("patched"), which
    were not ("missing"), and the first time each kind fires ("fired"). The sweep refuses to
    report latencies from a server whose draft or target_forward hook never fired.
  * Method names move between vLLM versions. Extra or replacement hooks can be given without a
    code change: SPECDEC_VLLM_EXTRA_HOOKS="draft:vllm.v1.spec_decode.foo:FooProposer.propose,..."

Registered as entry point `specdec_timing` in group `vllm.general_plugins` (pyproject.toml, or
the dist-info written by chtc/job_vllm.sh).
"""
from __future__ import annotations

import importlib
import importlib.abc
import json
import logging
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ENV_ON = "SPECDEC_VLLM_TIMING"
ENV_DIR = "SPECDEC_VLLM_TIMING_DIR"
ENV_EXTRA = "SPECDEC_VLLM_EXTRA_HOOKS"
MARKER = "timing_marker.jsonl"

# (kind, module, class, method). Candidates that do not exist in the installed vLLM are skipped
# and reported as "missing" in the marker file.
HOOKS: List[Tuple[str, str, str, str]] = [
    ("draft", "vllm.v1.spec_decode.llm_base_proposer", "SpecDecodeBaseProposer", "propose"),
    ("draft", "vllm.v1.spec_decode.eagle", "EagleProposer", "propose"),
    ("draft", "vllm.v1.spec_decode.dflash", "DFlashProposer", "propose"),
    ("target_forward", "vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "_model_forward"),
    ("rejection", "vllm.v1.sample.rejection_sampler", "RejectionSampler", "forward"),
    ("step", "vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "execute_model"),
]
TIMED_KINDS = ("draft", "target_forward", "rejection")


def parse_extra(spec: str) -> List[Tuple[str, str, str, str]]:
    out = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        kind, mod, qual = item.split(":")
        cls, meth = qual.rsplit(".", 1)
        if kind not in TIMED_KINDS + ("step",):
            raise ValueError(f"unknown hook kind {kind!r}")
        out.append((kind, mod, cls, meth))
    return out


# ----------------------------------------------------------------------------- step context
def step_context(scheduler_output) -> Dict:
    """Summary of one engine step from vLLM's SchedulerOutput (attributes read defensively)."""
    nst = getattr(scheduler_output, "num_scheduled_tokens", None)
    spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    new = getattr(scheduler_output, "scheduled_new_reqs", None)
    total = getattr(scheduler_output, "total_num_scheduled_tokens", None)
    if not isinstance(nst, dict):
        return {"pure_decode": None, "n_reqs": None, "n_tokens": total, "n_spec": None}
    n_spec = sum(len(v or ()) for v in spec.values())
    pure = (bool(nst) and not new and
            all(int(n) == 1 + len(spec.get(r) or ()) for r, n in nst.items()))
    return {"pure_decode": pure, "n_reqs": len(nst),
            "n_tokens": int(total) if total is not None else sum(int(n) for n in nst.values()),
            "n_spec": n_spec}


# ----------------------------------------------------------------------------- recorder
class _Clock:
    """CUDA events when a GPU is present, else perf_counter (tests, CPU-only runs)."""

    def __init__(self):
        self.torch = None
        try:
            import torch
            if torch.cuda.is_available():
                self.torch = torch
        except Exception:
            pass

    def capturing(self) -> bool:
        t = self.torch
        return bool(t is not None and t.cuda.is_current_stream_capturing())

    def mark(self):
        if self.torch is None:
            return time.perf_counter()
        e = self.torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def ready(self, end) -> bool:
        return True if self.torch is None else end.query()

    def elapsed_ms(self, start, end) -> float:
        if self.torch is None:
            return (end - start) * 1e3
        return start.elapsed_time(end)


class Recorder:
    def __init__(self, out_dir: str, clock: Optional[_Clock] = None, poll_s: float = 0.2,
                 background: bool = True):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"timing_{os.getpid()}.jsonl")
        self.clock = clock or _Clock()
        self.ctx: Dict = {"pure_decode": None, "n_reqs": None, "n_tokens": None, "n_spec": None}
        self.step = 0
        self.pending: List = []
        self.lock = threading.Lock()
        self.fired = set()
        self.poll_s = poll_s
        self._f = open(self.path, "a", buffering=1)
        self._stop = threading.Event()
        if background:
            self._thread = threading.Thread(target=self._loop, name="specdec-timing", daemon=True)
            self._thread.start()

    def set_step(self, ctx: Dict):
        self.step += 1
        self.ctx = ctx

    def add(self, kind: str, start, end, t_wall: float, cpu_ms: float, extra: Dict):
        rec = {"kind": kind, "t": t_wall, "cpu_ms": cpu_ms, "step": self.step, **self.ctx, **extra}
        with self.lock:
            self.pending.append((rec, start, end))
        if kind not in self.fired:
            self.fired.add(kind)
            write_marker(self.out_dir, "fired", kind=kind)

    def drain(self, wait: bool = False) -> int:
        with self.lock:
            pending, self.pending = self.pending, []
        keep, n = [], 0
        for rec, s, e in pending:
            if wait and self.clock.torch is not None:
                e.synchronize()
            if self.clock.ready(e):
                rec["gpu_ms"] = self.clock.elapsed_ms(s, e)
                self._f.write(json.dumps(rec) + "\n")
                n += 1
            else:
                keep.append((rec, s, e))
        if keep:
            with self.lock:
                self.pending[:0] = keep
        return n

    def _loop(self):
        while not self._stop.wait(self.poll_s):
            try:
                self.drain()
            except Exception as e:  # never take the server down over timing
                logger.warning("specdec timing: drain failed: %s", e)

    def close(self):
        self._stop.set()
        try:
            self.drain(wait=True)
        finally:
            self._f.close()


# ----------------------------------------------------------------------------- wrapping
_REC: Optional[Recorder] = None
_DEPTH: Dict[str, int] = {}


def _n_tokens(args, kwargs) -> Optional[int]:
    x = kwargs.get("input_ids")
    if x is None and len(args) > 1:
        x = args[1]
    if x is None:
        x = kwargs.get("inputs_embeds")
    shape = getattr(x, "shape", None)
    return int(shape[0]) if shape else None


def wrap(kind: str, fn, get_rec=lambda: _REC):
    if getattr(fn, "_specdec_timing", False):
        return fn

    if kind == "step":
        def step_wrapper(*args, **kwargs):
            rec = get_rec()
            if rec is not None:
                so = kwargs.get("scheduler_output", args[1] if len(args) > 1 else None)
                try:
                    rec.set_step(step_context(so))
                except Exception as e:
                    logger.warning("specdec timing: step context failed: %s", e)
            return fn(*args, **kwargs)
        step_wrapper._specdec_timing = True
        step_wrapper.__wrapped__ = fn
        return step_wrapper

    def timed(*args, **kwargs):
        rec = get_rec()
        if rec is None or _DEPTH.get(kind, 0) > 0 or rec.clock.capturing():
            return fn(*args, **kwargs)
        _DEPTH[kind] = _DEPTH.get(kind, 0) + 1
        extra = {"n_fwd_tokens": _n_tokens(args, kwargs)} if kind == "target_forward" else {}
        t_wall, c0 = time.time(), time.perf_counter()
        start = rec.clock.mark()
        try:
            return fn(*args, **kwargs)
        finally:
            end = rec.clock.mark()
            _DEPTH[kind] -= 1
            rec.add(kind, start, end, t_wall, (time.perf_counter() - c0) * 1e3, extra)

    timed._specdec_timing = True
    timed.__wrapped__ = fn
    return timed


def patch_module(module, hooks, patched: List[str]):
    for kind, mod, cls_name, meth in hooks:
        if mod != module.__name__:
            continue
        cls = getattr(module, cls_name, None)
        # patch only where the method is defined, so a subclass that inherits it is not wrapped twice
        if cls is None or meth not in vars(cls):
            continue
        setattr(cls, meth, wrap(kind, vars(cls)[meth]))
        patched.append(f"{kind}:{mod}:{cls_name}.{meth}")


class _LoaderProxy(importlib.abc.Loader):
    def __init__(self, loader, after):
        self._loader, self._after = loader, after

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._after(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class PostImportPatcher(importlib.abc.MetaPathFinder):
    """Applies `hooks` to a module right after it is first imported."""

    def __init__(self, hooks, patched: List[str]):
        self.hooks = hooks
        self.patched = patched
        self.modules = {h[1] for h in hooks}

    def find_spec(self, name, path, target=None):
        if name not in self.modules:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None:
            return spec
        spec.loader = _LoaderProxy(spec.loader, lambda m: patch_module(m, self.hooks, self.patched))
        return spec


def write_marker(out_dir: str, event: str, **extra):
    try:
        with open(os.path.join(out_dir, MARKER), "a") as f:
            f.write(json.dumps({"event": event, "pid": os.getpid(), "time": time.time(), **extra}) + "\n")
    except OSError as e:
        logger.warning("specdec timing: cannot write marker: %s", e)


def install(out_dir: str, hooks=None, clock=None, background: bool = True) -> Tuple[Recorder, List[str]]:
    """Start recording into out_dir and hook every listed method (now or on first import)."""
    global _REC
    hooks = list(hooks if hooks is not None else HOOKS)
    hooks += parse_extra(os.environ.get(ENV_EXTRA, ""))
    _REC = Recorder(out_dir, clock=clock, background=background)
    patched: List[str] = []
    for mod in {h[1] for h in hooks}:
        if mod in sys.modules:
            patch_module(sys.modules[mod], hooks, patched)
    sys.meta_path.insert(0, PostImportPatcher(hooks, patched))
    import atexit
    atexit.register(_finish, out_dir, hooks, patched)
    write_marker(out_dir, "registered", method=os.environ.get("SPECDEC_VLLM_METHOD"),
                 k=os.environ.get("SPECDEC_VLLM_K"), patched_now=list(patched))
    return _REC, patched


def _finish(out_dir, hooks, patched):
    if _REC is None or not os.path.isdir(out_dir):
        return
    found = set(patched)
    missing = [f"{k}:{m}:{c}.{f}" for k, m, c, f in hooks if f"{k}:{m}:{c}.{f}" not in found]
    write_marker(out_dir, "exit", patched=sorted(found), missing=missing)
    _REC.close()


def register():
    """vllm.general_plugins entry point; vLLM calls it in every process it starts."""
    if os.environ.get(ENV_ON) != "1" or _REC is not None:
        return
    out_dir = os.environ.get(ENV_DIR, ".")
    install(out_dir)
    logger.info("specdec timing plugin active -> %s", out_dir)


# ----------------------------------------------------------------------------- reading
def read_timing(dir_path: str) -> List[Dict]:
    events = []
    if not os.path.isdir(dir_path):
        return events
    for name in sorted(os.listdir(dir_path)):
        if name.startswith("timing_") and name.endswith(".jsonl") and name != MARKER:
            with open(os.path.join(dir_path, name)) as f:
                for line in f:
                    if line.endswith("\n"):
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
    return events


def read_marker(dir_path: str) -> List[Dict]:
    p = os.path.join(dir_path, MARKER)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]
