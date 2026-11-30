"""Tests for vllm-bench. No GPU, no vLLM: a fake streaming server stands in for `vllm serve`, and
fake classes with vLLM's method names stand in for the proposer and model runner.

  cd vllm-bench && python -m unittest discover -s tests
"""
import csv
import http.server
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "specdec-bench", "tests"))

import specdec_vllm  # noqa: E402,F401
from specdec_vllm import configs, metrics, timing_plugin  # noqa: E402
from specdec_vllm.configs import MethodSpec, ServerSpec  # noqa: E402

from fakes import FakeTokenizer  # noqa: E402  (specdec-bench's tokenizer double)


# ----------------------------------------------------------------------------- configs
class TestConfigs(unittest.TestCase):
    def test_names_and_spec_config(self):
        self.assertEqual(MethodSpec("ar").name, "ar")
        e = MethodSpec("eagle3", 5).validate()
        d = MethodSpec("dflash", 9).validate()
        self.assertEqual((e.name, d.name), ("eagle3_k5", "dflash_k9"))
        self.assertEqual(e.speculative_config(), {"method": "eagle3", "model": configs.EAGLE3_DRAFT,
                                                  "num_speculative_tokens": 5})
        self.assertEqual(d.speculative_config()["model"], configs.DFLASH_DRAFT)
        self.assertEqual(d.verified_per_seq, 10)
        self.assertIsNone(MethodSpec("ar").speculative_config())

    def test_validation(self):
        with self.assertRaises(ValueError):
            MethodSpec("dflash", 10).validate()          # block size 10 -> k <= 9
        MethodSpec("dflash", 15, block_size=16).validate()
        with self.assertRaises(ValueError):
            MethodSpec("eagle3", 0).validate()
        with self.assertRaises(ValueError):
            MethodSpec("ar", 3).validate()
        with self.assertRaises(ValueError):
            MethodSpec("medusa", 3).validate()

    def test_expand_and_duplicates(self):
        ms = configs.expand_methods([{"method": "ar"}, {"method": "eagle3", "ks": [1, 3]},
                                     {"method": "dflash", "k": 9}])
        self.assertEqual([m.name for m in ms], ["ar", "eagle3_k1", "eagle3_k3", "dflash_k9"])
        with self.assertRaises(ValueError):
            configs.expand_methods([{"method": "eagle3", "k": 3}, {"method": "eagle3", "ks": [3]}])
        with self.assertRaises(ValueError):
            configs.expand_servers({"server": {"bogus": 1}, "methods": [{"method": "ar"}]})

    def test_command(self):
        s = ServerSpec(MethodSpec("dflash", 9), port=1234)
        cmd = s.command("vllm")
        self.assertEqual(cmd[:3], ["vllm", "serve", configs.TARGET])
        i = cmd.index("--speculative-config")
        self.assertEqual(json.loads(cmd[i + 1])["method"], "dflash")
        for flag in ("--no-enable-prefix-caching", "--attention-backend", "--per-request-spec-decode-metrics"):
            self.assertIn(flag, cmd)
        ar = ServerSpec(MethodSpec("ar")).command("vllm")
        self.assertNotIn("--speculative-config", ar)
        self.assertNotIn("--per-request-spec-decode-metrics", ar)
        self.assertEqual(s.env("/x")["SPECDEC_VLLM_TIMING"], "1")
        self.assertEqual(ServerSpec(MethodSpec("ar"), timing=False).env("/x"), {})

    def test_config_files_load(self):
        import yaml
        for name in os.listdir(os.path.join(ROOT, "configs")):
            cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", name)))
            servers = configs.expand_servers(cfg)
            self.assertTrue(servers, name)
            self.assertEqual(servers[0].method.method, "ar", f"{name}: plain decoding first")
            for s in servers:
                self.assertLessEqual(max(cfg["run"]["batch_sizes"]), s.max_num_seqs)
                s.command("vllm")


# ----------------------------------------------------------------------------- metrics
PROM = """
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 300.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 180.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 90.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="1"} 60.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="2"} 30.0
vllm:generation_tokens_total{engine="0",model_name="m"} 280.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf",model_name="m"} 7.0
"""


class TestMetrics(unittest.TestCase):
    def test_prometheus_and_acceptance(self):
        before = metrics.parse_prometheus(PROM.replace("100.0", "0").replace("300.0", "0")
                                          .replace("180.0", "0").replace("90.0", "0")
                                          .replace("60.0", "0").replace("30.0", "0").replace("280.0", "0"))
        after = metrics.parse_prometheus(PROM)
        s = metrics.spec_summary(metrics.prom_diff(before, after), k=3)
        self.assertAlmostEqual(s["tau"], 2.8)
        self.assertAlmostEqual(s["acceptance_rate"], 0.6)
        self.assertEqual(s["pos_rate"], [0.9, 0.6, 0.3])
        self.assertAlmostEqual(s["tau"], 1 + sum(s["pos_rate"]))
        for got, want in zip(s["cond_rate"], [0.9, 60 / 90, 0.5]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(s["generation_tokens"], 280)

    def test_no_spec(self):
        s = metrics.spec_summary({}, k=0)
        self.assertTrue(s["tau"] != s["tau"])  # nan

    def test_request_aggregate(self):
        rows = [{"spec_metrics": {"num_spec_steps": 10, "num_accepted_draft_tokens": 20,
                                  "num_draft_tokens": 30, "acceptance_histogram": [1, 2, 3, 4]}},
                {"spec_metrics": {"num_spec_steps": 10, "num_accepted_draft_tokens": 10,
                                  "num_draft_tokens": 30, "acceptance_histogram": [4, 3, 2, 1]}},
                {"spec_metrics": None}]
        a = metrics.aggregate_request_metrics(rows, 3)
        self.assertEqual(a["n_requests"], 2)
        self.assertAlmostEqual(a["tau"], 2.5)
        self.assertEqual(a["acceptance_histogram"], [5, 5, 5, 5])
        self.assertAlmostEqual(a["full_accept_frac"], 0.25)

    def test_timing_summary_window_and_decode_filter(self):
        ev = [{"kind": "draft", "t": 1.5, "gpu_ms": 2.0, "pure_decode": True},
              {"kind": "draft", "t": 1.6, "gpu_ms": 4.0, "pure_decode": True},
              {"kind": "draft", "t": 1.7, "gpu_ms": 99.0, "pure_decode": False},   # prefill step
              {"kind": "draft", "t": 9.0, "gpu_ms": 99.0, "pure_decode": True},    # outside window
              {"kind": "target_forward", "t": 1.5, "gpu_ms": 7.0, "pure_decode": None}]  # unknown: kept
        t = metrics.timing_summary(ev, 1.0, 2.0)
        self.assertEqual(t["draft_ms_mean"], 3.0)
        self.assertEqual(t["draft_n"], 2)
        self.assertEqual(t["target_forward_ms_mean"], 7.0)

    def test_decompose(self):
        d = metrics.decompose(draft_ms=2.0, verify_ms=8.0, step_ms=12.0, tau=4.0, ar_token_ms=7.0)
        self.assertAlmostEqual(d["other_ms"], 2.0)
        self.assertAlmostEqual(d["per_token_ms"], 3.0)
        self.assertAlmostEqual(d["predicted_speedup"], 7.0 / 3.0)

    def test_latency_summary(self):
        rows = [{"ttft": 0.1, "wall_time": 1.1, "output_tokens": 11, "chunk_intervals": [0.02, 0.04],
                 "chunk_tokens": [1, 4, 6]}]
        l = metrics.latency_summary(rows)
        self.assertAlmostEqual(l["tpot_p50_ms"], 100.0)
        self.assertAlmostEqual(l["step_mean_ms"], 30.0)
        self.assertAlmostEqual(l["tokens_per_chunk_mean"], 5.0)


# ----------------------------------------------------------------------------- fake server
class _Handler(http.server.BaseHTTPRequestHandler):
    """Streams 3 chunks of token ids, then a usage chunk with per-request spec metrics."""
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = PROM.encode() if self.path == "/metrics" else b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(n))
        _Handler.seen.append(payload)
        assert self.path == "/v1/completions" and payload["stream"] is True
        assert all(isinstance(t, int) for t in payload["prompt"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [[5], [6, 7, 8], [9, 10]]
        for i, ids in enumerate(chunks):
            ch = {"choices": [{"index": 0, "text": "x" * len(ids), "token_ids": ids,
                               "finish_reason": "stop" if i == len(chunks) - 1 else None}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.flush()
        final = {"choices": [], "usage": {"prompt_tokens": len(payload["prompt"]), "completion_tokens": 6},
                 "metrics": {"speculative_decoding": {"num_spec_steps": 2, "num_accepted_draft_tokens": 3,
                                                      "num_draft_tokens": 6, "acceptance_histogram": [0, 1, 1, 0],
                                                      "num_spec_tokens": 3}}}
        self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())


class TestClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_run_load_multiturn(self):
        from specdec_vllm.client import get_metrics_text, run_load
        qs = [{"bench": "mt_bench", "question_id": i, "turns": ["hi", "more"]} for i in range(5)]
        res = run_load(self.url, FakeTokenizer(), qs, 2, model="m", max_new_tokens=16)
        self.assertEqual(res["summary"]["n_errors"], 0)
        self.assertEqual(len(res["rows"]), 10)
        r = res["rows"][0]
        self.assertEqual(r["output_ids"], [5, 6, 7, 8, 9, 10])
        self.assertEqual(r["output_tokens"], 6)
        self.assertEqual(r["chunk_tokens"], [1, 3, 2])
        self.assertEqual(len(r["chunk_intervals"]), 2)
        self.assertEqual(r["spec_metrics"]["num_spec_steps"], 2)
        self.assertIsNotNone(r["ttft"])
        w0, w1 = res["summary"]["window_wall"]
        self.assertLessEqual(w0, w1)
        # second turn feeds the first answer back, so its prompt is longer
        t0 = [x for x in res["rows"] if x["question_id"] == 0]
        self.assertGreater(t0[1]["prompt_tokens"], t0[0]["prompt_tokens"])
        self.assertTrue(all(p["return_token_ids"] for p in _Handler.seen))
        prom = metrics.parse_prometheus(get_metrics_text(self.url))
        self.assertEqual(metrics.spec_summary(prom, 3)["drafts"], 100)


# ----------------------------------------------------------------------------- timing plugin
FAKE_PKG = {
    "__init__.py": "",
    "proposer.py": """
        class BaseProposer:
            def propose(self, *a, **k):
                return "base"
        class ChildProposer(BaseProposer):
            def propose(self, *a, **k):
                return super().propose(*a, **k) + "+child"
        class InheritsProposer(BaseProposer):
            pass
    """,
    "runner.py": """
        class Shape:
            def __init__(self, n): self.shape = (n,)
        class Runner:
            def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False):
                return self._model_forward(Shape(scheduler_output.total_num_scheduled_tokens), None)
            def capture_model(self, probe=None):
                return probe() if probe else None
            def _model_forward(self, input_ids, positions, **kw):
                return input_ids.shape[0]
    """,
    # vLLM 0.34 layout: target forward through the CUDA-graph manager, drafter calling run_pw_graph
    "graphs.py": """
        class Desc:
            def __init__(self, n): self.num_tokens = n
        class Tok:
            def __init__(self, n): self.shape = (n,)
        class CudaGraphManager:
            def run_fullgraph(self, desc):
                return desc.num_tokens
            def run_pw_graph(self, model, model_inputs):
                return model_inputs["input_ids"].shape[0]
        class ModelCudaGraphManager(CudaGraphManager):
            def run_fullgraph(self, desc):
                return super().run_fullgraph(desc)
        class Speculator:
            def __init__(self): self.graphs = CudaGraphManager()
            def propose(self, n):
                self.graphs.run_fullgraph(Desc(n))          # drafter's own graphs: never target
                return self.graphs.run_pw_graph(None, {"input_ids": Tok(n)})
    """,
}


class SchedOut:
    def __init__(self, nst, spec=None, new=()):
        self.num_scheduled_tokens = nst
        self.scheduled_spec_decode_tokens = spec or {}
        self.scheduled_new_reqs = list(new)
        self.total_num_scheduled_tokens = sum(nst.values())


class TestTimingPlugin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        pkg = os.path.join(self.tmp, "fakevllm")
        os.makedirs(pkg)
        for name, src in FAKE_PKG.items():
            with open(os.path.join(pkg, name), "w") as f:
                f.write(textwrap.dedent(src))
        sys.path.insert(0, self.tmp)
        self.meta_before = list(sys.meta_path)

    def tearDown(self):
        if timing_plugin._REC is not None:
            timing_plugin._REC.close()
        timing_plugin._REC = None
        sys.meta_path[:] = self.meta_before
        sys.path.remove(self.tmp)
        for m in [m for m in sys.modules if m.startswith("fakevllm")]:
            del sys.modules[m]
        shutil.rmtree(self.tmp)

    HOOKS = [("draft", "fakevllm.proposer", "BaseProposer", "propose"),
             ("draft", "fakevllm.proposer", "ChildProposer", "propose"),
             ("target_forward", "fakevllm.runner", "Runner", "_model_forward"),
             ("step", "fakevllm.runner", "Runner", "execute_model")]

    def _install(self):
        rec, patched = timing_plugin.install(os.path.join(self.tmp, "out"), hooks=self.HOOKS,
                                             clock=timing_plugin._Clock(), background=False)
        rec.clock.torch = None   # CPU clock even if torch + CUDA happen to exist
        return rec, patched

    def test_post_import_patching_and_records(self):
        importlib.import_module("fakevllm.runner")   # imported BEFORE install: patched immediately
        rec, patched = self._install()
        prop = importlib.import_module("fakevllm.proposer")   # imported AFTER: patched on import
        self.assertIn("draft:fakevllm.proposer:ChildProposer.propose", patched)
        self.assertIn("target_forward:fakevllm.runner:Runner._model_forward", patched)
        runner = sys.modules["fakevllm.runner"].Runner()

        # decode step: 2 requests, each verifying 3 drafts (1 + 3 tokens)
        self.assertEqual(runner.execute_model(SchedOut({"a": 4, "b": 4}, {"a": [1, 2, 3], "b": [4, 5, 6]})), 8)
        self.assertEqual(prop.ChildProposer().propose(), "base+child")
        self.assertEqual(prop.InheritsProposer().propose(), "base")
        # prefill step
        runner.execute_model(SchedOut({"c": 120}, new=["c"]))
        rec.drain(wait=True)
        events = timing_plugin.read_timing(rec.out_dir)
        kinds = [e["kind"] for e in events]
        self.assertEqual(kinds.count("draft"), 2, "nested child -> base propose counts once")
        fw = [e for e in events if e["kind"] == "target_forward"]
        self.assertEqual([e["pure_decode"] for e in fw], [True, False])
        self.assertEqual([e["n_fwd_tokens"] for e in fw], [8, 120])
        self.assertEqual(fw[0]["n_reqs"], 2)
        self.assertTrue(all("gpu_ms" in e for e in events))
        fired = {e["kind"] for e in timing_plugin.read_marker(rec.out_dir) if e["event"] == "fired"}
        self.assertEqual(fired, {"draft", "target_forward"})

    def test_vllm034_layout(self):
        hooks = [("draft", "fakevllm.graphs", "Speculator", "propose"),
                 ("target_forward", "fakevllm.graphs", "ModelCudaGraphManager", "run_fullgraph"),
                 ("target_forward", "fakevllm.graphs", "CudaGraphManager", "run_pw_graph")]
        rec, patched = timing_plugin.install(os.path.join(self.tmp, "out"), hooks=hooks,
                                             clock=timing_plugin._Clock(), background=False)
        rec.clock.torch = None
        g = importlib.import_module("fakevllm.graphs")
        self.assertEqual(len(patched), 3)
        target = g.ModelCudaGraphManager()
        self.assertEqual(target.run_fullgraph(g.Desc(12)), 12)               # FULL graph decode step
        self.assertEqual(target.run_pw_graph(None, {"input_ids": g.Tok(300)}), 300)  # piecewise
        self.assertEqual(g.Speculator().propose(5), 5)
        rec.drain(wait=True)
        events = timing_plugin.read_timing(rec.out_dir)
        self.assertEqual([e["kind"] for e in events].count("draft"), 1)
        fw = [e for e in events if e["kind"] == "target_forward"]
        self.assertEqual([e["n_fwd_tokens"] for e in fw], [12, 300],
                         "drafter's graph calls are not target forwards")

    def test_startup_dummy_runs_and_capture_are_not_timed(self):
        hooks = self.HOOKS + [("pause", "fakevllm.runner", "Runner", "capture_model")]
        rec, patched = timing_plugin.install(os.path.join(self.tmp, "out"), hooks=hooks,
                                             clock=timing_plugin._Clock(), background=False)
        rec.clock.torch = None
        runner = importlib.import_module("fakevllm.runner").Runner()
        warm = SchedOut({"x": 64})
        runner.execute_model(warm, dummy_run=True)        # start-up profiling run
        self.assertFalse(rec.live)
        self.assertEqual(rec.pending, [])
        # capture before any real step: paused, and the drain thread leaves events alone
        seen = {}
        runner.capture_model(probe=lambda: seen.update(paused=rec.paused, drained=rec.drain()))
        self.assertEqual(seen, {"paused": 1, "drained": 0})
        self.assertEqual(rec.paused, 0)
        runner.execute_model(SchedOut({"a": 4}, {"a": [1, 2, 3]}))   # first real step
        self.assertTrue(rec.live)
        runner.execute_model(warm, dummy_run=True)        # dummy run while serving
        rec.drain(wait=True)
        fw = [e for e in timing_plugin.read_timing(rec.out_dir) if e["kind"] == "target_forward"]
        self.assertEqual([e["n_fwd_tokens"] for e in fw], [4])

    def test_step_context(self):
        self.assertTrue(timing_plugin.step_context(SchedOut({"a": 1, "b": 1}))["pure_decode"])  # AR
        self.assertFalse(timing_plugin.step_context(SchedOut({"a": 1, "b": 7}))["pure_decode"])  # chunked prefill
        self.assertIsNone(timing_plugin.step_context(object())["pure_decode"])  # unknown API

    def test_extra_hooks(self):
        self.assertEqual(timing_plugin.parse_extra("draft:a.b:C.d, target_forward:x:Y.z"),
                         [("draft", "a.b", "C", "d"), ("target_forward", "x", "Y", "z")])
        with self.assertRaises(ValueError):
            timing_plugin.parse_extra("bogus:a:B.c")

    def test_register_is_opt_in(self):
        os.environ.pop(timing_plugin.ENV_ON, None)
        timing_plugin.register()
        self.assertIsNone(timing_plugin._REC)


# ----------------------------------------------------------------------------- end to end
def _write_run(folder, method, k, bench, bs, tps_scale, tau, timing_events, step_s):
    from specdec_vllm.client import write_run
    s = ServerSpec(MethodSpec(method, k))
    rows = []
    for q in range(4):
        n = 101
        rows.append({"bench": bench, "question_id": q, "turn": 0, "qid_turn": f"{bench}:{q}:0",
                     "text": "t", "output_tokens": n, "output_ids": list(range(n)),
                     "wall_time": n * step_s / tau, "ttft": 0.05,
                     "chunk_intervals": [step_s] * 20, "chunk_tokens": [1] + [int(tau)] * 20,
                     "spec_metrics": None})
    total = sum(r["output_tokens"] for r in rows)
    summary = {"throughput_all": tps_scale, "n_errors": 0, "window_wall": [100.0, 200.0],
               "total_output_tokens": total,
               "prom_spec": {"tau": tau if k else float("nan"), "acceptance_rate": (tau - 1) / k if k else None,
                             "pos_rate": [0.8, 0.6][:k], "cond_rate": [0.8, 0.75][:k]},
               "request_spec": {}}
    meta = {"path": "vllm", "server": s.to_dict(), "bench": bench, "batch_size": bs, "temperature": 0.0,
            "repeat": 0, "gpu": "H200", "timing_dir": "timing"}
    d = os.path.join(folder, s.name)
    write_run(os.path.join(d, f"{bench}__bs{bs}__T0__r0.jsonl"), meta, {"summary": summary, "rows": rows})
    os.makedirs(os.path.join(d, "timing"), exist_ok=True)
    with open(os.path.join(d, "timing", "timing_1.jsonl"), "a") as f:
        for kind, ms in timing_events:
            f.write(json.dumps({"kind": kind, "t": 150.0, "gpu_ms": ms, "pure_decode": True}) + "\n")


class TestEndToEnd(unittest.TestCase):
    def test_summarize_plot_lossless_dryrun(self):
        tmp = tempfile.mkdtemp()
        try:
            _write_run(tmp, "ar", 0, "qa", 1, 50.0, 1.0, [("target_forward", 7.0)], 0.0075)
            _write_run(tmp, "eagle3", 2, "qa", 1, 100.0, 2.4, [("target_forward", 7.5), ("draft", 3.0)], 0.012)
            _write_run(tmp, "dflash", 2, "qa", 1, 150.0, 2.6, [("target_forward", 7.5), ("draft", 1.0)], 0.010)
            py = [sys.executable]
            subprocess.run(py + [os.path.join(ROOT, "scripts", "summarize.py"), tmp], check=True,
                           capture_output=True)
            rows = {r["server"]: r for r in csv.DictReader(open(os.path.join(tmp, "summary.csv")))}
            self.assertAlmostEqual(float(rows["dflash_k2"]["speedup"]), 3.0)
            self.assertAlmostEqual(float(rows["eagle3_k2"]["draft_ms"]), 3.0)
            self.assertAlmostEqual(float(rows["eagle3_k2"]["draft_ms_per_token"]), 1.5)
            self.assertAlmostEqual(float(rows["dflash_k2"]["other_ms"]), 10.0 - 1.0 - 7.5)
            self.assertAlmostEqual(float(rows["dflash_k2"]["verify_vs_ar_forward"]), 7.5 / 7.0, places=3)
            self.assertTrue(float(rows["dflash_k2"]["predicted_speedup"]) > 1)
            pos = list(csv.DictReader(open(os.path.join(tmp, "per_position.csv"))))
            self.assertEqual(len(pos), 4)
            self.assertTrue(os.path.exists(os.path.join(tmp, "summary_mean.csv")))

            subprocess.run(py + [os.path.join(ROOT, "scripts", "plot.py"), tmp], check=True, capture_output=True)
            for f in ("speedup_vs_batch", "tau_vs_k", "draft_ms_vs_k", "step_parts_vs_batch", "per_position"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "figures", f + ".png")), f)

            out = subprocess.run(py + [os.path.join(ROOT, "scripts", "check_lossless.py"),
                                       os.path.join(tmp, "dflash_k2", "qa__bs1__T0__r0.jsonl"),
                                       os.path.join(tmp, "ar", "qa__bs1__T0__r0.jsonl")],
                                 check=True, capture_output=True, text=True).stdout
            self.assertIn("4 identical (100.0%)", out)

            out = subprocess.run(py + [os.path.join(ROOT, "scripts", "run_sweep.py"), "--config",
                                       os.path.join(ROOT, "configs", "llama31_eagle3_vs_dflash.yaml"),
                                       "--data-dir", tmp, "--out-dir", tmp, "--dry-run"],
                                 check=True, capture_output=True, text=True).stdout
            self.assertEqual(out.count("--speculative-config"), 11)
            self.assertIn('"method":"dflash"', out)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
