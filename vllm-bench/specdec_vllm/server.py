"""Start one `vllm serve` per method, wait for /health, check the timing hooks, kill the group."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import List, Optional

from .configs import ServerSpec
from .timing_plugin import MARKER, read_marker


class Server:
    def __init__(self, spec: ServerSpec, out_dir: str, timeout_s: float = 1800,
                 host: str = "127.0.0.1", vllm_bin: Optional[str] = None):
        self.spec, self.timeout_s, self.vllm_bin = spec, timeout_s, vllm_bin
        self.out_dir = os.path.abspath(out_dir)
        self.log_path = os.path.join(self.out_dir, "server.log")
        self.timing_dir = os.path.join(self.out_dir, "timing")
        self.base_url = f"http://{host}:{spec.port}"
        self.proc: Optional[subprocess.Popen] = None

    def __enter__(self):
        import requests
        os.makedirs(self.timing_dir, exist_ok=True)
        marker = os.path.join(self.timing_dir, MARKER)
        if os.path.exists(marker):
            os.remove(marker)  # a stale marker must not vouch for this launch
        cmd = self.spec.command(self.vllm_bin)
        env = dict(os.environ, **self.spec.env(self.timing_dir))
        self._log = open(self.log_path, "w")
        self._log.write(" ".join(cmd) + "\n\n")
        self._log.flush()
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                if requests.get(self.base_url + "/health", timeout=5).status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"vllm not healthy after {self.timeout_s}s; see {self.log_path}")

    def timing_status(self) -> dict:
        """Which hooks fired in this server's processes (call after warm-up)."""
        events = read_marker(self.timing_dir)
        fired = sorted({e["kind"] for e in events if e.get("event") == "fired"})
        registered = sum(e.get("event") == "registered" for e in events)
        return {"registered_processes": registered, "fired": fired}

    def verify_timing(self) -> dict:
        """Raise unless the hooks needed for this method fired. AR needs target_forward;
        speculative methods also need draft."""
        if not self.spec.timing:
            return {"enabled": False}
        st = self.timing_status()
        need = ["target_forward"] + (["draft"] if self.spec.method.is_spec else [])
        missing = [k for k in need if k not in st["fired"]]
        if missing:
            raise RuntimeError(
                f"timing hooks {missing} never fired (status {st}). Check that the plugin is "
                "registered (entry point group vllm.general_plugins) and the hook names match this "
                "vLLM version; override with SPECDEC_VLLM_EXTRA_HOOKS (see timing_plugin.py), or "
                "set server.timing: false to run without latency breakdowns.")
        return dict(st, enabled=True)

    def __exit__(self, *exc):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)   # lets vLLM shut down and run atexit
                self.proc.wait(timeout=90)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if getattr(self, "_log", None):
            self._log.close()
        time.sleep(5)  # let GPU memory drain before the next launch
        return False


def tail(path: str, n: int = 40) -> List[str]:
    try:
        with open(path) as f:
            return f.readlines()[-n:]
    except OSError:
        return []
