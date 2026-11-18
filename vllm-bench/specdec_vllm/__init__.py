"""DFlash vs EAGLE-3 speculative decoding on vLLM (Llama-3.1-8B-Instruct target).

Prompts, chat formatting and the six benchmarks come from ../specdec-bench/specdec/data.py, so a
vLLM run sees exactly the token ids that Path A (SGLang) and Path B (EAGLE repo) saw.
"""
import os
import sys

__version__ = "0.1.0"

# Make `specdec` (the existing harness) importable without installing it.
_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "specdec-bench")
if os.path.isdir(_BENCH) and _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
