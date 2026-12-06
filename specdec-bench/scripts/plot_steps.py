#!/usr/bin/env python
"""Responses drawn with every verification step shaded by how many drafts it accepted (PNG).

The static counterpart of analyze_within_response.py --html, for the report and poster. Each
coloured block is one step: the drafts the target accepted plus its own token. Darker = more
accepted (one shade per length up to the tree's depth); underlined = the accepted path
reached the end of the tree. Needs --step-log runs.

  python scripts/plot_steps.py results/step_log_humaneval_h200 results/step_log_mt_bench_h200 \\
      --config eagle3_s9_k10_b60 --show humaneval:23:0 mt_bench:84:0 --out results/figures/steps_examples.png
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_within_response import RAMP  # noqa: E402
from plot_trees import INK, INK_2, SURFACE  # noqa: E402

BENCH_NAMES = {"humaneval": "HumanEval", "gsm8k": "GSM8K", "mt_bench": "MT-Bench", "alpaca": "Alpaca",
               "sum": "Sum", "qa": "QA"}


def find(folders, config, qid_turn):
    for folder in folders:
        for f in glob.glob(os.path.join(folder, config, "*.jsonl")):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line) if line.strip() else {}
                if r.get("qid_turn") == qid_turn and r.get("mode") == "spec":
                    return r
    raise SystemExit(f"{qid_turn} not found under {config}")


def layout(row, cols, max_lines):
    """[(line, col0, col1, text, accepted, leaf)] cell runs, wrapped at `cols` characters."""
    runs, line, col = [], 0, 0
    i = 0
    for a, n, _ in row["step_log"]:
        text = "".join(row["output_pieces"][i:i + a + 1]).replace("\t", "    ")
        i += a + 1
        start, buf = col, ""
        for ch in text:
            if ch == "\n" or col >= cols:
                if buf:
                    runs.append((line, start, col, buf, a, a >= n))
                line, col, start, buf = line + 1, 0, 0, ""
                if ch == "\n":
                    continue
            buf += ch
            col += 1
        if buf:
            runs.append((line, start, col, buf, a, a >= n))
        if line >= max_lines:
            break
    return [r for r in runs if r[0] < max_lines]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--config", default="eagle3_s9_k10_b60")
    p.add_argument("--show", nargs="+", required=True, help="qid_turn of each panel, e.g. humaneval:2:0")
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--lines", type=int, default=22)
    p.add_argument("--no-key", action="store_true", help="leave out the colour key")
    p.add_argument("--tight", action="store_true", help="crop the figure to its content")
    p.add_argument("--font-size", type=float, default=7.2, help="text size in pt; the figure scales with it")
    p.add_argument("--ramp", help="comma-separated colours, light to dark (default: the report's blue ramp)")
    p.add_argument("--surface", default=SURFACE, help="background colour")
    p.add_argument("--family", help="font family of the title and key")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    if a.family:
        plt.rcParams["font.family"] = a.family

    cw, lh = 0.6, 1.55                      # character width and line height, in font-size units
    fs = a.font_size
    k_fs = fs / 7.2                          # labels scale with the text
    rows = [find(a.folders, a.config, q) for q in a.show]
    # one shade per possible accepted length 0..max (the tree's depth in drafts), light to dark
    from matplotlib.colors import LinearSegmentedColormap
    top = max(s[1] for r in rows for s in r["step_log"])
    cmap = LinearSegmentedColormap.from_list("ramp", a.ramp.split(",") if a.ramp else RAMP)
    shade = [cmap(i / top) for i in range(top + 1)]
    dark = lambda k: k >= 0.5 * top
    w_in = a.cols * cw * fs / 72 + 0.3
    h_in = a.lines * lh * fs / 72 + 0.55 * k_fs
    fig, axes = plt.subplots(1, len(rows), figsize=(w_in * len(rows), h_in + 0.55 * k_fs), facecolor=a.surface,
                             squeeze=False)
    for ax, row in zip(axes[0], rows):
        ax.set_xlim(0, a.cols * cw)
        ax.set_ylim(a.lines * lh, 0)
        ax.axis("off")
        for line, c0, c1, text, acc, leaf in layout(row, a.cols, a.lines):
            k = min(acc, top)
            y = line * lh
            ax.add_patch(Rectangle((c0 * cw + 0.1, y + 0.14), (c1 - c0) * cw - 0.2, lh - 0.28,
                                   facecolor=shade[k], edgecolor="none"))
            ax.text(c0 * cw + 0.04, y + lh / 2, text, fontsize=fs, family="monospace", va="center",
                    ha="left", color="#ffffff" if dark(k) else INK)
            if leaf:
                ax.plot([c0 * cw + 0.1, c1 * cw - 0.1], [y + lh - 0.06] * 2, color=INK, linewidth=1.0)
        steps = row["step_log"]
        tau = row["new_tokens"] / len(steps)
        ax.set_title(f'{BENCH_NAMES.get(row["bench"], row["bench"])} (question {row["question_id"]}): '
                     f'{row["new_tokens"]} tokens, {len(steps)} steps, τ = {tau:.1f}',
                     fontsize=8.5 * k_fs, color=INK, loc="left")
    # colour key
    if not a.no_key:
        key = fig.add_axes([0.01, 0.005, 0.98, 0.07])
        key.axis("off")
        key.set_xlim(0, 100)
        key.set_ylim(0, 1)
        key.text(0, 0.5, "drafts accepted in the step:", fontsize=8 * k_fs, color=INK_2, va="center")
        for i, c in enumerate(shade):
            x = 19 + i * 2.6
            key.add_patch(Rectangle((x, 0.15), 2.3, 0.7, facecolor=c, edgecolor="none"))
            key.text(x + 1.15, 0.5, str(i), fontsize=7 * k_fs, ha="center", va="center",
                     color="#ffffff" if dark(i) else INK)
        key.text(19 + (top + 1) * 2.6 + 2, 0.5, "underlined: the whole tree path was accepted", fontsize=8 * k_fs, color=INK_2, va="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02 if a.no_key else 0.09, wspace=0.04)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    from figsave import save
    save(fig, a.out, dpi=200, facecolor=a.surface, **({"bbox_inches": "tight", "pad_inches": 0.04} if a.tight else {}))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
