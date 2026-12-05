"""Save a matplotlib figure as PNG plus vector copies (.pdf for the report, .svg for the poster)."""
import os


def save(fig, path, dpi=200, **kw):
    """Write path (raster, at dpi) and <base>.pdf and <base>.svg next to it; return the paths."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    base = os.path.splitext(path)[0]
    fig.savefig(path, dpi=dpi, **kw)
    fig.savefig(base + ".pdf", **kw)
    fig.savefig(base + ".svg", **kw)
    return [path, base + ".pdf", base + ".svg"]
