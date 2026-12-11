"""Numerical reproduction of matplotlib figures: record what a figure plots, and compare it with reference data.

  python report_figures/figdata.py run <data dir> <script> [args...]
      Runs <script> (as __main__, from its own folder on sys.path) with matplotlib's Figure.savefig wrapped so that,
      just before each save, the figure's plotted data are written to <data dir>/<file name without extension>.json.gz.
      The script itself is not modified, so frozen generators can be checked too.

What is recorded is independent of fonts, renderers and screen geometry: for every axes, the data of each line
(x, y), the offsets of scatter collections, the vertices of filled areas and line collections, the vertices of patches
(bars, boxes, spans) in their own coordinates, image arrays, and every text string with its position; titles, axis
labels and legend entries as strings. Pixels and tick formatting are not recorded (see make_all_figures.py)."""
import gzip, json, os, runpy, sys
import numpy as np

RTOL, ATOL = 1e-9, 1e-12


def _num(x):
    a = np.ma.filled(np.ma.asarray(x, dtype=float), np.nan)
    return a.tolist()


def _patch(p):
    try:
        v = p.get_patch_transform().transform(p.get_path().vertices)
    except Exception:                                                  # pragma: no cover - exotic patches
        v = p.get_path().vertices
    return {"type": type(p).__name__, "vertices": _num(v)}


def _collection(c):
    d = {"type": type(c).__name__}
    off = np.asarray(c.get_offsets())
    if off.size:
        d["offsets"] = _num(off)
    name = type(c).__name__
    if name in ("PolyCollection", "FillBetweenPolyCollection", "LineCollection", "PatchCollection"):
        d["paths"] = [_num(p.vertices) for p in c.get_paths()]
    if name == "QuadMesh":
        d["array"] = _num(c.get_array())
    return d


def _text(t):
    return {"text": t.get_text(), "position": _num(t.get_position())}


def extract(fig):
    out = {"figure_texts": [_text(t) for t in fig.texts], "figure_patches": [_patch(p) for p in fig.patches],
           "figure_legends": [[t.get_text() for t in lg.get_texts()] for lg in fig.legends], "axes": []}
    for ax in fig.axes:
        lg = ax.get_legend()
        out["axes"].append({
            "title": ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
            "lines": [_num(ln.get_xydata()) for ln in ax.lines],
            "collections": [_collection(c) for c in ax.collections],
            "patches": [_patch(p) for p in ax.patches],
            "images": [_num(im.get_array()) for im in ax.images],
            "texts": [_text(t) for t in ax.texts],
            "legend": [t.get_text() for t in lg.get_texts()] if lg else []})
    return out


def write(path, data):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def compare(a, b, path="", rtol=RTOL, atol=ATOL):
    """(equal, worst relative difference, first difference). Numbers within rtol/atol; strings and structure exact."""
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a) != sorted(b):
            return False, np.inf, f"{path}: keys {sorted(set(a) ^ set(b))}"
        worst = 0.0
        for k in a:
            ok, w, msg = compare(a[k], b[k], f"{path}/{k}", rtol, atol)
            if not ok:
                return False, w, msg
            worst = max(worst, w)
        return True, worst, ""
    if isinstance(a, str) or isinstance(b, str):
        return (a == b), (0.0 if a == b else np.inf), ("" if a == b else f"{path}: {a!r} != {b!r}")
    if isinstance(a, list) and isinstance(b, list):
        try:
            x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        except (TypeError, ValueError):                                # a list of dicts or strings
            if len(a) != len(b):
                return False, np.inf, f"{path}: length {len(a)} != {len(b)}"
            worst = 0.0
            for i, (u, v) in enumerate(zip(a, b)):
                ok, w, msg = compare(u, v, f"{path}[{i}]", rtol, atol)
                if not ok:
                    return False, w, msg
                worst = max(worst, w)
            return True, worst, ""
        if x.shape != y.shape:
            return False, np.inf, f"{path}: shape {x.shape} != {y.shape}"
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return False, np.inf, f"{path}: missing values differ"
        m = ~np.isnan(x)
        d = np.abs(x[m] - y[m])
        rel = float((d / np.maximum(np.abs(y[m]), atol / rtol)).max()) if d.size else 0.0
        ok = bool(np.all(d <= atol + rtol * np.abs(y[m])))
        return ok, rel, ("" if ok else f"{path}: relative difference {rel:.3g}")
    eq = a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= atol + rtol * abs(b))
    return eq, 0.0 if eq else np.inf, "" if eq else f"{path}: {a!r} != {b!r}"


def run(data_dir, script, args):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    os.makedirs(data_dir, exist_ok=True)
    original = Figure.savefig

    def savefig(self, fname, *a, **k):
        name = os.path.splitext(os.path.basename(str(fname)))[0]
        write(os.path.join(data_dir, name + ".json.gz"), extract(self))
        return original(self, fname, *a, **k)

    Figure.savefig = savefig
    script = os.path.abspath(script)
    sys.argv = [script, *args]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    assert sys.argv[1] == "run", __doc__
    run(sys.argv[2], sys.argv[3], sys.argv[4:])
