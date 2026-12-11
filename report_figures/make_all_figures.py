"""Rebuild the six figures of the report from the code and the stored results, and compare each with the copy embedded
in the submitted report (reference/). Nothing outside report_figures/out/ is written; stored results are only read.

| Report     | File             | Built by                                              | Data                              |
|------------|------------------|-------------------------------------------------------|-----------------------------------|
| Figure 1   | fig_mount        | report_figures/draw_figures.py                        | none (diagram)                    |
| Figure 2   | fig_loop         | report_figures/draw_figures.py                        | none (diagram)                    |
| Figure 3   | fig_robustness   | report_figures/draw_figures.py                        | results_ext6/eval/eval_interp.npz, or its extract report_figures/data/fig3_stage5_power.npz |
| Figure 4   | fig_reinforce    | report_figures/draw_figures.py                        | results_ext7/summary.json         |
| Figure 5   | fig_learning     | report_figures/draw_figures.py                        | results_ext8/summary.json         |
| Figure A.1 | figA_physics     | report_figures/draw_figures.py (mount/plant.py)       | mount/config.py                   |

Two checks are reported separately:
- **Numerical reproduction:** the data each figure plots (lines, points, areas, bars, texts; recorded by figdata.py at
  savefig, in data coordinates) are compared with reference/data/ within a relative tolerance of 1e-9. This is the
  check that should pass on any machine.
- **Pixel reproduction:** each PNG is compared with reference/. Pixels depend on matplotlib, FreeType and the fonts,
  so they are identical only in an environment like the one that made the report (versions in
  reference/ENVIRONMENT.json).

Exit status: 0 only if every figure passes both checks; 1 if a numerical check fails; 2 if only pixel checks fail.
  python report_figures/make_all_figures.py                   # both checks decide the exit status
  python report_figures/make_all_figures.py --numeric-only    # pixel results are printed but do not fail the run"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work")
REF = os.path.join(HERE, "reference")
PY = sys.executable
FIGS = ("fig_mount", "fig_loop", "fig_robustness", "fig_reinforce", "fig_learning", "figA_physics")


DATA, REF_DATA = os.path.join(OUT, "data"), os.path.join(REF, "data")


def run(script, env=None):
    """Run a figure script with its plotted data recorded (figdata.py) at every savefig."""
    print(f"$ python {script}", flush=True)
    subprocess.run([PY, os.path.join("report_figures", "figdata.py"), "run", DATA, script], cwd=ROOT, check=True,
                   env=dict(os.environ, **(env or {})))


def rasterise(pdf, png, dpi):
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf, png[:-4]], check=True,
                       stderr=subprocess.DEVNULL)
        return "pdftoppm"
    try:
        import fitz                                                    # PyMuPDF
    except ImportError:
        raise SystemExit("rasterising a PDF needs pdftoppm (Poppler) or PyMuPDF (pip install pymupdf)")
    fitz.open(pdf)[0].get_pixmap(dpi=dpi).save(png)
    return "PyMuPDF"


def pixel_check(name):
    """(identical, message)"""
    from PIL import Image
    f = os.path.join(OUT, name + ".png")
    if not os.path.exists(f):
        return False, "not built"
    if not os.path.exists(os.path.join(REF, name + ".png")):
        return False, "no reference figure"
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    b = np.asarray(Image.open(os.path.join(REF, name + ".png")).convert("RGB")).astype(int)
    if a.shape != b.shape:
        return False, f"size {a.shape[1]}x{a.shape[0]} vs report {b.shape[1]}x{b.shape[0]}"
    d = np.abs(a - b)
    return (not d.any()), ("identical pixels" if not d.any() else
                           f"differs: {int((d.max(2) > 0).sum()):,} pixels ({np.mean(d.max(2) > 0) * 100:.3g} %), largest difference {d.max()}")


def numeric_check(name):
    """(equal, message): plotted data against reference/data."""
    import figdata
    f, r = os.path.join(DATA, name + ".json.gz"), os.path.join(REF_DATA, name + ".json.gz")
    if not os.path.exists(f):
        return False, "no data recorded"
    if not os.path.exists(r):
        return False, "no reference data"
    ok, worst, msg = figdata.compare(figdata.read(f), figdata.read(r))
    return ok, (f"plotted data equal (largest relative difference {worst:.1e})" if ok else f"plotted data differ: {msg}")


def environment():
    import matplotlib, PIL
    from matplotlib import ft2font
    v = dict(python=sys.version.split()[0], numpy=np.__version__, matplotlib=matplotlib.__version__,
             freetype=ft2font.__freetype_version__, pillow=PIL.__version__)
    if shutil.which("pdftoppm"):
        r = subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True)
        v["pdftoppm"] = (r.stderr or r.stdout).split("\n")[0].split()[-1]
    return v


def main():
    numeric_only = "--numeric-only" in sys.argv[1:]
    sys.path.insert(0, HERE)
    os.makedirs(WORK, exist_ok=True)
    run("report_figures/draw_figures.py")
    how = {}
    num = {n: numeric_check(n) for n in FIGS}
    pix = {n: pixel_check(n) for n in FIGS}
    print("\nNumerical reproduction (plotted data against report_figures/reference/data/, relative tolerance 1e-9):")
    for n in FIGS:
        print(f"  {n:22s} {'PASS' if num[n][0] else 'FAIL'}  {num[n][1]}")
    print("\nPixel reproduction (PNG against the figures in the report, report_figures/reference/):")
    for n in FIGS:
        print(f"  {n:22s} {'PASS' if pix[n][0] else 'FAIL'}  {pix[n][1]}" + (f"   (rasterised with {how[n]})" if n in how else ""))
    n_num, n_pix = sum(v[0] for v in num.values()), sum(v[0] for v in pix.values())
    print(f"\nNumerical: {n_num} of {len(FIGS)} figures reproduced. Pixel: {n_pix} of {len(FIGS)} figures identical.")
    if n_pix < len(FIGS):
        ref_env = json.load(open(os.path.join(REF, "ENVIRONMENT.json")))
        print(f"Pixels depend on the rendering software. Reference: {ref_env}\nHere:      {environment()}")
    code = 1 if n_num < len(FIGS) else (2 if n_pix < len(FIGS) and not numeric_only else 0)
    print("RESULT:", {0: "PASS", 1: "FAIL (numerical)", 2: "FAIL (pixel)"}[code]
          + ("   (--numeric-only: pixel differences do not fail the run)" if numeric_only and n_pix < len(FIGS) else ""))
    sys.exit(code)


if __name__ == "__main__":
    main()
