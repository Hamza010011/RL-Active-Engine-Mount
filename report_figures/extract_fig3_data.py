"""Extract the data of report Figure 3 from the Stage 5 evaluation file.

Figure 3 plots one quantity of the Stage 5 evaluation: the per-episode mean squared true transmitted force P on the
reserved interpolation bank, for the four PPO arms (F0, FR, H0, HR; 10 seeds x 64 profiles each), fixed-step FxLMS,
IMC + memory and the passive mount, at the eight extra delays 0-4 ms. The full evaluation file
results_ext6/eval/eval_interp.npz (47,721,049 bytes, 1,434 arrays) is too large for the code package, so the 56 arrays
that the figure reads are stored, unchanged and under the same keys, in report_figures/data/fig3_stage5_power.npz.
report_figures/draw_figures.py reads eval_interp.npz when it is present and this extract otherwise.

  python report_figures/extract_fig3_data.py           # write the extract (needs eval_interp.npz)
  python report_figures/extract_fig3_data.py --check   # check the extract against eval_interp.npz, write nothing

Both commands first check that eval_interp.npz has the SHA-256 recorded by the Stage 5 evaluation
(results_ext6/eval/eval_interp.json, "npz_sha256"). eval_interp.npz comes in the data archives (tools/assemble_data.py)."""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "results_ext6", "eval", "eval_interp.npz")
REC = os.path.join(ROOT, "results_ext6", "eval", "eval_interp.json")
OUT = os.path.join(HERE, "data", "fig3_stage5_power.npz")
DL = (0, 1, 2, 3, 4, 5, 6, 8)                                       # extra delay [samples]; ms = samples / 2
NAMES = ("F0", "FR", "H0", "HR", "fixed", "imcmem", "passive")
KEYS = [f"interp|d{d}|{n}|P" for d in DL for n in NAMES]


def main():
    check = "--check" in sys.argv[1:]
    if not os.path.exists(SRC):
        sys.exit(f"{os.path.relpath(SRC, ROOT)} not found: unpack the data archives and run tools/assemble_data.py")
    h = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
    rec = json.load(open(REC))["npz_sha256"]
    if h != rec:
        sys.exit(f"eval_interp.npz has SHA-256 {h}, but the Stage 5 evaluation recorded {rec}")
    Z = np.load(SRC)
    data = {k: Z[k] for k in KEYS}
    if not check:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        np.savez_compressed(OUT, **data)
        print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(KEYS)} arrays from eval_interp.npz (SHA-256 {h[:12]}...)")
        return
    E = np.load(OUT)
    bad = [k for k in KEYS if k not in E.files or E[k].dtype != data[k].dtype or not np.array_equal(E[k], data[k])]
    extra = sorted(set(E.files) - set(KEYS))
    print(f"{len(KEYS) - len(bad)} of {len(KEYS)} arrays of the extract are identical to eval_interp.npz"
          + (f"; unexpected keys: {extra}" if extra else ""))
    sys.exit(1 if bad or extra else 0)


if __name__ == "__main__":
    main()
