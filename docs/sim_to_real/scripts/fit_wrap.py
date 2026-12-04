"""Run sysid/fit.py on a truncated log: joints with no data keep a zero residual, and the
missing test E is tolerated. usage: fit_wrap.py <log.npz> --out-dir <dir>"""
import sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "sysid"))
import fit
_orig = fit._residual
def _residual(x, names, j, base, wins):
    if not wins:
        return np.zeros(1)
    return _orig(x, names, j, base, wins)
fit._residual = _residual
try:
    fit.main(sys.argv[1:])
except StopIteration:
    print("[wrap] no test-E traces to plot (expected for the truncated log)")
