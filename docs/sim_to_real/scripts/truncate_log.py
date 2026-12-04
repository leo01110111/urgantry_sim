"""Keep only the part of a sysid log recorded before the RTDE receive stream froze.
usage: truncate_log.py <in.npz> <out.npz> <t_end_s>"""
import json, sys
import numpy as np
src, dst, t_end = sys.argv[1], sys.argv[2], float(sys.argv[3])
d = np.load(src)
t = d["t"] - d["t"][0]
k = t < t_end
m = json.loads(str(d["meta"]))
m["truncated_note"] = f"truncated at t={t_end} s: RTDE receive stream (ctrl_time) froze"
out = {kk: (d[kk][k] if d[kk].shape and d[kk].shape[0] == len(t) else d[kk]) for kk in d.files}
out["meta"] = np.array(json.dumps(m))
np.savez(dst, **out)
