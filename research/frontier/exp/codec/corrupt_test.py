"""Corruption test: flip one random byte (random bit) in a .sphc file, decode, classify the outcome.

usage: corrupt_test.py FILE.sphc TRIALS
Outcomes per trial: 'rejected' (container/model/index check failed, nothing decoded), 'detected' (decoder
flagged >= 1 entry), 'silent' (decoder reported success but the output differs from the clean decode),
'harmless' (identical output), 'crash' (signal / abnormal exit). Region of the flip is reported too.
"""
import os, sys, struct, subprocess, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = "$TESTBED/tmp/codec"
os.environ["TMPDIR"] = TMP
BIN = os.path.join(HERE, "src", "sphc")


def run_decode(path, prefix):
    r = subprocess.run([BIN, "decode", path, prefix, "--threads", "1"], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    src, trials = sys.argv[1], int(sys.argv[2])
    data = bytearray(open(src, "rb").read())
    magic, ver, N, zn, rawn = struct.unpack_from("<5I", data, 0)
    regions = {"header": (0, 20), "model": (20, 20 + zn)}
    idx_end = 20 + zn + 4 * N + 8 * ((N + 63) // 64)
    regions["index"] = (20 + zn, idx_end); regions["streams"] = (idx_end, len(data))
    rc, _ = run_decode(src, TMP + "/clean"); assert rc == 0
    clean = np.fromfile(TMP + "/clean.ca.i32", np.int32)
    rng = random.Random(1)
    # weight the trials towards the stream region (where almost all bytes are), but hit every region
    plan = ["streams"] * (trials - 30) + ["header"] * 5 + ["model"] * 10 + ["index"] * 15
    res = {}
    for reg in plan:
        lo, hi = regions[reg]; pos = rng.randrange(lo, hi); bit = rng.randrange(8)
        d = bytearray(data); d[pos] ^= (1 << bit)
        p = TMP + "/corrupt.sphc"; open(p, "wb").write(d)
        rc, out = run_decode(p, TMP + "/cor")
        if rc < 0 or rc > 3:
            k = "crash"
        elif "cannot read container" in out:
            k = "rejected"
        elif "decode error" in out:
            k = "detected"
        else:
            o = np.fromfile(TMP + "/cor.ca.i32", np.int32)
            k = "harmless" if (len(o) == len(clean) and np.array_equal(o, clean)) else "silent"
        res.setdefault(reg, {}).setdefault(k, 0); res[reg][k] += 1
    for reg, v in res.items():
        print(reg, v)
    for f in ("corrupt.sphc", "cor.ca.i32", "cor.ca.f32", "cor.len.i32", "cor.seg.i32", "clean.ca.i32", "clean.ca.f32", "clean.len.i32", "clean.seg.i32"):
        if os.path.exists(TMP + "/" + f):
            os.unlink(TMP + "/" + f)


if __name__ == "__main__":
    main()
