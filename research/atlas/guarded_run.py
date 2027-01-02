"""Runs one command on a borrowed GPU (0-5, weekend of 2-3 January 2027 only) and kills it at once, mid job, when another user logs in or the weekend ends. Same login test as a1_guarded.py. usage: guarded_run.py GPU LOG COMMAND..."""
import os, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a1_guarded as G
g, lf, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
# 2027-01-02 16:13 UTC: another user logged in, GPUs 0-5 were given back for good. Only 6 and 7 from here on (the owner's standing rule), no login watch there.
if g in (6, 7): h = open(lf, "w"); r = subprocess.run(cmd, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="4"), stdout=h, stderr=subprocess.STDOUT); h.write(f"\nguarded_run: GPU {g} ended, code {r.returncode}\n"); sys.exit(0)
sys.exit("GPUs 0-5 were given back on 2027-01-02")
base = G.logins(); h = open(lf, "w")
p = subprocess.Popen(cmd, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="4"), stdout=h, stderr=subprocess.STDOUT, preexec_fn=lambda: (os.setsid(), G.die())); why = ""
def stop(w): global why; why = w; os.killpg(p.pid, signal.SIGKILL)
signal.signal(signal.SIGTERM, lambda *_: stop("stopped"))
while p.poll() is None:
    time.sleep(2)
    try: new = G.logins() - base
    except Exception as e: stop(f"login check failed: {e!r}"); break
    if new: stop(f"login {sorted(new)}"); break
    if time.time() > G.END: stop("end of the weekend"); break
p.wait(); h.write(f"\nguarded_run: GPU {g} ended, code {p.returncode} {why}\n")
