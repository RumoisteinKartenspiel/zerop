#!/usr/bin/env python3
"""ATLAS step 1 on borrowed GPUs 0-5 (owner's permission 2027-01-02, this weekend only). With 'own' as first argument: GPUs 6 and 7, no release.
Every AFDB-cluster representative (3,725,575) against all of them, ungapped 3Di scan, best 10,000 targets, then zatlas trim (pairs after the first 2,000 whose lengths differ more than twofold). Chunks of 10,000 queries in random order, restartable.
Gives ALL borrowed GPUs back at once (SIGKILL, also mid job) when another user logs in (new logind session or new sshd/login process of another user), and a single GPU when foreign memory appears on it.
Never takes a GPU back by itself. Ends 2027-01-03 22:00 UTC. The jobs die with this process (PDEATHSIG). usage: a1_guarded.py [own] [GPU...]"""
import ctypes, datetime, glob, os, pwd, shutil, signal, subprocess, sys, time
A = "/home/noahh/frontier_testbed/atlas"; M = "/dev/shm/zerop_master/atlas"; FG = "/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu"; PY = "/home/noahh/frontier_testbed/env/bin/python"
END = datetime.datetime(2027, 1, 3, 22, tzinfo=datetime.timezone.utc).timestamp(); ME = os.getuid(); LIM = 11.0   # GiB; one scan uses 1.7 and 9.5-9.8 while it finishes
libc = ctypes.CDLL("libc.so.6"); die = lambda: libc.prctl(1, signal.SIGKILL)
def log(*a): print(datetime.datetime.now().isoformat(timespec="seconds"), *a, flush=True)
def human(u): return 1000 <= u < 60000 and u != ME
def logins():
    s = set()
    for l in subprocess.run(["loginctl", "list-sessions", "--no-legend"], capture_output=True, text=True, timeout=10).stdout.splitlines():
        f = l.split()
        if len(f) > 2 and human(int(f[1])): s.add(("session", f[0], f[2]))
    for l in subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=10).stdout.splitlines():
        p, a = l.split(None, 1)
        if a.startswith("sshd: "):
            n = a[6:].split()[0].split("@")[0]
            try:
                if human(pwd.getpwnam(n).pw_uid): s.add(("sshd", p, n))
            except KeyError: pass
    with open("/var/log/lastlog", "rb") as f:   # also logins that are over before the next look: time of the last login per user id
        for u in pwd.getpwall():
            if human(u.pw_uid): f.seek(292 * u.pw_uid); t = int.from_bytes(f.read(4), "little"); s.add(("lastlog", t, u.pw_name))
    return s
def memory(g):
    c = "import cupy as c\nfor i in range(c.cuda.runtime.getDeviceCount()):\n  c.cuda.Device(i).use(); f,t=c.cuda.runtime.memGetInfo(); print((t-f)/2**30)"
    r = subprocess.run([PY, "-c", c], env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, g))), capture_output=True, text=True, timeout=60)
    v = [float(x) for x in r.stdout.split()]; assert len(v) == len(g), r.stderr[-300:]; return dict(zip(g, v))
def clean(c):
    for f in glob.glob(f"{A}/scan/{c}") + glob.glob(f"{A}/scan/{c}.raw*") + glob.glob(f"{A}/scan/{c}.index") + glob.glob(f"{A}/scan/{c}.dbtype") + glob.glob(f"{M}/q_{c}_ss*"): os.remove(f)
    shutil.rmtree(f"{A}/scan/{c}.lock", ignore_errors=True)
def start(g):
    while shutil.disk_usage("/home").free < 1200 << 30: log("disk low, waiting"); time.sleep(5); return None
    for k in sorted(os.listdir(A + "/chunks"), reverse=True):
        if os.path.exists(f"{A}/scan/{k}.done"): continue
        try: os.mkdir(f"{A}/scan/{k}.lock")
        except FileExistsError: continue
        q = f"{M}/q_{k}_ss"; subprocess.run([FG, "createsubdb", f"{A}/chunks/{k}", M + "/n_ss", q, "--subdb-mode", "1", "-v", "1"], check=True)
        cmd = [FG, "ungappedprefilter", q, M + "/pad_ss", f"{A}/scan/{k}.raw"] + "--sub-mat aa:3di.out,nucl:3di.out -c 0 -e inf --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --max-seqs 10000 --gpu 1 --gpu-server 0 --threads 8 --db-load-mode 0 -v 2".split()
        p = subprocess.Popen(cmd, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g)), preexec_fn=die); log("GPU", g, k, "pid", p.pid); return p, k, time.time()
    return None
def finish(g, j):
    p, k, t = j; n = lambda f: sum(1 for _ in open(f))
    if p.returncode == 0 and n(f"{A}/scan/{k}.raw.index") == n(f"{A}/chunks/{k}"):
        subprocess.run([A + "/zatlas", "trim", M + "/ca", f"{A}/scan/{k}.raw", M + "/qmap.u32", f"{A}/scan/{k}", "2000"], check=True, stdout=subprocess.DEVNULL); os.replace(f"{A}/scan/{k}.raw.dbtype", f"{A}/scan/{k}.dbtype")
        for f in glob.glob(f"{A}/scan/{k}.raw*"): os.remove(f)
        open(f"{A}/scan/times.tsv", "a").write(f"{k}\t{g}\t{time.time() - t:.0f}\t{datetime.datetime.now().isoformat()}\n"); open(f"{A}/scan/{k}.done", "w").close()
        for f in glob.glob(f"{M}/q_{k}_ss*"): os.remove(f)
        shutil.rmtree(f"{A}/scan/{k}.lock", ignore_errors=True); return True
    log("FAILED", g, k, p.returncode); clean(k); return False
def release(js, why):
    for j in js.values(): j[0].kill()
    for j in js.values(): j[0].wait()
    log("RELEASED GPUs", sorted(js), why)
    for j in js.values(): clean(j[1])
def main():
    av = sys.argv[1:]; own = av[:1] == ["own"]; assert own, "GPUs 0-5 were given back on 2027-01-02 16:13 UTC (login of another user)"; G = [int(x) for x in av[own:]] or ([6, 7] if own else [0, 1, 2, 3, 4, 5]); assert set(G) <= (set((6, 7)) if own else set(range(6))); base = logins(); m = memory(G); log("logins at start", sorted(base), "memory", m)
    G = [g for g in G if m[g] < 0.6]; J = {}; high = {}; last = time.time(); stop = []; signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    for g in G:
        j = start(g)
        if j: J[g] = j
    while J:
        time.sleep(2)
        try: new = set() if own else logins() - base
        except Exception as e: release(J, f"login check failed: {e!r}"); break
        if new and not own: release(J, f"login {sorted(new)}"); break
        if stop or (time.time() > END and not own): release(J, "stopped" if stop else "end of the weekend"); break
        for g in list(J):
            if J[g][0].poll() is not None:
                ok = finish(g, J.pop(g)); j = start(g) if ok else None
                if j: J[g] = j
        if J and not own and time.time() - last > 15:
            try: m = memory(sorted(J))
            except Exception as e: release(J, f"memory check failed: {e!r}"); break
            last = time.time()
            # only memory above the peak of my own scan that stays for a minute is somebody else's
            high = {g: high.get(g, time.time()) for g in m if m[g] > LIM}
            for g in [g for g in J if g in high and time.time() - high[g] > 60]: release({g: J.pop(g)}, f"{m[g]:.1f} GiB in use, somebody else's job")
    log("guard ends")
if __name__ == "__main__": main()
