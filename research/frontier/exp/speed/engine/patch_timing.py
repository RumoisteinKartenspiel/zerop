"""Make an instrumented copy of the stock engine: per-section rdtsc accumulators in the multi-query
int8 Stage-2 path (no change to the computation). Writes engine/sw_fast_0p_mmap_prof.cpp.

Sections: 0 query-profile init (incl. lDDT neighbour graph), 1 unary build (55-D dots -> int16 matrix),
2 forward Farrar SW, 3 reverse Farrar SW, 4 traceback (trace prefix + decode), 5 lDDT, 6 TM,
7 per-query sort + TSV formatting. Extra JSON keys: prof_<name>_s (thread-seconds), prof_<name>_calls,
prof_cells_fwd (sum n*m over forward calls), prof_cells_rev_full (sum n*m over reverse calls).
"""
import re, sys
from pathlib import Path

src = Path("$TESTBED/zerop/cpp/sw_fast_0p_mmap.cpp").read_text()
out = Path(__file__).with_name("sw_fast_0p_mmap_prof.cpp")

NAMES = ["qp_init", "unary", "fwd", "rev", "trace", "lddt", "tm", "emit"]
glob = ("#include <x86intrin.h>\nstatic std::atomic<uint64_t> g_prof_t[8];\nstatic std::atomic<uint64_t> g_prof_c[8];\n"
        "static std::atomic<uint64_t> g_cells_fwd{0}, g_cells_rev{0};\n")
src = src.replace('#include <omp.h>\n', '#include <omp.h>\n#include <atomic>\n' + glob, 1)

# region: multi-query parallel loop
start = src.index("        PathTM* tm = do3d ? new PathTM((int)maxL + 8) : nullptr;\n\n        #pragma omp for schedule(dynamic, 1)")
end = src.index("        total_3d_calls.fetch_add(local_3d_calls, std::memory_order_relaxed);\n        total_rev_skips", start)
reg = src[start:end]

reg = reg.replace("#pragma omp for schedule(dynamic, 1)",
                  "uint64_t lt[8] = {0}, lc[8] = {0}, lcf = 0, lcr = 0; uint64_t _ta = 0;\n        #pragma omp for schedule(dynamic, 1)", 1)

def wrap(pat, k, extra=""):
    global reg
    n0 = len(re.findall(pat, reg, flags=re.S))
    reg = re.sub(pat, lambda mm: "_ta = __rdtsc(); " + mm.group(1) + " lt[%d] += __rdtsc() - _ta; lc[%d]++; %s" % (k, k, extra), reg, flags=re.S)
    return n0

counts = {}
counts["qp"] = wrap(r"(QP\.init_from_mmap\(qdb, q_dom, D,.*?\);)", 0)
counts["unary"] = wrap(r"(build_unary_fn\(.*?\);)", 1)
counts["fwd"] = wrap(r"(int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2\(.*?\);)", 2, "lcf += (uint64_t)n * (uint64_t)m;")
counts["rev"] = wrap(r"(int16_t rev_i16 = farrar_qstriped_rev_score_avx2\(.*?\);)", 3, "lcr += (uint64_t)n * (uint64_t)m;")
counts["trace"] = wrap(r"(farrar_qstriped_trace_prefix_avx2\(.*?\);\s*decode_qstriped_trace_u8\(.*?\);)", 4)
counts["lddt"] = wrap(r"(lddt = doVec3d\s*\?.*?;)", 5)
counts["tm"] = wrap(r"(tmv = tm->approxTM\(.*?\);)", 6)
# emit: from n_emit to the dump-aln block
i0 = reg.index("            int n_emit = (int)hits.size();")
reg = reg[:i0] + "            _ta = __rdtsc();\n" + reg[i0:]
i1 = reg.index("            if (doDumpAln && n_emit > 0) {")
reg = reg[:i1] + "            lt[7] += __rdtsc() - _ta; lc[7]++;\n" + reg[i1:]
reg += ("        for (int k = 0; k < 8; k++) { g_prof_t[k] += lt[k]; g_prof_c[k] += lc[k]; }\n"
        "        g_cells_fwd += lcf; g_cells_rev += lcr;\n")
print(counts, file=sys.stderr)
src = src[:start] + reg + src[end:]

# TSC calibration around Stage 2 + JSON output
src = src.replace("    auto t_stage1_done = std::chrono::steady_clock::now();\n",
                  "    auto t_stage1_done = std::chrono::steady_clock::now();\n    const uint64_t tsc_s2_start = __rdtsc();\n", 1)
src = src.replace("    auto t_stage2_done = std::chrono::steady_clock::now();\n",
                  "    auto t_stage2_done = std::chrono::steady_clock::now();\n    const uint64_t tsc_s2_end = __rdtsc();\n", 1)
js = '           << "  \\"tsc_hz\\": " << tsc_hz << ",\\n"\n'
for k, nm in enumerate(NAMES):
    js += '           << "  \\"prof_%s_s\\": " << (double)g_prof_t[%d].load() / tsc_hz << ",\\n"\n' % (nm, k)
    js += '           << "  \\"prof_%s_calls\\": " << g_prof_c[%d].load() << ",\\n"\n' % (nm, k)
js += '           << "  \\"prof_cells_fwd\\": " << g_cells_fwd.load() << ",\\n"\n'
js += '           << "  \\"prof_cells_rev_full\\": " << g_cells_rev.load() << ",\\n"\n'
anchor = '           << "  \\"mmap_open_s\\": " << mmap_s << ",\\n"\n'
assert anchor in src
src = src.replace(anchor, js + anchor, 1)
src = src.replace("    if (!timing_json_path.empty()) {\n        char s1_thresh_json[64];",
                  "    const double tsc_hz = (double)(tsc_s2_end - tsc_s2_start) / std::max(1e-9, stage2_s);\n"
                  "    if (!timing_json_path.empty()) {\n        char s1_thresh_json[64];", 1)
out.write_text(src)
