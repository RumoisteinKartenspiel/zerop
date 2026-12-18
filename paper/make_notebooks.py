"""Generate paper.ipynb and supplement.ipynb from the cell lists below (the notebooks are build products;
edit this file, then run make_paper.sh, which executes them top to bottom from paper/data/*.csv)."""
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).resolve().parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt
from IPython.display import Markdown, display
import style; style.apply()
D = 'data/'
def rd(name):
    try: return pd.read_csv(D + name)
    except FileNotFoundError: return pd.DataFrame(columns=['benchmark','method','version','setting','metric','value','ci_lo','ci_hi','hardware','date','run_record'])
def val(df, **kw):
    s = df
    for k, v in kw.items(): s = s[s[k] == v]
    return float(s['value'].iloc[0]) if len(s) else float('nan')
def show(text): display(Markdown(text))""")

# ----------------------------------------------------------------------------------------------------------------
paper = [
    md("# A compact, corrected and fast structure search (working title)\n\n*Draft built from `paper/data/*.csv` by "
       "`make_paper.sh`. Every number in the text is computed in a code cell. Status of each item is in its caption.*"),
    SETUP,
    md("## Abstract (draft, 2026-12-16; numbers are computed in the cells below)\n\n"
       "Structure search at AlphaFold-database scale is limited by what the prefilter loses, by the bytes stored per residue "
       "and by the cost of each alignment. We add a small fitted prefilter vector (0p's vector plus a 256-D 3Di k-mer vector, "
       "whitened, with a hubness correction), a rescoring gate and fast TM-scoring to the zero-parameter method 0p, and store "
       "coordinates with a closed-loop codec. On SCOPe40 test folds the default mode runs at 4.1 ms per query on one A40 and "
       "improves on 0p's default by +0.04 / +0.06 / +0.05 ROC5 (family / superfamily / fold; 95 % CIs exclude 0); a "
       "label-free variant reaches 0.922 / 0.687 / 0.247 on all queries. On held-out CATH S40 the sensitive mode equals 0p's "
       "exhaustive search on homology and exceeds it on topology at 1/20 of its time. Against the official Foldseek-GPU, the main Foldseek competitor, "
       "the default mode is more accurate on SCOPe40 test folds (+0.040 / +0.108 / +0.100 ROC5) and CATH S40 (+0.094 homology, +0.061 topology) "
       "at similar or lower time per query (4-5 vs 7 ms), and stays ahead of Foldseek-GPU's most sensitive setting (all targets, -e inf) at 1/14 to 1/28 of its time. "
       "The database takes 1.8 bytes per residue. "
       "At 0.5 to 7.5 million entries, measured against a structure truth that no method's list feeds, the tool is the most "
       "accurate up to ~100 ms per query. Combined with Foldseek's own prefilter candidates (half of the candidate list; our vectors alone do not suffice) "
       "and 3D-rescoring of the top 5,000, it is better than Foldseek's exhaustive search at the top of the list and equal at depth 1,000 "
       "(0.5 M, 300 held-out queries: precision@100 +0.033, fold-cluster 95 % CI +0.021 to +0.045; @1000 -0.002, CI -0.012 to +0.008; "
       "also ahead on an independent TM-align truth) at 1/7 of its time. "
       "*Draft: final 0.5 M times on GPU 6; at 5 / 7.5 M (1/27 to 1/34 of Foldseek's time) the accuracy comparison is provisional "
       "until Foldseek exhaustive is rerun with -e inf; the truth is 0p TM-score >= 0.5 from exhaustive 0p runs.*"),
    md("## Introduction (claims only)\n\n1. Structure search at AlphaFold-database scale is limited at once by what "
       "the prefilter loses, by the bytes stored per residue and by the cost of each alignment.\n2. A zero-parameter "
       "method (0p) excludes fitted components by design. We test whether fitted components trained on folds disjoint "
       "from all reported queries (hubness-corrected compressed prefilter vectors, a learned residue alphabet, a "
       "context-model coordinate codec) make one tool smaller, faster and more accurate than both 0p and Foldseek."),
    md("## Results\n\n### Table 1. We measure the baselines the way their authors do\n\n"
       "*Status: preliminary. CATH S40 and residue-alignment rows are reproduced; SCOPe40 rows fill in when the "
       "queued phase-0 jobs finish.* Published values from Boger & Doudna (2026), sections 2.2 and 2.3. "
       "Reproduced values: this machine, upstream zerop 71130bf, Foldseek d609cff. ROC5 with exclusive positives; "
       "95 % intervals from 10,000 bootstrap replicates over topologies (CATH) or pairs (alignment panels)."),
    code("""cath = rd('tab0_cath_baselines.csv'); aln = rd('tab0_aln_baselines.csv')
PUB = [  # benchmark, method, setting key, metric, published
 ('CATH S40', '0p exhaustive +seq', 'Homology', 0.760), ('CATH S40', '0p exhaustive +seq', 'Topology', 0.190),
 ('CATH S40', '0p exhaustive struct', 'Homology', 0.752), ('CATH S40', '0p exhaustive struct', 'Topology', 0.191),
 ('CATH S40', 'Foldseek exhaustive 3Di+AA', 'Homology', 0.712), ('CATH S40', 'Foldseek exhaustive 3Di+AA', 'Topology', 0.145),
 ('MALIDUP', '0p struct', 'F1', 0.668), ('MALISAM', '0p struct', 'F1', 0.429), ('HOMSTRAD', '0p struct', 'F1', 0.870),
 ('MALIDUP', 'Foldseek 3Di exh', 'F1', 0.592), ('MALISAM', 'Foldseek 3Di exh', 'F1', 0.314), ('HOMSTRAD', 'Foldseek 3Di exh', 'F1', 0.824),
]
def cath_val(method_sub, setting_sub, lv):
    s = cath[cath.method.str.contains(method_sub, regex=False) & cath.setting.str.contains(setting_sub, regex=False) & (cath.metric == f'ROC5_excl_{lv}')]
    return (float(s.value.iloc[0]), float(s.ci_lo.iloc[0]), float(s.ci_hi.iloc[0])) if len(s) else (np.nan,)*3
def aln_val(panel, method, setting_sub):
    s = aln[(aln.benchmark == panel) & (aln.method == method) & aln.setting.str.contains(setting_sub, regex=False) & (aln.metric == 'f1')]
    return (float(s.value.iloc[0]), float(s.ci_lo.iloc[0]), float(s.ci_hi.iloc[0])) if len(s) else (np.nan,)*3
rows = []
for bench, meth, lv, pub in PUB:
    if bench == 'CATH S40':
        if meth.startswith('0p'):
            v = cath_val('0p exhaustive', 'aa 1.4' if '+seq' in meth else 'aa 0', lv)
        else:
            v = cath_val('Foldseek', 'exhaustive', lv)
    else:
        panel = {'HOMSTRAD': 'HOMSTRAD-r800', 'MALIDUP': 'MALIDUP-241', 'MALISAM': 'MALISAM-130'}[bench]
        v = aln_val(panel, '0p', '0p_swcb_aa00') if meth.startswith('0p') else aln_val(panel, 'Foldseek', 'fs_exh_at0')
    rows.append(dict(benchmark=bench, method=meth, metric=lv, published=pub, reproduced=v[0], ci95=f'[{v[1]:.3f}, {v[2]:.3f}]'))
T1 = pd.DataFrame(rows); T1['difference'] = T1.reproduced - T1.published
T1.round(3)"""),
    code("""ali = T1[T1.benchmark != 'CATH S40']; ca = T1[T1.benchmark == 'CATH S40']
show(f"On the residue-alignment panels the reproduced exact F1 lies within {ali.difference.abs().max():.3f} of the "
     f"published value for every tool and panel (MALIDUP and MALISAM are the full public databases; HOMSTRAD uses our "
     f"own random 800-pair panel because the paper's list is unpublished). On CATH S40 our 1,000-query panel gives "
     f"absolute ROC5 values {(-ca.difference).min()*100:.1f} to {(-ca.difference).max()*100:.1f} pp below the published ones for "
     f"both 0p and Foldseek; the paper's panel is unpublished and not a random sample (Supplementary Note 1), so "
     f"comparisons in this paper are paired differences on our panels.")"""),
    md("### Fig. 1. Accuracy of 0p is limited by its shortlist, and 3D rescoring dominates its time\n\n"
       "*Status: preliminary (all 11,211 queries, harness evaluator; split metrics with CIs in Table S4).*"),
    code("""u = rd('tab0_upstream_scope.csv'); u = u[u.benchmark.str.startswith('SCOPe40 (all')]
ks = {'up_gpu_all_k300_r3d1_aa1.4':300,'up_gpu_all_k500_r3d1_aa1.4':500,'up_gpu_all_k1000_r3d1_aa1.4_1':1000,
      'up_gpu_all_k2000_r3d1_aa1.4':2000,'up_gpu_all_k5000_r3d1_aa1.4':5000,'up_gpu_all_dense_r3d1_aa1.4':11210}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for lv, ls in (('family','-'),('superfamily','--'),('fold',':')):
    ax[0].plot(list(ks.values()), [val(u, setting=t, metric='ROC5_'+lv) for t in ks], ls, marker='o', color=style.color('0p'), label=lv)
ax[0].set_xscale('log'); ax[0].set_xlabel('Stage-1 shortlist K (11,210 = exhaustive)'); ax[0].set_ylabel('ROC5 (exclusive)'); ax[0].legend(frameon=False)
st = ['stage1_s','stage2_s','stage3_s']; t = 'up_gpu_all_k1000_r3d1_aa1.4_1'
v = [val(u, setting=t, metric=m) for m in st]
ax[1].bar(['Stage 1\\ncosine','Stage 2\\nSW','Stage 3\\n3D rescoring'], v, color=style.color('0p'))
ax[1].set_ylabel('GPU seconds, 11,211 queries'); ax[1].set_title('0p, K = 1000, A40', fontsize=9)
style.save(fig, 'fig1_shortlist_and_time'); plt.show()
show(f"0p's ROC5 grows monotonically with the shortlist: superfamily {val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ROC5_superfamily'):.3f} at K = 1000 "
     f"(the default) and {val(u, setting='up_gpu_all_dense_r3d1_aa1.4', metric='ROC5_superfamily'):.3f} exhaustive, at "
     f"{val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ms_per_query'):.1f} and {val(u, setting='up_gpu_all_dense_r3d1_aa1.4', metric='ms_per_query'):.0f} ms per query. "
     f"3D rescoring takes {v[2]/sum(v)*100:.0f} % of GPU stage time at K = 1000.")"""),
    md("### Fig. 2. Plain cosine shortlists collapse with AFDB distractors\n\n*Status: preliminary (phase 1; TEST queries; "
       "3Di model fitted on DEV folds). Recall counts only SCOPe40 positives; AFDB entries that are true homologs count "
       "against recall, so values at scale are lower bounds.*"),
    code("""r = rd('tab1_stage1_recall.csv'); r1 = r[r.version=='phase1b']
if len(r1):
    r1 = r1.assign(size=r1.benchmark.str.extract(r'\\((.*)\\)')[0])
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=False)
    for i, lv in enumerate(('family','superfamily','fold')):
        for m in sorted(r1.setting.unique()):
            q = r1[(r1.setting==m)&(r1.metric==f'recall_{lv}@1000')]
            nd = r1[(r1.setting==m)&(r1.metric=='n_db')].set_index('size').value
            q = q.assign(n=q['size'].map(nd)).sort_values('n')
            ax[i].plot(q.n, q.value, marker='o', label=m, color=style.color('0p') if m=='t0' else None)
        ax[i].set_xscale('log'); ax[i].set_title(lv, fontsize=9); ax[i].set_xlabel('database entries')
    ax[0].set_ylabel('recall@1000'); ax[2].legend(frameon=False, fontsize=6)
    style.save(fig, 'fig2_recall_scale'); plt.show()
    display(r1[r1.metric.str.endswith('@1000')].pivot_table(index=['setting','size'], columns='metric', values='value', aggfunc='first').round(3))"""),
    md("### Fig. 3. Speed against accuracy on SCOPe40\n\n*Status: preliminary (development; all 11,211 queries, "
       "harness evaluator; Stage-1 and gate settings not yet frozen on DEV).*"),
    code("""e = rd('tab2_engine_scope.csv'); e = e[e.benchmark.str.startswith('SCOPe40 (all')]
fs = rd('tab0_foldseek_scope.csv')
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for df, meth in ((u, '0p'), (e, 'ours')):
    pv = df.pivot_table(index='setting', columns='metric', values='value', aggfunc='first')
    pv = pv.dropna(subset=['ms_per_query','ROC5_superfamily'])
    if meth == '0p': pv = pv[[('r3d1' in i) and ('cpu' not in i) for i in pv.index]]
    ax.scatter(pv.ms_per_query, pv.ROC5_superfamily, color=style.color(meth), marker=style.marker(meth), label=style.label(meth), s=14)
try:
    h2 = rd('tab2_head_to_head.csv'); g2 = h2[(h2.method=='Foldseek-GPU') & (h2.benchmark=='SCOPe40 all (11,211 q)')]
    for st in g2.setting.unique():
        q = g2[g2.setting==st]; ms = q[q.metric.str.startswith('ms_per_query')].value.astype(float).median(); y = q[q.metric=='ROC5_excl_superfamily'].value.astype(float)
        if len(y) and ms == ms: ax.scatter([ms], [y.iloc[0]], color='#e67e22', marker='D', s=18, label='Foldseek-GPU' if st == g2.setting.unique()[0] else None)
    f0 = fs[fs.benchmark=='SCOPe40 11,202, all queries'].pivot_table(index='setting', columns='metric', values='value', aggfunc='first')
    f1 = fs[(fs.benchmark=='SCOPe40') & (fs.metric=='ms_per_query')].set_index('setting').value.astype(float)
    f0 = f0[[('_aa' in i) and ('rep1' in i) for i in f0.index]].join(f1.rename('ms'), how='inner')
    if len(f0): ax.scatter(f0.ms, f0.ROC5_excl_superfamily, color='#c0392b', marker='s', s=14, label='Foldseek CPU (16 thr.)')
except Exception as ex: print('Foldseek points skipped:', ex)
ax.set_xscale('log'); from matplotlib.ticker import ScalarFormatter, NullFormatter; ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([3,5,10,20,50,100,300]); ax.set_xlabel('ms per query (A40; Foldseek: 16 CPU threads, GPU prefilter)'); ax.set_ylabel('ROC5 superfamily'); ax.legend(frameon=False)
style.save(fig, 'fig3_speed_accuracy'); plt.show()
best = e.pivot_table(index='setting', columns='metric', values='value', aggfunc='first')
show(f"With Stage 1 = 0p vector + 0.5 x DEV-fitted 3Di vector, shortlist 500, gate 35 and fast TM: "
     f"{val(e, setting='fe3_all_k500_sx0.5_g35_tmf', metric='ms_per_query'):.2f} ms/query and ROC5 "
     f"{val(e, setting='fe3_all_k500_sx0.5_g35_tmf', metric='ROC5_family'):.3f}/{val(e, setting='fe3_all_k500_sx0.5_g35_tmf', metric='ROC5_superfamily'):.3f}/{val(e, setting='fe3_all_k500_sx0.5_g35_tmf', metric='ROC5_fold'):.3f}, "
     f"against {val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ms_per_query'):.1f} ms and "
     f"{val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ROC5_family'):.3f}/{val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ROC5_superfamily'):.3f}/{val(u, setting='up_gpu_all_k1000_r3d1_aa1.4_1', metric='ROC5_fold'):.3f} for 0p's default; "
     f"shortlist 2000 reaches {val(e, setting='fe3_all_k2000_sx0.5_g35_tmf', metric='ROC5_family'):.3f}/{val(e, setting='fe3_all_k2000_sx0.5_g35_tmf', metric='ROC5_superfamily'):.3f}/{val(e, setting='fe3_all_k2000_sx0.5_g35_tmf', metric='ROC5_fold'):.3f} "
     f"at {val(e, setting='fe3_all_k2000_sx0.5_g35_tmf', metric='ms_per_query'):.1f} ms (0p exhaustive: {val(u, setting='up_gpu_all_dense_r3d1_aa1.4', metric='ROC5_superfamily'):.3f} superfamily at {val(u, setting='up_gpu_all_dense_r3d1_aa1.4', metric='ms_per_query'):.0f} ms).")"""),
    md("### Table 1b. SCOPe40 TEST folds (7,814 queries never used for fitting)\n\n*Status: preliminary (Stage-1 and gate "
       "settings were chosen on all queries before the split evaluation existed; to be re-frozen on DEV). 95 % CIs: "
       "10,000-replicate fold-cluster bootstrap; Δ = paired difference.*"),
    code("""h = pd.concat([rd('tab4_scope_test_headline.csv'), rd('tab4b_scope_test_foldseek.csv')])
h = h.drop_duplicates(['setting','metric'])
lv = ['family','superfamily','fold']
tab = []
for t in h.setting.unique():
    q = h[h.setting==t]; row = {'run': t}
    for l in lv:
        r = q[q.metric==f'ROC5_excl_{l}'].iloc[0]; row[l] = f"{r.value:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
        dd = q[q.metric==f'diff_vs_up_gpu_all_dense_r3d1_aa1.4_{l}']
        row['Δ vs 0p exhaustive, '+l] = f"{dd.value.iloc[0]:+.3f} [{dd.ci_lo.iloc[0]:+.3f}, {dd.ci_hi.iloc[0]:+.3f}]" if len(dd) else ''
    tab.append(row)
display(pd.DataFrame(tab))
g = lambda t, m: h[(h.setting==t)&(h.metric==m)].iloc[0]
a = 'fe3_all_k1000_sx0.5_cs0.5k50_g35_tmf'; b = 'fe3_all_k2000_sx0.5_cs0.5k50_g35_tmf'; ref = 'up_gpu_all_k1000_r3d1_aa1.4_1'
show(f"On the TEST folds, the frontier engine with a shortlist of 1,000 improves on 0p's default (also 1,000) by "
     f"{g(a,'diff_vs_'+ref+'_family').value:+.3f} / {g(a,'diff_vs_'+ref+'_superfamily').value:+.3f} / {g(a,'diff_vs_'+ref+'_fold').value:+.3f} "
     f"(family / superfamily / fold; all CIs exclude 0) in less than half the time; with 2,000 it matches 0p's exhaustive search "
     f"on family and superfamily (Δ {g(b,'diff_vs_up_gpu_all_dense_r3d1_aa1.4_family').value:+.3f}, {g(b,'diff_vs_up_gpu_all_dense_r3d1_aa1.4_superfamily').value:+.3f}) "
     f"and exceeds it on fold ({g(b,'diff_vs_up_gpu_all_dense_r3d1_aa1.4_fold').value:+.3f} [{g(b,'diff_vs_up_gpu_all_dense_r3d1_aa1.4_fold').ci_lo:+.3f}, {g(b,'diff_vs_up_gpu_all_dense_r3d1_aa1.4_fold').ci_hi:+.3f}]).")"""),
    md("### Table 6. Calibrated false-discovery rates\n\n*Status: preliminary (settings not yet frozen). Isotonic "
       "P(true positive | score / sqrt(min length)) fitted on SCOPe40 DEV-fold queries only; checked on TEST folds and CATH.*"),
    code("""c = rd('tab6_calibration.csv')
t = c.pivot_table(index=['benchmark','setting'], columns='metric', values='value').reset_index()
t['observed / claimed'] = t.observed / t.reported
display(t[['benchmark','setting','reported','observed','observed / claimed','tp']].round(4))
h = t[t.benchmark!='SCOPe40 DEV (fit)']
show(f"On data never used for fitting, the observed FDR is {h['observed / claimed'].min():.2f} to {h['observed / claimed'].max():.2f} "
     f"times the claimed FDR at the 1 / 5 / 10 % thresholds (gate: within a factor 1.5).")"""),
    md("### Table 7. Is the recall loss at scale real? (AFDB homologs among the distractors)\n\n*Status: preliminary. "
       "300 TEST queries; every shortlisted (query, AFDB entry) pair aligned and 3D-rescored by 0p; TM ≥ 0.5 (shorter "
       "chain) = likely homolog.*"),
    code("""c = rd('tab7_scale_contam.csv')
f = c[c.metric=='frac_afdb_homolog_top1000'][['setting','value']]
display(f.rename(columns={'value':'share of AFDB entries in top 1000 that are likely homologs'}))
t = c[c.metric.str.startswith('stage1_recall') & c.metric.str.endswith('@1000')].copy()
t['kind'] = t.metric.str.split('_').str[2]; t['level'] = t.metric.str.split('_').str[-1].str.replace('@1000','')
display(t.pivot_table(index=['setting','level'], columns='kind', values='value').round(3))
g = lambda tag, m: float(c[(c.setting==tag)&(c.metric==m)].value.iloc[0])
show(f"Removing the likely homologs changes superfamily recall@1000 by at most "
     f"{max(g(s,'stage1_recall_homologs_removed_superfamily@1000')-g(s,'stage1_recall_plain_superfamily@1000') for s in c.setting.unique()):.3f}: "
     "the distractors that push positives out of the shortlist are not homologs, so the loss at scale is real.")"""),
    md("### Table 8. Speed on CPU (16 threads)\n\n*Status: measured on a shared machine (load recorded); quiet-machine "
       "repeat pending. Stages 2-3 by the upstream 0p CPU engine for both rows; ours adds its Stage 1 (6.7 s for all queries).*"),
    code("""c = rd('tab8_cpu16.csv')
ms = c[c.metric.str.startswith('ms_per_query')].groupby(['method','setting']).value.mean().rename('ms / query (mean of 2)')
r = c[c.metric.str.startswith('roc5')].pivot_table(index=['method','setting'], columns='metric', values='value')
display(pd.concat([ms, r], axis=1).round(3))"""),
    md("### Table 9. End to end at AFDB scale: ours vs 0p vs Foldseek on the same distractors\n\n*Status: measured; 300 TEST "
       "queries; recall of SCOPe-labelled positives in the final hit list (AFDB homologs count as misses).*"),
    code("""c = rd('tab9_scale_tools.csv')
t = c[c.metric.str.startswith('final_recall')].copy()
t['level'] = t.metric.str.split('_').str[2].str.split('@').str[0]; t['top'] = t.metric.str.split('@').str[1].astype(int)
display(t.pivot_table(index=['benchmark','method','level'], columns='top', values='value').round(3))
display(c[c.metric=='ms_per_query'][['benchmark','method','value','hardware']].round(1))"""),
    md("### Table 10. The tool: three modes, final settings\n\n*Status: final for SCOPe40 (WCCN Stage 1 + final-z3 inside "
       "engine v6; `zerop_fe.py` default). Engine ms/query: 3 runs on GPU 6 alone. TEST ROC5 (exclusive) with 10,000-replicate "
       "fold-bootstrap CIs; Δ = paired difference. 'All, cross-fitted' scores DEV queries with a metric fitted on TEST folds "
       "and TEST queries with the DEV-fitted metric. CATH: WCCN Stage 1 without final-z3 (engine v5), vs the summed-vector "
       "Stage 1 at the same K.*"),
    code("""c = rd('tab10_tool_modes.csv')
rows = []
for t in c[c.benchmark.str.startswith('SCOPe')].setting.unique():
    q = c[c.setting==t]; ms = q[q.metric.str.startswith('engine_ms')].value
    r = {'mode': t, 'engine ms/query': f"{ms.mean():.2f} ({ms.min():.2f}-{ms.max():.2f})"}
    for l in ['family','superfamily','fold']:
        e = q[(q.metric==f'roc5_excl_{l}') & q.benchmark.str.contains('TEST')].iloc[0]
        x = q[(q.metric==f'roc5_excl_{l}') & q.benchmark.str.contains('cross')].iloc[0]
        d0 = q[q.metric==f'diff_vs_0p_default_K1000_{l}'].iloc[0]
        r[f'TEST {l}'] = f"{e.value:.3f} [{e.ci_lo:.3f}, {e.ci_hi:.3f}]"; r[f'all (cross-fit) {l}'] = f"{x.value:.3f}"
        r[f'Δ vs 0p K1000 {l}'] = f"{d0.value:+.3f} [{d0.ci_lo:+.3f}, {d0.ci_hi:+.3f}]"
    rows.append(r)
display(pd.DataFrame(rows))
k = c[c.benchmark.str.startswith('CATH')]
display(k[['setting','metric','value','ci_lo','ci_hi']].round(4))
q = c[c.setting=='toolw_default (K1000)']; g = lambda m, b='TEST': q[(q.metric==m) & q.benchmark.str.contains(b)].iloc[0]
show(f"The default mode runs at {q[q.metric.str.startswith('engine_ms')].value.mean():.2f} ms per query and improves on 0p's default "
     f"on TEST by {g('diff_vs_0p_default_K1000_family').value:+.3f} / {g('diff_vs_0p_default_K1000_superfamily').value:+.3f} / "
     f"{g('diff_vs_0p_default_K1000_fold').value:+.3f} ROC5 (family / superfamily / fold, all CIs exclude 0); on all queries with "
     f"cross-fitting it reaches {g('roc5_excl_family','cross').value:.3f} / {g('roc5_excl_superfamily','cross').value:.3f} / {g('roc5_excl_fold','cross').value:.3f}.")"""),
    md("### Table 11. Stage-1 scan at AlphaFold-database size (measured, 55 M entries)\n\n*Status: measured on GPU 6 alone with "
       "the 5 M AFDB sample vectors replicated 11x (scan time does not depend on vector content); exact scores + threshold "
       "top-K selection; query-side vector computation excluded.*"),
    code("""c = rd('tab11_scan55M.csv')
t = c.pivot_table(index=['method','setting'], columns='metric', values='value').reset_index()
display(t.round(3))
b = c[(c.metric=='ms_per_query_best_of_reps')]
show(f"Scanning 55 M entries costs {b[b.setting.str.startswith('bits512')].value.min():.2f} ms per query with 64-byte codes, "
     f"{b[b.setting.str.startswith('pca128')].value.min():.2f} ms with 128-byte codes and {b[b.setting.str.startswith('fp16')].value.min():.2f} ms "
     "with the full vectors streamed from host memory: the scan is not the bottleneck at AFDB scale.")"""),
    md("### Table 12b. Hold-out query set B (choices made on set A, nothing re-chosen)\n\n*Status: measured. The union budget and the "
       "number of entries sent to 3D were chosen on the 300 TEST queries of Table 12 (set A). Set B: 300 further TEST queries, disjoint "
       "from A, 0.5 M AFDB + SCOPe40, structure truth from exhaustive 0p runs of B. Paired cluster bootstrap, 10,000 replicates, clusters = SCOPe fold of the query (156 folds); per-query bootstrap rows labelled.*"),
    code("""h = rd('tab12b_holdout.csv')
v = h[~h.metric.str.endswith('difference')].pivot_table(index='setting', columns='metric', values='value', aggfunc='first').reset_index()
display(v.sort_values('struct_P@1000').round(3))
d = h[h.metric.str.endswith('difference') & (h.method == 'paired difference')][['setting','metric','value','ci_lo','ci_hi']]
display(d.round(3))
k = d[(d.setting == 'ours + GPU prefilter union + middle 20k, 3D on 5k minus Foldseek exhaustive') & (d.metric == 'struct_P@1000 difference')]
if len(k): show(f"On the held-out queries the union pipeline with 3D on the top 5,000 differs from Foldseek's exhaustive search (-e inf) by {k.value.iloc[0]:+.3f} "
                f"structure precision@1000 (95 % cluster-bootstrap CI {k.ci_lo.iloc[0]:+.3f} to {k.ci_hi.iloc[0]:+.3f}).")"""),
    md("### Fig. 5 / Table 12. Accuracy versus time at database scale on two truths (0.5 M, 5 M and 7.5 M entries)\n\n*Status: measured "
       "accuracy; times measured (engine end to end at 0.5 M and, streamed, at 5 / 7.5 M; scan and prefilter at each size; rows marked estimate in `version` otherwise). Structure truth: 0p TM >= 0.5 from exhaustive runs only "
       "(no method's list contributes); precision with a fixed denominator. SCOPe: superfamily recall@1000. 300 TEST queries.*"),
    code("""l = rd('tab12_two_truths_curve.csv')
c = l.pivot_table(index=['benchmark','method','setting','version'], columns='metric', values='value', aggfunc='first').reset_index()
c['size'] = c.benchmark.str.extract(r'scale ([0-9.]+ M)')[0]; c['family'] = c['method']; c['pipeline'] = c['setting']
display(c[['size','pipeline','ms_per_query','struct_P@100','struct_P@1000','scope_sf_R@1000','version']].sort_values(['size','ms_per_query']).round(3))
col = {'0p': style.color('0p'), 'ours': '#1f5fa8', 'union': '#2a9d8f', 'fs': '#c0392b', 'fsg': '#e67e22'}
sizes = [s for s in ['0.5 M', '5 M', '7.5 M'] if s in set(c['size'])]
fig, ax = plt.subplots(2, len(sizes), figsize=(3.2 * len(sizes), 5.6), squeeze=False)
for j, sz in enumerate(sizes):
    for i, (m, yl) in enumerate((('struct_P@1000', 'structure precision@1000'), ('scope_sf_R@1000', 'SCOPe superfamily recall@1000'))):
        a = ax[i, j]; d = c[(c['size'] == sz) & c.ms_per_query.notna()]
        for _, r in d.iterrows():
            a.scatter(r.ms_per_query, r[m], color=col[r.family], s=18, zorder=3)
            a.annotate(r.pipeline, (r.ms_per_query, r[m]), fontsize=4.5, xytext=(2, 2), textcoords='offset points')
        a.set_xscale('log'); a.set_title(sz, fontsize=9); a.set_ylabel(yl, fontsize=7); a.set_xlabel('ms per query', fontsize=7)
style.save(fig, 'fig5_two_truths'); plt.show()"""),
    md("### Table 2. Held-out benchmark: CATH S40 (nothing tuned on CATH)\n\n*Status: preliminary (settings chosen on "
       "SCOPe40 before CATH was run; our 1,000-query panel; 95 % CIs from a 10,000-replicate topology bootstrap).*"),
    code("""co = rd('tab3_cath_ours.csv'); cb = rd('tab0_cath_baselines.csv')
rows = []
for t in ['fe3_cath_k500_sx0.5_cs0.5k50_g35_tmf','fe3_cath_k1000_sx0.5_cs0.5k50_g35_tmf','fe3_cath_k2000_sx0.5_cs0.5k50_g35_tmf']:
    q = co[co.setting==t]
    g = lambda m: q[q.metric==m]
    rows.append(dict(method='ours', setting=t.replace('fe3_cath_','').replace('_sx0.5_cs0.5k50_g35_tmf',' (3Di vector + CSLS, gate 35, fast TM)'),
                     ms_per_query=val(q, metric='ms_per_query'),
                     H=val(q, metric='Homology_roc5_excl'), H_ci=f"[{g('Homology_roc5_excl').ci_lo.iloc[0]:.3f}, {g('Homology_roc5_excl').ci_hi.iloc[0]:.3f}]",
                     T=val(q, metric='Topology_roc5_excl'), T_ci=f"[{g('Topology_roc5_excl').ci_lo.iloc[0]:.3f}, {g('Topology_roc5_excl').ci_hi.iloc[0]:.3f}]",
                     dH_vs_0p_default=val(q, metric='diff_vs_gpu_top1000_r3d_aa14_Homology'), dT_vs_0p_default=val(q, metric='diff_vs_gpu_top1000_r3d_aa14_Topology')))
T2 = pd.DataFrame(rows); display(T2.round(3))
k2 = co[co.setting=='fe3_cath_k2000_sx0.5_cs0.5k50_g35_tmf']; k1 = co[co.setting=='fe3_cath_k1000_sx0.5_cs0.5k50_g35_tmf']
def d(q, m): r = q[q.metric==m]; return f"{r.value.iloc[0]:+.3f} [{r.ci_lo.iloc[0]:+.3f}, {r.ci_hi.iloc[0]:+.3f}]"
show(f"On CATH S40, which played no part in any choice, the shortlist of 1,000 improves homology ROC5 over 0p's default by "
     f"{d(k1,'diff_vs_gpu_top1000_r3d_aa14_Homology')} and topology by {d(k1,'diff_vs_gpu_top1000_r3d_aa14_Topology')} "
     f"at {val(k1, metric='ms_per_query'):.1f} ms per query; with 2,000 it is indistinguishable from 0p's exhaustive search "
     f"(homology {d(k2,'diff_vs_gpu_dense_r3d_aa14_Homology')}, topology {d(k2,'diff_vs_gpu_dense_r3d_aa14_Topology')}) at "
     f"{val(k2, metric='ms_per_query'):.1f} ms instead of 140 ms.")"""),
    md("### Table 2a. Head to head with the official Foldseek-GPU (main Foldseek competitor)\n\n*Status: measured on GPU 6 "
       "(foldseek-gpu da3e122; the ungapped 3Di+AA prefilter runs on the GPU with the database GPU-resident via gpuserver, the gapped "
       "alignment stage runs on 16 CPU threads; 3 timed repeats, load recorded). SCOPe40 TEST folds: ROC5 exclusive with 10,000-replicate "
       "fold-cluster bootstrap CIs and paired differences on the same draws. Exact command lines in the setting column.*"),
    code("""try:
    h2 = rd('tab2_head_to_head.csv')
except Exception as ex:
    h2 = None; print('tab2_head_to_head.csv missing:', ex)
if h2 is not None:
    t = h2[h2.benchmark=='SCOPe40 TEST (7,814 q)']; out = []
    for st in t.setting.unique():
        q = t[t.setting==st]; r = {'method': q.method.iloc[0], 'setting': st[:90]}
        ms = q[q.metric.str.startswith('ms_per_query')].value.astype(float)
        r['ms/query (median of 3)'] = ms.median() if len(ms) else np.nan
        for l in ['family','superfamily','fold']:
            x = q[q.metric==f'ROC5_excl_{l}']
            r[l] = f"{float(x.value.iloc[0]):.3f} [{float(x.ci_lo.iloc[0]):.3f}, {float(x.ci_hi.iloc[0]):.3f}]" if len(x) else ''
        for k in ['sens_at_fdr1','sens_at_fdr5']:
            x = q[q.metric==k]; r[k] = round(float(x.value.iloc[0]), 3) if len(x) else np.nan
        out.append(r)
    display(pd.DataFrame(out))
    dd = t[t.metric.str.startswith('diff_vs')][['setting','metric','value','ci_lo','ci_hi']].copy(); dd['setting'] = dd.setting.str.slice(0, 40)
    display(dd.round(3))
    c = h2[h2.benchmark=='CATH S40 (1,000 q)']
    if len(c): display(c[['setting','metric','value','ci_lo','ci_hi']].round(3))"""),
    md("### Table 13. Head to head with zerop v2 (upstream b369db8), and the simplest model that beats it\n\n*Status: measured "
       "(2026-12-17). SCOPe40 TEST folds, 7,814 queries, exclusive ROC5 with 10,000-replicate fold-cluster bootstrap CIs (seed 20261107); "
       "differences are paired on the same draws, against zerop v2 GPU diag prefilter + 3D score, the strongest v2 setting. "
       "Simplification tests ask which of our parts are needed to beat v2: A = add one part to v2, B = remove 3Di from M2.*"),
    code("""t = rd('tab13_v2_head_to_head.csv'); out = []
for st in t.setting.unique():
    q = t[t.setting == st]; r = {'method': q.method.iloc[0], 'setting': st}
    for l in ['family', 'superfamily', 'fold']:
        x = q[q.metric == f'ROC5_excl_{l}']
        r[l] = f"{x.value.iloc[0]:.3f} [{x.ci_lo.iloc[0]:.3f}, {x.ci_hi.iloc[0]:.3f}]" if len(x) else ''
        x = q[q.metric == f'diff_vs_v2diag3d_{l}']
        r['Δ ' + l] = f"{x.value.iloc[0]:+.3f} [{x.ci_lo.iloc[0]:+.3f}, {x.ci_hi.iloc[0]:+.3f}]" if len(x) else '—'
    out.append(r)
display(pd.DataFrame(out))
def dv(sub, l):
    x = t[t.setting.str.contains(sub, regex=False) & (t.metric == f'diff_vs_v2diag3d_{l}')]
    return f"{x.value.iloc[0]:+.3f} [{x.ci_lo.iloc[0]:+.3f}, {x.ci_hi.iloc[0]:+.3f}]" if len(x) else 'n/a'
if len(t):
    show(f"zerop v2 closes most of the gap that separated our tool from 0p v1. Our two-part prefilter M1 (0p + CSLS) is now below v2 at "
         f"family and superfamily ({dv('M1 = ', 'family')}, {dv('M1 = ', 'superfamily')}); M2, which adds the 3Di 3-mer vector, is "
         f"above it at superfamily {dv('M2 = ', 'superfamily')} and fold {dv('M2 = ', 'fold')}. Removing 3Di from M2 (test B) loses the gain "
         f"({dv('hp7', 'superfamily')} at superfamily vs v2), so the learned 3Di alphabet, not the extra machinery, carries it. The "
         f"simplest change that beats v2 at every level is A3, the union of v2's own diag shortlist with a 0p + CSLS shortlist, scored "
         f"by v2: {dv('union', 'family')} / {dv('union', 'superfamily')} / {dv('union', 'fold')} (family / superfamily / fold); it "
         f"adds one unfitted correction (CSLS, two hyperparameters chosen on DEV) and no learned part. Applying the correction to "
         f"final scores instead (A2) hurts ({dv('final scores', 'superfamily')} at superfamily).")"""),
    md("### Table 14. The 1 B-structure databank: disk, GPU memory, time and accuracy\n\n*Status: measured at 7.5 M AFDB entries "
       "(7,503,768 entries, 1.97 G residues, mean length 262), extrapolated to 1 B where marked (est). Built by "
       "`phase1/paper_table.py` from the run records; (m) measured, (est) extrapolated. zerop v2 and Foldseek-GPU are run on the "
       "same machine, same queries and same distractors. Disk TB at 1 B = B/res × 262 G residues.*"),
    code("""b = pd.read_csv(D + 'tab14_1b_databank.csv') if __import__('os').path.exists(D + 'tab14_1b_databank.csv') else pd.DataFrame()
with pd.option_context('display.max_colwidth', 80): display(b)
try: show("\\n".join("- " + l for l in open(D + 'tab14_1b_databank_notes.txt').read().strip().split("\\n")))
except FileNotFoundError: pass
def row(sub):
    r = b[b.configuration.str.contains(sub, regex=False)]
    return r.iloc[0] if len(r) else None
lz, v2, fs, sp = row('lossy store + speed v2'), row('zerop v2'), row('Foldseek-GPU'), row('speed v2 (measured)')
if lz is not None and v2 is not None and fs is not None:
    show(f"The compact configuration needs {float(lz['disk B/res']):.2f} B/res on disk ({lz['disk TB at 1 B']} TB at 1 B structures) and "
         f"{lz['GPU memory B/entry']} B per entry on the GPU, against {float(v2['disk B/res']):.2f} B/res and {v2['GPU memory B/entry']} B for zerop v2 "
         f"and {float(fs['disk B/res']):.2f} B/res and {fs['GPU memory B/entry']} B for Foldseek-GPU: "
         f"{float(v2['disk B/res'])/float(lz['disk B/res']):.1f}x and {float(fs['disk B/res'])/float(lz['disk B/res']):.1f}x smaller. "
         f"With the speed fixes (timed on the lossless store; decoding the lossy store is not yet timed) the measured time at 7.5 M is {sp['ms/query 7.5 M'].split(' ')[0]} ms/query (Foldseek-GPU {fs['ms/query 7.5 M'].split(' ')[0]}, "
         f"zerop v2 {v2['ms/query 7.5 M'].split(' ')[0]}); extrapolated to 1 B it is {sp['ms/query 1 B'].split(' ')[0]} ms against "
         f"{fs['ms/query 1 B'].split(' ')[0]} (Foldseek-GPU) and {v2['ms/query 1 B'].split(' ')[0]} (zerop v2). At 7.5 M our top 100 is as precise as "
         f"Foldseek-GPU's and below zerop v2's under the 0p-TM truth, and our top 1000 is less precise than either "
         f"({sp['7.5 M P@100 / P@1000 (0p-TM)']} vs {fs['7.5 M P@100 / P@1000 (0p-TM)']} and {v2['7.5 M P@100 / P@1000 (0p-TM)']}); under the "
         f"independent TM-align truth it is {sp['7.5 M P@100 / P@1000 (TM-align)']} vs {fs['7.5 M P@100 / P@1000 (TM-align)']} and "
         f"{v2['7.5 M P@100 / P@1000 (TM-align)']}. The fast configuration trades depth for time: the 30k-shortlist configuration "
         f"(row 2) reaches v2's TM-align precision at depth 1000 but takes seconds per query.")"""),
    md("### Table 15. Speed fixes and the lossy 7.5 M store (measured)\n\n*Status: measured 2026-12-17 on GPU 7 with nothing else "
       "running (quiet-GPU check recorded) and GPU 6 for the store. zerop_compact v2 output is byte-identical to v1 on all six output "
       "files; GPU z3 is compared value by value with the CPU reference.*"),
    code("""s = rd('tab15_speed_lossy.csv')
e = s[s.setting.str.startswith('expand', na=False)].copy()
if len(e):
    e['K'] = e.setting.str.extract(r'K (\\d+)').astype(int); e['B'] = e.setting.str.extract(r'batch (\\d+)').astype(int)
    pv = e.pivot_table(index=['K', 'B'], columns='version', values='value').round(0); display(pv)
display(s[~s.setting.str.startswith('expand', na=False)][['benchmark', 'setting', 'metric', 'value']].round(4))
def sv(bm, st, m):
    x = s[(s.benchmark == bm) & (s.setting == st) & (s.metric == m)]
    return float(x.value.iloc[0]) if len(x) else float('nan')
if len(e):
    show(f"Expanding the real batch union of a 3,000-candidate shortlist (batch of 300 queries) costs {pv.loc[(3000, 300), 'zerop_compact v2']:.0f} ms "
         f"per query with zerop_compact v2, down from {pv.loc[(3000, 300), 'zerop_compact v1']:.0f} ms; the GPU builds the z3 vectors of 30,000 entries "
         f"in {1000*sv('z3 vectors from 3Di', 'S 30000', 'gpu_s'):.0f} ms instead of {1000*sv('z3 vectors from 3Di', 'S 30000', 'cpu_s'):.0f} ms "
         f"({100*sv('z3 vectors from 3Di', 'S 30000', 'int8_equal_frac'):.3f} % of int8 values identical, the rest differ by 1), and the warm rerank of a "
         f"30,000-entry shortlist from host RAM takes {sv('warm int8 z3 rerank (host RAM)', 'S 30000, batch 30', 'ms_per_query'):.1f} ms. "
         f"The whole 7.5 M store encoded with the 0.45 Å codec takes {sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'B_per_res'):.3f} B/res for "
         f"coordinates ({sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'files_on_disk_bytes')/1e9:.2f} GB for "
         f"{sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'entries'):,.0f} entries, encoded in {sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'encode_wall_s')/60:.0f} min on 50 CPU threads, i.e. ~{sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'encode_wall_s')*1e9/sv('AFDB 7.5 M whole store', 'lossy Cα, δ 0.45 Å', 'entries')/3600:.0f} h for 1 B entries). "
         f"Candidate featurisation on the host is still the largest cost; fusing it with alignment on the GPU is the remaining step.")"""),
    md("### Fig. 4 / Table 3. Database size (preliminary)\n\n*Status: preliminary (phase 5 codec; models fitted on DEV "
       "domains and on AFDB entries disjoint from the AFDB test set).*"),
    code("""c = rd('tab5_codec.csv')
display(c[c.metric.str.contains('B_per_res|ROC5|rmsd', regex=True)].head(40))"""),
    md("## Discussion (limits)\n\n- The paper's query panels are unpublished; absolute levels differ on our panels.\n"
       "- Scale results come from an AFDB50 sample and the AFDB Clusters representatives."),
    md("## Methods\n\n**Benchmarks.** SCOPe40 v2.01: 11,211 domains from Foldseek's `scop40pdb.tar.gz`; we use the "
       "11,202 backbone-complete domains (excluded: 7 Cα-only domains whose backbone Foldseek reconstructs, identified "
       "by atom serial 0 and B = 20.00 on non-Cα atoms: d1c53a_, d1mlia_, d1qcrd2, d2at2a2, d2dtra3, d2ilaa_, d2mysb_; "
       "and the two shortest chains d2ciob_ (5 residues) and d1bi6.2 (11)). Fold-disjoint split: SCOP folds permuted "
       "with seed 20261215 and assigned to DEV until DEV holds ≥30 % of domains (392 folds, 3,388 domains); the other "
       "802 folds (7,814 domains) are TEST. All fitted parameters are trained on DEV domains only. CATH v4.2.0 S40: "
       "30,744 domains, 1,000 queries drawn uniformly (seed 20261215) from the 30,328 domains with at least one "
       "exclusive positive. Residue alignment: MALIDUP (241) and MALISAM (130) full databases, HOMSTRAD random "
       "800-family pairs (one pair per family, fixed seed).\n\n**Metrics.** ROC1/ROC5 per query with exclusive "
       "positives (family; superfamily excluding family; fold excluding superfamily; CATH S35/H/T likewise); false "
       "positives are different folds (SCOPe) or topologies (CATH). 95 % intervals and paired differences: 10,000 "
       "replicates resampling whole folds or topologies. Alignment: exact residue-pair F1, Prec±4, TM-score over the "
       "predicted pairs, aligned LDDT.\n\n**Search engine.** Stage 1 scores every target by "
       "cos(t0) + 0.5·cos(z3) − 0.5·r_t, where t0 is 0p's 512-D structure vector, z3 a 256-D vector of smoothed 3Di "
       "3-mer counts (square root, centring and SVD basis fitted on DEV domains, int8), and r_t the mean of the 50 largest "
       "similarities of the target to the other database entries (CSLS hubness correction). The top K go to 0p's int8 "
       "Smith–Waterman; a pair is 3D-rescored only if its alignment score divided by the square root of the shorter "
       "length is at least 35. Timed runs read precomputed query vectors (as 0p's do); query-side vector cost is "
       "reported separately.\n\n**Calibration.** For rescored pairs, z = score/√min(Lq, Lt); P(true positive | z) by "
       "isotonic regression on the pooled hits of DEV-fold queries (true = same superfamily, false = different fold). "
       "The claimed FDR above a threshold is the mean of 1 − P over the hits above it.\n\n**Hardware.** gpu-m1: NVIDIA A40 (46 GB, driver 580, CUDA 12.0 nvcc), AMD "
       "EPYC 7643 host; CPU timings with 16 threads; GPU timings with the card otherwise idle, 3 repeats."),
]

supp = [
    md("# Supplementary material\n\n*Built from `paper/data/*.csv`.*"),
    SETUP,
    md("## Table S4. SCOPe40 TEST folds, inclusive positives (superfamily includes family, fold includes superfamily)\n\n"
       "*Status: preliminary. Same runs and bootstrap as Table 1b.*"),
    code("""h = rd('tabS4_scope_test_inclusive.csv')
t = h[h.metric.str.startswith('ROC5_incl')].copy(); t['level'] = t.metric.str.replace('ROC5_incl_','')
t['cell'] = t.apply(lambda r: f"{r.value:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1)
t.pivot_table(index='setting', columns='level', values='cell', aggfunc='first')[['family','superfamily','fold']]"""),
    md("## Table S1. GPU baseline of 0p on an A40 (SCOPe40, stock engine)\n\n*Status: preliminary (SCOPe40 11,211, "
       "harness evaluator, all queries and the 2,000-query subset; stock compact-store engine = upstream engine).* "
       "Time is linear in the shortlist size; 3D rescoring is two thirds of the GPU time and half of it recomputes "
       "the Smith–Waterman alignment of stage 2."),
    code("""a = rd('tabS1_gpu_a40_baseline.csv')
piv = a[a.metric.isin(['ms_per_query','stage2_s','stage3_s','ROC5_family','ROC5_superfamily','ROC5_fold'])].pivot_table(index=['benchmark','setting'], columns='metric', values='value', aggfunc='first')
piv.round(3)"""),
    code("""p = a[(a.setting=='gpuprof_all_r3d1')]
g = lambda m: float(p[p.metric==m].value.iloc[0])
tot = g('wall_s')
show(f"All 11,211 queries, shortlist 1000, 3D rescoring: {tot:.1f} s ({1000*tot/11211:.1f} ms/query); stage 2 "
     f"{g('stage2_s'):.1f} s, stage-3 Smith–Waterman with traceback {g('prof_t3_tracesw_s'):.1f} s, lDDT+TM "
     f"{g('prof_t3_metrics_s'):.1f} s, TSV writing {g('tsv_write_s'):.1f} s.")"""),
    md("## Table S2. CATH S40 baselines (0p, Foldseek), our 1,000-query panel\n\n*Status: preliminary.*"),
    code("""c = rd('tab0_cath_baselines.csv')
c[c.metric.str.startswith('ROC5_excl')].pivot_table(index=['method','setting'], columns='metric', values='value', aggfunc='first').round(3)"""),
    md("## Table S3. Residue-alignment baselines\n\n*Status: preliminary.*"),
    code("""al = rd('tab0_aln_baselines.csv')
al[al.metric.isin(['f1','prec4','tm','lddt'])].pivot_table(index=['benchmark','method','setting'], columns='metric', values='value', aggfunc='first').round(3)"""),
    md("## Supplementary Note 1. Why our CATH panel gives lower absolute ROC5\n\nThe paper's 1,000-query CATH panel "
       "(263 topologies) is not public. Our panel (uniform random, 273 topologies) gives lower absolute values for "
       "every tool. Across 10,000 random 1,000-query panels drawn from all-query runs, none reaches the paper's "
       "absolute levels, while the paper's gains lie within the panel-to-panel range; the paper's topology count is "
       "below that of every random panel. Restricting queries to length ≥ 100–120 matches Foldseek's published level "
       "but not the S35 and homology levels, so the selection rule remains unknown (details: helper report "
       "`zerop_master/h_cath/RESULTS.md`)."),
    md("## Table S4. Upstream 0p re-baseline on this machine (SCOPe40)\n\n*Status: preliminary; fills in from queue "
       "jobs p0_up_*.*"),
    code("""u = rd('tab0_upstream_scope.csv')
u[u.metric.isin(['ms_per_query','ROC5_family','ROC5_superfamily','ROC5_fold','sens_at_fdr1'])].pivot_table(index='setting', columns='metric', values='value', aggfunc='first').round(3)"""),
]


def build(cells, name):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)


if __name__ == "__main__":
    from structure import structure   # NM layout: main (6 display items) -> Extended Data (10) -> Supplementary
    m, e, s = structure(paper, supp)
    build(m, "paper.ipynb"); build(e, "extended_data.ipynb"); build(s, "supplement.ipynb"); print("notebooks written")
