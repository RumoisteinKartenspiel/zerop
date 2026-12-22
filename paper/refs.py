"""Citations: [@key] or [@key1,key2] in any cell becomes superscript numbers, in order of first use; the list is built from refs.json (Crossref records,
fetch_refs.py). Main text and Supplementary Information have separate lists. An unknown key or an uncited list entry stops the build."""
import json, os, re
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs.json")))
J = {"Nucleic Acids Research": "Nucleic Acids Res.", "Nature Biotechnology": "Nat. Biotechnol.", "Nature Methods": "Nat. Methods", "Molecular Systems Biology": "Mol. Syst. Biol.", "Journal of Molecular Biology": "J. Mol. Biol.",
     "Protein Science": "Protein Sci.", "Proteins: Structure, Function, and Bioinformatics": "Proteins", "PLoS Computational Biology": "PLoS Comput. Biol.", "Computational and Structural Biotechnology Journal": "Comput. Struct. Biotechnol. J.",
     "Scientific Reports": "Sci. Rep.", "Nature Communications": "Nat. Commun.", "Proceedings of the National Academy of Sciences": "Proc. Natl Acad. Sci. USA", "Algorithms for Molecular Biology": "Algorithms Mol. Biol.",
     "IEEE Transactions on Pattern Analysis and Machine Intelligence": "IEEE Trans. Pattern Anal. Mach. Intell.", "Genome Biology": "Genome Biol.", "Molecular Biology and Evolution": "Mol. Biol. Evol."}
def ini(g): return " ".join("-".join(p[0].upper() + "." for p in w.split("-") if p) for w in g.replace(".", ". ").split())
def fmt(r):
    a = [(f"{f}, {ini(g)}" if g else f) for f, g in r["authors"]]
    who = a[0] + " et al." if len(a) > 5 else (a[0] if len(a) == 1 else ", ".join(a[:-1]) + " & " + a[-1]); who = who if who.endswith(".") else who + "."
    t = r["title"].rstrip("."); j = J.get(r["journal"], r["journal"]); doi = f"https://doi.org/{r['doi']}"
    if r["type"] == "posted-content": return f"{who} {t}. Preprint at {doi} ({r['year']})."
    v = f" **{r['volume']}**, {(r['pages'] or '').replace('-', '–')}" if r["volume"] else ""
    return f"{who} {t}. *{j}*{v} ({r['year']}). {doi}"
def number(cells, title="## References"):
    order = []
    def sub(m):
        n = []
        for k in m[1].split(","):
            k = k.strip()
            if k not in R: raise KeyError("no reference " + k)
            if k not in order: order.append(k)
            n.append(order.index(k) + 1)
        n = sorted(n); out, i = [], 0
        while i < len(n):
            j = i
            while j + 1 < len(n) and n[j + 1] == n[j] + 1: j += 1
            out.append(f"{n[i]}–{n[j]}" if j - i > 1 else ",".join(map(str, n[i:j + 1]))); i = j + 1
        return "<sup>" + ",".join(out) + "</sup>"
    cells = [(k, re.sub(r"\[@([a-z0-9_, ]+)\]", sub, s)) for k, s in cells]
    return cells + ([("md", title + "\n\n" + "\n".join(f"{i}. {fmt(R[k])}" for i, k in enumerate(order, 1)))] if order else [])
if __name__ == "__main__":
    for k, r in R.items(): print(k, "|", fmt(r))
