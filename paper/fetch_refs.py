#!/usr/bin/env python3
"""Bibliography of the paper: DOIs chosen by hand (each checked by title), every other field taken from the Crossref record -> refs.json"""
import json, os, re, time, urllib.parse, urllib.request
DOI = dict(afdb="10.1093/nar/gkad1011", clusters="10.1038/s41586-023-06510-w", foldseek="10.1038/s41587-023-01773-0", mmgpu="10.1038/s41592-025-02819-8", esmatlas="10.1126/science.ade2574",
  zerop2="10.64898/2026.12.03.771265", foldcomp="10.1093/bioinformatics/btad153", tmvec="10.1038/s41587-023-01917-2", tmalign="10.1093/nar/gki524", tmscore="10.1002/prot.20264", scope="10.1093/nar/gkt1240", cath="10.1093/nar/gkaa1079",
  homstrad="10.1002/pro.5560071126", malidup="10.1002/prot.21783", malisam="10.1093/nar/gkm698", itq="10.1109/TPAMI.2012.193", wccn="10.21437/Interspeech.2006-183", sw="10.1016/0022-2836(81)90087-5", gotoh="10.1016/0022-2836(82)90398-9",
  lddt="10.1093/bioinformatics/btt473", blosum="10.1073/pnas.89.22.10915")
# Crossref records that are incomplete or formatted differently from the article itself
FIX = dict(tmalign=dict(authors=[["Zhang", "Y."], ["Skolnick", "J."]]))
def get(u):
    for i in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-client"}), timeout=60))["message"]
        except Exception as e: err = e; time.sleep(5 * (i + 1))
    raise err
# csls (arXiv 1710.04087) is not in Crossref: its record in refs.json was taken from DataCite; the journal field of wccn was shortened by hand
if __name__ == "__main__":
    out = json.load(open("refs.json")) if os.path.exists("refs.json") else {}
    for k, d in DOI.items():
        if k in out: continue
        x = get("https://api.crossref.org/works/" + urllib.parse.quote(d)); y = lambda f: (x.get(f) or {}).get("date-parts", [[None]])[0][0]
        out[k] = dict(doi=x["DOI"], title=re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x["title"][0])), authors=[[a.get("family") or a.get("name"), a.get("given", "")] for a in x.get("author", [])], journal=(x.get("container-title") or [""])[0], volume=x.get("volume"), pages=x.get("page") or x.get("article-number"),
                      year=y("published-print") or y("issued"), type=x["type"]); time.sleep(1.2)
        json.dump(out, open("refs.json", "w"), indent=1, ensure_ascii=False)
    for k, f in FIX.items(): out[k].update(f)
    json.dump(out, open("refs.json", "w"), indent=1, ensure_ascii=False)
    for k, r in out.items(): print(k, r["authors"][0][0], len(r["authors"]), r["journal"], r["volume"], r["pages"], r["year"], r["title"][:70])
