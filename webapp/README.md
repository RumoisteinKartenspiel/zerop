# 0p Web Server (`sw_fast_0p_mmap`)

Portable, CPU-only, public protein structure search server powered by `sw_fast_0p_mmap` (`fp16` Stage-1 512D, `int8` gallery descriptors, `int16` striped SW, AVX2+FMA+F16C, zero RAM preload of gallery coordinates).

## Features
- **Fast interactive latency:** Powered by `sw_fast_0p_mmap` (`top-1000` Stage-1 candidates, `top-50` tracebacks). By default (`ZEROP_VEC3D=0, ZEROP_TM_FAST1=0`), the server runs the paper's exact scalar 2-pass 3D TM+LDDT rescoring profile so Simplified Venn-Abers (`SVA`) probabilities match published calibration tables (~22.8 ms/query warm batch mean on 16 Xeon Silver 4210 threads in paper Supplementary Table S8b). An opt-in vectorized 3D profile (`ZEROP_VEC3D=1`) accelerates single-query 3D rescoring (~38 ms on 8 threads to ~104 ms on 2 threads kernel time; SVA probabilities are automatically omitted unless running the validated scalar 2-pass profile).
- **Multi-database support:** Supports SCOPe40 (11,202 domains, 152 MB), CATH S40 (30,744 domains, 374 MB), and larger `mmap` galleries (such as AFDB-SwissProt v6) via `databases.json`.
- **Public + hardened:** Open public API by default (optional `ZEROP_TOKEN_SHA256`), outermost CORS middleware (`ZEROP_CORS_ORIGINS=*`, supporting `OPTIONS` preflights on token-protected deployments), streaming HTTP request body limits (`22 MB` search/chains, `44 MB` align), bounded admission control before decompression/parsing/featurization, chain length cap (`ZEROP_MAX_RESIDUES`, default 2,500 for 2 GiB deployments), and per-IP sliding-window rate limiting (`ZEROP_RATE_LIMIT_RPM`, default 30/min; defaults to direct peer IP `ZEROP_TRUST_PROXY=0`, with rightmost `X-Forwarded-For` enabled only when `ZEROP_TRUST_PROXY=1` behind a trusted reverse proxy).
- **Inputs:** File upload (`.pdb`, `.ent`, `.cif`, `.mmcif`, and `.gz` compressed files), RCSB PDB ID, AlphaFold UniProt ID (resolved via the EBI prediction API with v6/v4 fallback), or gallery domain ID with live autocomplete.
- **Calibrated probabilities:** Reports SVA Fold / Superfamily (SCOPe40) or Topology / Homology (CATH S40) probabilities when running the default validated scalar 2-pass 3D profile.

## Local run (any AVX2 Linux box)

```bash
# 1. Install zerop and web server dependencies
pip install -e . -r webapp/requirements.txt

# 2. Build sw_fast_0p_mmap (includes built-in MIT 3D TM+lDDT rescoring)
cmake -S . -B build
cmake --build build --target sw_fast_0p_mmap -j   # writes ./bin/sw_fast_0p_mmap

# 3. Generate databases.json pointing at your SCOPe40 + CATH S40 mmap DBs
python webapp/build_meta.py --dbs-dir /path/to/0p_dbs --out-dir webapp/data_local

# 4. Serve locally (ZEROP_TRUST_PROXY defaults to 0; --no-proxy-headers keeps direct peer IP intact)
ZEROP_DB_CONFIG=webapp/data_local/databases.json \
  uvicorn webapp.server:app --host 0.0.0.0 --port 8080 --no-proxy-headers
```

## Deploy to Google Cloud Run

```bash
# Stage databases into webapp/data_docker
python webapp/build_meta.py --dbs-dir /path/to/0p_dbs --copy-dbs --out-dir webapp/data_docker

# Deploy (default MIN_INSTANCES=1 for zero cold start; pass MIN_INSTANCES=0 to scale to zero)
PROJECT_ID=my-project-id MIN_INSTANCES=1 ./webapp/deploy_cloudrun.sh
```

## Deploy always-warm on a VPS (0 ms cold start, NVMe-ready)

```bash
# First stage webapp/data_docker via webapp/build_meta.py (see above), then:
DOMAIN=search.example.org docker compose -f webapp/docker-compose.yml up -d
```

## Split static frontend and remote API

Host `webapp/static/` on any static host (e.g., GitHub Pages) and set the API endpoint before `app.js` loads:

```html
<script>
  window.ZEROP_API_BASE = "https://api.example.org";
  window.ZEROP_ALLOWED_API_ORIGINS = ["https://api.example.org"];
</script>
```

For security, `?api=` query-string overrides only accept same-origin, `localhost`, or origins explicitly listed in `window.ZEROP_ALLOWED_API_ORIGINS`, and optional access tokens are stored per API origin.

## Remote databases (proxy to another backend)

A `databases.json` entry with `remote_url` instead of `prefix` is served by another 0p-compatible HTTP backend (for example, a large gallery on a GPU host). The server forwards searches to it and returns the same JSON to the browser. Users see one database list.

```json
{
  "id": "big_db",
  "label": "Big DB (2.0M)",
  "kind": "afdb",
  "description": "Large gallery served by a remote backend",
  "remote_url": "https://backend.example.org",
  "remote_token_env": "BIG_DB_TOKEN",
  "n_domains": 2000000,
  "remote_timeout_s": 300
}
```

- `remote_token_env` names an environment variable that holds the backend's bearer token. The token is never read from `databases.json`. If the variable is unset, searches on that database return 503.
- Optional keys: `remote_db` (the database id on the backend; default `id`), `default_topk`, `has_sva`, `remote_max_parallel` (default 4 in-flight requests), `remote_short_timeout_s` (structure and ID lookups; default 60).
- `/api/info` and `/api/databases` list remote databases with `"backend": "remote"`. `remote_url` is not exposed.
- The local CPU slot is released before the remote call, so a slow or cold backend does not block local searches.
- Backend errors map to: 400/404 passed through, auth failures to 502, busy to 503, timeouts to 504.

The backend must implement (all with `Authorization: Bearer <token>`):

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/search` | JSON `{"db", "query": {"name", "pdb"}, "top", "topk", "mode", "exclude"}`; `pdb` is the selected chain as PDB text | same object as a local `/api/search` result |
| `GET /api/structure/{db}/{sid}` | | PDB text |
| `GET /api/domains?db=&q=&limit=` | | `[{"sid", "sccs", "protein", "L"}]` |
