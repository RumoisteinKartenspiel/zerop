"""Tests for newly exposed zerop CLI search flags (--aa-weight, --no-rev, --tm-fast1, --stage1-thresh)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from zerop import cli, search
from zerop.io import Entry


def _helix_entry(name: str, n: int = 40, phase: float = 0.0) -> Entry:
    t = np.arange(n, dtype=np.float32) * 1.75 + phase
    ca = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n, dtype=np.float32)], axis=1)
    # Build rough N, CA, C backbone
    bb = np.zeros((n, 3, 3), dtype=np.float32)
    bb[:, 1, :] = ca
    bb[:, 0, :] = ca + np.array([-0.5, 0.5, -0.5], dtype=np.float32)
    bb[:, 2, :] = ca + np.array([0.5, -0.5, 0.5], dtype=np.float32)
    from zerop.features import featurize
    from zerop.pool import domain_vector
    seg = np.zeros(n, dtype=np.int32)
    X = featurize(bb, seg)
    seq = "A" * n
    return Entry(name, ca, seq, X, seg, domain_vector(X, seg))


def test_cli_search_flags_forwarded(tmp_path: Path):
    captured = []

    def fake_run(kernel, args):
        captured.append((kernel, [str(a) for a in args]))
        out_p = Path(args[3])
        out_p.write_text("q1\tt1\t100.0\n")

    out_tsv = tmp_path / "hits.tsv"
    with patch("zerop.kernels.run", side_effect=fake_run), \
         patch("zerop.kernels.has_tmalign", return_value=True):
        cli.main([
            "search", "qdb", "tdb", "-o", str(out_tsv),
            "--aa-weight", "0.0", "--no-rev", "--tm-fast1",
            "--stage1-thresh", "0.25", "--stage1-min-k", "5", "--stage1-max-k", "50",
            "--max-out", "25", "--threads", "2",
        ])

    assert len(captured) == 1
    kernel, args = captured[0]
    assert kernel == "sw_fast_0p_mmap"
    assert "--aa-weight" in args and args[args.index("--aa-weight") + 1] == "0.0"
    assert "--rev" not in args
    assert "--comp-bias" not in args
    assert "--rescore3d" in args
    assert "--tm-fast1" in args
    assert "--stage1-thresh" in args and args[args.index("--stage1-thresh") + 1] == "0.25"
    assert "--stage1-min-k" in args and args[args.index("--stage1-min-k") + 1] == "5"
    assert "--stage1-max-k" in args and args[args.index("--stage1-max-k") + 1] == "50"
    assert "--max-out" in args and args[args.index("--max-out") + 1] == "25"
    assert "--topk" not in args


def test_cli_search_end_to_end_no_rev_and_aa0(tmp_path: Path):
    e1 = _helix_entry("h1", 40, 0.0)
    e2 = _helix_entry("h2", 42, 0.2)
    db = search.createdb([e1, e2], tmp_path / "db")
    out_tsv = tmp_path / "hits.tsv"
    cli.main([
        "search", str(db), str(db), "-o", str(out_tsv),
        "--aa-weight", "0.0", "--no-rev", "--rescore3d", "off",
        "--stage1-thresh", "-1.0", "--threads", "2",
    ])
    lines = [ln for ln in out_tsv.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 2
