"""Path roots for the paper reproduction scripts.

The original scripts used absolute paths on the authors' machine. Every such path was rewritten
to ``_P("<KEY>") + "<rest>"``. Set the environment variables below to point at your copies of the
data (Zenodo deposit) and third-party tools.

    ZEROP_DATA        root of the 0p panel data (feature stores, candidate sets, benchmark work dirs)
    ZEROP_MPNN_DATA       root of the gallery/record data (SCOPe/CATH records, per-task outputs)
    ZEROP_MPNN_REPO       directory holding the historical helper binaries (bin/) and sources
    FOLDSEEK_SRC_DIR      Foldseek source/build tree (baselines and TM-align)
    ZEROP_NSA_REPO        alignment-benchmark helper tree (HOMSTRAD/MALIDUP/MALISAM, CRISPR-Cas panels)
    ZEROP_NSA_DATA        alignment-benchmark data (SCOPe pdbstyle files, reference alignments)
    ZEROP_MULTIMER_REPO   multimer / OT-Cas helper tree (DALI and full-chain reference structures)
    ZEROP_DATA_ROOT   fallback for any other data path
"""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_HOME = os.path.expanduser("~")

_ENV = {
    "PANEL": "ZEROP_DATA",
    "MPNN_DATA": "ZEROP_MPNN_DATA",
    "MPNN_REPO": "ZEROP_MPNN_REPO",
    "FOLDSEEK": "FOLDSEEK_SRC_DIR",
    "NSA_REPO": "ZEROP_NSA_REPO",
    "NSA_DATA": "ZEROP_NSA_DATA",
    "MULTIMER_REPO": "ZEROP_MULTIMER_REPO",
    "DATA_ROOT": "ZEROP_DATA_ROOT",
}


def P(key: str) -> str:
    if key == "LIB":
        return str(_ROOT / "lib")
    if key == "HOME":
        return _HOME
    var = _ENV[key]
    val = os.environ.get(var)
    if val:
        return val.rstrip("/")
    return f"/MISSING_ENV_{var}"
