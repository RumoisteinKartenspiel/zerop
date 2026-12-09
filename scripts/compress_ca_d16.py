#!/usr/bin/env python3
"""Encode raw float32 0PDBv4 .ca coordinates to bit-exact lossless 0PCAD16 delta-int16 format."""
from __future__ import annotations

import argparse
import math
import mmap
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

DB_HDR_FMT = "<8sIIIIQIIQ16s"
DB_HDR_SIZE = struct.calcsize(DB_HDR_FMT)
DOM_REC_FMT = "<QIHHIIII"
DOM_REC_SIZE = struct.calcsize(DOM_REC_FMT)

CA_D16_MAGIC = b"0PCAD16\x00"
CA_D16_FLAG_META_CRC32 = 1
CA_D16_HDR_FMT = "<8sIIQdQIIQQ"
CA_D16_JUMP_FMT = "<QfffI"


def _quant_scalar(f: float, scale: float) -> tuple[bool, int]:
    if not math.isfinite(f):
        return False, 0
    s = float(f) * scale
    if not math.isfinite(s) or abs(s) >= 4e18:
        return False, 0
    r = round(s)
    if abs(r) >= 4e18:
        return False, 0
    return True, int(r)


def _quant_anchor(anchor: np.ndarray, scale: float) -> np.ndarray:
    return np.array([_quant_scalar(float(x), scale)[1] for x in anchor], dtype=np.int64)


def compress_ca(
    prefix: Path,
    out_path: Path | None = None,
    *,
    scale: float = 1000.0,
    verify: bool = False,
) -> dict:
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid scale {scale}")
    t0 = time.monotonic()
    meta_path = Path(f"{prefix}.meta")
    ca_path = Path(f"{prefix}.ca")
    if out_path is None:
        out_path = Path(f"{prefix}.ca_d16")

    with open(meta_path, "rb") as fm, open(ca_path, "rb") as fc:
        mm = mmap.mmap(fm.fileno(), 0, access=mmap.ACCESS_READ)
        mc = mmap.mmap(fc.fileno(), 0, access=mmap.ACCESS_READ)
        ca = None
        orig = None
        try:
            if len(mc) >= 64 and mc[:8] == CA_D16_MAGIC:
                raise ValueError(f"{ca_path} is already 0PCAD16 encoded")
            magic, n_doms, _, _, _, total_res, _, _, _, _ = struct.unpack_from(DB_HDR_FMT, mm, 0)
            if not magic.startswith(b"0PDBv4"):
                raise ValueError(f"Invalid .meta magic in {meta_path}")
            need_bytes = total_res * 12
            if len(mc) < need_bytes:
                raise ValueError(f"Truncated .ca file {ca_path}: {len(mc)} < {need_bytes}")

            with memoryview(mm)[DB_HDR_SIZE : DB_HDR_SIZE + n_doms * DOM_REC_SIZE] as mv:
                doms_crc = zlib.crc32(mv) & 0xFFFFFFFF

            anchors = np.zeros((n_doms, 3), dtype=np.float32)
            deltas = np.zeros(total_res * 3, dtype=np.int16)
            jumps: list[tuple[int, float, float, float]] = []

            for d in range(n_doms):
                res_off, _, _, L, _, _, _, _ = struct.unpack_from(
                    DOM_REC_FMT, mm, DB_HDR_SIZE + d * DOM_REC_SIZE
                )
                if L == 0:
                    continue
                ca = np.frombuffer(mc, dtype=np.float32, count=3 * L, offset=res_off * 12).reshape(3, L)
                anchors[d] = ca[:, 0]
                if L == 1:
                    continue
                scaled = ca.astype(np.float64) * scale
                if np.all(np.isfinite(scaled)) and np.all(np.abs(scaled) < 4e18):
                    q = np.rint(scaled).astype(np.int64)
                    dq = np.diff(q, axis=1)
                    if np.all((dq >= -32767) & (dq <= 32767)):
                        rec_tail = (q[:, 1:] / scale).astype(np.float32)
                        if np.array_equal(rec_tail.view(np.uint32), ca[:, 1:].view(np.uint32)):
                            out_d = deltas[res_off * 3 : (res_off + L) * 3].reshape(3, L)
                            out_d[:, 1:] = dq.astype(np.int16)
                            continue
                # Slow path: handles jumps (>32.767 A), off-grid / -0.0 bit mismatches, non-finite, or huge floats
                out_d = deltas[res_off * 3 : (res_off + L) * 3].reshape(3, L)
                cur = [_quant_scalar(float(ca[c, 0]), scale)[1] for c in range(3)]
                for i in range(1, L):
                    fx, fy, fz = float(ca[0, i]), float(ca[1, i]), float(ca[2, i])
                    okx, qx = _quant_scalar(fx, scale)
                    oky, qy = _quant_scalar(fy, scale)
                    okz, qz = _quant_scalar(fz, scale)
                    ok = okx and oky and okz
                    if ok:
                        dqx, dqy, dqz = qx - cur[0], qy - cur[1], qz - cur[2]
                        if -32767 <= dqx <= 32767 and -32767 <= dqy <= 32767 and -32767 <= dqz <= 32767:
                            r_arr = np.array([qx / scale, qy / scale, qz / scale], dtype=np.float32)
                            o_arr = ca[:, i]
                            if np.array_equal(r_arr.view(np.uint32), o_arr.view(np.uint32)):
                                out_d[0, i] = dqx
                                out_d[1, i] = dqy
                                out_d[2, i] = dqz
                                cur = [qx, qy, qz]
                                continue
                    out_d[:, i] = -32768
                    jumps.append((res_off + i, fx, fy, fz))
                    cur = [_quant_scalar(fx, scale)[1], _quant_scalar(fy, scale)[1], _quant_scalar(fz, scale)[1]]

            jumps.sort(key=lambda j: j[0])
            max_err = 0.0
            bit_mismatches = 0
            if verify:
                jmap = {g: (x, y, z) for g, x, y, z in jumps}
                for d in range(n_doms):
                    res_off, _, _, L, _, _, _, _ = struct.unpack_from(
                        DOM_REC_FMT, mm, DB_HDR_SIZE + d * DOM_REC_SIZE
                    )
                    if L == 0:
                        continue
                    orig = np.frombuffer(mc, dtype=np.float32, count=3 * L, offset=res_off * 12).reshape(3, L)
                    dd = deltas[res_off * 3 : (res_off + L) * 3].reshape(3, L)
                    rec = np.empty_like(orig)
                    rec[:, 0] = anchors[d]
                    if L > 1:
                        if not np.any(dd[:, 1:] == -32768):
                            q0 = _quant_anchor(anchors[d], scale)[:, None]
                            q = q0 + np.cumsum(dd[:, 1:].astype(np.int64), axis=1)
                            rec[:, 1:] = (q / scale).astype(np.float32)
                        else:
                            cur = [_quant_scalar(float(anchors[d, c]), scale)[1] for c in range(3)]
                            for i in range(1, L):
                                if np.any(dd[:, i] == -32768):
                                    jx, jy, jz = jmap[res_off + i]
                                    rec[:, i] = (jx, jy, jz)
                                    cur = [_quant_scalar(jx, scale)[1], _quant_scalar(jy, scale)[1], _quant_scalar(jz, scale)[1]]
                                else:
                                    for c in range(3):
                                        cur[c] += int(dd[c, i])
                                        rec[c, i] = np.float32(cur[c] / scale)
                    bm = int(np.sum(rec.view(np.uint32) != orig.view(np.uint32)))
                    bit_mismatches += bm
                    both_fin = np.isfinite(rec) & np.isfinite(orig)
                    if np.any(both_fin):
                        err = float(np.max(np.abs(rec[both_fin] - orig[both_fin])))
                        if err > max_err:
                            max_err = err
                    if bm > 0 and not np.all(both_fin):
                        max_err = float("inf")
                if bit_mismatches > 0:
                    raise ValueError(
                        f"--verify failed: {bit_mismatches} bit mismatches (max_coord_err={max_err})"
                    )
        finally:
            ca = orig = o_arr = rec_tail = None
            mc.close()
            mm.close()

    raw_jumps_off = 64 + n_doms * 12 + total_res * 6
    jumps_off = (raw_jumps_off + 7) & ~7
    pad_bytes = jumps_off - raw_jumps_off

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    hdr = struct.pack(
        CA_D16_HDR_FMT,
        CA_D16_MAGIC,
        1,
        n_doms,
        total_res,
        float(scale),
        len(jumps),
        CA_D16_FLAG_META_CRC32,
        0,
        doms_crc,
        0,
    )
    with open(tmp_path, "wb") as fo:
        fo.write(hdr)
        fo.write(anchors.tobytes())
        fo.write(deltas.tobytes())
        if pad_bytes:
            fo.write(b"\x00" * pad_bytes)
        for gidx, jx, jy, jz in jumps:
            fo.write(struct.pack(CA_D16_JUMP_FMT, gidx, jx, jy, jz, 0))
    os.replace(tmp_path, out_path)

    out_bytes = out_path.stat().st_size
    in_bytes = total_res * 12
    return dict(
        out_path=str(out_path),
        n_doms=n_doms,
        total_res=total_res,
        scale=scale,
        n_jumps=len(jumps),
        in_bytes=in_bytes,
        out_bytes=out_bytes,
        ratio=(in_bytes / out_bytes) if out_bytes else 0.0,
        max_coord_err=max_err if verify else None,
        bit_mismatches=bit_mismatches if verify else None,
        seconds=time.monotonic() - t0,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress raw float32 .ca to bit-exact lossless 0PCAD16 delta-int16.")
    ap.add_argument("db_prefix", help="0PDBv4 database prefix")
    ap.add_argument("out_path", nargs="?", help="Output path (default <db_prefix>.ca_d16)")
    ap.add_argument("--scale", type=float, default=1000.0, help="Quantization units per Angstrom (default 1000 = 0.001 A)")
    ap.add_argument("--verify", action="store_true", help="Decode back and verify bit-exact equality")
    a = ap.parse_args()
    try:
        res = compress_ca(Path(a.db_prefix), Path(a.out_path) if a.out_path else None, scale=a.scale, verify=a.verify)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print(
        f"COMPRESSCA_OK: out={res['out_path']} n_doms={res['n_doms']} total_res={res['total_res']} "
        f"scale={res['scale']} n_jumps={res['n_jumps']} in_bytes={res['in_bytes']} "
        f"out_bytes={res['out_bytes']} ratio={res['ratio']:.4f}"
        + (f" max_coord_err={res['max_coord_err']:.9g} bit_mismatches={res['bit_mismatches']}"
           if res["max_coord_err"] is not None else "")
        + f" seconds={res['seconds']:.2f}"
    )


if __name__ == "__main__":
    main()
