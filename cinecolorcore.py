#!/usr/bin/env python3
# cineColor -- primary colour correction of film scans
#
# Copyright (C) 2026 Dr. R. Henkel
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version. See <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Commercial licences are available for use cases the GPL does not cover.
# Enquiries: license@pixelcircus.com

import json
import os
import struct
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

import cinemedia

VERSION = "4.4"

CACHE_NAME = "cinecolor_cache.npz"
STATE_NAME = "cinecolor_state.json"
LUT_NAME = "csample.cube"
LUT_DIR = "_LUT"
WORK_DIR = "_cineColor"

def work_path(folder, name, make=False):
    d = os.path.join(folder, WORK_DIR)
    p = os.path.join(d, name)
    old = os.path.join(folder, name)
    if os.path.isfile(old) and not os.path.exists(p):
        try:
            os.makedirs(d, exist_ok=True)
            os.replace(old, p)
        except OSError:
            return old
    if make:
        os.makedirs(d, exist_ok=True)
    return p

def lut_dir(folder, make=False):
    d = os.path.join(folder, LUT_DIR)
    if make:
        os.makedirs(d, exist_ok=True)
    return d

def oetf709(L):
    L = np.clip(L, 0, 1)
    return np.where(L < 0.018, 4.5 * L, 1.099 * L ** 0.45 - 0.099)

def inv709(V):
    V = np.clip(V, 0, 1)
    return np.where(V < 0.081, V / 4.5, ((V + 0.099) / 1.099) ** (1 / 0.45))

CACHE_VERSION = 4
CH = ("R", "G", "B")

ANA = {
    "crop": (0.178, 0.816, 0.148, 0.863),
    "half": 2,
    "small": 8,
    "per_frame": 1500,
    "warn": False,
}

TRUST = {"geo_mismatch": 0.5, "geo_softness": 0.15,
         "photo_mismatch": 0.06, "photo_softness": 0.02}

DEFAULTS = {
    "trust_cut": 0.30, "hist_cut": 0.40,
    "unstable_len": 3, "unstable_short": 12, "unstable_trust": 0.30,
    "pool_max": 1000000,
    "lin_min": float(inv709(0.02)),
    "lin_max": float(inv709(253.5 / 255)),
    "anchors": [["Schatten", 10.0, 20.0], ["Mitten", 40.0, 60.0], ["Lichter", 98.0, 99.7]],
    "low_sat": 10.0, "gamma_lo": 0.4, "gamma_hi": 2.5,
    "stage2": True,
    "knot_edges": [10, 25, 40, 55, 70, 80, 88, 93, 96, 97.5, 98.5, 99.2, 99.7, 99.95],
    "sat_abs": 0.04, "max_shift": 0.06, "min_grey": 200, "limit": 0.10,
    "amount": 1.0,
}

LUM = np.array([0.2126, 0.7152, 0.0722])

STAGE1_PASSES = 5
STAGE1_MAX_PASSES = 30
MIN_GREY_POOL = 130000
MIN_GREY_FLOOR = 50

_FAM = {"TIFF": "tif", "PNG": "png", "JPEG": "jpg"}

def material(layout):
    folder = layout.path
    imgs = [c for c in layout.containers if c.kind == "images"]
    vids = [c for c in layout.containers if c.kind == "video"]
    names = [os.path.relpath(p, folder) for c in imgs for p in c.files]
    cnt = {}
    for c in imgs:
        cnt[c.family] = cnt.get(c.family, 0) + len(c)
    fam = _FAM.get(max(cnt, key=cnt.get)) if cnt else None
    notes = []
    if vids:
        notes.append(f"{len(vids)} video file(s) skipped -- cineColor reads image folders only")
    ign = sum(c.ignored for c in imgs)
    if ign:
        notes.append(f"{ign} image file(s) in another format ignored")
    if len(cnt) > 1:
        notes.append("scene folders in different formats: " + ", ".join(
            f"{c.name} {c.family}" for c in imgs))
    return names, fam, notes, cinemedia.check(cinemedia.Layout(folder, layout.mode, imgs))

def selection(folder, files):
    groups = {}
    for f in files:
        fam = cinemedia.image_family(f)
        if fam:
            groups.setdefault(fam, []).append(os.path.join(folder, os.path.basename(f)))
    if not groups:
        return cinemedia.Layout(folder, "empty")
    fam = max(groups, key=lambda k: len(groups[k]))
    rest = sum(len(v) for k, v in groups.items() if k != fam)
    return cinemedia.Layout(folder, "flat", [cinemedia.Container("images", folder, groups[fam], fam, rest)])

def dir_cuts(names):
    return [k for k in range(len(names) - 1)
            if os.path.dirname(names[k]) != os.path.dirname(names[k + 1])]

def read_code(path, reduced=False):
    if reduced:
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2) if buf.size else None
        if img is None:
            raise OSError(f"cannot read {path}")
        return np.ascontiguousarray(img[..., ::-1], dtype=np.float32) * np.float32(1 / 255)
    img = cinemedia.read_frame(path)
    div = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) * np.float32(1.0 / div)

def read_icc(buf):
    b = bytes(buf)
    try:
        if b[:4] in (b"II*\0", b"MM\0*"):
            e = "<" if b[:2] == b"II" else ">"
            off = struct.unpack(e + "I", b[4:8])[0]
            n = struct.unpack(e + "H", b[off:off + 2])[0]
            for k in range(n):
                tag, typ, cnt, val = struct.unpack(e + "HHII", b[off + 2 + 12 * k:off + 14 + 12 * k])
                if tag == 34675:
                    return b[val:val + cnt] if cnt > 4 else b[off + 10 + 12 * k:off + 10 + 12 * k + cnt]
        elif b[:8] == b"\x89PNG\r\n\x1a\n":
            p = 8
            while p + 8 <= len(b):
                ln, typ = struct.unpack(">I4s", b[p:p + 8])
                if typ == b"iCCP":
                    d = b[p + 8:p + 8 + ln]
                    z = d.index(b"\0")
                    return zlib.decompress(d[z + 2:])
                if typ == b"IDAT":
                    break
                p += 12 + ln
        elif b[:2] == b"\xff\xd8":
            p, parts = 2, {}
            while p + 4 <= len(b) and b[p] == 0xFF:
                m = b[p + 1]
                if m in (0xD9, 0xDA):
                    break
                ln = struct.unpack(">H", b[p + 2:p + 4])[0]
                if m == 0xE2 and b[p + 4:p + 16] == b"ICC_PROFILE\0":
                    parts[b[p + 16]] = b[p + 18:p + 2 + ln]
                p += 2 + ln
            if parts:
                return b"".join(parts[k] for k in sorted(parts))
    except (struct.error, ValueError, IndexError, zlib.error):
        return None
    return None

def _tiff16(rgb, icc):
    h, w = rgb.shape[:2]
    data = np.ascontiguousarray(rgb, "<u2").tobytes()
    tags = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 3, None), (259, 3, 1, 1),
            (262, 3, 1, 2), (273, 4, 1, None), (277, 3, 1, 3), (278, 4, 1, h),
            (279, 4, 1, len(data)), (284, 3, 1, 1), (339, 3, 3, None)]
    if icc:
        tags.append((34675, 7, len(icc), None))
    ifd = 8
    extra = ifd + 2 + 12 * len(tags) + 4
    blobs, out = [], []
    for tag, typ, cnt, val in tags:
        if tag == 258:
            blob = struct.pack("<3H", 16, 16, 16)
        elif tag == 339:
            blob = struct.pack("<3H", 1, 1, 1)
        elif tag == 34675:
            blob = bytes(icc)
        else:
            blob = None
        if blob is not None:
            val = extra
            blobs.append(blob + (b"\0" if len(blob) % 2 else b""))
            extra += len(blobs[-1])
        out.append([tag, typ, cnt, val])
    for t in out:
        if t[0] == 273:
            t[3] = extra
    hdr = b"II*\0" + struct.pack("<I", ifd) + struct.pack("<H", len(out))
    for tag, typ, cnt, val in out:
        v = struct.pack("<HH", val, 0) if (typ == 3 and cnt == 1) else struct.pack("<I", val)
        hdr += struct.pack("<HHI", tag, typ, cnt) + v
    return hdr + struct.pack("<I", 0) + b"".join(blobs) + data

def encode_image(ext, bgr, params, icc=None):
    if ext == ".tif" and bgr.dtype == np.uint16:
        return _tiff16(bgr[..., ::-1], icc)
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise OSError(f"cannot encode {ext}")
    b = buf.tobytes()
    if not icc:
        return b
    if ext == ".png":
        d = b"ICC Profile\0\0" + zlib.compress(bytes(icc))
        chunk = struct.pack(">I", len(d)) + b"iCCP" + d + struct.pack(">I", zlib.crc32(b"iCCP" + d) & 0xFFFFFFFF)
        p = 8 + 12 + struct.unpack(">I", b[8:12])[0]
        return b[:p] + chunk + b[p:]
    if ext == ".jpg":
        n = 65519 - 14
        parts = [icc[i:i + n] for i in range(0, len(icc), n)]
        seg = b"".join(b"\xff\xe2" + struct.pack(">H", 16 + len(c)) + b"ICC_PROFILE\0"
                       + bytes([k + 1, len(parts)]) + c for k, c in enumerate(parts))
        p = 2
        if b[2:4] == b"\xff\xe0":
            p = 4 + struct.unpack(">H", b[4:6])[0]
        return b[:p] + seg + b[p:]
    return b

def half_code(path, half=2):
    if path.lower().endswith((".jpg", ".jpeg")) and half == 2:
        return read_code(path, reduced=True)
    return halve(read_code(path), half)

def halve(c, half=2):
    if half == 1:
        return c
    return cv2.resize(c, (c.shape[1] // half, c.shape[0] // half), interpolation=cv2.INTER_AREA)

WARN_AREA = 0.001
CLIP_CODE = 0.999
SAT_ZERO = 0.002
SAT_BRIGHT = 0.15
CONTENT_CODE = 0.03
GATE_FRAC = 0.97

def _warn_area(mask, content, Y, gate):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    h, w = m.shape
    rows = np.flatnonzero(content.any(1))
    cols = np.flatnonzero(content.any(0))
    if not len(rows) or not len(cols):
        return 0.0
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    ty, tx = max(2, int(0.01 * h)), max(2, int(0.01 * w))
    n, lab, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = 0
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if not (x > x0 + tx and y > y0 + ty and x + bw < x1 - tx and y + bh < y1 - ty):
            continue
        if gate is not None and np.median(Y[lab == i]) >= GATE_FRAC * gate:
            continue
        area += a
    return area / float(h * w)

def image_warnings(code):
    c = code[::2, ::2]
    Y = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    content = c.max(-1) > CONTENT_CODE
    gate = float(np.percentile(Y, 99.9))
    clip = (c >= CLIP_CODE).any(-1)
    satm = (c <= SAT_ZERO).any(-1) & (c >= SAT_BRIGHT).any(-1)
    return _warn_area(clip, content, Y, gate), _warn_area(satm, content, Y, None)

def warn_flags(A):
    return ((A["clip"] > WARN_AREA).astype(int) + 2 * (A["satw"] > WARN_AREA).astype(int))

def to_lin(code):
    return inv709(code).astype(np.float32)

def to_code(lin):
    return np.clip(oetf709(np.clip(lin, 0, None)), 0, 1).astype(np.float32)

def crop_box(shape, frac):
    h, w = shape[:2]
    return int(frac[0] * h), int(frac[1] * h), int(frac[2] * w), int(frac[3] * w)

def lum(X):
    return 0.2126 * X[..., 0] + 0.7152 * X[..., 1] + 0.0722 * X[..., 2]

def chroma(X):
    L = np.log10(np.maximum(X, 1e-6))
    return np.stack([L[..., 0] - L[..., 1], L[..., 2] - L[..., 1]], -1)

def sat(X):
    C = chroma(X)
    return np.hypot(C[..., 0], C[..., 1])

def _hist(small):
    h = cv2.calcHist([(np.clip(small, 0, 1) * 255).astype(np.uint8)], [0, 1, 2],
                     None, [8, 8, 8], [0, 256] * 3).ravel()
    return h / h.sum()

def _sigmoid_trust(x, mismatch, softness):
    z = np.clip((x - mismatch) / max(softness, 1e-6), -50, 50)
    return 1.0 / (1.0 + np.exp(z))

def _warp(img, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)

def _gray8(small):
    g = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    return (np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)

_TLS = threading.local()

def edge_trust(a, b, prm=TRUST):
    dis = getattr(_TLS, "dis", None)
    if dis is None:
        dis = _TLS.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = _gray8(a), _gray8(b)
    f = dis.calc(ga, gb, None)
    g = dis.calc(gb, ga, None)
    fa, fb = ga.astype(np.float32) / 255.0, gb.astype(np.float32) / 255.0
    out = []
    for src, dst, fl, back in ((fa, fb, f, g), (fb, fa, g, f)):
        err = np.hypot(*np.moveaxis(fl + _warp(back, fl), -1, 0))
        geo = _sigmoid_trust(err, prm["geo_mismatch"], prm["geo_softness"])
        dif = cv2.blur(np.abs(src - _warp(dst, fl)), (3, 3))
        pho = _sigmoid_trust(dif, prm["photo_mismatch"], prm["photo_softness"])
        out.append(float((geo * pho).mean()))
    return min(out)

def folder_sig(folder, names):
    out = []
    for f in (names[0], names[len(names) // 2], names[-1]):
        try:
            st = os.stat(os.path.join(folder, f))
            out.append([int(st.st_size), int(st.st_mtime)])
        except OSError:
            out.append(None)
    return out

def _frame_job(path, i, ana, seed):
    t0 = time.perf_counter()
    if ana["warn"] or not (path.lower().endswith((".jpg", ".jpeg")) and ana["half"] == 2):
        full_c = read_code(path)
        hc = None
    else:
        full_c, hc = None, read_code(path, reduced=True)
    t1 = time.perf_counter()
    clip = satw = 0.0
    if ana["warn"]:
        clip, satw = image_warnings(full_c)
    t2 = time.perf_counter()
    if hc is None:
        hc = halve(full_c, ana["half"])
    del full_c
    y0, y1, x0, x1 = crop_box(hc.shape, ana["crop"])
    win = hc[y0:y1, x0:x1]
    sd = ana["small"] // ana["half"]
    small = cv2.resize(win, (max(8, win.shape[1] // sd), max(8, win.shape[0] // sd)),
                       interpolation=cv2.INTER_AREA)
    h = _hist(small)
    px = win.reshape(-1, 3)
    rng = np.random.default_rng((seed, i))
    smp = to_lin(px[rng.integers(0, len(px), ana["per_frame"])])
    cnt = frame_counts(smp[None])[0]
    t3 = time.perf_counter()
    return {"i": i, "small": small, "hist": h, "samples": smp, "counts": cnt,
            "clip": clip, "satw": satw,
            "shape": hc.shape, "t": (t1 - t0, t2 - t1, t3 - t2)}

def _edge_job(a, b):
    t0 = time.perf_counter()
    e = edge_trust(a, b)
    return e, time.perf_counter() - t0

def analyse(folder, names, progress=None, cancel=None, ana=ANA, seed=0, threads=1):
    n = len(names)
    threads = max(1, int(threads))
    edge = np.full(max(n - 1, 0), np.nan, np.float32)
    hdist = np.full(max(n - 1, 0), np.nan, np.float32)
    samples = np.zeros((n, ana["per_frame"], 3), np.float32)
    clip = np.zeros(n, np.float32)
    satw = np.zeros(n, np.float32)
    counts = np.zeros((n, 9), np.int32)
    shape = None
    tsum = np.zeros(4)
    wall0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        pending, edges = deque(), []
        nxt = 0
        prev = None
        window = 2 * threads
        while done < n:
            if cancel is not None and cancel():
                break
            while nxt < n and len(pending) < window:
                pending.append(ex.submit(_frame_job, os.path.join(folder, names[nxt]),
                                         nxt, ana, seed))
                nxt += 1
            r = pending.popleft().result()
            i = r["i"]
            samples[i], clip[i], satw[i] = r["samples"], r["clip"], r["satw"]
            counts[i] = r["counts"]
            shape = r["shape"]
            tsum[:3] += r["t"]
            if prev is not None:
                hdist[i - 1] = 0.5 * np.abs(r["hist"] - prev["hist"]).sum()
                edges.append((i - 1, ex.submit(_edge_job, prev["small"], r["small"])))
            prev = r
            done = i + 1
            if progress is not None:
                progress(done, n)
        for f in pending:
            f.cancel()
        for k, f in edges:
            e, t = f.result()
            edge[k] = e
            tsum[3] += t
    timing = {"frames": done, "threads": threads, "wall": time.perf_counter() - wall0,
              "read": tsum[0], "warn": tsum[1], "rest": tsum[2], "flow": tsum[3]}
    if done < n:
        if done < 2:
            return None
        names = list(names[:done])
        return {"version": CACHE_VERSION, "names": names, "n": done, "ana": dict(ana),
                "sig": folder_sig(folder, names), "shape": list(shape) if shape else None,
                "edge": edge[:done - 1], "hdist": hdist[:done - 1], "samples": samples[:done],
                "clip": clip[:done], "satw": satw[:done], "counts": counts[:done],
                "partial": True, "timing": timing}
    return {"version": CACHE_VERSION, "names": list(names), "n": n, "ana": dict(ana),
            "sig": folder_sig(folder, names), "shape": list(shape) if shape else None,
            "edge": edge, "hdist": hdist, "samples": samples,
            "clip": clip, "satw": satw, "counts": counts, "timing": timing}

def save_cache(folder, A):
    meta = json.dumps({k: A[k] for k in ("version", "names", "n", "ana", "sig", "shape")})
    path = work_path(folder, CACHE_NAME, make=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(meta), edge=A["edge"], hdist=A["hdist"],
                        samples=A["samples"].astype(np.float16),
                        clip=A["clip"], satw=A["satw"], counts=A["counts"])
    os.replace(tmp, path)

def cache_crop(folder):
    try:
        with np.load(work_path(folder, CACHE_NAME), allow_pickle=False) as z:
            return clean_crop((json.loads(str(z["meta"])).get("ana") or {}).get("crop"))
    except Exception:
        return None

def load_cache(folder, names, ana=ANA, why=None):
    def no(reason):
        if why is not None:
            why.append(reason)
        return None
    path = work_path(folder, CACHE_NAME)
    if not os.path.isfile(path):
        return no("no cache yet")
    try:
        t0 = time.perf_counter()
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        t1 = time.perf_counter()
        sig = folder_sig(folder, names)
        t2 = time.perf_counter()
        if meta.get("version") != CACHE_VERSION:
            return no(f"cache from another program version ({meta.get('version')}, now {CACHE_VERSION})")
        old = meta.get("names") or []
        if old != list(names):
            added = sorted(set(names) - set(old))
            gone = sorted(set(old) - set(names))
            return no("file list changed -- " + ", ".join(
                ([f"{len(added)} new (e.g. {added[0]})"] if added else [])
                + ([f"{len(gone)} missing (e.g. {gone[0]})"] if gone else [])
                + ([] if added or gone else ["order"])))
        if meta.get("sig") != sig:
            pos = [names[0], names[len(names) // 2], names[-1]]
            diff = [f for f, x, y in zip(pos, meta.get("sig") or [None] * 3, sig) if x != y]
            return no("files modified (size or time) -- " + ", ".join(diff))
        if (json.dumps(meta.get("ana"), sort_keys=True)
                != json.dumps(json.loads(json.dumps(dict(ana))), sort_keys=True)):
            ka = {k for k in set(meta.get("ana") or {}) | set(dict(ana))
                  if (meta.get("ana") or {}).get(k) != json.loads(json.dumps(dict(ana))).get(k)}
            return no("analysis settings changed (" + ", ".join(sorted(ka)) + ")")
        A = dict(meta)
        for k in ("edge", "hdist", "samples", "clip", "satw"):
            A[k] = z[k]
        A["samples"] = A["samples"].astype(np.float32)
        if "counts" in z.files:
            A["counts"] = z["counts"]
        t3 = time.perf_counter()
        A["_load_t"] = {"meta": t1 - t0, "sig": t2 - t1, "data": t3 - t2}
        return A
    except Exception as e:
        return no(f"cache unreadable ({type(e).__name__}: {e})")

def scenes_from(A, prm=DEFAULTS, force_cuts=()):
    e, h = A["edge"], A["hdist"]
    n = A["n"]
    cuts = [k for k in range(n - 1) if e[k] < prm["trust_cut"] and h[k] > prm["hist_cut"]]
    forced = {int(k) for k in force_cuts if 0 <= k < n - 1}
    cuts = sorted(set(cuts) | forced)
    b = [0] + [k + 1 for k in cuts] + [n]
    out = []
    for j in range(len(b) - 1):
        a, c = b[j], b[j + 1]
        L = c - a
        uns = L < prm["unstable_len"] or (
            L < prm["unstable_short"] and float(np.median(e[a:c - 1])) < prm["unstable_trust"])
        if out and uns and out[-1][2] and (a - 1) not in forced:
            out[-1] = (out[-1][0], c, True)
        else:
            out.append((a, c, uns))
    scenes = [(a, c) for a, c, _ in out]
    cuts = [a - 1 for a, _ in scenes[1:]]
    return scenes, cuts, [u for _, _, u in out]

def build_pool(A, scenes, excluded=(), prm=DEFAULTS, seed=0):
    prm = dict(DEFAULTS, **prm)
    rng = np.random.default_rng(seed)
    S = A["samples"]
    used = [j for j in range(len(scenes)) if j not in excluded]
    total = sum(scenes[j][1] - scenes[j][0] for j in used) * S.shape[1]
    rate = min(1.0, prm["pool_max"] / max(1, total))
    parts, ids = [], []
    for j in used:
        a, b = scenes[j]
        P = S[a:b].reshape(-1, 3)
        k = int(round(rate * len(P)))
        if k < len(P):
            P = P[rng.choice(len(P), k, replace=False)]
        parts.append(P)
        ids.append(np.full(len(P), j, np.int32))
    if not parts:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
    P, PS = np.concatenate(parts), np.concatenate(ids)
    ok = (P.min(1) > prm["lin_min"]) & (P.max(1) < prm["lin_max"])
    return P[ok], PS[ok]

CLIP_WARN = 0.02
ANCHOR_SAT_WARN = 0.10
ANCHOR_EN = {"Schatten": "shadows", "Mitten": "mid tones", "Lichter": "highlights"}

def frame_counts(S, prm=DEFAULTS):
    lo = S <= prm["lin_min"]
    hi = S >= prm["lin_max"]
    hia = hi.any(2)
    C = np.empty((len(S), 9), np.int32)
    C[:, 0] = S.shape[1]
    C[:, 1] = (~(lo.any(2) | hia)).sum(1)
    C[:, 2] = hia.sum(1)
    C[:, 3:6] = lo.sum(1)
    C[:, 6:9] = hi.sum(1)
    return C

def _sample_counts(A, prm=DEFAULTS):
    key = (prm["lin_min"], prm["lin_max"])
    c = A.get("_counts")
    if c is not None and c[0] == key:
        return c[1]
    if A.get("counts") is not None and key == (DEFAULTS["lin_min"], DEFAULTS["lin_max"]):
        F = np.asarray(A["counts"], np.int64)
    else:
        S = A["samples"]
        F = np.concatenate([frame_counts(S[a:a + 1024], prm)
                            for a in range(0, len(S), 1024)]).astype(np.int64)
    C = np.zeros((len(F) + 1, 9), np.int64)
    C[1:] = np.cumsum(F, 0)
    A["_counts"] = (key, C)
    return C

def pool_warnings(A, scenes, excluded=(), M=None, prm=DEFAULTS, usable_min=0.2):
    out = []
    C = _sample_counts(A, prm)
    N = n_ok = n_clip = 0
    n_lo = np.zeros(3)
    n_hi = np.zeros(3)
    for j, (a, b) in enumerate(scenes):
        if j in excluded:
            continue
        d = C[b] - C[a]
        N += d[0]
        n_ok += d[1]
        n_clip += d[2]
        n_lo += d[3:6]
        n_hi += d[6:9]
    if N:
        frac = n_ok / N
        clipped = n_clip / N
        if clipped >= CLIP_WARN:
            out.append(f"{clipped:.0%} of samples clipped ("
                       + ", ".join(f"{ch} {n_hi[c] / N:.0%}" for c, ch in enumerate(CH)
                                   if n_hi[c] / N >= 0.005)
                       + "), unused")
        if frac < usable_min:
            why = []
            for c, ch in enumerate(CH):
                f = float(n_lo[c] / N)
                if f > 0.3:
                    why.append(f"{ch} near noise floor in {f:.0%}")
            if clipped > 0.3:
                why.append(f"clipped in {clipped:.0%}")
            out.append(f"only {frac:.0%} of samples usable"
                       + (" (" + ", ".join(why) + ")" if why else ""))
    if M is not None and not M.get("picks"):
        for a in M.get("anchors", []):
            if a["sat"] > ANCHOR_SAT_WARN:
                out.append(f"Stage 1: little gray in {ANCHOR_EN.get(a['name'], a['name'])} "
                           f"({a['sat']:.2f}) -- consider other scenes or gray picks")
    if M is not None and M.get("T1"):
        for c in CH:
            g = M["T1"][c]["gamma"]
            if min(abs(g - prm["gamma_lo"]), abs(g - prm["gamma_hi"])) < 1e-3:
                out.append(f"Stage 1: {c} γ at its limit ({g:.2f}), "
                           + ("Stage 2 corrects the rest" if M.get("T2")
                              else "mid tones not fully neutral"))
    return out

def fit_picks(picks, prm=DEFAULTS, log=None):
    from scipy.optimize import least_squares
    log = log or (lambda s: None)
    prm = dict(DEFAULTS, **prm)
    X = np.asarray(picks, np.float64)
    y = lum(X)
    k = len(X)
    T1 = {}
    for i, c in enumerate(CH):
        x = X[:, i]
        o = np.argsort(x)
        xs, ys = x[o], y[o]
        lo, hi = float(np.log10(xs[0])), float(np.log10(xs[-1]))
        if hi - lo < 1e-3:
            lo, hi = lo - 1e-3, hi
        p = None
        if k >= 2 and xs[-1] > xs[0] and ys[-1] > ys[0]:
            g = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
            p = {"o": float(ys[0] - g * xs[0]), "g": float(g), "gamma": 1.0}
            if k >= 3:
                def res(v):
                    out = v[0] + v[1] * xs ** v[2]
                    return np.log10(np.maximum(out, 1e-6)) - np.log10(ys)
                r = least_squares(res, [p["o"], p["g"], 1.0],
                                  bounds=([-1, 1e-3, prm["gamma_lo"]], [1, 50, prm["gamma_hi"]]))
                p = {"o": float(r.x[0]), "g": float(r.x[1]), "gamma": float(r.x[2])}
        if p is None:
            g = float(np.exp(np.mean(np.log(ys / xs))))
            p = {"o": 0.0, "g": g, "gamma": 1.0}
        p.update(lo=lo, hi=hi)
        T1[c] = p
    Ymin, Ymax = float(y.min()), float(y.max())
    return {"prm": prm, "T1": T1, "T2": None, "anchors": [], "bands": [], "picks": k,
            "picks_y": (Ymin, Ymax)}

def _delta_eval(lx, d_inner, lo, hi):
    d = d_inner(np.clip(lx, lo, hi))
    d_hi = d_inner(np.array([hi]))[0]
    top = d_hi * np.clip(lx / hi, 0, 1) if hi < 0 else 0.0 * lx
    return np.where(lx > hi, top, d)

def lgg_fit(x, y, glo, ghi):
    if not (x[0] < x[1] < x[2] and y[0] < y[1] < y[2]):
        return None

    def og(gm):
        g = (y[2] - y[0]) / (x[2] ** gm - x[0] ** gm)
        return y[0] - g * x[0] ** gm, g

    def err(gm):
        o, g = og(gm)
        v = o + g * x[1] ** gm
        return (np.log10(max(v, 1e-6)) - np.log10(y[1])) ** 2

    gm = minimize_scalar(err, bounds=(glo, ghi), method="bounded").x
    o, g = og(gm)
    return {"o": float(o), "g": float(g), "gamma": float(gm),
            "lo": float(np.log10(x[0])), "hi": float(np.log10(x[2]))}

IDENT_LGG = {"o": 0.0, "g": 1.0, "gamma": 1.0, "lo": -3.0, "hi": -0.01}

def lgg_apply(x, p):
    lx = np.log10(np.maximum(x, 1e-6))

    def inner(l):
        v = p["o"] + p["g"] * (10 ** l) ** p["gamma"]
        return np.log10(np.maximum(v, 1e-6)) - l
    return (10 ** (lx + _delta_eval(lx, inner, p["lo"], p["hi"]))).astype(np.float32)

def curve_make(xc, y, limit):
    u, v = np.log10(xc), np.log10(y)
    o = np.argsort(u)
    u, v = u[o], v[o]
    d = v - u
    if len(d) >= 3:
        d[1:-1] = 0.25 * d[:-2] + 0.5 * d[1:-1] + 0.25 * d[2:]
    hit = int((np.abs(d) > limit).sum())
    d = np.clip(d, -limit, limit)
    v = np.maximum.accumulate(u + d + 1e-4 * np.arange(len(d)))
    keep = np.r_[True, np.diff(u) > 1e-4]
    return {"u": u[keep].tolist(), "v": v[keep].tolist(), "hit": hit}

def curve_apply(x, c):
    u, v = np.asarray(c["u"]), np.asarray(c["v"])
    if len(u) < 2:
        return x.astype(np.float32)
    lx = np.log10(np.maximum(x, 1e-6))
    pch = PchipInterpolator(u, v - u)
    return (10 ** (lx + _delta_eval(lx, pch, u[0], u[-1]))).astype(np.float32)

def stage1(X, M):
    T1 = M.get("T1") if M else None
    if not T1:
        return np.asarray(X, np.float32).copy()
    return np.stack([lgg_apply(X[..., i], T1[c]) for i, c in enumerate(CH)], -1)

def stage2(X, M):
    T2 = M.get("T2") if M else None
    if not T2:
        return np.asarray(X, np.float32).copy()
    return np.stack([curve_apply(X[..., i], T2[c]) for i, c in enumerate(CH)], -1)

def full(X, M, amount=None):
    if not M:
        return np.asarray(X, np.float32).copy()
    s = M["prm"]["amount"] if amount is None else amount
    Y = stage2(stage1(X, M), M)
    if s != 1.0:
        lx, ly = np.log(np.maximum(X, 1e-6)), np.log(np.maximum(Y, 1e-6))
        Y = np.exp((1 - s) * lx + s * ly).astype(np.float32)
    return Y

def _mean_shift(C, h, n_min):
    c = np.zeros(2)
    m = None
    for _ in range(50):
        m = np.hypot(C[:, 0] - c[0], C[:, 1] - c[1]) <= h
        if m.sum() < n_min:
            return None, m
        nc = np.median(C[m], axis=0)
        if np.hypot(*(nc - c)) < 1e-4:
            break
        c = nc
    return c, m

def fit(P, prm=DEFAULTS, log=None):
    log = log or (lambda s: None)
    prm = dict(DEFAULTS, **prm)
    M = {"prm": prm, "T1": None, "T2": None}
    anchors, x = [], None
    trace = []
    probe = np.logspace(-3, 0, 61).astype(np.float32)
    probe3 = np.stack([probe] * 3, -1)
    prev = np.log10(stage1(probe3, M) / probe3[..., :1])
    passes = int(np.clip(prm.get("passes", STAGE1_PASSES), 0, STAGE1_MAX_PASSES))
    if passes:
        log("Stage 1 passes: Δ change of the curve (decades), anchor color in the input (log R/G B/G)")
    for k in range(passes):
        Xc = stage1(P, M)
        Y, S = lum(Xc), sat(Xc)
        pts, anchors = [], []
        for name, lo, hi in prm["anchors"]:
            a, b = np.percentile(Y, [lo, hi])
            band = (Y >= a) & (Y <= b)
            sc = float(np.percentile(S[band], prm["low_sat"]))
            m = band & (S <= sc)
            pts.append(np.median(P[m], axis=0))
            anchors.append({"name": name, "lo": float(a), "hi": float(b), "sat": sc,
                            "n": int(m.sum())})
        x = np.array(pts)
        y = lum(x)
        T1 = {}
        for i, c in enumerate(CH):
            p = lgg_fit(x[:, i], y, prm["gamma_lo"], prm["gamma_hi"])
            if p is None:
                log(f"Stage 1: channel {c} -- anchors not monotonic, left unchanged")
                p = dict(IDENT_LGG)
            T1[c] = p
        M["T1"] = T1
        cur = np.log10(stage1(probe3, M) / probe3[..., :1])
        dlt = float(np.abs(cur - prev).max())
        prev = cur
        L = np.log10(np.maximum(x, 1e-9))
        trace.append({"x": x.tolist(), "y": y.tolist(), "n": [a["n"] for a in anchors],
                      "delta": dlt})
        log(f"  {k + 1:2d}  Δ {dlt:.4f}  " + "  ".join(
            f"{'SMH'[j]} {L[j, 0] - L[j, 1]:+.3f} {L[j, 2] - L[j, 1]:+.3f}" for j in range(len(anchors))))
    if passes:
        log("  anchors  " + "  ".join(f"{'SMH'[j]} log Y {np.log10(max(lum(x[j]), 1e-9)):.2f} n {a['n']}"
                                      for j, a in enumerate(anchors)))
        log("  gamma    " + "  ".join(f"{c} {M['T1'][c]['gamma']:.2f}" for c in CH))
    M["anchors"] = anchors
    M["trace"] = trace
    X1 = stage1(P, M)
    bands = []
    if prm["stage2"]:
        Y1, C1 = lum(X1), chroma(X1)
        edges = np.percentile(Y1, prm["knot_edges"])
        n_min = int(np.clip(prm["min_grey"] * len(P) / MIN_GREY_POOL, MIN_GREY_FLOOR, prm["min_grey"]))
        if n_min < prm["min_grey"]:
            log(f"Stage 2: small group ({len(P)} samples) -- clusters need {n_min} pixels "
                f"instead of {prm['min_grey']}")
        pts = []
        for a, b in zip(edges[:-1], edges[1:]):
            band = (Y1 >= a) & (Y1 <= b)
            ctr, m = _mean_shift(C1[band], prm["sat_abs"], n_min)
            rec = {"lo": float(a), "hi": float(b), "center": None, "status": "leer", "n": 0}
            if ctr is not None:
                rec["center"] = [float(ctr[0]), float(ctr[1])]
                rec["n"] = int(m.sum())
                if np.hypot(*ctr) > prm["max_shift"]:
                    rec["status"] = "verworfen"
                else:
                    rec["status"] = "ok"
                    pts.append(np.median(X1[band][m], axis=0))
            bands.append(rec)
        if len(pts) >= 2:
            pts = np.array(pts)
            yy = lum(pts)
            M["T2"] = {c: curve_make(pts[:, i], yy, prm["limit"]) for i, c in enumerate(CH)}
        log("Stage 2 bands: log Y range, status, cluster center (log R/G B/G), pixels")
        for r in bands:
            st = {"ok": "gray", "verworfen": "colored", "leer": "empty"}[r["status"]]
            ctr = (f"{r['center'][0]:+.3f} {r['center'][1]:+.3f}  n {r['n']}"
                   if r["center"] is not None else "")
            lo, hi = (float(np.log10(max(r[k], 1e-9))) for k in ("lo", "hi"))
            log(f"  {lo:5.2f} … {hi:5.2f}  {st:8s}{ctr}")
        if M["T2"]:
            hits = {c: M["T2"][c]["hit"] for c in CH if M["T2"][c]["hit"]}
            if hits:
                log(f"Stage 2 at the limit ±{prm['limit']} decades: {hits}")
        else:
            log("Stage 2: too few bands with gray -- not applied")
    M["bands"] = bands
    return M

CONV_DONE = 0.003
CONV_SETTLE = 0.01
CONV_RATIO = 0.8
CAST_NEUTRAL = 0.01
CAST_SLIGHT = 0.03
CAST_STRONG = 0.08
CAST_NAMES = ("red", "magenta", "blue", "azure", "cyan", "green", "yellow", "orange")
HIGH_BAND = 93.0

def s1_convergence(trace):
    d = [t["delta"] for t in trace or []]
    if not d:
        return None
    if d[-1] < CONV_DONE:
        return "converged"
    falling = len(d) < 2 or d[-1] < CONV_RATIO * d[-2]
    if d[-1] < CONV_SETTLE and falling:
        return "settling"
    return "drifting"

def cast_name(rg, bg):
    m = float(np.hypot(rg, bg))
    if m < CAST_NEUTRAL:
        return "neutral"
    k = int(np.round(np.degrees(np.arctan2(bg, rg)) / 45.0)) % 8
    name = CAST_NAMES[k]
    if m < CAST_SLIGHT:
        return "slight " + name
    if m > CAST_STRONG:
        return "strong " + name
    return name

def band_strip(bands):
    sym = {"ok": "✓", "verworfen": "✗", "leer": "·"}
    n = [sum(r["status"] == s for r in bands) for s in ("ok", "verworfen", "leer")]
    return " ".join(sym[r["status"]] for r in bands), n

def highlights_unsupported(bands, prm=DEFAULTS):
    edges = list(prm.get("knot_edges", DEFAULTS["knot_edges"]))
    hi = [r for r, lo in zip(bands, edges[:-1]) if lo >= HIGH_BAND]
    return bool(bands) and not any(r["status"] == "ok" for r in hi)

FINE = list(np.linspace(1, 90, 18)) + [92, 94, 96, 97, 98, 98.75, 99.5]

def neutral_curve(X, pct, low_sat=10.0):
    Y, S = lum(X), sat(X)
    edges = np.percentile(Y, pct)
    cx, rr, bb = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        band = (Y >= a) & (Y <= b)
        if band.sum() < 20:
            continue
        m = band & (S <= np.percentile(S[band], low_sat))
        med = np.median(X[m], axis=0)
        L = np.log10(np.maximum(med, 1e-6))
        cx.append(np.log10(lum(med))); rr.append(L[0] - L[1]); bb.append(L[2] - L[1])
    return np.array(cx), np.array(rr), np.array(bb)

def scene_dev(A, scenes, M, prm=DEFAULTS, low_sat=10.0):
    out = np.full((len(scenes), 2), np.nan)
    for j, (a, b) in enumerate(scenes):
        P = A["samples"][a:b].reshape(-1, 3)
        P = P[(P.min(1) > prm["lin_min"]) & (P.max(1) < prm["lin_max"])]
        if len(P) < 500:
            continue
        if len(P) > 30000:
            P = P[np.linspace(0, len(P) - 1, 30000).astype(int)]
        X = full(P, M)
        S = sat(X)
        m = S <= np.percentile(S, low_sat)
        L = np.log10(np.maximum(X[m], 1e-6))
        out[j] = (np.median(L[:, 0] - L[:, 1]), np.median(L[:, 2] - L[:, 1]))
    return out

def grey_masks(code, M, crop_frac):
    X1 = stage1(to_lin(code), M)
    Y, S = lum(X1), sat(X1)
    m1 = np.zeros(Y.shape, bool)
    for a in M.get("anchors", []):
        m1 |= (Y >= a["lo"]) & (Y <= a["hi"]) & (S <= a["sat"])
    C = chroma(X1)
    ok = np.zeros(Y.shape, bool)
    rej = np.zeros(Y.shape, bool)
    h = M["prm"]["sat_abs"]
    for r in M.get("bands", []):
        if r["center"] is None:
            continue
        m = (Y >= r["lo"]) & (Y <= r["hi"]) & \
            (np.hypot(C[..., 0] - r["center"][0], C[..., 1] - r["center"][1]) <= h)
        if r["status"] == "ok":
            ok |= m
        else:
            rej |= m
    y0, y1, x0, x1 = crop_box(code.shape, crop_frac)
    win = np.zeros(Y.shape, bool)
    win[y0:y1, x0:x1] = True
    return m1 & win, ok & win, rej & win

LUT_N = 4096

def code_curve(M, version=2, n=LUT_N):
    v = np.linspace(0, 1, n, dtype=np.float32)
    X = np.stack([to_lin(v)] * 3, -1)
    if not M:
        Y = X
    elif version == 1:
        Y = stage1(X, M)
    else:
        Y = full(X, M)
    return to_code(Y)

TRIM_TOP = -0.3

def identity_curve(n=LUT_N):
    v = np.linspace(0, 1, n, dtype=np.float32)
    return np.stack([v] * 3, -1)

def eff_trims(gs):
    if not gs.get("trim_on", True):
        return 0.0, 0.0
    return gs["trim_rg"], gs["trim_bg"]

def eff_in(gs):
    if not gs.get("trim_in_on", True) or gs.get("est") == "orig":
        return 0.0, 0.0
    return float(gs.get("trim_in_rg", 0.0)), float(gs.get("trim_in_bg", 0.0))

def trim_curve(trim_rg, trim_bg, n=LUT_N):
    if not (trim_rg or trim_bg):
        return None
    return adjust_curve(identity_curve(n), 1.0, trim_rg, trim_bg)

def compose(first, then):
    if first is None:
        return then
    v = np.linspace(0, 1, len(then), dtype=np.float32)
    return np.stack([np.interp(first[:, c], v, then[:, c]) for c in range(3)], -1).astype(np.float32)

def unmap_log(curve, lx):
    v = np.linspace(0, 1, len(curve), dtype=np.float32)
    xin = to_lin(v).astype(np.float64)
    ok = xin > 1e-6
    out = []
    for c in range(3):
        y = np.log10(np.maximum(to_lin(curve[:, c]).astype(np.float64)[ok], 1e-9))
        out.append(float(np.interp(lx[c], y, np.log10(xin[ok]))))
    return out

def adjust_curve(curve, amount=1.0, trim_rg=0.0, trim_bg=0.0):
    n = len(curve)
    v = np.linspace(0, 1, n, dtype=np.float32)
    x = to_lin(v).astype(np.float64)
    y = to_lin(curve).astype(np.float64)
    ok = x > 1e-6
    lx = np.log10(np.where(ok, x, 1.0))
    d = np.where(ok[:, None], np.log10(np.maximum(y, 1e-9) / np.where(ok, x, 1.0)[:, None]), 0.0)
    d *= amount
    w = np.where(lx <= TRIM_TOP, 1.0, np.clip(lx / TRIM_TOP, 0, 1)) * ok
    d[:, 0] += trim_rg * w
    d[:, 2] += trim_bg * w
    out = to_code(x[:, None] * 10 ** d)
    out[~ok] = curve[~ok] if amount else v[~ok, None]
    return np.maximum.accumulate(np.clip(out, 0, 1), axis=0).astype(np.float32)

EDGE_FLOOR = float(np.log10(DEFAULTS["lin_min"]))
EDGE_DEFAULTS = {"shadows": True, "highlights": False}

def edge_curve(curve, support, clamp_lo=True, clamp_hi=False):
    n = len(curve)
    v = np.linspace(0, 1, n, dtype=np.float32)
    x = to_lin(v).astype(np.float64)
    ok = x > 1e-6
    lx = np.log10(np.where(ok, x, 1e-6))
    y = to_lin(curve).astype(np.float64)
    d = np.log10(np.maximum(y, 1e-9) / np.where(ok, x, 1.0)[:, None])
    out = d.copy()
    for c in range(3):
        lo, hi = support[c]
        floor = EDGE_FLOOR if lo > EDGE_FLOOR + 0.05 else lo - 0.5
        dlo = float(np.interp(lo, lx, d[:, c]))
        dhi = float(np.interp(hi, lx, d[:, c]))
        m = lx < lo
        if clamp_lo:
            out[m, c] = dlo
        else:
            w = np.clip((lx[m] - floor) / max(lo - floor, 1e-6), 0, 1)
            out[m, c] = dlo * w
        m = lx > hi
        if clamp_hi:
            out[m, c] = dhi
        else:
            w = np.clip(lx[m] / min(hi, -1e-6), 0, 1)
            out[m, c] = dhi * w
    res = to_code(x[:, None] * 10 ** out)
    res[~ok] = curve[~ok]
    return np.maximum.accumulate(np.clip(res, 0, 1), axis=0).astype(np.float32)

def map_lin(X, curve):
    v = np.linspace(0, 1, len(curve), dtype=np.float32)
    C = to_code(X)
    out = np.empty_like(C)
    for c in range(3):
        out[..., c] = np.interp(C[..., c], v, curve[:, c])
    return to_lin(out)

def seg_subset(A, a, b, prm=DEFAULTS):
    cache = A.setdefault("_segsub", {})
    P = cache.get((a, b))
    if P is None:
        P = A["samples"][a:b].reshape(-1, 3)
        P = P[(P.min(1) > prm["lin_min"]) & (P.max(1) < prm["lin_max"])]
        if len(P) > 30000:
            P = P[np.linspace(0, len(P) - 1, 30000).astype(int)]
        cache[(a, b)] = P
    return P

def seg_median(A, a, b):
    cache = A.setdefault("_segmed", {})
    m = cache.get((a, b))
    if m is None:
        P = A["samples"][a:b].reshape(-1, 3)
        m = np.median(P[:: max(1, len(P) // 20000)], 0)
        cache[(a, b)] = m
    return m

def seg_dev(P, curve, low_sat=10.0):
    if len(P) < 500:
        return (np.nan, np.nan)
    X = map_lin(P, curve)
    S = sat(X)
    m = S <= np.percentile(S, low_sat)
    L = np.log10(np.maximum(X[m], 1e-6))
    return (float(np.median(L[:, 0] - L[:, 1])), float(np.median(L[:, 2] - L[:, 1])))

def scene_dev_map(A, scenes, curves, prm=DEFAULTS, low_sat=10.0):
    out = np.full((len(scenes), 2), np.nan)
    for j, (a, b) in enumerate(scenes):
        if curves[j] is None:
            continue
        out[j] = seg_dev(seg_subset(A, a, b, prm), curves[j], low_sat)
    return out

def write_cube(path, curve, comments=()):
    n = len(curve)
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for c in comments:
            fh.write(f"# {c}\n")
        fh.write(f'TITLE "{name}"\n')
        fh.write(f"LUT_1D_SIZE {n}\n")
        fh.write("LUT_1D_INPUT_RANGE 0.0 1.0\n")
        for r, g, b in curve:
            fh.write(f"{r:.6f} {g:.6f} {b:.6f}\n")

def read_cube(path):
    com, rows, n = [], [], None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            t = ln.strip()
            if not t:
                continue
            if t.startswith("#"):
                com.append(t[1:].strip())
                continue
            k = t.split()[0].upper()
            if k == "LUT_1D_SIZE":
                n = int(t.split()[1])
            elif k == "LUT_3D_SIZE":
                raise ValueError("3D LUT -- only 1D LUTs (as cineColor writes them)")
            elif k in ("TITLE", "LUT_1D_INPUT_RANGE", "DOMAIN_MIN", "DOMAIN_MAX"):
                continue
            else:
                rows.append([float(v) for v in t.split()[:3]])
    c = np.asarray(rows, np.float64)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) < 2 or (n is not None and len(c) != n):
        raise ValueError("not a 1D .cube with 3 columns")
    if len(c) != LUT_N:
        x0 = np.linspace(0, 1, len(c))
        x1 = np.linspace(0, 1, LUT_N)
        c = np.stack([np.interp(x1, x0, c[:, i]) for i in range(3)], -1)
    return c.astype(np.float32), com

def cube_group_info(com):
    for t in com:
        if t.startswith(GROUP_TAG):
            try:
                d = json.loads(t[len(GROUP_TAG):].strip())
                if isinstance(d, dict):
                    return d
            except ValueError:
                pass
    d = {}
    for t in com:
        if t.startswith("Group:") and "name" not in d:
            d["name"] = t[len("Group:"):].split(",")[0].strip()
        elif t.startswith("Film:") and "film" not in d:
            d["film"] = t[len("Film:"):].strip()
    return d

def curve_to_text(c):
    import base64
    return base64.b64encode(np.ascontiguousarray(c, np.float32).tobytes()).decode("ascii")

def curve_from_text(t):
    import base64
    c = np.frombuffer(base64.b64decode(t), np.float32).reshape(-1, 3)
    return c.copy()

EST = ("orig", "s1", "s2", "s12", "picks", "lut")
EST_NAME = {"orig": "Original", "s1": "Stage 1", "s2": "Stage 2", "s12": "Stage 1+2",
            "picks": "Picks", "lut": "LUT"}
EST_LUT = {"orig": 0, "s1": 1, "s2": 2, "s12": 2, "picks": 2, "lut": 2}

def est_passes(gs):
    if gs.get("est") == "s2":
        return 0
    return max(1, int(gs.get("passes", STAGE1_PASSES)))

GROUP_TAG = "cineColor-group:"

def lut_comments(film, folder, nframes, fam, M, group, nseg, gset=None, frames=None):
    lines = [f"Film: {film}",
             f"cineColorQt -- {folder}",
             f"Material: {nframes} {fam.upper()}, Rec.709-Code -> Rec.709-Code",
             f"Group: {group}, {nseg} segment(s)" + (f", frames {frames}" if frames else ""),
             time.strftime("geschrieben %Y-%m-%d %H:%M")]
    tag = {"name": group, "film": film}
    if gset is not None:
        tag.update({k: gset[k] for k in GROUP_DEFAULTS})
    if M is not None and M.get("imported"):
        tag["imported_from"] = {k: M["imported"].get(k) for k in ("film", "group", "file")}
    lines.append(GROUP_TAG + " " + json.dumps(tag, ensure_ascii=False))
    tin = (0.0, 0.0)
    if gset is not None:
        tin = eff_in(gset)
        lines.append(f"Estimator: {EST_NAME[gset['est']]}, amount {gset['amount']:.2f}, "
                     f"in trim R/G {tin[0]:+.3f}, B/G {tin[1]:+.3f}, "
                     f"out trim R/G {gset['trim_rg']:+.3f}, B/G {gset['trim_bg']:+.3f}")
    if gset is not None and gset["est"] == "orig" and (gset["trim_rg"] or gset["trim_bg"] or any(tin)):
        lines.append("Original mit Handverschiebung (Trims), keine automatische Korrektur")
        return lines
    if M is None or (gset is not None and gset["est"] == "orig"):
        lines.append("Keine Korrektur (Einheitstransformation)")
        return lines
    if any(tin):
        lines.append("Schaetzung auf dem Material nach der Eingangstrafo (in trim)")
    if M.get("imported"):
        im = M["imported"]
        lines.append(f"Importierte LUT: Film {im.get('film')}, Gruppe {im.get('group')}, "
                     f"Datei {im.get('file')}")
        return lines
    for c in CH:
        if not M.get("T1"):
            lines.append("Stufe 1: aus (Stufe 2 allein)")
            break
        p = M["T1"][c]
        lines.append(f"Stufe 1 {c}: lift {p['o']:+.5f} gain {p['g']:.5f} gamma {p['gamma']:.4f}"
                     f" (Code-linear)")
    lines.append("Stufe 2: " + ("Kurve je Kanal, " + str(sum(r["status"] == "ok" for r in M["bands"]))
                                + " Stuetzpunkte" if M.get("T2") else "nicht angewandt"))
    return lines

GROUP_ALL, GROUP_OFF = "All", "1:1"
GROUP_DEFAULTS = {"est": "s12",
                  "amount": 1.0,
                  "trim_in_rg": 0.0, "trim_in_bg": 0.0,
                  "trim_in_on": True,
                  "trim_rg": 0.0, "trim_bg": 0.0,
                  "trim_on": True,
                  "passes": STAGE1_PASSES,
                  "s2_tol": DEFAULTS["max_shift"]}
LEGACY_PICKS = "_picks_legacy"
LEGACY_SPREAD = "_picks_spread"

def clean_picks(lst):
    out = []
    for q in lst if isinstance(lst, list) else []:
        try:
            out.append({"f": int(q["f"]), "x": float(q["x"]), "y": float(q["y"]),
                        "rgb": [float(v) for v in q["rgb"]][:3]})
        except (KeyError, TypeError, ValueError):
            continue
    return out

def gset_from(g, imported=False):
    if "amount" not in g and "strength" in g:
        g = dict(g, amount=g["strength"])
    out = {}
    for k, v0 in GROUP_DEFAULTS.items():
        if k == "est":
            continue
        try:
            out[k] = type(v0)(g.get(k, v0))
        except (TypeError, ValueError):
            out[k] = v0
    est = g.get("est")
    if est not in EST:
        try:
            lut = int(g.get("lut", 2))
        except (TypeError, ValueError):
            lut = 2
        if lut == 0:
            est = "orig"
        elif imported:
            est = "lut"
        elif lut == 1:
            est = "s1" if out["passes"] > 0 else "orig"
        else:
            est = "s12" if out["passes"] > 0 else "s2"
        if lut != 0 and bool(g.get("picks_on", True)):
            out[LEGACY_PICKS] = True
    elif g.get(LEGACY_PICKS):
        out[LEGACY_PICKS] = True
    out["est"] = est
    if est == "orig" and out["trim_in_on"] and (out["trim_in_rg"] or out["trim_in_bg"]):
        out["trim_rg"] = round(out["trim_rg"] + out["trim_in_rg"], 4) + 0.0
        out["trim_bg"] = round(out["trim_bg"] + out["trim_in_bg"], 4) + 0.0
        out["trim_in_rg"] = out["trim_in_bg"] = 0.0
    if "picks" in g:
        out["picks"] = clean_picks(g["picks"])
    else:
        out["picks"] = []
        out[LEGACY_SPREAD] = True
    if out["passes"] < 1:
        out["passes"] = STAGE1_PASSES
    return out

def default_state():
    return {"film": "", "bounds": None, "assign": {}, "groups": {}, "order": [], "nofit": set(),
            "edges": dict(EDGE_DEFAULTS), "flip": False, "picks": [], "crop": None}

def load_state(folder):
    st = default_state()
    try:
        with open(work_path(folder, STATE_NAME), encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        return st
    st["film"] = str(d.get("film", ""))
    if d.get("version", 1) >= 3:
        b = d.get("bounds")
        st["bounds"] = [int(v) for v in b] if isinstance(b, list) else None
        st["assign"] = {int(k): str(v) for k, v in d.get("assign", {}).items()}
        for name, g in d.get("groups", {}).items():
            im = g.get("imported")
            has_im = isinstance(im, dict) and isinstance(im.get("curve"), str)
            st["groups"][str(name)] = gset_from(g, has_im)
            if has_im:
                st["groups"][str(name)]["imported"] = im
            vs = g.get("versions")
            if isinstance(vs, list) and len(vs) > 1 and all(isinstance(v, dict) for v in vs):
                st["groups"][str(name)]["versions"] = [gset_from(v, has_im) for v in vs]
                try:
                    i = int(g.get("ver", 0))
                except (TypeError, ValueError):
                    i = 0
                st["groups"][str(name)]["ver"] = min(max(i, 0), len(vs) - 1)
        st["order"] = [str(v) for v in d.get("order", []) if str(v) in st["groups"]]
        st["nofit"] = {int(v) for v in d.get("nofit", [])}
        e = d.get("edges", {})
        st["edges"] = {k: bool(e.get(k, v)) for k, v in EDGE_DEFAULTS.items()}
        st["flip"] = bool(d.get("flip", False))
        st["crop"] = clean_crop(d.get("crop"))
        st["picks"] = clean_picks(d.get("picks", []))
    else:
        for v in d.get("excluded_starts", []):
            st["assign"][int(v)] = GROUP_OFF
        for v in d.get("included_starts", []):
            st["assign"][int(v)] = GROUP_ALL
    return st

def clean_crop(c):
    try:
        y0, y1, x0, x1 = (float(v) for v in c)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= y0 < y1 <= 1.0 and 0.0 <= x0 < x1 <= 1.0 and y1 - y0 >= 0.1 and x1 - x0 >= 0.1):
        return None
    return (round(y0, 4), round(y1, 4), round(x0, 4), round(x1, 4))

def save_state(folder, film, bounds, assign, groups, order, nofit=(), edges=None, flip=False,
               picks=(), crop=None):
    path = work_path(folder, STATE_NAME, make=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"version": 3, "film": film,
                   "bounds": None if bounds is None else [int(v) for v in bounds],
                   "assign": {str(int(k)): v for k, v in sorted(assign.items())},
                   "groups": groups, "order": order,
                   "nofit": sorted(int(v) for v in nofit),
                   "edges": edges or dict(EDGE_DEFAULTS), "flip": bool(flip),
                   "picks": list(picks),
                   "crop": None if crop is None else list(crop)}, fh, indent=1)
    os.replace(tmp, path)
