#!/usr/bin/env python3
"""Sanity-check a converted COLMAP dataset: NerfBaselines loading, image sizes, reprojection error.
Usage: verify_dataset.py <dataset_dir> [<raw_calib_dir>]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from nerfbaselines.datasets.colmap import load_colmap_dataset


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
                     [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
                     [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]])


def parse(sparse):
    cams = {}
    for l in (sparse / "cameras.txt").read_text().splitlines():
        if l and not l.startswith("#"):
            e = l.split(); cams[e[0]] = (int(e[2]), int(e[3]), np.array(e[4:8], float))
    pts3d = {}
    for l in (sparse / "points3D.txt").read_text().splitlines():
        if l and not l.startswith("#"):
            e = l.split(); pts3d[int(e[0])] = np.array(e[1:4], float)
    body = [l for l in (sparse / "images.txt").read_text().splitlines() if not l.startswith("#")]
    imgs = []
    for i in range(0, len(body), 2):
        e = body[i].split()
        p = np.array(body[i + 1].split(), float).reshape(-1, 3) if body[i + 1].strip() else np.zeros((0, 3))
        imgs.append((e[9], e[8], np.array(e[1:5], float), np.array(e[5:8], float), p))
    return cams, pts3d, imgs


def reproj(cams, pts3d, imgs):
    errs = []
    for _, cid, q, t, obs in imgs:
        fx, fy, cx, cy = cams[cid][2]
        R = qvec2rot(q)
        for x, y, pid in obs:
            if pid < 0:
                continue
            Xc = R @ pts3d[int(pid)] + t
            u, v = fx * Xc[0] / Xc[2] + cx, fy * Xc[1] / Xc[2] + cy
            errs.append(np.hypot(u - x, v - y))
    return np.array(errs)


def main():
    d = Path(sys.argv[1])
    cams, pts3d, imgs = parse(d / "sparse/0")
    print(f"== {d.name}")
    for cid, (w, h, p) in cams.items():
        print(f"  cam {cid}: {w}x{h} fx={p[0]:.3f} fy={p[1]:.3f} cx={p[2]:.3f} cy={p[3]:.3f}")
    bad = [n for n, cid, *_ in imgs if Image.open(d / "images" / n).size != cams[cid][:2]]
    print(f"  images.txt: {len(imgs)} entries, files: {len(list((d/'images').iterdir()))}, size mismatches: {len(bad)}")
    e = reproj(cams, pts3d, imgs)
    print(f"  reprojection error (px, scaled): median={np.median(e):.3f} mean={e.mean():.3f} n={len(e)}")
    if len(sys.argv) > 2:
        c0, p0, i0 = parse(Path(sys.argv[2]))
        e0 = reproj(c0, p0, i0)
        print(f"  reprojection error (px, original): median={np.median(e0):.3f} -> ratio {np.median(e0)/np.median(e):.2f} (expect ~4)")
    for split in ("train", "test"):
        ds = load_colmap_dataset(d, split=split, features=frozenset({"points3D_xyz", "points3D_rgb"}))
        sizes = {tuple(s) for s in ds["cameras"].image_sizes.tolist()}
        print(f"  NB loader [{split}]: {len(ds['image_paths'])} images, sizes={sizes}, "
              f"points3D={len(ds['points3D_xyz'])}")
    print("  test:", (d / "test_list.txt").read_text().split())


if __name__ == "__main__":
    main()
