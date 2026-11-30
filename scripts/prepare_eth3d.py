#!/usr/bin/env python3
"""Convert an ETH3D high-res (dslr_undistorted) scene to a NerfBaselines COLMAP dataset.

Output layout:
    <out>/images/<NAME>.png
    <out>/sparse/0/{cameras,images,points3D}.txt
    <out>/train_list.txt, <out>/test_list.txt   (LLFF hold-8 split on sorted names)

Intrinsics and 2D observations are scaled per axis with sx = W'/W, sy = H'/H,
where W' = round(W / factor). COLMAP puts the origin at the top-left corner of
the top-left pixel, so plain multiplication is exact (no +/-0.5 shift).
The source directory is only read, never written.

Usage: prepare_eth3d.py <raw_scene_dir> <scene> <out_dir> [--factor 4] [--llffhold 8]
"""
import argparse
import os
import sys
from pathlib import Path

from PIL import Image


def read_cameras(path):
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        el = line.split()
        cam_id, model, w, h = el[0], el[1], int(el[2]), int(el[3])
        assert model == "PINHOLE", f"unexpected camera model {model}"
        cams[cam_id] = (w, h, [float(x) for x in el[4:]])
    return cams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_scene_dir")
    ap.add_argument("scene")
    ap.add_argument("out_dir")
    ap.add_argument("--factor", type=float, default=4)
    ap.add_argument("--llffhold", type=int, default=8)
    args = ap.parse_args()

    src = Path(args.raw_scene_dir) / f"{args.scene}_dslr_undistorted" / args.scene
    calib = src / "dslr_calibration_undistorted"
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists and is not empty; remove it first")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)

    # cameras.txt
    cams = read_cameras(calib / "cameras.txt")
    scale = {}
    cam_lines = ["# Camera list with one line of data per camera:",
                 "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
                 f"# Number of cameras: {len(cams)}"]
    for cid, (w, h, (fx, fy, cx, cy)) in cams.items():
        nw, nh = round(w / args.factor), round(h / args.factor)
        sx, sy = nw / w, nh / h
        scale[cid] = (nw, nh, sx, sy, w, h)
        cam_lines.append(f"{cid} PINHOLE {nw} {nh} {fx*sx:.6f} {fy*sy:.6f} {cx*sx:.6f} {cy*sy:.6f}")
    (out / "sparse/0/cameras.txt").write_text("\n".join(cam_lines) + "\n")

    # images.txt (+ image resize)
    lines = (calib / "images.txt").read_text().splitlines()
    header = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    assert len(body) % 2 == 0
    out_lines = list(header)
    names = []
    for i in range(0, len(body), 2):
        el = body[i].split()
        cid, name = el[8], " ".join(el[9:])
        nw, nh, sx, sy, w, h = scale[cid]
        new_name = Path(name).stem + ".png"
        names.append(new_name)
        img = Image.open(src / "images" / name)
        assert img.size == (w, h), f"{name}: size {img.size} != camera {(w, h)}"
        img.convert("RGB").resize((nw, nh), Image.LANCZOS).save(out / "images" / new_name)
        out_lines.append(" ".join(el[:9] + [new_name]))
        pts = body[i + 1].split()
        assert len(pts) % 3 == 0
        new_pts = []
        for j in range(0, len(pts), 3):
            new_pts += [f"{float(pts[j])*sx:.4f}", f"{float(pts[j+1])*sy:.4f}", pts[j + 2]]
        out_lines.append(" ".join(new_pts))
    (out / "sparse/0/images.txt").write_text("\n".join(out_lines) + "\n")

    # points3D.txt is resolution-independent
    (out / "sparse/0/points3D.txt").write_bytes((calib / "points3D.txt").read_bytes())

    # LLFF hold-N split on sorted names (same rule as NerfBaselines' default)
    sorted_names = sorted(names)
    test = [n for k, n in enumerate(sorted_names) if k % args.llffhold == 0]
    train = [n for k, n in enumerate(sorted_names) if k % args.llffhold != 0]
    (out / "train_list.txt").write_text("\n".join(train) + "\n")
    (out / "test_list.txt").write_text("\n".join(test) + "\n")
    print(f"{args.scene}: {len(names)} images -> {len(train)} train / {len(test)} test; "
          + ", ".join(f"cam {c}: {v[4]}x{v[5]} -> {v[0]}x{v[1]}" for c, v in scale.items()))


if __name__ == "__main__":
    main()
