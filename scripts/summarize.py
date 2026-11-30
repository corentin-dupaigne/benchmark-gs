#!/usr/bin/env python3
"""Tableau récapitulatif méthode × scène : PSNR, SSIM, LPIPS, temps, VRAM, statut.

    python -I scripts/summarize.py [--runs ~/runs] [--csv out.csv] [--md out.md]

Sources : <runs>/<scene>_x4/<method>/results-*.json (métriques, nb_info.total_train_time),
<runs>/logs/<scene>_x4-<method>.summary.txt (VRAM pic − base, temps wall),
<runs>/bench_status.tsv (dernier statut et raison d'échec, écrit par run_all.sh).
"""
import argparse
import csv
import json
import os
from pathlib import Path

METHODS = ["2d-gaussian-splatting", "pgsr", "gaussian-opacity-fields", "3dgs-mcmc", "scaffold-gs",
           "mip-splatting", "gsplat", "gaussian-splatting"]
SCENES = ["office", "delivery_area", "terrains"]


def read_kv(path):
    d = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.expanduser("~/runs"))
    ap.add_argument("--csv"); ap.add_argument("--md")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    status = {}
    st = runs / "bench_status.tsv"
    if st.exists():
        for r in csv.DictReader(st.open(), delimiter="\t"):
            status[(r["scene"], r["method"])] = (r["status"], r["reason"], r["time"])
    rows = []
    for s in SCENES:
        for m in METHODS:
            out = runs / f"{s}_x4" / m
            res = sorted(out.glob("results-*.json"), key=lambda p: int(p.stem.split("-")[1])) if out.exists() else []
            summ = read_kv(runs / "logs" / f"{s}_x4-{m}.summary.txt")
            row = dict(scene=s, method=m, psnr="", ssim="", lpips="", train_min="", wall_min="", vram_gb="",
                       status="", reason="")
            if res and list(out.glob("checkpoint-*")):
                r = json.loads(res[-1].read_text())
                mt = r.get("metrics", {})
                row.update(psnr=f"{mt.get('psnr', float('nan')):.2f}", ssim=f"{mt.get('ssim', float('nan')):.3f}",
                           lpips=f"{mt.get('lpips', float('nan')):.3f}",
                           train_min=f"{r.get('nb_info', {}).get('total_train_time', float('nan'))/60:.1f}",
                           status="OK")
                if summ.get("exit_code") == "0":
                    row["wall_min"] = f"{int(summ['wall_time_s'])/60:.1f}"
                    row["vram_gb"] = f"{int(summ['vram_peak_minus_baseline_MiB'])/1024:.1f}"
            elif (s, m) in status:
                stt, why, t = status[(s, m)]
                if stt == "RUNNING":
                    row.update(status="interrompu", reason=f"démarré le {t}, jamais terminé (en cours, ou arrêt brutal)")
                else:
                    row.update(status="échec" if stt != "OK" else "incomplet", reason=f"{why} ({t})")
                if summ.get("vram_peak_minus_baseline_MiB"):
                    row["vram_gb"] = f"{int(summ['vram_peak_minus_baseline_MiB'])/1024:.1f}"
            else:
                row["status"] = "pas encore lancé"
            rows.append(row)

    hdr = ["scène", "méthode", "PSNR", "SSIM", "LPIPS", "entraînement (min)", "wall (min)", "VRAM pic (Go)", "statut"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        stat = r["status"] + (f" — {r['reason']}" if r["reason"] else "")
        lines.append("| " + " | ".join([r["scene"], r["method"], r["psnr"], r["ssim"], r["lpips"], r["train_min"],
                                         r["wall_min"], r["vram_gb"], stat]) + " |")
    md = "\n".join(lines)
    print(md)
    if a.md:
        Path(a.md).write_text(md + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
