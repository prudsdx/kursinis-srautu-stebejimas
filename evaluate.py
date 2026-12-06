"""Testavimo rezultatų skaičiavimas pagal priėmimo kriterijus (R2, R3, R5, R10, R11, R12).

1) Vieno paleidimo įvertinimas pagal rankinį žymėjimą:
    python evaluate.py results/20261205_201500_yolo26n --gt ground_truth/video1.yaml

2) Kelių paleidimų palyginimas (R8, R9) – FPS, kirtimai, RAM:
    python evaluate.py --compare results/*
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml


def load_zone_log(run):
    rows = defaultdict(dict)  # zona -> {sekundė: (count, alert_active)}
    with open(run / "zones.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["zone"]][int(r["video_t_s"])] = (int(r["count"]), int(r["alert_active"]), float(r["ram_mb"]))
    return rows


def pct_error(pred, true):
    return None if true == 0 else round(abs(pred - true) / true * 100, 1)


def evaluate(run, gt_path):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    gt = yaml.safe_load(Path(gt_path).read_text(encoding="utf-8"))
    log = load_zone_log(run)
    res = {"run": run.name, "model": summary["model"], "avg_processing_fps": summary["avg_processing_fps"]}

    # R2 – linijos kirtimai
    if "line_in" in gt:
        res["R2_line_in"] = {"system": summary["line_in"], "manual": gt["line_in"],
                             "error_pct": pct_error(summary["line_in"], gt["line_in"])}
        res["R2_line_out"] = {"system": summary["line_out"], "manual": gt["line_out"],
                              "error_pct": pct_error(summary["line_out"], gt["line_out"])}

    # R3 – zonos užimtumas atskiromis sekundėmis
    if gt.get("zone_counts"):
        diffs = []
        for item in gt["zone_counts"]:
            pred = log[item["zone"]].get(int(item["t"]), (None,))[0]
            if pred is not None:
                diffs.append({"t": item["t"], "zone": item["zone"], "system": pred, "manual": item["count"],
                              "abs_error": abs(pred - item["count"])})
        res["R3_zone_counts"] = diffs
        if diffs:
            res["R3_mae"] = round(sum(d["abs_error"] for d in diffs) / len(diffs), 2)

    # R5 – įspėjimų tikslumas ir atkuriamumas (kiekviena sekundė kiekvienoje zonoje)
    if "congestion" in gt:
        tp = fp = fn = tn = 0
        for zone, secs in log.items():
            truth = {s for c in gt["congestion"] if c["zone"] == zone
                     for s in range(int(c["start"]), int(c["end"]) + 1)}
            for s, (_, active, _) in secs.items():
                t = s in truth
                tp += active and t
                fp += active and not t
                fn += (not active) and t
                tn += (not active) and not t
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
        res["R5_alerts"] = {"tp_s": tp, "fp_s": fp, "fn_s": fn, "tn_s": tn,
                            "precision": round(precision, 3) if precision is not None else None,
                            "recall": round(recall, 3) if recall is not None else None,
                            "f1": round(f1, 3) if f1 is not None else None}

    # R11 – įspėjimo vėlavimas
    delays = []
    with open(run / "events.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["event"] == "START":
                delays.append((float(r["delay_s"]), float(r["wall_delay_s"])))
    if delays:
        res["R11_max_delay_video_s"] = max(d[0] for d in delays)
        res["R11_max_delay_wall_s"] = max(d[1] for d in delays)
    res["alert_starts"] = len(delays)

    # R10 – ar išsaugota kas nors daugiau nei skaičiai ir šilumos žemėlapis
    allowed = {"zones.csv", "events.csv", "summary.json", "heatmap.png", "heatmap_acc.npy", "evaluation.json"}
    extra = [p.name for p in run.iterdir() if p.name not in allowed]
    res["R10_extra_files"] = extra
    res["R10_no_personal_data"] = not extra

    # R12 – RAM per paleidimą
    res["R12_ram_mb"] = {"start": summary["ram_start_mb"], "peak": summary["ram_peak_mb"],
                         "end": summary["ram_end_mb"]}
    res["video_seconds"] = summary["video_seconds"]

    (run / "evaluation.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def compare(runs):
    rows = []
    for run in runs:
        p = Path(run) / "summary.json"
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            rows.append([Path(run).name, s["model"], s["device"], s["frames"], s["avg_processing_fps"],
                         s["wall_fps_with_display"], s["line_in"], s["line_out"], s["ram_peak_mb"]])
    header = ["run", "model", "device", "frames", "avg_fps", "wall_fps", "in", "out", "ram_peak_mb"]
    out = Path("results") / "comparison.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for r in [header] + rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    print("\nIšsaugota:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="results/<paleidimo aplankas>")
    ap.add_argument("--gt", help="rankinio žymėjimo YAML failas")
    ap.add_argument("--compare", nargs="+", help="keli paleidimų aplankai")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
    elif a.run and a.gt:
        evaluate(Path(a.run), a.gt)
    else:
        ap.print_help()
