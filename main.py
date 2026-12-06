"""Masinio žmonių srautų stebėjimo ir spūsčių anomalijų aptikimo prototipas.

Srautas: vaizdas -> YOLO aptikimas -> ByteTrack sekimas -> linija, zonos,
šilumos žemėlapis (Supervision) -> įspėjimo modulis -> langas ir CSV žurnalai.

Paleidimas:
    python main.py
    python main.py --model yolov8n.pt --no-show
    python main.py --device cpu --max-seconds 60
"""

import argparse
from collections import deque
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import supervision as sv
import yaml
from ultralytics import YOLO

from alerts import ZoneAlert
from heatmap import LightHeatmap

PERSON_CLASS = 0


def parse_args():
    p = argparse.ArgumentParser(description="Žmonių srautų stebėjimo prototipas")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--video", help="vaizdo failas arba 0 kamerai (perrašo config)")
    p.add_argument("--model", help="yolo26n.pt arba yolov8n.pt (perrašo config)")
    p.add_argument("--device", help="0 (GPU) arba cpu (perrašo config)")
    p.add_argument("--conf", type=float, help="aptikimo slenkstis (perrašo config)")
    p.add_argument("--tracker", help="sekiklio yaml, pvz. bytetrack.yaml (perrašo config)")
    p.add_argument("--imgsz", type=int, help="įvesties dydis (perrašo config)")
    p.add_argument("--min-cross", type=int, help="linijos min_crossing_frames (perrašo config)")
    p.add_argument("--delay", type=int, default=1, help="lango pauzė tarp kadrų ms (pvz., 100 = sulėtinta peržiūra)")
    p.add_argument("--no-show", action="store_true", help="nerodyti lango (tikslesnis FPS)")
    p.add_argument("--max-seconds", type=float, help="apdoroti tik tiek vaizdo sekundžių")
    return p.parse_args()


def load_config(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.video is not None:
        cfg["video"] = args.video
    if args.model is not None:
        cfg["model"] = args.model
    if args.device is not None:
        cfg["device"] = args.device
    if args.conf is not None:
        cfg["conf"] = args.conf
    if args.tracker is not None:
        cfg["tracker"] = args.tracker
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.min_cross is not None:
        cfg["line"]["min_crossing_frames"] = args.min_cross
    if args.no_show:
        cfg["show"] = False
    video = cfg["video"]
    if isinstance(video, str) and video.isdigit():
        cfg["video"] = int(video)
    device = cfg["device"]
    if isinstance(device, str) and device.isdigit():
        cfg["device"] = int(device)
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args)

    cap = cv2.VideoCapture(cfg["video"])
    if not cap.isOpened():
        raise SystemExit(f"Nepavyko atidaryti vaizdo: {cfg['video']}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    is_camera = isinstance(cfg["video"], int) or video_fps <= 0

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + Path(cfg["model"]).stem
    out_dir = Path(cfg["output_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(cfg["model"])
    use_fp16 = bool(cfg.get("half", False)) and cfg["device"] != "cpu"

    # Linija (FR2)
    line = sv.LineZone(
        start=sv.Point(*cfg["line"]["start"]),
        end=sv.Point(*cfg["line"]["end"]),
        triggering_anchors=[sv.Position.BOTTOM_CENTER],
        # kiek kadrų iš eilės žmogus turi būti kitoje pusėje, kad kirtimas būtų užskaitytas;
        # >1 apsaugo nuo „drebėjimo“, kai rėmelio apačia šokinėja per liniją
        minimum_crossing_threshold=int(cfg["line"].get("min_crossing_frames", 1)),
    )
    line_annotator = sv.LineZoneAnnotator(thickness=2, text_scale=0.6)

    # Zonos (FR3) ir jų įspėjimai (FR5)
    palette = sv.ColorPalette.DEFAULT
    zones, zone_annotators, zone_alerts = [], [], []
    for i, z in enumerate(cfg["zones"]):
        zone = sv.PolygonZone(polygon=np.array(z["polygon"], dtype=np.int64))
        zones.append(zone)
        zone_annotators.append(
            sv.PolygonZoneAnnotator(zone=zone, color=palette.by_idx(i), thickness=2, text_scale=0.7)
        )
        zone_alerts.append(
            ZoneAlert(
                name=z["name"],
                threshold=int(z["threshold"]),
                min_duration_s=float(cfg["alert"]["min_duration_s"]),
                repeat_every_s=float(cfg["alert"]["repeat_every_s"]),
                smoothing_s=float(cfg["alert"].get("smoothing_s", 1.0)),
                max_speed=cfg["alert"].get("max_speed"),
            )
        )

    # Šilumos žemėlapis (FR4)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    heatmap = LightHeatmap(frame_w, frame_h, radius=int(cfg["heatmap"]["radius"]))
    heat_opacity = float(cfg["heatmap"]["opacity"])
    box_annotator = sv.BoxAnnotator(thickness=1)
    label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=3)

    # Žurnalai (FR7). Saugomi tik skaičiai, jokių kadrų (NFR2).
    zones_file = open(out_dir / "zones.csv", "w", newline="", encoding="utf-8")
    zones_csv = csv.writer(zones_file)
    zones_csv.writerow(["video_t_s", "zone", "count", "count_smoothed", "speed_h_per_s", "threshold", "alert_active", "line_in", "line_out", "ram_mb"])
    events_file = open(out_dir / "events.csv", "w", newline="", encoding="utf-8")
    events_csv = csv.writer(events_file)
    events_csv.writerow(["video_t_s", "zone", "event", "count", "threshold", "exceeded_at_s", "delay_s", "wall_delay_s"])

    process = psutil.Process()
    ram_start = process.memory_info().rss / 2**20
    ram_peak = ram_start

    frame_idx = 0
    track_hist = {}  # sekimo ID -> deque[(t, kojų x, kojų y)] greičiui skaičiuoti (tik atmintyje)
    seen_ids = set()  # visi kada nors suteikti sekimo ID (R1: kuo mažiau, tuo mažiau ID perjungimų)
    proc_times = []
    stage = {"model_ms": [], "zones_ms": [], "draw_ms": []}  # kur sugaištamas laikas
    last_logged_second = -1
    exceeded_wall = {}  # zona -> sieninis laikas, kai slenkstis viršytas (R11)
    first_frame = None
    t_start = time.perf_counter()
    window = "Srauto stebejimas (tarpas - pauze, q - iseiti)"
    if cfg["show"]:
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)  # didelis kadras sumažinamas iki ekrano
        s = min(1280 / w0, 720 / h0, 1.0)
        cv2.resizeWindow(window, int(w0 * s), int(h0 * s))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if first_frame is None:
                first_frame = frame.copy()

            t0 = time.perf_counter()
            video_t = (time.perf_counter() - t_start) if is_camera else frame_idx / video_fps
            if args.max_seconds and video_t > args.max_seconds:
                break

            # Aptikimas + sekimas (FR1)
            result = model.track(
                frame,
                persist=True,
                tracker=cfg.get("tracker", "bytetrack.yaml"),
                classes=[PERSON_CLASS],
                conf=float(cfg["conf"]),
                imgsz=int(cfg["imgsz"]),
                device=cfg["device"],
                quantize=16 if use_fp16 else None,  # FP16 (anksčiau „half“)
                verbose=False,
            )[0]
            detections = sv.Detections.from_ultralytics(result)
            if detections.tracker_id is not None:
                seen_ids.update(int(i) for i in detections.tracker_id)
            t_model = time.perf_counter()

            # Linijos kirtimai skaičiuojami tik sekamiems žmonėms (reikia ID)
            if detections.tracker_id is not None and len(detections) > 0:
                line.trigger(detections)

            # Kiekvieno žmogaus greitis kūno aukščiais per sekundę (perspektyvai nejautrus)
            speeds = np.zeros(len(detections))
            if detections.tracker_id is not None and len(detections) > 0:
                active = set()
                for k, (box, tid) in enumerate(zip(detections.xyxy, detections.tracker_id)):
                    tid = int(tid)
                    active.add(tid)
                    fx, fy, bh = (box[0] + box[2]) / 2, box[3], max(box[3] - box[1], 1.0)
                    hist = track_hist.setdefault(tid, deque())
                    hist.append((video_t, fx, fy))
                    while hist and video_t - hist[0][0] > 0.5:
                        hist.popleft()
                    dt = video_t - hist[0][0]
                    if dt > 0.2:
                        speeds[k] = np.hypot(fx - hist[0][1], fy - hist[0][2]) / bh / dt
                for tid in list(track_hist):
                    if tid not in active and video_t - track_hist[tid][-1][0] > 2.0:
                        del track_hist[tid]

            masks = [zone.trigger(detections) for zone in zones]
            counts = [int(m.sum()) for m in masks]
            zone_speeds = [float(np.median(speeds[m])) if m.sum() > 0 else 0.0 for m in masks]

            # Įspėjimai
            now_wall = time.perf_counter()
            active_alerts = []
            for za, count, spd in zip(zone_alerts, counts, zone_speeds):
                event = za.update(count, video_t, spd)
                # spūsties sąlyga (daug žmonių IR jie beveik stovi) įvykdyta – nuo čia matuojamas vėlavimas
                if za.above_since is not None and za.name not in exceeded_wall:
                    exceeded_wall[za.name] = now_wall
                if event in ("START", "REPEAT"):
                    exceeded_at = za.above_since
                    wall_delay = now_wall - exceeded_wall.get(za.name, now_wall)
                    events_csv.writerow([
                        f"{video_t:.2f}", za.name, event, f"{za.smoothed:g}", za.threshold,
                        f"{exceeded_at:.2f}", f"{video_t - exceeded_at:.2f}", f"{wall_delay:.2f}",
                    ])
                    print(f"[{video_t:7.1f} s] SPUSTIS zonoje {za.name}: {za.smoothed:g} > {za.threshold} ({event})")
                elif event == "END":
                    events_csv.writerow([f"{video_t:.2f}", za.name, "END", f"{za.smoothed:g}", za.threshold, "", "", ""])
                    print(f"[{video_t:7.1f} s] Spustis zonoje {za.name} baigesi")
                if za.above_since is None:
                    exceeded_wall.pop(za.name, None)
                if za.active:
                    active_alerts.append((za.name, f"{za.smoothed:g}", za.threshold))

            heatmap.add(detections.xyxy, detections.tracker_id)
            t_zones = time.perf_counter()

            # Vaizdas operatoriui (NFR5) – piešiamas tik kai rodomas langas
            if cfg["show"]:
                annotated = heatmap.overlay(frame, heat_opacity)
                for za_annot in zone_annotators:
                    annotated = za_annot.annotate(annotated)
                annotated = box_annotator.annotate(annotated, detections)
                if detections.tracker_id is not None:
                    labels = [f"#{tid}" for tid in detections.tracker_id]
                    annotated = label_annotator.annotate(annotated, detections, labels=labels)
                annotated = line_annotator.annotate(annotated, line_counter=line)

            t_end = time.perf_counter()
            proc_times.append(t_end - t0)
            stage["model_ms"].append((t_model - t0) * 1000)
            stage["zones_ms"].append((t_zones - t_model) * 1000)
            stage["draw_ms"].append((t_end - t_zones) * 1000)

            if cfg["show"]:
                fps_now = 1.0 / np.mean(proc_times[-30:])
                cv2.putText(annotated, f"FPS: {fps_now:.1f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                for k, (name, count, thr) in enumerate(active_alerts):
                    text = f"SPUSTIS zonoje {name}: {count} > {thr}"
                    y = 100 + 55 * k
                    cv2.rectangle(annotated, (5, y - 40), (25 + 21 * len(text), y + 15), (0, 0, 200), -1)
                    cv2.putText(annotated, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.imshow(window, annotated)
                key = cv2.waitKey(max(1, args.delay)) & 0xFF
                if key == ord(" "):  # tarpas – pauzė, dar kartą tarpas – tęsti
                    while (cv2.waitKey(50) & 0xFF) not in (ord(" "), ord("q")):
                        pass
                if key == ord("q"):
                    break

            # Kartą per vaizdo sekundę – įrašas į zones.csv (FR7, R12)
            second = int(video_t)
            if second != last_logged_second:
                last_logged_second = second
                ram = process.memory_info().rss / 2**20
                ram_peak = max(ram_peak, ram)
                for za, count in zip(zone_alerts, counts):
                    zones_csv.writerow([second, za.name, count, f"{za.smoothed:g}", f"{za.speed:.2f}", za.threshold, int(za.active),
                                        line.in_count, line.out_count, f"{ram:.0f}"])

            frame_idx += 1
    finally:
        cap.release()
        zones_file.close()
        events_file.close()
        if cfg["show"]:
            cv2.destroyAllWindows()

    if frame_idx == 0:
        raise SystemExit("Nenuskaitytas nė vienas kadras.")

    # Šilumos žemėlapis ant stipriai sulieto fono: vietos matomos, žmonės ne (NFR2)
    background = cv2.GaussianBlur(first_frame, (0, 0), sigmaX=25)
    cv2.imwrite(str(out_dir / "heatmap.png"), heatmap.render(background, opacity=0.6))
    heatmap.save(out_dir / "heatmap_acc.npy")

    total_s = time.perf_counter() - t_start
    summary = {
        "model": cfg["model"],
        "device": str(cfg["device"]),
        "video": str(cfg["video"]),
        "imgsz": cfg["imgsz"],
        "frames": frame_idx,
        "video_seconds": round(frame_idx / video_fps, 1) if not is_camera else round(total_s, 1),
        "avg_processing_fps": round(1.0 / float(np.mean(proc_times)), 1),
        "wall_fps_with_display": round(frame_idx / total_s, 1),
        "avg_model_ms": round(float(np.mean(stage["model_ms"])), 1),
        "avg_zones_alerts_ms": round(float(np.mean(stage["zones_ms"])), 1),
        "avg_drawing_ms": round(float(np.mean(stage["draw_ms"])), 1),
        "fp16": use_fp16,
        "tracker": str(cfg.get("tracker", "bytetrack.yaml")),
        "conf": cfg["conf"],
        "unique_track_ids": len(seen_ids),
        "min_crossing_frames": int(cfg["line"].get("min_crossing_frames", 1)),
        "line_in": line.in_count,
        "line_out": line.out_count,
        "ram_start_mb": round(ram_start),
        "ram_peak_mb": round(ram_peak),
        "ram_end_mb": round(process.memory_info().rss / 2**20),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nRezultatai:", out_dir)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
