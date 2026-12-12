"""Evaluate fine-tuned detectors (Phase 2): test-set mAP, touching-carton recall and merges, M4 tracking FPS.

Usage: .venv/bin/python tools/eval_detector.py --run y26_boc --run y11_boc [--skip-fps]
Writes reports/phase2_eval_<run>.json and prints a summary.
"""
import argparse, csv, json, sys, time
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.eval.detection import (polygons_to_masks, touching_stats, box_iou_matrix, greedy_match, box_ioa_gt)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "config" / "eval.yaml"))
ap.add_argument("--run", action="append", required=True); ap.add_argument("--skip-fps", action="store_true")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
from ultralytics import YOLO
BOX = cfg["box_class"]


def test_set_map(model):
    m = model.val(data=str(ROOT / cfg["dataset"]), split="test", imgsz=cfg["imgsz"], batch=16, device=cfg["device"],
                  plots=False, verbose=False)
    k = list(m.ap_class_index).index(BOX)
    return {"box_map50_Box": float(m.box.ap50[k]), "box_map50_95_Box": float(m.box.ap[k]),
            "mask_map50_Box": float(m.seg.ap50[k]), "mask_map50_95_Box": float(m.seg.ap[k]),
            "mask_p_Box": float(m.seg.p[k]), "mask_r_Box": float(m.seg.r[k]),
            "mask_map50_all": float(m.seg.map50), "mask_map50_95_all": float(m.seg.map)}


def real_touching(model):
    img_dir = ROOT / Path(cfg["dataset"]).parent / "images" / "test"
    tot = defaultdict(int)
    for img in sorted(img_dir.iterdir()):
        lab = img.parent.parent.parent / "labels" / "test" / (img.stem + ".txt")
        polys = [np.array(l.split()[1:], float).reshape(-1, 2) for l in lab.read_text().splitlines() if l.split()[:1] == [str(BOX)]]
        r = model.predict(str(img), imgsz=cfg["imgsz"], conf=cfg["conf"], device=cfg["device"], retina_masks=True, verbose=False)[0]
        h, w = r.orig_shape
        gt = polygons_to_masks(polys, h, w)
        if r.masks is not None:
            keep = (r.boxes.cls.cpu().numpy() == BOX)
            pm = r.masks.data.cpu().numpy()[keep] > 0.5; pc = r.boxes.conf.cpu().numpy()[keep]
        else:
            pm, pc = np.zeros((0, h, w), bool), np.zeros(0)
        for k, v in touching_stats(gt, pm, pc, cfg["touch_px"], cfg["iou_match"], cfg["merge_ioa"]).items():
            tot[k] += v
    return dict(tot)


def synthetic(model):
    sc = cfg["synthetic"]; out = {}
    for cid in sc["clips"]:
        d = ROOT / "data" / "synthetic" / cid
        gt = json.loads((d / "gt.json").read_text())
        groups = defaultdict(int)
        for c in gt["cartons"]:
            groups[c["group"]] += 1
        touching_ids = {c["id"] for c in gt["cartons"] if groups[c["group"]] > 1}
        group_of = {c["id"]: c["group"] for c in gt["cartons"]}
        rows = defaultdict(list)
        for r in csv.DictReader(open(d / "objects.csv")):
            if float(r["visible_frac"]) >= sc["min_visible_frac"]:
                rows[int(r["frame"])].append((int(r["id"]), [float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]))
        cap = cv2.VideoCapture(str(d / "video.mp4")); i = -1
        s = defaultdict(int)
        while True:
            ok, frame = cap.read(); i += 1
            if not ok:
                break
            if i % sc["frame_step"] or i not in rows:
                continue
            ids = [x[0] for x in rows[i]]; gtb = np.array([x[1] for x in rows[i]])
            r = model.predict(frame, imgsz=cfg["imgsz"], conf=cfg["conf"], device=cfg["device"], verbose=False)[0]
            keep = r.boxes.cls.cpu().numpy() == BOX
            pb = r.boxes.xyxy.cpu().numpy()[keep]; pc = r.boxes.conf.cpu().numpy()[keep]
            m = greedy_match(box_iou_matrix(gtb, pb), pc, cfg["iou_match"])
            cover = box_ioa_gt(gtb, pb)
            for k, cid_ in enumerate(ids):
                s["gt"] += 1; s["found"] += m[k] >= 0
                if cid_ in touching_ids:
                    s["touch_gt"] += 1; s["touch_found"] += m[k] >= 0
            for p in range(len(ids)):
                for q in range(p + 1, len(ids)):
                    if group_of[ids[p]] == group_of[ids[q]] and abs(ids[p] - ids[q]) == 1:   # adjacent in a touching row
                        s["pairs"] += 1
                        s["merges"] += bool(((cover[p] >= cfg["merge_ioa"]) & (cover[q] >= cfg["merge_ioa"])).any())
            s["false_pos"] += int(len(pb) - (m >= 0).sum())
        out[cid] = {k: int(v) for k, v in s.items()}
    return out


def fps(weights):
    fc = cfg["fps"]; model = YOLO(str(weights)); n, t0 = 0, None
    for i, _ in enumerate(model.track(str(ROOT / fc["clip"]), tracker=str(ROOT / fc["tracker"]), device=cfg["device"],
                                      imgsz=cfg["imgsz"], conf=cfg["conf"], stream=True, verbose=False, persist=True)):
        if i == fc["warmup"]:
            t0 = time.perf_counter()
        if i >= fc["warmup"]:
            n += 1
        if i >= fc["warmup"] + fc["frames"]:
            break
    return round(n / (time.perf_counter() - t0), 1)


ratio = lambda a, b: round(a / b, 4) if b else None
for run in a.run:
    w = ROOT / cfg["runs_dir"] / run / "weights" / "best.pt"
    model = YOLO(str(w))
    res = {"run": run, "weights": str(w), "conf": cfg["conf"]}
    res["test_map"] = test_set_map(model)
    rt = real_touching(model); res["real_test_touching"] = rt
    sy = synthetic(model); res["synthetic"] = sy
    tot = defaultdict(int)
    for v in sy.values():
        for k, x in v.items():
            tot[k] += x
    res["summary"] = {
        "mask_map50_Box": round(res["test_map"]["mask_map50_Box"], 4),
        "mask_map50_95_Box": round(res["test_map"]["mask_map50_95_Box"], 4),
        "real_recall_Box@conf": ratio(rt["found"], rt["gt"]),
        "real_touching_recall": ratio(rt["touch_found"], rt["touch_gt"]), "real_touching_n": rt["touch_gt"],
        "real_merges": rt["merges"],
        "synth_recall": ratio(tot["found"], tot["gt"]),
        "synth_touching_recall": ratio(tot["touch_found"], tot["touch_gt"]), "synth_touching_n": tot["touch_gt"],
        "synth_merges": tot["merges"], "synth_pairs": tot["pairs"], "synth_false_pos": tot["false_pos"],
    }
    if not a.skip_fps:
        res["summary"]["track_fps_m4"] = fps(w)
    g = cfg["gate"]
    res["gate"] = {"mask_map50_ok": res["summary"]["mask_map50_Box"] >= g["mask_map50"],
                   "touching_recall_ok": (res["summary"]["synth_touching_recall"] or 0) >= g["touching_recall"]}
    (ROOT / "reports" / f"phase2_eval_{run}.json").write_text(json.dumps(res, indent=1))
    print(run, json.dumps(res["summary"]), json.dumps(res["gate"]), flush=True)
