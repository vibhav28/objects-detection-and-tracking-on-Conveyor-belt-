"""Build the YOLO-seg training dataset from boxes-on-conv (time-block split) and an OSCD subset (train only).

boxes-on-conv is ~566 frames from ONE video, exported by Roboflow with a random split and 3 augmented
copies per train frame. Neighbouring frames are near-identical, so we re-split by blocks of consecutive
frame indices and drop a gap of frames at every boundary between splits.
"""
from __future__ import annotations
import csv, json, random, re, shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PRIORITY = {"train": 0, "val": 1, "test": 2}   # at a boundary, the lower-priority side loses its frames
MARKER = "manifest.csv"


# ---------- split logic (pure, unit-tested) ----------

def assign_blocks(n_blocks: int, counts: dict[str, int], seed: int) -> list[str]:
    """Split name for each block id. Counts are scaled to n_blocks; val/test get at least one block each."""
    total = sum(counts.values())
    want = {s: max(1, round(c * n_blocks / total)) if s != "train" else 0 for s, c in counts.items()}
    want["train"] = n_blocks - sum(v for s, v in want.items() if s != "train")
    if want["train"] < 1:
        raise ValueError("too few blocks for a train/val/test split")
    labels = [s for s, c in want.items() for _ in range(c)]
    random.Random(seed).shuffle(labels)
    return labels


def split_frames(frame_ids: list[int], block_size: int, counts: dict[str, int], gap: int, seed: int
                 ) -> tuple[dict[int, str], list[str]]:
    """frame index -> split (dropped frames are absent). Also returns the per-block labels."""
    lo, hi = min(frame_ids), max(frame_ids)
    n_blocks = (hi - lo) // block_size + 1
    blocks = assign_blocks(n_blocks, counts, seed)
    split_of = lambda f: blocks[(f - lo) // block_size]
    # boundaries: (position between f-1 and f, left split, right split)
    bounds = []
    for b in range(1, n_blocks):
        if blocks[b] != blocks[b - 1]:
            bounds.append((lo + b * block_size, blocks[b - 1], blocks[b]))
    out = {}
    for f in frame_ids:
        s, drop = split_of(f), False
        for pos, left, right in bounds:
            other = right if f < pos else left
            dist = pos - f if f < pos else f - pos + 1      # frames to the boundary, 1 = adjacent
            if other != s and dist <= gap and PRIORITY[s] < PRIORITY[other]:
                drop = True; break
        if not drop:
            out[f] = s
    return out, blocks


def balanced_split(frame_ids: list[int], weights: dict[int, int], block_size: int, counts: dict[str, int],
                   gap: int, seed: int, tries: int) -> tuple[dict[int, str], list[str], dict]:
    """Try `tries` seeded block assignments; keep the one whose val/test shares of frames AND of
    weighted objects (e.g. Box instances) are closest to the target shares. Deterministic for a seed."""
    total = sum(counts.values())
    target = {s: c / total for s, c in counts.items()}
    rng, best = random.Random(seed), None
    for _ in range(tries):
        cand_seed = rng.randrange(2**31)
        assign, blocks = split_frames(frame_ids, block_size, counts, gap, cand_seed)
        nf = len(assign); nw = sum(weights.get(f, 0) for f in assign) or 1
        shares = {s: (sum(1 for v in assign.values() if v == s) / nf,
                      sum(weights.get(f, 0) for f, v in assign.items() if v == s) / nw) for s in counts}
        score = sum(abs(fs - target[s]) + abs(ws - target[s]) for s, (fs, ws) in shares.items() if s != "train")
        if best is None or score < best[0]:
            best = (score, assign, blocks, {"seed": cand_seed, "score": round(score, 4),
                                            "frame_share": {s: round(v[0], 3) for s, v in shares.items()},
                                            "object_share": {s: round(v[1], 3) for s, v in shares.items()}})
    return best[1], best[2], best[3]


def min_cross_split_distance(assign: dict[int, str]) -> int:
    """Smallest frame-index distance between two frames in different splits (leak check)."""
    fs = sorted(assign)
    return min((b - a for a, b in zip(fs, fs[1:]) if assign[a] != assign[b]), default=10**9)


# ---------- label helpers (pure, unit-tested) ----------

def coco_polygon_to_yolo(segmentation, w: int, h: int) -> list[float] | None:
    """Largest polygon part of a COCO instance, normalised to [0,1]. None for RLE / degenerate shapes."""
    if not isinstance(segmentation, list) or not segmentation:
        return None
    parts = [np.asarray(p, dtype=float).reshape(-1, 2) for p in segmentation if len(p) >= 6]
    if not parts:
        return None
    best = max(parts, key=lambda p: abs(cv2.contourArea(p.astype(np.float32))))
    best = np.clip(best / [w, h], 0.0, 1.0)
    return best.ravel().round(6).tolist()


def check_label_file(path: Path, n_classes: int) -> list[str]:
    errs = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        v = line.split()
        if not v:
            continue
        if not v[0].isdigit() or int(v[0]) >= n_classes:
            errs.append(f"{path.name}:{i} bad class {v[0]}")
        xy = v[1:]
        if len(xy) < 6 or len(xy) % 2:
            errs.append(f"{path.name}:{i} not a polygon ({len(xy)} coords)")
        elif any(not 0.0 <= float(x) <= 1.0 for x in xy):
            errs.append(f"{path.name}:{i} coordinate outside [0,1]")
    return errs


# ---------- builders ----------

def _border_frac(img_path: Path, level: int) -> float:
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    return float((im < level).mean())


def _label_for(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def build_boxes_on_conv(cfg: dict, root: Path, out: Path, rows: list[dict]) -> dict:
    c = cfg["boxes_on_conv"]; src = root / c["root"]; rx = re.compile(c["frame_regex"])
    groups: dict[int, list[tuple[str, Path]]] = defaultdict(list)       # frame idx -> [(subset, image)]
    for sub in c["subsets"]:
        for p in sorted((src / sub / "images").glob("*.jpg")):
            m = rx.search(p.name)
            if not m:
                raise ValueError(f"no frame index in {p.name}")
            groups[int(m.group(1))].append((sub, p))
    def n_objects(copies):   # count of the balance class in one copy (a Roboflow original when there is one)
        p = sorted(copies, key=lambda sp: sp[0] == "train")[0][1]
        return sum(1 for l in _label_for(p).read_text().splitlines() if l.split()[:1] == [str(c["balance_class"])])
    weights = {f: n_objects(v) for f, v in groups.items()}
    assign, blocks, balance = balanced_split(sorted(groups), weights, c["block_size"], c["split_blocks"],
                                             c["gap"], cfg["seed"], c["balance_tries"])
    stats = defaultdict(int)
    for f, copies in sorted(groups.items()):
        s = assign.get(f)
        if s is None:
            stats["dropped_gap"] += 1; continue
        originals = [p for sub, p in copies if sub != "train"]           # Roboflow val/test = never augmented
        ranked = sorted((p for _, p in copies), key=lambda p: _border_frac(p, c["border_black_level"]))
        if s == "train":
            chosen = (originals + [p for p in ranked if p not in originals])[: c["max_train_copies"]]
        else:
            chosen = [originals[0] if originals else ranked[0]]
        for k, p in enumerate(chosen):
            name = f"boc_f{f:04d}_{k}"
            shutil.copy2(p, out / "images" / s / f"{name}.jpg")
            shutil.copy2(_label_for(p), out / "labels" / s / f"{name}.txt")
            is_orig = p in originals
            rows.append({"file": f"{name}.jpg", "source": "boxes_on_conv", "split": s, "frame_idx": f,
                         "original": "yes" if is_orig else "no",
                         "border_frac": round(_border_frac(p, c["border_black_level"]), 4), "src_name": p.name})
            stats[f"{s}_images"] += 1
        stats[f"{s}_frames"] += 1
    stats["min_cross_split_gap"] = min_cross_split_distance(assign)
    stats["blocks"] = "".join({"train": "-", "val": "V", "test": "T"}[b] for b in blocks)  # e.g. --V-T for the report
    stats["balance"] = balance
    return dict(stats)


def build_oscd(cfg: dict, root: Path, out: Path, rows: list[dict]) -> dict:
    c = cfg["oscd"]; base = root / c["root"]
    coco = json.loads((base / c["annotations"]).read_text())
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    pool = [im for im in coco["images"] if 1 <= len(anns[im["id"]]) <= c["max_instances"]]
    pool.sort(key=lambda im: im["id"])
    pick = random.Random(cfg["seed"]).sample(pool, min(c["n_images"], len(pool)))
    stats = defaultdict(int)
    for im in pick:
        w, h = im["width"], im["height"]
        lines = []
        for a in anns[im["id"]]:
            if a.get("iscrowd"):
                stats["skipped_crowd"] += 1; continue
            if a["area"] < c["min_area_frac"] * w * h:
                stats["skipped_tiny"] += 1; continue
            if isinstance(a["segmentation"], list) and len(a["segmentation"]) > 1:
                stats["multipart_largest_kept"] += 1
            poly = coco_polygon_to_yolo(a["segmentation"], w, h)
            if poly is None:
                stats["skipped_bad_polygon"] += 1; continue
            lines.append(f"{c['class_id']} " + " ".join(f"{v:.6f}" for v in poly))
        if not lines:
            stats["images_without_instances"] += 1; continue
        name = f"oscd_{im['id']:06d}"
        img_src = base / c["images"] / im["file_name"]
        ext = img_src.suffix.lower()
        shutil.copy2(img_src, out / "images" / "train" / f"{name}{ext}")
        (out / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        rows.append({"file": f"{name}{ext}", "source": "oscd", "split": "train", "frame_idx": "",
                     "original": "yes", "border_frac": "", "src_name": im["file_name"]})
        stats["images"] += 1; stats["instances"] += len(lines)
    return dict(stats)


def verify(out: Path, n_classes: int) -> list[str]:
    errs = []
    for s in ("train", "val", "test"):
        imgs = {p.stem for p in (out / "images" / s).iterdir()}
        labs = {p.stem for p in (out / "labels" / s).glob("*.txt")}
        if imgs != labs:
            errs.append(f"{s}: {len(imgs ^ labs)} images/labels without a partner")
        for p in (out / "labels" / s).glob("*.txt"):
            errs += check_label_file(p, n_classes)
    for s in ("val", "test"):
        if any(p.name.startswith("oscd_") for p in (out / "images" / s).iterdir()):
            errs.append(f"{s}: contains OSCD images (must be boxes-on-conv only)")
    return errs


def build(cfg: dict, root: Path) -> dict:
    out = root / cfg["out_dir"]
    if out.exists():
        if not (out / MARKER).exists():
            raise RuntimeError(f"{out} exists but was not made by this tool; refusing to delete it")
        shutil.rmtree(out)
    for kind in ("images", "labels"):
        for s in ("train", "val", "test"):
            (out / kind / s).mkdir(parents=True)
    rows: list[dict] = []
    report = {"boxes_on_conv": build_boxes_on_conv(cfg, root, out, rows),
              "oscd": build_oscd(cfg, root, out, rows) if cfg.get("oscd") else {}}
    with open(out / MARKER, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(cfg["classes"])))
    # second view for the OSCD ablation: same val/test, train = boxes-on-conv only
    boc = sorted(str(q) for q in (out / "images" / "train").iterdir() if q.name.startswith("boc_"))
    (out / "train_boc_only.txt").write_text("\n".join(boc) + "\n")
    (out / "data_boc_only.yaml").write_text(
        f"path: {out}\ntrain: {out / 'train_boc_only.txt'}\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(cfg["classes"])))
    n_sub = cfg.get("oscd", {}).get("ablation_subset")
    if n_sub:
        oscd = sorted(str(q) for q in (out / "images" / "train").iterdir() if q.name.startswith("oscd_"))
        sub = sorted(random.Random(cfg["seed"]).sample(oscd, min(n_sub, len(oscd))))
        (out / f"train_boc_oscd{n_sub}.txt").write_text("\n".join(boc + sub) + "\n")
        (out / f"data_boc_oscd{n_sub}.yaml").write_text(
            f"path: {out}\ntrain: {out / f'train_boc_oscd{n_sub}.txt'}\nval: images/val\ntest: images/test\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(cfg["classes"])))
    report["errors"] = verify(out, len(cfg["classes"]))
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    return report
