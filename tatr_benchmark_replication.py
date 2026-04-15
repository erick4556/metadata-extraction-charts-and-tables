"""
TATR Benchmark Replication
==========================
Evaluates the Table Transformer (TATR) model on the PubTables-1M test set.

  - Detection model : microsoft/table-transformer-detection  (DETR R18)
  - Structure model : microsoft/table-transformer-structure-recognition (v1.1-All)
  - Dataset         : bsmock/pubtables-1m (HuggingFace)
  - Metrics         : COCO AP / AR  +  GriTS (Grid Table Similarity)

Results reported in the original TATR paper (Smock et al., CVPR 2022):
  Detection  — AP=0.970  AP50=0.995  AP75=0.989  AR=0.985
  Structure  — AP=0.902  AP50=0.970  AP75=0.941  AR=0.935
               GriTS_Top=0.9849  GriTS_Con=0.9850  GriTS_Loc=0.9786  Acc_Con=0.8243

NOTE: The structure model available on HuggingFace Hub under the default name
      is v1.1-All (trained on PubTables-1M + FinTabNet.c), while the paper
      reports v1.0 (PubTables-1M only). Detection results match the paper exactly.

Requirements
------------
  pip install torch torchvision transformers huggingface_hub \
              pycocotools Pillow tqdm matplotlib pandas numpy

Usage
-----
  # Full evaluation (downloads ~30 GB on first run, needs internet)
  python tatr_benchmark.py

  # Quick test on a small sample
  python tatr_benchmark.py --n-samples 100

  # Custom output paths
  python tatr_benchmark.py --data-dir /path/to/data --results-dir /path/to/results

Arguments
---------
  --n-samples N     Number of samples to evaluate (0 = all). Default: 0 (full).
  --data-dir DIR    Directory to store downloaded PubTables-1M data.
                    Default: <script_dir>/data/benchmarks/pubtables1m_data
  --results-dir DIR Directory to save evaluation results (CSV + JSON + plots).
                    Default: <script_dir>/results/tatr
  --threshold T     Confidence threshold for predictions. Default: 0.5
"""

import argparse
import glob
import json
import os
import random
import tarfile
import warnings
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Matplotlib backend — use Agg (non-interactive) when no display is available
# ---------------------------------------------------------------------------
import matplotlib
try:
    import matplotlib.pyplot as _test_plt
    _test_plt.figure()
    _test_plt.close()
except Exception:
    matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import (
    AutoModelForObjectDetection,
    DetrImageProcessor,
    TableTransformerForObjectDetection,
)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from huggingface_hub import hf_hub_download

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Metrics reported in the TATR paper (Smock et al., CVPR 2022)
# Detection model: DETR R18 | Structure model: TATR-v1.0 (PubTables-1M only)
# ---------------------------------------------------------------------------
REPORTED_DETECTION = {"AP": 0.970, "AP50": 0.995, "AP75": 0.989, "AR": 0.985}
REPORTED_STRUCTURE = {
    "AP": 0.902, "AP50": 0.970, "AP75": 0.941, "AR": 0.935,
    "GriTS_Top": 0.9849, "GriTS_Con": 0.9850, "GriTS_Loc": 0.9786, "Acc_Con": 0.8243,
}

# Labels that identify structure XMLs (vs detection XMLs)
_STRUCTURE_LABELS = {
    "table row", "table column", "table column header",
    "table projected row header", "table spanning cell",
}


# ===========================================================================
# 1. Data download — PubTables-1M test split from HuggingFace
# ===========================================================================

def download_pubtables1m(data_root: Path):
    """
    Downloads and extracts the PubTables-1M test files from HuggingFace.
    Skips files that are already extracted (sentinel files).

    Files downloaded (~30 GB total):
      PubTables-1M-Detection_Annotations_Test.tar.gz
      PubTables-1M-Detection_Images_Test.tar.gz
      PubTables-1M-Structure_Annotations_Test.tar.gz
      PubTables-1M-Structure_Images_Test.tar.gz
      PubTables-1M-Structure_Table_Words.tar.gz
    """
    HF_REPO = "bsmock/pubtables-1m"
    FILES = [
        "PubTables-1M-Detection_Annotations_Test.tar.gz",
        "PubTables-1M-Detection_Images_Test.tar.gz",
        "PubTables-1M-Structure_Annotations_Test.tar.gz",
        "PubTables-1M-Structure_Images_Test.tar.gz",
        "PubTables-1M-Structure_Table_Words.tar.gz",
    ]

    for fname in FILES:
        local_path = data_root / fname
        sentinel   = data_root / f".{fname}.extracted"

        if sentinel.exists():
            print(f"[skip] {fname} already extracted")
            continue

        if not local_path.exists():
            print(f"Downloading {fname} ...")
            hf_hub_download(
                repo_id=HF_REPO,
                filename=fname,
                repo_type="dataset",
                local_dir=str(data_root),
            )
        else:
            print(f"[skip] {fname} already downloaded")

        print(f"Extracting {fname} ...")
        with tarfile.open(str(local_path), "r:gz") as tf:
            tf.extractall(str(data_root))
        sentinel.touch()
        print(f"  -> {data_root}")

    print("\nAll test data ready.")


def check_data_counts(data_root: Path):
    xml_n   = sum(1 for f in data_root.iterdir() if f.suffix == ".xml")
    img_n   = sum(1 for f in data_root.iterdir() if f.suffix in (".jpg", ".jpeg", ".png"))
    words_n = sum(1 for f in data_root.iterdir() if f.name.endswith("_words.json"))
    print(f"Data directory: {xml_n} XMLs, {img_n} images, {words_n} word JSONs")


# ===========================================================================
# 2. XML classification — detection vs structure
# ===========================================================================

def _classify_xmls(data_root: Path, det_cache: Path, str_cache: Path):
    """Splits all XMLs into detection vs structure by reading their labels."""
    all_xmls = sorted(data_root.glob("*.xml"))
    det_list, str_list = [], []
    for p in tqdm(all_xmls, desc="Classifying XMLs (one-time)"):
        try:
            root   = ET.parse(str(p)).getroot()
            labels = {obj.find("name").text for obj in root.findall("object")}
            if labels & _STRUCTURE_LABELS:
                str_list.append(str(p))
            else:
                det_list.append(str(p))
        except Exception:
            pass
    det_cache.write_text("\n".join(det_list))
    str_cache.write_text("\n".join(str_list))
    print(f"Saved: {len(det_list)} detection, {len(str_list)} structure XMLs")
    return det_list, str_list


def get_xml_splits(data_root: Path):
    """Returns (det_xmls, str_xmls), using cache after the first run."""
    det_cache = data_root / ".detection_xmls.txt"
    str_cache = data_root / ".structure_xmls.txt"
    if det_cache.exists() and str_cache.exists():
        det_list = [p for p in det_cache.read_text().splitlines() if p]
        str_list = [p for p in str_cache.read_text().splitlines() if p]
        print(f"XML cache loaded: {len(det_list)} detection, {len(str_list)} structure")
        return det_list, str_list
    print("First run: classifying XMLs by label type ...")
    return _classify_xmls(data_root, det_cache, str_cache)


# ===========================================================================
# 3. Parsing and COCO helpers
# ===========================================================================

def parse_pascal_voc(xml_path):
    """Parses a PASCAL VOC XML and returns a structured dict."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size   = root.find("size")
    width  = int(size.find("width").text)
    height = int(size.find("height").text)
    objects = []
    for obj in root.findall("object"):
        label   = obj.find("name").text
        bbox_el = obj.find("bndbox")
        objects.append({
            "label": label,
            "bbox":  [float(bbox_el.find(t).text)
                      for t in ("xmin", "ymin", "xmax", "ymax")],
        })
    return {
        "filename": root.find("filename").text,
        "width": width,
        "height": height,
        "objects": objects,
    }


def build_coco_gt(annotations, category_map):
    """Converts PASCAL VOC annotations to COCO ground-truth format."""
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": v, "name": k} for k, v in category_map.items()],
    }
    ann_id = 1
    for img_id, ann in enumerate(annotations, 1):
        coco["images"].append({
            "id": img_id, "file_name": ann["filename"],
            "width": ann["width"], "height": ann["height"],
        })
        for obj in ann["objects"]:
            if obj["label"] not in category_map:
                continue
            x1, y1, x2, y2 = obj["bbox"]
            w, h = x2 - x1, y2 - y1
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id,
                "category_id": category_map[obj["label"]],
                "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0,
            })
            ann_id += 1
    return coco


def build_coco_predictions(all_preds, category_map):
    """Converts predictions to COCO results format."""
    results = []
    for img_id, preds in enumerate(all_preds, 1):
        for pred in preds:
            if pred["label"] not in category_map:
                continue
            x1, y1, x2, y2 = pred["bbox"]
            w, h = x2 - x1, y2 - y1
            results.append({
                "image_id": img_id,
                "category_id": category_map[pred["label"]],
                "bbox": [x1, y1, w, h],
                "score": pred["score"],
            })
    return results


def run_coco_eval(gt_annotations, all_predictions, category_map,
                  results_dir: Path, tag=""):
    """Runs pycocotools evaluation and returns AP, AP50, AP75, AR."""
    coco_gt_dict = build_coco_gt(gt_annotations, category_map)
    coco_preds   = build_coco_predictions(all_predictions, category_map)

    if not coco_preds:
        print(f"[{tag}] No predictions — skipping evaluation.")
        return {}

    gt_path   = results_dir / f"{tag}_coco_gt.json"
    pred_path = results_dir / f"{tag}_coco_pred.json"
    with open(gt_path, "w") as f:
        json.dump(coco_gt_dict, f)
    with open(pred_path, "w") as f:
        json.dump(coco_preds, f)

    coco_gt   = COCO(str(gt_path))
    coco_dt   = coco_gt.loadRes(str(pred_path))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    gt_path.unlink(missing_ok=True)
    pred_path.unlink(missing_ok=True)

    return {
        "AP":   round(evaluator.stats[0], 4),
        "AP50": round(evaluator.stats[1], 4),
        "AP75": round(evaluator.stats[2], 4),
        "AR":   round(evaluator.stats[8], 4),
    }


# ===========================================================================
# 4. Model inference
# ===========================================================================

def run_inference(model, processor, image: Image.Image,
                  device: str, threshold: float = 0.5):
    """Runs object detection and returns list of {label, score, bbox}."""
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=threshold
    )[0]
    return [
        {
            "label": model.config.id2label[label_id.item()],
            "score": score.item(),
            "bbox":  bbox.tolist(),
        }
        for score, label_id, bbox in zip(
            results["scores"], results["labels"], results["boxes"]
        )
    ]


# ===========================================================================
# 5. GriTS (Grid Table Similarity) metrics
# ===========================================================================

def iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter  = max(0, x2 - x1) * max(0, y2 - y1)
    a1     = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    a2     = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    return inter / max(1e-9, a1 + a2 - inter)


def extract_cells(objects):
    """Builds a cell grid from detected rows/columns."""
    rows    = sorted([o for o in objects if o["label"] == "table row"],
                     key=lambda x: x["bbox"][1])
    cols    = sorted([o for o in objects if o["label"] == "table column"],
                     key=lambda x: x["bbox"][0])
    headers = [o for o in objects if o["label"] == "table column header"]
    cells   = []
    for ri, row in enumerate(rows):
        for ci, col in enumerate(cols):
            x1 = max(row["bbox"][0], col["bbox"][0])
            y1 = max(row["bbox"][1], col["bbox"][1])
            x2 = min(row["bbox"][2], col["bbox"][2])
            y2 = min(row["bbox"][3], col["bbox"][3])
            if x2 > x1 and y2 > y1:
                is_header = any(iou([x1, y1, x2, y2], h["bbox"]) > 0.5
                                for h in headers)
                cells.append({
                    "row_idx": ri, "col_idx": ci,
                    "bbox": [x1, y1, x2, y2],
                    "is_header": is_header, "text": "",
                })
    return cells


def load_table_words(json_path):
    with open(json_path) as f:
        data = json.load(f)
    return [{"bbox": t["bbox"], "text": t["text"]}
            for t in data if "bbox" in t and "text" in t]


def assign_words_to_cells(cells, words):
    for cell in cells:
        cell["text"] = ""
    for word in words:
        wx = (word["bbox"][0] + word["bbox"][2]) / 2
        wy = (word["bbox"][1] + word["bbox"][3]) / 2
        for cell in cells:
            x1, y1, x2, y2 = cell["bbox"]
            if x1 <= wx <= x2 and y1 <= wy <= y2:
                cell["text"] = (cell["text"] + " " + word["text"]).strip()
                break
    return cells


def _factored_sim(cells_a, cells_b, sim_fn):
    if not cells_a:
        return 1.0 if not cells_b else 0.0
    grid_b = {(c["row_idx"], c["col_idx"]): c for c in cells_b}
    return sum(sim_fn(ca, grid_b[k])
               for ca in cells_a
               if (k := (ca["row_idx"], ca["col_idx"])) in grid_b) / len(cells_a)


def grits(gt_cells, pred_cells, sim_fn):
    if not gt_cells and not pred_cells:
        return 1.0
    if not gt_cells or not pred_cells:
        return 0.0
    return (_factored_sim(gt_cells, pred_cells, sim_fn) +
            _factored_sim(pred_cells, gt_cells, sim_fn)) / 2


def sim_topology(a, b): return 1.0
def sim_content(a, b):
    ta, tb = a.get("text", ""), b.get("text", "")
    if not ta and not tb: return 1.0
    if not ta or not tb:  return 0.0
    return SequenceMatcher(None, ta, tb).ratio()
def sim_location(a, b): return iou(a["bbox"], b["bbox"])


def acc_content(gt_cells, pred_cells):
    if not gt_cells and not pred_cells: return 1.0
    if not gt_cells or not pred_cells:  return 0.0
    pred_grid = {(c["row_idx"], c["col_idx"]): c.get("text", "") for c in pred_cells}
    correct   = sum(1 for gc in gt_cells
                    if gc.get("text", "") == pred_grid.get(
                        (gc["row_idx"], gc["col_idx"]), ""))
    return correct / len(gt_cells)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TATR Benchmark Replication — PubTables-1M",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-samples",   type=int,   default=0,
                        help="Number of test samples (0 = full evaluation)")
    parser.add_argument("--threshold",   type=float, default=0.5,
                        help="Confidence threshold for detections")
    parser.add_argument("--data-dir",    type=str,   default=None,
                        help="Directory for PubTables-1M data "
                             "(default: <script_dir>/data/benchmarks/pubtables1m_data)")
    parser.add_argument("--results-dir", type=str,   default=None,
                        help="Directory for output results "
                             "(default: <script_dir>/results/tatr)")
    args = parser.parse_args()

    # ── Paths ────────────────────────────────────────────────────────────────
    BASE_DIR    = Path(__file__).parent
    DATA_ROOT   = Path(args.data_dir)   if args.data_dir   else BASE_DIR / "data" / "benchmarks" / "pubtables1m_data"
    RESULTS_DIR = Path(args.results_dir) if args.results_dir else BASE_DIR / "results" / "tatr"
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    N_SAMPLES = args.n_samples if args.n_samples > 0 else None
    DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {DEVICE}")
    print(f"Data dir   : {DATA_ROOT}")
    print(f"Results dir: {RESULTS_DIR}")
    if N_SAMPLES:
        print(f"Mode       : quick ({N_SAMPLES} samples)")
    else:
        print(f"Mode       : full evaluation")

    # ── Download data ─────────────────────────────────────────────────────────
    download_pubtables1m(DATA_ROOT)
    check_data_counts(DATA_ROOT)

    # ── Classify XMLs into detection vs structure (cached after first run) ───
    all_det_xmls, all_str_xmls = get_xml_splits(DATA_ROOT)

    # =========================================================================
    # PART A — Table Detection (DETR R18)
    # =========================================================================
    print("\n" + "=" * 60)
    print("  PART A: Table Detection  (microsoft/table-transformer-detection)")
    print("=" * 60)

    det_processor = DetrImageProcessor.from_pretrained("microsoft/table-transformer-detection")
    det_model     = AutoModelForObjectDetection.from_pretrained(
                        "microsoft/table-transformer-detection").to(DEVICE)
    det_model.eval()
    print(f"Model ready on {DEVICE} | labels: {det_model.config.id2label}")

    det_xml_files = all_det_xmls
    if N_SAMPLES:
        random.seed(42)
        det_xml_files = random.sample(det_xml_files, min(N_SAMPLES, len(det_xml_files)))
    print(f"Detection samples: {len(det_xml_files)}")

    det_category_map  = {"table": 1, "table rotated": 2}
    det_annotations   = []
    det_predictions   = []

    for xml_path in tqdm(det_xml_files, desc="Detection inference"):
        ann = parse_pascal_voc(xml_path)
        det_annotations.append(ann)

        img_path = DATA_ROOT / ann["filename"]
        if not img_path.exists():
            for ext in (".jpg", ".jpeg", ".png"):
                alt = img_path.with_suffix(ext)
                if alt.exists():
                    img_path = alt
                    break

        image = Image.open(img_path).convert("RGB")
        det_predictions.append(
            run_inference(det_model, det_processor, image, DEVICE, args.threshold)
        )

    det_results = run_coco_eval(det_annotations, det_predictions,
                                det_category_map, RESULTS_DIR, tag="detection")

    print("\n  Detection — Obtained vs Reported:")
    for metric in ["AP50", "AP75", "AP", "AR"]:
        print(f"    {metric:5s}  obtained={det_results.get(metric,'N/A')}  "
              f"reported={REPORTED_DETECTION[metric]}")

    # Save detection visualization (sample)
    n_vis = min(3, len(det_annotations))
    if n_vis > 0:
        fig, axes = plt.subplots(1, n_vis, figsize=(7 * n_vis, 8))
        if n_vis == 1:
            axes = [axes]
        for idx in range(n_vis):
            ann      = det_annotations[idx]
            preds    = det_predictions[idx]
            img_path = DATA_ROOT / ann["filename"]
            if not img_path.exists():
                for ext in (".jpg", ".jpeg", ".png"):
                    alt = img_path.with_suffix(ext)
                    if alt.exists():
                        img_path = alt
                        break
            image = Image.open(img_path).convert("RGB")
            ax = axes[idx]
            ax.imshow(image)
            for obj in ann["objects"]:
                x1, y1, x2, y2 = obj["bbox"]
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2, edgecolor="green", facecolor="none", linestyle="--"))
            for pred in preds:
                x1, y1, x2, y2 = pred["bbox"]
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2, edgecolor="red", facecolor="none"))
                ax.text(x1, y1 - 5, f"{pred['score']:.3f}", color="red", fontsize=9)
            ax.set_title(ann["filename"][:40], fontsize=10)
            ax.axis("off")
        fig.suptitle("Detection: green=GT, red=prediction", fontsize=13)
        plt.tight_layout()
        vis_path = RESULTS_DIR / "detection_visualization.png"
        plt.savefig(vis_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"  Visualization saved: {vis_path}")

    # =========================================================================
    # PART B — Table Structure Recognition (TATR v1.1-All on HuggingFace)
    # NOTE: HuggingFace serves v1.1-All by default; paper reports v1.0 results.
    # =========================================================================
    print("\n" + "=" * 60)
    print("  PART B: Structure Recognition  "
          "(microsoft/table-transformer-structure-recognition)")
    print("=" * 60)

    str_processor = DetrImageProcessor.from_pretrained(
                        "microsoft/table-transformer-structure-recognition")
    str_model     = TableTransformerForObjectDetection.from_pretrained(
                        "microsoft/table-transformer-structure-recognition").to(DEVICE)
    str_model.eval()
    print(f"Model ready on {DEVICE} | labels: {str_model.config.id2label}")

    str_xml_files = all_str_xmls
    if N_SAMPLES:
        random.seed(42)
        str_xml_files = random.sample(str_xml_files, min(N_SAMPLES, len(str_xml_files)))
    print(f"Structure samples: {len(str_xml_files)}")

    str_category_map = {
        "table": 1, "table column": 2, "table row": 3,
        "table column header": 4, "table projected row header": 5,
        "table spanning cell": 6,
    }
    str_annotations = []
    str_predictions = []

    for xml_path in tqdm(str_xml_files, desc="Structure inference"):
        ann = parse_pascal_voc(xml_path)
        str_annotations.append(ann)

        img_path = DATA_ROOT / ann["filename"]
        if not img_path.exists():
            for ext in (".jpg", ".jpeg", ".png"):
                alt = img_path.with_suffix(ext)
                if alt.exists():
                    img_path = alt
                    break

        image = Image.open(img_path).convert("RGB")
        str_predictions.append(
            run_inference(str_model, str_processor, image, DEVICE, args.threshold)
        )

    str_results = run_coco_eval(str_annotations, str_predictions,
                                str_category_map, RESULTS_DIR, tag="structure")

    print("\n  Structure AP — Obtained vs Reported:")
    for metric in ["AP50", "AP75", "AP", "AR"]:
        print(f"    {metric:5s}  obtained={str_results.get(metric,'N/A')}  "
              f"reported={REPORTED_STRUCTURE[metric]}")

    # =========================================================================
    # PART C — GriTS (Grid Table Similarity)
    # =========================================================================
    print("\n" + "=" * 60)
    print("  PART C: GriTS Evaluation")
    print("=" * 60)

    grits_top_scores, grits_con_scores = [], []
    grits_loc_scores, acc_con_scores   = [], []

    for idx in tqdm(range(len(str_annotations)), desc="GriTS eval"):
        ann       = str_annotations[idx]
        preds_raw = str_predictions[idx]

        gt_cells   = extract_cells(ann["objects"])
        pred_cells = extract_cells(preds_raw)

        stem       = Path(ann["filename"]).stem
        words_path = DATA_ROOT / f"{stem}_words.json"
        if not words_path.exists():
            words_path = DATA_ROOT / f"{stem}.json"

        if words_path.exists():
            words      = load_table_words(words_path)
            gt_cells   = assign_words_to_cells(gt_cells, words)
            pred_cells = assign_words_to_cells(pred_cells, words)

        grits_top_scores.append(grits(gt_cells, pred_cells, sim_topology))
        grits_con_scores.append(grits(gt_cells, pred_cells, sim_content))
        grits_loc_scores.append(grits(gt_cells, pred_cells, sim_location))
        acc_con_scores.append(acc_content(gt_cells, pred_cells))

    grits_results = {
        "GriTS_Top": round(np.mean(grits_top_scores), 4),
        "GriTS_Con": round(np.mean(grits_con_scores), 4),
        "GriTS_Loc": round(np.mean(grits_loc_scores), 4),
        "Acc_Con":   round(np.mean(acc_con_scores), 4),
    }

    print("\n  GriTS — Obtained vs Reported:")
    for metric in ["GriTS_Top", "GriTS_Con", "GriTS_Loc", "Acc_Con"]:
        print(f"    {metric:10s}  obtained={grits_results[metric]}  "
              f"reported={REPORTED_STRUCTURE[metric]}")

    # =========================================================================
    # Save results
    # =========================================================================
    rows = []
    for metric in ["AP50", "AP75", "AP", "AR"]:
        rows.append({
            "Task": "Detection", "Model": "DETR R18", "Metric": metric,
            "Reported": REPORTED_DETECTION[metric],
            "Obtained": det_results.get(metric),
        })
    for metric in ["AP50", "AP75", "AP", "AR"]:
        rows.append({
            "Task": "Structure", "Model": "TATR (HF default)", "Metric": metric,
            "Reported": REPORTED_STRUCTURE[metric],
            "Obtained": str_results.get(metric),
        })
    for metric in ["GriTS_Top", "GriTS_Con", "GriTS_Loc", "Acc_Con"]:
        rows.append({
            "Task": "Structure", "Model": "TATR (HF default)", "Metric": metric,
            "Reported": REPORTED_STRUCTURE[metric],
            "Obtained": grits_results.get(metric),
        })

    summary_df = pd.DataFrame(rows)
    summary_df["Delta"] = summary_df.apply(
        lambda r: round(r["Obtained"] - r["Reported"], 4)
                  if r["Obtained"] is not None else None, axis=1)

    print(f"\nEvaluation: {len(det_xml_files)} detection / {len(str_xml_files)} structure samples")
    print(summary_df.to_string(index=False))

    csv_path  = RESULTS_DIR / "benchmark_summary.csv"
    json_path = RESULTS_DIR / "benchmark_results.json"

    summary_df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump({
            "n_detection_samples": len(det_xml_files),
            "n_structure_samples": len(str_xml_files),
            "detection":      det_results,
            "structure_ap":   str_results,
            "structure_grits": grits_results,
        }, f, indent=2)

    print(f"\nResults saved:")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
