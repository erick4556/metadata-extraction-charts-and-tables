"""
DocLayNet Benchmark — Cross-Domain Evaluation with TATR
=======================================================
Evaluates the TATR table detection model on the DocLayNet test set.
This is a cross-domain experiment: TATR was trained on PubTables-1M
(scientific articles) and is evaluated on DocLayNet (6 document types).

  - Model   : microsoft/table-transformer-detection (DETR R18)
  - Dataset : ds4sd/DocLayNet — test split (4,999 pages)
  - Metric  : COCO mAP  (AP, AP50, AP75, AR)  — values in [0, 1]

Baselines reported in DocLayNet paper (Pfitzmann et al., KDD 2022) — in-domain:
  FRCNN-R50  AP=0.826  AP50=0.943  AP75=0.891
  MRCNN-R50  AP=0.873  AP50=0.961  AP75=0.934
  YOLOv5x    AP=0.844  AP50=0.960  AP75=0.915

DocLayNet document categories:
  financial_reports, scientific_articles, laws_and_regulations,
  government_tenders, manuals, patents

Requirements
------------
  pip install torch torchvision transformers remotezip \
              pycocotools Pillow tqdm matplotlib pandas numpy

  Note: 'remotezip' is required to download images efficiently from the
  DocLayNet zip (~28 GB) without downloading the entire archive.

Usage
-----
  # Step 1: download and cache the test set (requires internet, ~10 min)
  python doclaynet_eval.py --prepare

  # Step 2: run evaluation (no internet needed after --prepare)
  python doclaynet_eval.py

  # Quick test on a small sample (still requires --prepare first)
  python doclaynet_eval.py --n-samples 200

  # Combine prepare + evaluate in one run (when internet is available)
  python doclaynet_eval.py --prepare --n-samples 500

  # Save a mosaic of detection examples
  python doclaynet_eval.py --vis

  # Custom output paths
  python doclaynet_eval.py --data-dir /my/data --results-dir /my/results

Arguments
---------
  --prepare         Download and cache the DocLayNet test set (needs internet)
  --n-samples N     Pages to evaluate (0 = all). Default: 0
  --threshold T     Confidence threshold for TATR. Default: 0.5
  --vis             Save a mosaic image of example detections
  --data-dir DIR    Where to store cached data
                    Default: <script_dir>/data/benchmarks/doclaynet_data
  --results-dir DIR Where to save results (CSV, JSON, PNG)
                    Default: <script_dir>/results/doclaynet
"""

import argparse
import json
import random
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
from transformers import AutoModelForObjectDetection, DetrImageProcessor

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# DocLayNet constants
# ---------------------------------------------------------------------------
# URL of the full DocLayNet zip hosted by IBM Cloud Object Storage
DOCLAYNET_ZIP_URL = (
    "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud"
    "/dax-doclaynet/1.0.0/DocLayNet_core.zip"
)

# category_id=9 in the zip's COCO JSON (1-indexed, standard COCO) = Table
TABLE_CAT_ZIP = 9
# We renumber Table to category_id=1 in our filtered ground-truth
COCO_TABLE    = 1

DOC_CATEGORIES = [
    "financial_reports",
    "scientific_articles",
    "laws_and_regulations",
    "government_tenders",
    "manuals",
    "patents",
]

# ---------------------------------------------------------------------------
# Baselines from DocLayNet paper (KDD 2022) — trained IN-DOMAIN on DocLayNet
# Values in [0, 1] (raw COCO output, NOT multiplied by 100)
# ---------------------------------------------------------------------------
REPORTED = {
    "FRCNN-R50": {"AP": 0.826, "AP50": 0.943, "AP75": 0.891},
    "MRCNN-R50": {"AP": 0.873, "AP50": 0.961, "AP75": 0.934},
    "YOLOv5x":   {"AP": 0.844, "AP50": 0.960, "AP75": 0.915},
}


# ===========================================================================
# 1. Data preparation — download DocLayNet test images from IBM COS zip
# ===========================================================================

def prepare_data(data_root: Path):
    """
    Downloads the DocLayNet test set from the official IBM COS zip using
    remotezip (partial downloads with 8 parallel threads, ~10 min).

    Internet access is required. If you are on an isolated compute node
    (e.g., HPC GPU node without internet), run this on a login node first:
        python doclaynet_eval.py --prepare

    Files created in data_root:
      images/<image_id>.png    — original PNG pages (1025x1025)
      test_coco_tables.json    — COCO GT (Table class only, category_id=1)
      test_meta.json           — {image_id: doc_category}
      .prepared                — sentinel file (prevents re-download)
    """
    sentinel    = data_root / ".prepared"
    images_dir  = data_root / "images"
    tables_coco = data_root / "test_coco_tables.json"
    meta_json   = data_root / "test_meta.json"

    if sentinel.exists():
        print(f"[skip] DocLayNet test set already prepared in {data_root}")
        return

    try:
        import remotezip
    except ImportError:
        raise ImportError(
            "remotezip is required to download DocLayNet efficiently.\n"
            "Install it with:  pip install remotezip"
        )

    images_dir.mkdir(parents=True, exist_ok=True)
    N_THREADS = 8

    # Step 1 — download COCO/test.json (single range-request, fast)
    print("1/3  Downloading COCO/test.json from zip ...")
    with remotezip.RemoteZip(DOCLAYNET_ZIP_URL) as rz:
        coco_raw = json.loads(rz.read("COCO/test.json"))

    all_images = coco_raw["images"]
    all_anns   = coco_raw["annotations"]
    print(f"     {len(all_images)} pages  |  {len(all_anns)} total annotations")

    # Step 2 — build and save filtered GT (Table only) + metadata
    img_meta   = {img["id"]: img["doc_category"] for img in all_images}
    table_anns = [a for a in all_anns if a["category_id"] == TABLE_CAT_ZIP]
    coco_anns  = [
        {
            "id":          i + 1,
            "image_id":    a["image_id"],
            "category_id": COCO_TABLE,
            "bbox":        a["bbox"],
            "area":        float(a["area"]),
            "iscrowd":     int(a.get("iscrowd", 0)),
        }
        for i, a in enumerate(table_anns)
    ]
    coco_gt = {
        "images": [
            {"id": img["id"], "width": img["width"],
             "height": img["height"], "file_name": img["file_name"]}
            for img in all_images
        ],
        "annotations": coco_anns,
        "categories":  [{"id": COCO_TABLE, "name": "table"}],
    }
    with open(tables_coco, "w") as f:
        json.dump(coco_gt, f)
    with open(meta_json, "w") as f:
        json.dump({str(k): v for k, v in img_meta.items()}, f)

    n_with_tables = len({a["image_id"] for a in coco_anns})
    print(f"2/3  GT saved: {len(coco_anns)} table annotations  "
          f"({n_with_tables} pages with at least one table)")

    # Step 3 — download images in parallel (each thread has its own RemoteZip)
    to_download = [
        img for img in all_images
        if not (images_dir / f"{img['id']}.png").exists()
    ]
    already = len(all_images) - len(to_download)
    print(f"3/3  Images: {already} already cached, "
          f"{len(to_download)} to download ({N_THREADS} threads) ...")

    if to_download:
        lock    = threading.Lock()
        counter = {"n": 0, "errors": 0}
        total   = len(to_download)

        batch_size = max(1, (total + N_THREADS - 1) // N_THREADS)
        batches    = [to_download[i:i + batch_size]
                      for i in range(0, total, batch_size)]

        def download_batch(batch):
            with remotezip.RemoteZip(DOCLAYNET_ZIP_URL) as rz:
                for img_info in batch:
                    out_path = images_dir / f"{img_info['id']}.png"
                    if out_path.exists():
                        with lock:
                            counter["n"] += 1
                        continue
                    try:
                        data = rz.read(f"PNG/{img_info['file_name']}")
                        out_path.write_bytes(data)
                    except Exception as exc:
                        print(f"\n  [WARN] {img_info['file_name']}: {exc}")
                        with lock:
                            counter["errors"] += 1
                    with lock:
                        counter["n"] += 1
                        if counter["n"] % 200 == 0:
                            pct = counter["n"] / total * 100
                            print(f"         {counter['n']:5d}/{total}  ({pct:.0f}%)")

        with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
            for fut in [executor.submit(download_batch, b) for b in batches]:
                fut.result()

        n_ok = total - counter["errors"]
        print(f"     Download complete: {n_ok} OK, {counter['errors']} errors")

    sentinel.touch()
    print(f"\nPreparation complete:")
    print(f"  {len(all_images):5d} pages cached")
    print(f"  {n_with_tables:5d} pages with at least one table")
    print(f"  {len(coco_anns):5d} table annotations")


# ===========================================================================
# 2. TATR inference
# ===========================================================================

def run_inference(model, processor, image: Image.Image,
                  device: str, threshold: float) -> list:
    """
    Runs TATR on a single image.
    Returns list of {"score": float, "bbox": [x1, y1, x2, y2]}.
    Both TATR labels ("table" and "table rotated") are treated as table.
    """
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=threshold
    )[0]
    return [
        {"score": score.item(), "bbox": bbox.tolist()}
        for score, bbox in zip(results["scores"], results["boxes"])
    ]


# ===========================================================================
# 3. COCO evaluation
# ===========================================================================

def run_coco_eval(gt_coco_dict: dict, dt_list: list,
                  results_dir: Path, tag: str = "") -> dict:
    """
    Computes COCO mAP using pycocotools.
    dt_list items must be: {"image_id", "category_id", "bbox": [x,y,w,h], "score"}
    Returns {"AP", "AP50", "AP75", "AR"} in [0, 1].
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not gt_coco_dict.get("images"):
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR": 0.0}

    gt_path = results_dir / f"_tmp_gt_{tag}.json"
    dt_path = results_dir / f"_tmp_dt_{tag}.json"
    with open(gt_path, "w") as f:
        json.dump(gt_coco_dict, f)
    with open(dt_path, "w") as f:
        json.dump(dt_list, f)

    coco_gt = COCO(str(gt_path))
    if not dt_list:
        gt_path.unlink(missing_ok=True)
        dt_path.unlink(missing_ok=True)
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR": 0.0}

    coco_dt   = coco_gt.loadRes(str(dt_path))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    gt_path.unlink(missing_ok=True)
    dt_path.unlink(missing_ok=True)

    return {
        "AP":   round(float(evaluator.stats[0]), 4),
        "AP50": round(float(evaluator.stats[1]), 4),
        "AP75": round(float(evaluator.stats[2]), 4),
        "AR":   round(float(evaluator.stats[8]), 4),
    }


# ===========================================================================
# 4. Visualization
# ===========================================================================

def save_visualization(gt_anns_by_img: dict, dt_by_img: dict,
                       img_meta: dict, images_dir: Path,
                       results_dir: Path, n_vis: int = 9):
    """Saves a mosaic of example pages (GT=green dashed, prediction=red)."""
    candidates = [img_id for img_id, anns in gt_anns_by_img.items()
                  if anns and (images_dir / f"{img_id}.png").exists()]
    random.seed(0)
    random.shuffle(candidates)
    found = candidates[:n_vis]

    if not found:
        print("  Visualization skipped: no valid images found.")
        return

    cols      = 3
    rows_vis  = (len(found) + cols - 1) // cols
    fig, axes = plt.subplots(rows_vis, cols, figsize=(cols * 5, rows_vis * 5))
    axes      = np.array(axes).flatten()

    for ax, img_id in zip(axes, found):
        image   = Image.open(images_dir / f"{img_id}.png")
        doc_cat = img_meta.get(img_id, "")
        ax.imshow(image)
        for x, y, w, h in gt_anns_by_img.get(img_id, []):
            ax.add_patch(patches.Rectangle(
                (x, y), w, h,
                linewidth=2, edgecolor="green", facecolor="none", linestyle="--"))
        for det in dt_by_img.get(img_id, []):
            x, y, w, h = det["bbox"]
            ax.add_patch(patches.Rectangle(
                (x, y), w, h,
                linewidth=2, edgecolor="red", facecolor="none"))
            ax.text(x, y - 4, f"{det['score']:.2f}", color="red", fontsize=7)
        ax.set_title(doc_cat, fontsize=8)
        ax.axis("off")

    for ax in axes[len(found):]:
        ax.axis("off")

    fig.suptitle("DocLayNet Test — green=GT, red=TATR prediction", fontsize=13)
    plt.tight_layout()
    vis_path = results_dir / "doclaynet_visualization.png"
    plt.savefig(vis_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Visualization saved: {vis_path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="DocLayNet Benchmark — TATR cross-domain evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--prepare",     action="store_true",
                        help="Download and cache the test set (requires internet)")
    parser.add_argument("--n-samples",   type=int,   default=0,
                        help="Pages to evaluate (0 = all)")
    parser.add_argument("--threshold",   type=float, default=0.5,
                        help="TATR confidence threshold")
    parser.add_argument("--vis",         action="store_true",
                        help="Save mosaic of example detections")
    parser.add_argument("--data-dir",    type=str,   default=None,
                        help="Directory for cached data")
    parser.add_argument("--results-dir", type=str,   default=None,
                        help="Directory for output results")
    args = parser.parse_args()

    # ── Paths ────────────────────────────────────────────────────────────────
    BASE_DIR    = Path(__file__).parent
    DATA_ROOT   = Path(args.data_dir)    if args.data_dir    else BASE_DIR / "data" / "benchmarks" / "doclaynet_data"
    RESULTS_DIR = Path(args.results_dir) if args.results_dir else BASE_DIR / "results" / "doclaynet"
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    IMAGES_DIR  = DATA_ROOT / "images"
    TABLES_COCO = DATA_ROOT / "test_coco_tables.json"
    META_JSON   = DATA_ROOT / "test_meta.json"
    SENTINEL    = DATA_ROOT / ".prepared"
    N_SAMPLES   = args.n_samples if args.n_samples > 0 else None

    print(f"Data dir   : {DATA_ROOT}")
    print(f"Results dir: {RESULTS_DIR}")

    # ── Prepare data if requested ─────────────────────────────────────────────
    if args.prepare:
        prepare_data(DATA_ROOT)
        if N_SAMPLES is None and not args.vis:
            return  # prepare only, exit

    if not SENTINEL.exists():
        print(
            "ERROR: test set not prepared.\n"
            "Run first (with internet access):\n"
            "  python doclaynet_eval.py --prepare"
        )
        return

    # ── Load ground truth and metadata ───────────────────────────────────────
    with open(TABLES_COCO) as f:
        coco_data = json.load(f)
    with open(META_JSON) as f:
        img_meta = {int(k): v for k, v in json.load(f).items()}

    all_image_ids = [img["id"] for img in coco_data["images"]]
    images_info   = {img["id"]: img for img in coco_data["images"]}

    if N_SAMPLES:
        random.seed(42)
        all_image_ids = random.sample(all_image_ids, min(N_SAMPLES, len(all_image_ids)))
        print(f"Quick mode: {len(all_image_ids)} pages "
              f"(out of {len(coco_data['images'])} total)")
    else:
        print(f"Full evaluation: {len(all_image_ids)} pages")

    sampled_set = set(all_image_ids)
    gt_filtered = {
        "images":      [img for img in coco_data["images"] if img["id"] in sampled_set],
        "annotations": [a   for a   in coco_data["annotations"] if a["image_id"] in sampled_set],
        "categories":  coco_data["categories"],
    }

    ann_by_img = {}
    for a in gt_filtered["annotations"]:
        ann_by_img.setdefault(a["image_id"], []).append(a)

    cat_to_ids = {}
    for img_id in all_image_ids:
        doc_cat = img_meta.get(img_id, "unknown")
        cat_to_ids.setdefault(doc_cat, set()).add(img_id)

    # ── Load TATR detection model ─────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    print("Loading microsoft/table-transformer-detection ...")
    processor = DetrImageProcessor.from_pretrained("microsoft/table-transformer-detection")
    model     = AutoModelForObjectDetection.from_pretrained(
                    "microsoft/table-transformer-detection").to(device)
    model.eval()
    print(f"Model ready  |  threshold={args.threshold}")

    # ── Inference ─────────────────────────────────────────────────────────────
    dt_all         = []
    gt_anns_by_img = {}
    dt_by_img_vis  = {}
    missing        = 0

    for img_id in tqdm(all_image_ids, desc="Inference"):
        img_path = IMAGES_DIR / f"{img_id}.png"
        gt_anns_by_img[img_id] = [a["bbox"] for a in ann_by_img.get(img_id, [])]

        if not img_path.exists():
            missing += 1
            continue

        image = Image.open(img_path).convert("RGB")
        preds = run_inference(model, processor, image, device, args.threshold)

        for p in preds:
            x1, y1, x2, y2 = p["bbox"]
            det = {
                "image_id":    img_id,
                "category_id": COCO_TABLE,
                "bbox":        [x1, y1, x2 - x1, y2 - y1],  # xyxy -> xywh (COCO format)
                "score":       p["score"],
            }
            dt_all.append(det)
            dt_by_img_vis.setdefault(img_id, []).append(det)

    if missing:
        print(f"  Warning: {missing} images not found in {IMAGES_DIR}")

    # ── Global COCO evaluation ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  GLOBAL EVALUATION — Table class")
    print("=" * 60)
    global_ap = run_coco_eval(gt_filtered, dt_all, RESULTS_DIR, tag="global")

    print(f"\n  TATR (cross-domain, threshold={args.threshold}):")
    print(f"    AP={global_ap['AP']:.4f}  AP50={global_ap['AP50']:.4f}  "
          f"AP75={global_ap['AP75']:.4f}  AR={global_ap['AR']:.4f}")
    print("\n  Reported in DocLayNet paper (in-domain, trained on DocLayNet):")
    for name, vals in REPORTED.items():
        print(f"    {name:12s}  AP={vals['AP']:.3f}  AP50={vals['AP50']:.3f}  "
              f"AP75={vals['AP75']:.3f}")

    # ── Per-document-category breakdown ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  BREAKDOWN BY DOCUMENT CATEGORY")
    print("=" * 60)
    cat_results = {}
    for doc_cat in DOC_CATEGORIES:
        ids = cat_to_ids.get(doc_cat, set())
        if not ids:
            continue
        gd = {
            "images":      [images_info[i] for i in ids],
            "annotations": [a for i in ids for a in ann_by_img.get(i, [])],
            "categories":  coco_data["categories"],
        }
        dt  = [d for d in dt_all if d["image_id"] in ids]
        ap  = run_coco_eval(gd, dt, RESULTS_DIR, tag=doc_cat)
        cat_results[doc_cat] = {**ap, "n": len(ids)}
        print(f"  {doc_cat:30s}  n={len(ids):4d}  "
              f"AP={ap['AP']:.4f}  AP50={ap['AP50']:.4f}  AP75={ap['AP75']:.4f}")

    # ── Visualization ─────────────────────────────────────────────────────────
    if args.vis:
        save_visualization(gt_anns_by_img, dt_by_img_vis, img_meta,
                           IMAGES_DIR, RESULTS_DIR)

    # ── Save results ──────────────────────────────────────────────────────────
    rows = []
    for m in ("AP", "AP50", "AP75", "AR"):
        row = {"Scope": "ALL", "N_pages": len(all_image_ids),
               "Metric": m, "TATR": global_ap.get(m)}
        for name in REPORTED:
            row[f"Reported_{name}"] = REPORTED[name].get(m)
        rows.append(row)
    for doc_cat, res in cat_results.items():
        for m in ("AP", "AP50", "AP75", "AR"):
            rows.append({"Scope": doc_cat, "N_pages": res["n"],
                         "Metric": m, "TATR": res.get(m)})

    summary_df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print(summary_df.to_string(index=False))

    csv_path  = RESULTS_DIR / "doclaynet_summary.csv"
    json_path = RESULTS_DIR / "doclaynet_results.json"

    summary_df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump({
            "global":          global_ap,
            "by_doc_category": cat_results,
            "reported":        REPORTED,
            "n_evaluated":     len(all_image_ids),
            "threshold":       args.threshold,
        }, f, indent=2)

    print(f"\nResults saved:")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
