# Metadata Extraction

Test project for extracting information from PDFs and images using the `Chart_Table_Extraction.ipynb` notebook.

## Basic Structure

- `Chart_Table_Extraction.ipynb`: main notebook.
- `images/`: local images used by some cells.
- `papers/`: local input PDFs.
- `pdf_tables_ground_truth/`: evaluation and ground-truth files.

## Benchmark Evaluation Scripts

### tatr_benchmark_replication.py

Replicates the published evaluation results of the Table Transformer (TATR) on the **PubTables-1M** test set.

- **Detection model**: `microsoft/table-transformer-detection` (DETR R18)
- **Structure model**: `microsoft/table-transformer-structure-recognition` (TATR v1.1-All)
- **Dataset**: `bsmock/pubtables-1m` from HuggingFace (~30 GB on first download)
- **Metrics**: COCO AP/AR + GriTS (Grid Table Similarity)

```bash
# Install dependencies
pip install torch torchvision transformers huggingface_hub \
            pycocotools Pillow tqdm matplotlib pandas numpy

# Full evaluation (downloads data on first run)
python tatr_benchmark_replication.py

# Quick test with a small sample
python tatr_benchmark_replication.py --n-samples 100

# Custom paths
python tatr_benchmark_replication.py --data-dir /path/to/data --results-dir /path/to/results
```

Results are saved to `results/tatr/` (CSV + JSON).

### doclaynet_eval.py

Cross-domain evaluation: runs the TATR detection model (trained on PubTables-1M) against the **DocLayNet** test set (6 document types: financial reports, scientific articles, laws, government tenders, manuals, patents).

- **Model**: `microsoft/table-transformer-detection` (DETR R18)
- **Dataset**: DocLayNet (IBM) -- 4,999 test pages
- **Metrics**: COCO AP/AR, compared against in-domain baselines (FRCNN, MRCNN, YOLOv5x)

```bash
# Install dependencies
pip install torch torchvision transformers remotezip \
            pycocotools Pillow tqdm matplotlib pandas numpy

# Step 1: download and cache the test set (requires internet, ~10 min)
python doclaynet_eval.py --prepare

# Step 2: run evaluation (no internet needed after --prepare)
python doclaynet_eval.py

# Quick test on a small sample
python doclaynet_eval.py --n-samples 200

# Combine prepare + evaluate in one run
python doclaynet_eval.py --prepare --n-samples 500

# Save a mosaic of detection examples
python doclaynet_eval.py --vis
```

Results are saved to `results/doclaynet/` (CSV + JSON + optional PNG mosaic).

## Related Folders Outside This Root

The notebook also references relative paths to:

- `../data/images/`
- `../data/documents/papers/`
- `../data/documents/tables_output/`

