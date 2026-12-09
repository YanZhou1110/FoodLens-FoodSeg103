# FoodLens Streamlit app

FoodLens runs the ResNet50 ingredient classifier and SegFormer-B1 segmenter on the same uploaded JPEG or PNG. It shows classification scores, a segmentation overlay and visible pixel area shares.

## Run locally

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py --server.maxUploadSize 10
```

On first inference, the default setup downloads the team checkpoints from Google Drive and verifies their SHA-256 hashes. For an offline demo, place the checkpoints here before uploading a photo:

| Model | Checkpoint |
| --- | --- |
| ResNet50 | `classification/runs/resnet50_strong_384/best.pt` |
| SegFormer-B1 | `segmentation/runs/segformer-b1_ce_384/best.pt` |

The classifier's `metrics.json` and the shared `member1_outputs/config.json` ship with the code. Use the matching model artifacts from the team and keep checkpoints out of Git. Inference runs locally without the training dataset. The app defaults to CPU. Set `FOODLENS_DEVICE` to a supported device such as `cuda` to override it. `FOODLENS_CLASSIFIER_DIR` and `FOODLENS_SEGMENTER_WEIGHTS` override artifact locations. Restart the app when changing checkpoint files.

## Reading predictions

ResNet50 uses the validation-selected threshold (0.35 for the released run). If no score meets it, the app labels the three highest-scoring results as candidates. SegFormer-B1 hides categories covering less than 0.5% of the photo. Its area columns use all pixels or only the retained foreground pixels as the denominator. Area describes visible pixels in the photo.

## Deployment and maintenance

Run one CPU Streamlit worker initially, with versioned checkpoint files on read-only storage and TLS at the hosting boundary. Each worker caches its own models. The application processes the upload in memory and does not explicitly persist it.

Measure first prediction, warm p50/p95, peak resident memory and errors under representative workloads before selecting an instance. Record model identity and aggregate latency and failures without collecting user photos in logs. Review labeled error cases and monitor performance on a fixed validation set. Validate replacement checkpoints against the current release on shared fixtures and quality metrics, then keep the previous artifact bundle available for rollback.
