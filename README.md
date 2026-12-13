# Mineralizer

Mineralizer is a computer-vision portfolio project for segmenting microscope images and measuring image instances. The included web demo runs a public-data instance-segmentation model; it does not assign mineral labels.

The original workflow segments individual sand grains, classifies each grain into a mineral class, and computes class-level quantitative summaries. This repository preserves the class map and classification code without the original trained weights or images.

The model shipped here is trained on public data, not on the original samples.

## Pipeline

1. Select one of the included public microscopy samples or upload an image.
2. Run YOLOv8x-seg instance segmentation.
3. View the instance polygons and draw or delete polygons in the browser.
4. Export the current instance list and confidence values to an Excel workbook.

The original mineral-classification stage is included as code and a class map only. It is separate from the public demo.

## Architecture and stack

- Python and Flask provide the local web application and JSON endpoints.
- YOLOv8x-seg performs instance segmentation for the public demo.
- OpenCV and Pillow handle images and polygon preparation.
- The browser uses JavaScript and SVG for polygon display and editing.
- Pandas and OpenPyXL create the Excel export.

`data.yaml` preserves the original five-class order. `class_map.json` documents its class IDs and names. The public model uses a separate one-class mapping, `instances`, in `public_data.yaml`; it is never mapped to a mineral class.

## Public-data training results

The following are segmentation metrics from the model trained for this repository on the public Data Science Bowl 2018 microscopy dataset (CC0). They are aggregate instance-segmentation results only.

| Metric | Public-data run |
| --- | ---: |
| Segmentation mAP50 | 0.4155 |
| Segmentation mAP50-95 | 0.1327 |

The public training workflow is in `training.ipynb`, `prepare_public_data.py`, and `train_public.py`. Download the CC0 Data Science Bowl 2018 training archive and place it at `data/source/stage1_train.zip`, then run:

```powershell
python -m pip install -r requirements.txt
python prepare_public_data.py
python train_public.py
```

The measured run used five epochs of YOLOv8x-seg training at 256-pixel input size on CPU, using 20% of the training split, and evaluated the exported ONNX model on all 134 held-out validation images. It uses one generic instance class. The original five-class data configuration is not used for this run. `.pt` training checkpoints and source data are excluded by `.gitignore`; the app uses the exported ONNX model.

## Limitations

The original work used proprietary microscope images that are not included and cannot be shared. The model in this repository is trained on a different public microscopy dataset and performs instance segmentation only. Therefore, the public-data numbers above are not the original system's numbers and must not be read as such.

The classification stage ships as code and a class map only; it cannot be demonstrated on the public data. No classification metric is claimed from the original work. No mineral-class result is produced by the public demo.

## Demo

The repository includes a two-view Streamlit app (`streamlit_app.py`):

- **View 1 · Public data** runs the public-data model on one of the committed microscopy images and shows the image, predicted instance masks, instance count, and pipeline time.
- **View 2 · Synthetic grains** generates watermarked synthetic scenes and compares aggregate instance count, foreground area fraction, and mask overlap with exact generated ground truth. The generated class composition is reference information only; the model predicts instances and does not predict mineral classes.

Run the app locally:

```powershell
python -m streamlit run streamlit_app.py
```

### Fixed synthetic-set evaluation

These are measured results for the public one-class model on 20 deterministic synthetic scenes (seed `20261213`), not results on real mineral samples.

| Measure | Result |
| --- | ---: |
| Mean absolute count error | 2.80 instances per image |
| Exact count match | 0.0% |
| Mean absolute area-fraction error | 2.17 percentage points |
| Mean foreground-mask IoU | 0.768 |

View 2 measures the pipeline against synthetic ground truth, not against real mineral samples. These synthetic results are not a substitute for validation on real data.

**Live deployment:** Setup is pending; no live URL is claimed yet.

**Screenshots:** Not yet captured as repository assets.

## Not included

- `new/images/`, `new/annotations/`, `uploads/`, `results/`, `results_/`, `result_numerical/`, and `exports/`: original sample imagery, image-encoded annotations, or outputs from real samples.
- Original or ambiguous sample images and videos, Excel/CSV outputs, and trained weights, including `models/*.pt` and root-level `.pt` files. Only the four downsized public demo images are included.
- Workplace or institutional documents, names, logos, sample IDs, measurements, and figures, along with credentials, API keys, and tokens.
- `flask_session/`, `flask_session_old/`, `.wz_cache/`, `static/scripts.txt`, and `static/styles.txt`: runtime/cache state or loose scratch files with unclear provenance.
- `fineY11.ipynb` was not copied verbatim because it contains a credential and references to the original private training project. The included notebook is a cleaned public-data workflow using relative paths.
- The original mineral training images are not included. `data.yaml` and the class map are configuration only; their training data is not part of this repository.

## Run the web demo

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask and choose one of the included public samples. The app requires `models/public_instances.onnx`, which is generated by `train_public.py`.

The separate Streamlit app uses the same exported ONNX model and can be started with `python -m streamlit run streamlit_app.py`.
