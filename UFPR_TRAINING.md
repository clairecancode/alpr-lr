# UFPR-SR-Plates image preparation

The UFPR-SR-Plates data are licensed for academic research. Keep the original images,
annotations, ground truth, OCR output, and intermediate CSVs private. Check the
dataset agreement before sharing derived model parameters. Obtain the dataset at
https://github.com/valfride/UFPR-SR-Plates.

## Set up

Use Python 3.10+ and install the image processing dependencies:

```sh
python -m pip install numpy pillow "fast-plate-ocr[onnx]==1.1.0"
```

## Extract image measurements

Keep the JSON files next to their corresponding PNG or WEBP images in the extracted
dataset. The importer reads plate, plate_layout, imagePath, imageWidth and imageHeight
from the supplied annotations. The imagePath parent identifies the track; the filename
identifies low- or high-resolution frames.

```sh
python ufpr_prepare.py scan /path/to/private/dataset measurements.csv
```

The output contains native dimensions, mean grayscale brightness, contrast (standard
deviation) and a Laplacian variance sharpness proxy at a standardized size. The latter
is affected by image content, noise and resolution; it is not a calibrated optical blur
measurement. None of these numbers uses the OCR outcome.

## Obtain OCR outputs with FastPlateOCR (recommended)

Run the fixed global cropped-plate recognizer, cct-s-v2-global-model, on the
same images. The first use requires internet access to download its pretrained
weights. No plate images are uploaded by this local inference workflow.

```sh
python ufpr_prepare.py scan /path/to/private/dataset fastocr.csv --fast-ocr
```

The command performs image measurements and recognition in batches of 32.
It stores the predicted plate, recognition engine, model name, version, and
raw character confidence array in each row. The raw confidence values can
include padding slots and are not calibrated likelihood ratios. A blank
prediction is preserved; low confidence predictions are not silently
converted to failures. Inference errors abort the scan rather than being
counted as misreads. Use fastocr.csv as both the measurements and OCR input
in the trials command. The terminal summary reports exact matches and
empty predictions separately for high- and low-resolution frames.

The fixed model is a research candidate, not a validated Brazilian or US
field reader. Check whether its original training data overlap with
UFPR-SR-Plates before claiming independent OCR performance. Record the
software environment (e.g. pip freeze), model name, and cached model
artifact hashes for reproducibility. Do not fine-tune on held-out partitions
or use ground truth to correct OCR predictions.

An external OCR engine may instead supply a private CSV with columns
image_id,ocr_read and one row for every image, including confirmed empty
reads. The scan without an OCR flag is measurements-only and is rejected
as an OCR results input. The previous experimental Tesseract baseline
remains available with --tesseract, but is not recommended for this dataset.

## Preserve official partitions

Create a split manifest from the dataset's supplied partition records (do not randomly
split frames). It has columns track_id,split. Track IDs match measurements.csv.
Use train, validation, test for the official partitions. Example fictitious IDs:

```csv
track_id,split
1280_0960/brazilian/plate-example-a,train
1280_0960/brazilian/plate-example-b,validation
1280_0960/mercosur/plate-example-c,test
```

Ensure all frames of a plate are in one partition. The actual dataset partition file
format was not provided with the sample, so this manifest is an explicit input, not an
automatic guess. The trials command rejects cross-partition plate identities. It uses
median brightness and standardized sharpness from training data only as pilot cutoffs.

```sh
python ufpr_prepare.py trials fastocr.csv splits.csv fastocr.csv validation_trials.csv
python alpr_lr.py fit validation_trials.csv validation_model.json --reader "FastPlateOCR 1.1.0; cct-s-v2-global-model; default decoding" --population "UFPR; uniform different observed plate texts within the same layout and partition"
```

After choosing and freezing the method on validation data, perform the final held-out
test:

```sh
python ufpr_prepare.py trials fastocr.csv splits.csv fastocr.csv test_trials.csv --evaluation test
python alpr_lr.py fit test_trials.csv fitted.json --reader "FastPlateOCR 1.1.0; cct-s-v2-global-model; default decoding" --population "UFPR; uniform different observed plate texts within the same layout and partition"
```

Save the printed cutoffs, seed and reader details with the local model. The existing
alpr_lr.py scores the supplied lighting and blur labels; it does not yet infer these
from images automatically. The preparer keeps resolution as a separate measurement,
but the existing estimator only conditions on brightness and sharpness labels.

One alternative candidate is sampled per track from distinct observed plate texts
in its own partition and layout, without using OCR results. This is a pilot
reference population, not a proxy for police hotlist selection or targeted lookalikes.
Exact false matches may be too sparse for stable LR estimates. The estimator abstains
when an outcome is unobserved under either hypothesis. Do not interpret 10 frames per
track as 10 independent vehicle observations; assess uncertainty at track/plate level
and report coverage. A representative Brazilian dataset is not validation for
American plate systems; no court-use claims are supported without independent validation.
