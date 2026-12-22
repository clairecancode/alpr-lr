# UFPR-SR-Plates image preparation

The UFPR-SR-Plates data are licensed for academic research. Keep the original images,
annotations, ground truth, OCR output, and intermediate CSVs private. Check the
dataset agreement before sharing derived model parameters. Obtain the dataset at
https://github.com/valfride/UFPR-SR-Plates.

## Set up

Use Python 3.10+ and install the image processing dependencies:

```sh
python -m pip install numpy pillow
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

## Obtain OCR outputs

Run a fixed Brazilian/Mercosur-compatible plate reader over the same images. Store its
results as a private CSV with columns image_id,ocr_read. Copy the image_id values from
measurements.csv. Include a row for every image, including confirmed failures (empty
ocr_read). Record the reader/version, configuration and preprocessing. Do not correct
the OCR outputs using the ground truth.

An experimental general-purpose Tesseract baseline is available if Tesseract is
installed and on PATH:

```sh
python ufpr_prepare.py scan /path/to/private/dataset pilot_ocr.csv --tesseract
```

Do not treat Tesseract results as field ALPR recognition accuracy; it is not a validated
Brazilian ALPR engine. Its fixed single-line preprocessing is only a pilot. When
using it, pilot_ocr.csv can be both the measurement and OCR-results input. The scan
without the flag is measurements-only and is rejected as an OCR results input.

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
python ufpr_prepare.py trials measurements.csv splits.csv ocr_results.csv validation_trials.csv
python alpr_lr.py fit validation_trials.csv validation_model.json --reader "reader/version/settings" --population "UFPR; uniform different observed plate texts within the same layout and partition"
```

After choosing and freezing the method on validation data, perform the final held-out
test:

```sh
python ufpr_prepare.py trials measurements.csv splits.csv ocr_results.csv test_trials.csv --evaluation test
python alpr_lr.py fit test_trials.csv fitted.json --reader "reader/version/settings" --population "UFPR; uniform different observed plate texts within the same layout and partition"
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
