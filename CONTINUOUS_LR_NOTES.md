# ALPR research: continuous quality conditions and exhaustive comparisons

Read this alongside continuous_lr.py. The original alpr_lr.py and PYTHON_LEARNING_NOTES.md remain unchanged. This is an experimental research model, not a validated forensic tool.

## Big picture

1. Crop each license plate at its **original pixel resolution**.
2. Record independently verified ground-truth plate text and the OCR result, including empty reads. Use the same OCR pipeline and version for every image (for example, Fast Plate OCR if that is your chosen reader).
3. Measure sharpness, brightness, original crop width and contrast.
4. Split by plate identity before generating comparisons; also keep the same vehicle/session or related images together whenever applicable.
5. Generate one same-plate comparison and all different-plate comparisons against each split's unique plate strings.
6. Train two regularized multinomial logistic regressions on successful OCR reads.
7. Use their predicted probability ratio for the observed comparison outcome and evaluate on untouched test plates.

## Start here in VS Code

Open a PowerShell terminal in the repository folder. Install the extra libraries:

    python -m pip install -r requirements-continuous.txt

Run a fully synthetic demo (choose new output filenames each time):

    python continuous_lr.py demo quality_demo.csv
    python continuous_lr.py fit quality_demo.csv quality_model.json --reader "Synthetic" --population "Synthetic near-neighbor plates"
    python continuous_lr.py score quality_model.json --read T0000A --candidate T0000A --sharpness 350 --brightness 120 --resolution 180 --contrast 42
    python -m unittest test_continuous_lr.py

None of the demo data are empirical ALPR results. No images or license plate records are uploaded by these scripts. Store private research data outside this public repository or ignore it locally.

## Real data

Create a local CSV manifest, with paths relative to the manifest. The OCR reading must already have been collected; this version does not run Fast Plate OCR automatically.

    image_id,crop_path,true_plate,ocr_read,split
    img1,crops/001.png,ABC123,ABC128,train
    img2,crops/002.png,DEF456,,test

The two rows show format only. Both splits need at least two distinct plates and training must include all three successful-read outcomes under both hypotheses. Keep the original-resolution plate crop, not a stretched whole-vehicle image.

    python extract_quality.py manifest.csv quality_trials.csv
    python continuous_lr.py fit quality_trials.csv fitted_quality.json --reader "Fast Plate OCR version and settings" --population "Describe the plate population and selection process"

### The four inputs

- Sharpness: variance of the discrete four-neighbor Laplacian of grayscale pixels (interior pixels only).
- Brightness: mean grayscale pixel intensity, 0–255.
- Resolution: width of the unresized crop, in pixels. This is not directly the camera distance.
- Contrast: standard deviation of grayscale pixel intensity.

These measures are proxies, not perfect independent measurements of imaging conditions. In particular, sharpness and contrast can be related. Keep crop preparation consistent. The fit uses log(1+sharpness), brightness, log(width), and contrast, then standardizes using training data only.

## How to read the new Python file

| Function | What it does |
| --- | --- |
| quality | Validates the four values and reduces the skew of sharpness and width with logs. |
| read_images | Reads CSV rows and checks for duplicate images and true-plate leakage. |
| comparisons | Compares each OCR reading with every unique candidate in its split. It stores counts rather than millions of rows. |
| samples | Converts counts to weighted regression records. Every successful image contributes one unit of weight per hypothesis. |
| fit_distribution | Fits a regularized multinomial logistic regression to the three successful-read outcomes. |
| probabilities | Standardizes new inputs, computes class scores and applies softmax. |
| estimate | Divides the predicted probabilities for the observed outcome, or declines to score when support is insufficient. |
| evaluate | Computes class-balanced, per-image-weighted Cllr and coverage for the continuous model and a pooled baseline on identical supported comparisons. |
| fit / score | Expose training and scoring from the terminal; models are saved as readable JSON. |

### Why two multinomial models?

Under the same-plate hypothesis, compare the read to its true plate. Under the different-plate hypothesis, compare it to all other distinct strings in the reference set. Each model predicts probabilities for exact, one edit or two or more edits conditioned on a successful OCR read and quality features. We use a shared uninformative no-read result (LR = 1): the construction treats acquisition failure as independent of the candidate hypothesis for the same image distribution. That assumption must be reconsidered for different acquisition/selection protocols.

For each outcome k, the model learns a score z_k = intercept_k + sum(beta_kj * x_j). Softmax is exp(z_k) / sum(exp(z_j)). The fitting algorithm minimizes weighted cross-entropy plus regularization. The same-quality inputs go into both models and the corresponding probabilities are divided.

### Character-level alternative

We discussed binary regression per character as a research extension. This version deliberately does not multiply individual character LRs: OCR errors across characters can be dependent, and insertions/deletions need alignment. A separate character-level model or confusion matrix could be validated and calibrated at the full-plate level before comparison with this model.

## Statistical and court-use warnings

- The LR compares the probability of an observed comparison outcome under two hypotheses; it is not the probability of a correct plate, driver identity or guilt.
- Exhaustive comparisons are dependent. Weighting by image prevents a large negative pair count from being treated as a larger independent image sample; it does not produce uncertainty intervals. Use grouped resampling of independent plate/vehicle/capture units for uncertainty studies.
- Candidate selection matters. This implementation uses a uniformly weighted collection of distinct plate strings per split, not a case-specific candidate-conditioned model or hotlist/search-adjusted LR. If a candidate was selected because of the OCR result, model that selection explicitly before applying the LR.
- In a sample of distinct plate strings, exact different-plate matches are rare. Regularization does not fix missing observations or establish forensic validity. This pilot rejects training without all read outcomes and declines scoring if fewer than the configured number of distinct true plates support the observed event under either hypothesis. The default threshold of ten is an exploratory choice, not a legal or scientific standard.
- A marginal feature-range check blocks simple extrapolation, but it cannot detect all unsupported combinations. No confidence or credible intervals are implemented yet.
- No-read contributes LR 1 to both models. The reported probabilities for successful reads are conditional on a read, not unconditional error rates.
- Cllr (lower is better, LR=1 yields 1) compares both models on equivalent held-out comparisons. Inspect coverage too. The pooled baseline in this file uses the very same exhaustive comparisons; the original categorical script uses a different pairing design, so its historical scores are not directly comparable.
- Fit parameters are fixed rather than tuned on test data. If tuning, add a separate validation split or grouped cross-validation first.
- Do not transfer a pilot LR to a different OCR model, jurisdiction, camera, settings, image preparation or reference population without independent validation. Plate strings alone do not distinguish identical text across jurisdictions, cloned plates or vehicles.
- Under FRE 702, reliability and applicable methodology matter, not a numeric threshold for LR magnitude.

## Next research steps

Add a genuinely independent validation dataset, uncertainty intervals with clustered resampling, calibration and Tippett plots, an identical-comparison categorical baseline, and a separately validated character-level model. Compare methods using the same held-out observations and report limitations. Never treat the synthetic demo as evidence of real-world performance.
