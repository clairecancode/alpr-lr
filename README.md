# Condition-based likelihood ratios for plate reads

## New: continuous image-quality model

The original categorical pilot below remains unchanged. For the new four-variable model, exhaustive pairwise comparisons, held-out evaluation and beginner learning guide, start with [CONTINUOUS_LR_NOTES.md](CONTINUOUS_LR_NOTES.md). The new model uses separately trained multinomial logistic regressions, and accepts previously collected OCR readings. It is an experimental research prototype, not a validated forensic system.


This research prototype estimates how strongly an OCR result supports a candidate license plate, given the image's lighting and blur. It compares two hypotheses.

- **Same plate.** The image shows the candidate plate text.
- **Different plate.** The image shows a different plate drawn from a stated reference population.

The model puts the read and candidate into one of four categories: exact match, one character edit (substitution, insertion, or deletion), two or more edits, or no read. It estimates how often that outcome occurs under each hypothesis in the same lighting and blur category. The likelihood ratio (LR) is the same-plate probability divided by the different-plate probability. An LR of 10 means the comparison outcome is estimated to be 10 times as likely under the same-plate hypothesis as under the specified different-plate hypothesis. It does not give the probability that the candidate is the true plate.

## Run the synthetic demo

Use Python 3.10 or newer. The core model uses only the standard library.

```sh
python alpr_lr.py demo demo.csv
python alpr_lr.py fit demo.csv demo_model.json --reader "Simulated reader" --population "Synthetic plate pairs"
python alpr_lr.py score demo_model.json --read T1234A --candidate T1234A --lighting dim --blur blurry
```

The demo file must be a new path. The data simulate plate reads and deliberately include some similar alternative plates. The results illustrate how to run the model. They are not empirical recognition rates for OpenALPR, Flock, or any field system. Model JSON contains counts and evaluation metrics. Keep it with the dataset version and a record of your OCR and labeling settings.

## Fit on labeled images

Supply a CSV with one row per image. These examples show the format.

```csv
image_id,true_plate,ocr_read,different_candidate,lighting,blur,split
frame-001,ABC123,A8C123,ABC124,dim,blurry,train
frame-002,ABC125,,GKL906,dim,blurry,train
frame-003,XYZ789,XYZ789,XY2789,bright,sharp,test
```

- Use independently verified `true_plate` text and the reader's highest-ranked `ocr_read`. Include failed reads with an empty `ocr_read`. Use the same OCR version, configuration, image preparation, and plate-selection rule at training and scoring.
- Supply one `different_candidate` per image, sampled independently of OCR output according to a recorded rule. The alternative candidates should reflect how a candidate would be selected in the intended application. A randomly drawn plate and a plate shortlisted because it looks similar can yield very different LRs. The CLI trusts the sampled alternatives in the CSV.
- Assign `lighting` and `blur` using a recorded rule before evaluating the OCR result. For example, use fixed thresholds for image measurements or use levels from a controlled degradation experiment. Scoring takes these labels as inputs. It does not infer them from the image.
- Keep all views and synthetic variants of the same plate in a single split. Hold out complete capture groups if images share vehicles or sessions. The program rejects repeated image IDs and true plate strings across splits. You must account for any dependence the IDs do not capture. Repeated views receive the same per-image weight as independent images, so sampling many near-duplicate frames can skew the estimates.
- Use a consistent alphanumeric text representation. For a study where plate jurisdiction or plate type distinguishes identical strings, restrict the reference population or extend the comparison to include those fields.

```sh
python alpr_lr.py fit trials.csv fitted.json --reader "OpenALPR version and settings" --population "Describe the plates and alternative sampling rule"
```

To read and score a single image directly, install the OpenALPR command-line tool and use the same settings and labeling procedure as in training. The image command scores the top read from a single target vehicle. It treats zero detections as a no-read and rejects multiple detections.

```sh
python alpr_lr.py score-image fitted.json frame.jpg --country us --candidate ABC123 --lighting dim --blur blurry
```

For this workflow, the training OCR results can be collected with `alpr -c us -n 1 -j frame.jpg`. The [OpenALPR benchmark](https://github.com/openalpr/benchmarks/tree/master/endtoend/us) supplies U.S. images and plate text for a pilot. It still needs quality labels and alternative candidate sampling.

## Check model performance

Within each condition, the model adds 0.5 to each outcome count and divides by the resulting total. It returns the LR, training sample sizes, and raw outcome counts. It abstains when a condition has fewer than 30 training comparisons per hypothesis by default, or when the outcome was unobserved under either hypothesis. The count threshold is a configurable pilot setting via `--minimum`.

Fitting also evaluates a pooled baseline that ignores blur and lighting. Both models are scored on the **same** supported test comparisons using **Cllr** (log-likelihood-ratio cost). Lower is better, and always outputting LR = 1 gives Cllr = 1. Read the metric alongside coverage, especially if sparse conditions prevent scoring. The two comparisons from each image are paired, so the number of comparisons does not equal the number of independent images.

The coarseness of the edit categories limits what the model can distinguish. For instance, the model currently treats a B/8 substitution and a K/7 substitution alike. Any result applies to the specified OCR pipeline, test conditions and reference population. Validate on independent, representative data before using the model to characterize field performance.
