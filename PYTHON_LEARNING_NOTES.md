# Learn Python through your ALPR likelihood-ratio project

A beginner-friendly companion to [alpr_lr.py](alpr_lr.py). You can open the two files side by side in VS Code. **This guide does not change or replace the runnable model.**

The line numbers refer to the original Python file (Git blob `e8d1e21e7c7c83d25fc1d3176da770f646894dd6`). Every nonblank line is explained; blank lines simply separate related code and do not execute.

## How to study in VS Code

1. Open `alpr_lr.py` and this file.
2. Right-click the notes tab and choose **Split Right** so the code and notes are visible together.
3. Press Ctrl+G in the Python editor and enter a line number to jump straight to it.
4. Read a small section and predict what the code will do before running anything.
5. Press Ctrl+Shift+V to preview these notes as formatted Markdown, if desired.

## What your code does overall

```text
Labeled image records (CSV)
          |
          v
Normalize text and classify comparison outcomes
          |
          v
Count outcomes under same_plate and different_plate
          |
          v
Fit condition-specific and pooled count tables
          |
          +----> Evaluate on held-out test plates
          |
          v
Calculate a likelihood ratio for a new comparison
```

### Python fundamentals you will meet

| Syntax | Meaning | Example |
| --- | --- | --- |
| `=` | Assign a value | `count = 3` |
| `==`, `!=` | Equal to, not equal to | `read == candidate` |
| `str`, `int`, `float`, `bool` | Text, whole number, decimal number, true/false | `"ABC123"`, `30`, `0.5`, `True` |
| `None` | No value | No LR available |
| `[]` | List or index lookup | `probabilities[0]` is the first item |
| `()` | Function call or tuple | `len(read)` |
| `{}` | Dictionary of key-value pairs or set | `{"same_plate": 10}` |
| `def` | Define a reusable function | `def outcome(read, candidate):` |
| `return` | Send a function result back | `return "exact"` |
| `if / elif / else` | Make a decision | Compare two plate strings |
| `for ... in` | Repeat for each item | Read each CSV row |
| `#` | Comment, not executed | `# This explains the next line` |
| Indentation | Groups lines into a block | Four spaces inside a function |

## Line-by-line explanations

## 1. Imports and constants (lines 1–17)

Start here. Python runs top-level statements from top to bottom. Imports bring in tools; the named constants are the shared vocabulary of your research.

- **Line 1:** `"""Estimate full-plate likelihood ratios conditional on image quality."""`
  - A docstring describes the purpose of this Python file. Triple quotes allow a string to span multiple lines.
- **Line 2:** `import argparse`
  - Imports argparse, which reads the commands and options you type in the terminal.
- **Line 3:** `import csv`
  - Imports csv, which reads and writes comma-separated tables.
- **Line 4:** `import json`
  - Imports json, which reads and saves structured data such as the fitted model.
- **Line 5:** `import math`
  - Imports math for mathematical operations, including logarithms.
- **Line 6:** `import random`
  - Imports random for generating simulated training data.
- **Line 7:** `import re`
  - Imports re (regular expressions), which checks whether text matches a pattern.
- **Line 8:** `import subprocess`
  - Imports subprocess, which lets Python run an external program such as OpenALPR.
- **Line 9:** `from collections import defaultdict`
  - Imports defaultdict, a dictionary that automatically creates a default value for a new key.
- **Line 10:** `from pathlib import Path`
  - Imports Path, an object for naming, opening and checking files.
- **Line 12:** `CONDITIONS = ("lighting", "blur")`
  - Creates a tuple (an ordered, fixed collection) of the two image-quality factors.
- **Line 13:** `OUTCOMES = ("exact", "one_edit", "two_or_more_edits", "no_read")`
  - Lists the four possible OCR comparison outcomes. The quotation marks make each item a string.
- **Line 14:** `HYPOTHESES = ("same_plate", "different_plate")`
  - Lists the two hypotheses in order: same plate first, different plate second. This order matters for the LR.
- **Line 15:** `FIELDS = ("image_id", "true_plate", "ocr_read", "different_candidate",`
  - Starts a tuple of required CSV column names.
- **Line 16:** `"lighting", "blur", "split")`
  - Finishes the tuple with the remaining three column names. Parentheses allow the expression to span lines.
- **Line 17:** `PRIOR = 0.5`
  - Sets the smoothing pseudocount to 0.5 per outcome. Uppercase names conventionally identify constants.

## 2. Cleaning plate strings: normalize_plate (lines 20–24)

Input: a plate string such as `" abc123 "`. Output: `"ABC123"`.

- **Line 20:** `def normalize_plate(value, *, allow_empty=False):`
  - Defines a function named normalize_plate. It takes value and an optional keyword-only argument allow_empty, which defaults to False. The indented lines below are the function body.
- **Line 21:** `plate = value.strip().upper()`
  - Removes surrounding whitespace with strip() and converts letters to uppercase with upper(). The = symbol stores the result in plate.
- **Line 22:** `if (plate or not allow_empty) and not re.fullmatch(r"[A-Z0-9]+", plate):`
  - Checks whether a nonempty plate (or a required plate) fails the regular expression. A-Z means uppercase letters, 0-9 means digits, and + means one or more. An empty plate is permitted only when allow_empty=True.
- **Line 23:** `raise ValueError(f"Expected uppercase letters and digits after normalization: {value!r}")`
  - Stops with ValueError if the text is invalid. In an f-string, {value!r} inserts the original value in its repr form, usually showing quotes.
- **Line 24:** `return plate`
  - Returns the cleaned text to whatever called this function.

## 3. Comparing plates: outcome (lines 27–39)

Try predicting the result for `ABC123` versus `ABC124`. One substitution should produce `one_edit`. The function uses the four defined comparison outcomes, not a full numeric edit distance.

- **Line 27:** `def outcome(read, candidate):`
  - Defines outcome, a function comparing the OCR result read with a candidate plate.
- **Line 28:** `if not read:`
  - Checks whether the OCR string is empty. An empty string is false in a condition.
- **Line 29:** `return "no_read"`
  - Immediately returns the no_read label; no later comparisons are needed.
- **Line 30:** `if read == candidate:`
  - Uses == to check whether the two strings are identical. Unlike =, == compares values.
- **Line 31:** `return "exact"`
  - Returns the exact-match label if every character matches.
- **Line 32:** `if len(read) == len(candidate):`
  - Checks whether the two strings have the same length. len() counts characters.
- **Line 33:** `one_edit = sum(left != right for left, right in zip(read, candidate)) == 1`
  - zip pairs the characters from both strings. Each != produces True for a mismatch; sum counts True as 1. Checks whether exactly one substitution occurred.
- **Line 34:** `elif abs(len(read) - len(candidate)) == 1:`
  - elif means otherwise, if. abs() removes the negative sign, so this tests whether one plate has exactly one extra character.
- **Line 35:** `shorter, longer = sorted((read, candidate), key=len)`
  - Sorts the two strings by their lengths and unpacks the shorter and longer strings into separate variables.
- **Line 36:** `one_edit = any(shorter == longer[:i] + longer[i + 1:] for i in range(len(longer)))`
  - Tries deleting each character from the longer string using slices. any() becomes True if at least one deletion makes the strings identical. range(len(longer)) supplies every character index.
- **Line 37:** `else:`
  - Handles all other length differences.
- **Line 38:** `one_edit = False`
  - Sets one_edit to the Boolean False because more than one insertion/deletion is needed.
- **Line 39:** `return "one_edit" if one_edit else "two_or_more_edits"`
  - Returns one_edit when one_edit is True, otherwise two_or_more_edits. This is a conditional expression.

## 4. Combining image conditions: condition_key (lines 42–46)

Example: `condition_key(" Dim ", "Blurry")` returns `dim/blurry`.

- **Line 42:** `def condition_key(lighting, blur):`
  - Defines condition_key, which builds a single label for a combination of lighting and blur.
- **Line 43:** `labels = tuple(value.strip().lower() for value in (lighting, blur))`
  - Uses a generator expression to trim and lowercase both labels, then converts them into a tuple.
- **Line 44:** `if any(not re.fullmatch(r"[a-z0-9_-]+", value) for value in labels):`
  - Checks each label against a pattern allowing lowercase letters, digits, underscores and hyphens. any() detects an invalid label.
- **Line 45:** `raise ValueError("Lighting and blur labels must use letters, digits, underscores or hyphens.")`
  - Raises an error rather than accepting an inconsistent category name.
- **Line 46:** `return "/".join(labels)`
  - Joins both labels with a slash. For example, dim and blurry become dim/blurry.

## 5. Reading and validating the dataset: read_trials (lines 49–77)

A CSV is a table where the first row names columns. Each image supplies two comparison events, one for each hypothesis. Test leakage is checked before fitting.

- **Line 49:** `def read_trials(path):`
  - Defines a function to read and validate the training/test CSV. Because it uses yield later, it is a generator.
- **Line 50:** `with path.open(newline="", encoding="utf-8-sig") as stream:`
  - Opens a file with a with block, which closes it automatically. utf-8-sig also handles an optional byte-order mark. newline='' lets the CSV reader handle line endings.
- **Line 51:** `reader = csv.DictReader(stream)`
  - Makes a DictReader, which represents each CSV row as a dictionary keyed by its column names.
- **Line 52:** `missing = set(FIELDS) - set(reader.fieldnames or [])`
  - Converts required and actual headers to sets. Set subtraction finds required fields missing from the file; or [] handles an absent header.
- **Line 53:** `if missing:`
  - Tests whether the set of missing fields contains anything.
- **Line 54:** `raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))`
  - Raises an error listing missing columns in sorted order, separated by commas.
- **Line 55:** `seen_images, splits_by_plate = set(), {}`
  - Creates an empty set of image IDs and an empty dictionary mapping true plate text to its train/test split.
- **Line 56:** `for row in reader:`
  - Starts a for loop, repeating the indented block once for each CSV row.
- **Line 57:** `try:`
  - Begins a try block to catch validation errors and attach the CSV line number.
- **Line 58:** `if any(row[field] is None for field in FIELDS):`
  - Checks whether a required column has a missing value represented by None. This differs from a supplied empty string.
- **Line 59:** `raise ValueError("Incomplete CSV row.")`
  - Rejects a row that is incomplete.
- **Line 60:** `identity = row["image_id"].strip()`
  - Extracts the image_id column and removes whitespace.
- **Line 61:** `truth = normalize_plate(row["true_plate"])`
  - Extracts and cleans the known true plate text from the CSV.
- **Line 62:** `alternative = normalize_plate(row["different_candidate"])`
  - Extracts and cleans the alternative, nonmatching candidate text.
- **Line 63:** `read = normalize_plate(row["ocr_read"], allow_empty=True)`
  - Cleans OCR text while allowing an empty OCR result, which represents a failed read.
- **Line 64:** `split = row["split"].strip().lower()`
  - Extracts the split and normalizes it to lowercase.
- **Line 65:** `condition = condition_key(*(row[field] for field in CONDITIONS))`
  - Collects lighting and blur in CONDITIONS order. The * unpacks those two values into separate arguments for condition_key.
- **Line 66:** `if not identity or identity in seen_images:`
  - Checks whether the image ID is empty or already in the set of previously seen IDs.
- **Line 67:** `raise ValueError("Each image_id must be present and unique.")`
  - Rejects absent or repeated image IDs.
- **Line 68:** `if split not in ("train", "test"):`
  - Checks that split is one of exactly two accepted strings, train or test.
- **Line 69:** `raise ValueError("Split must be train or test.")`
  - Rejects other split labels.
- **Line 70:** `if truth == alternative:`
  - Checks that the known true plate and the designated different candidate are not identical.
- **Line 71:** `raise ValueError("The different candidate must differ from the true plate text.")`
  - Rejects an invalid different-plate comparison.
- **Line 72:** `if splits_by_plate.setdefault(truth, split) != split:`
  - setdefault records a plate's split the first time it appears and returns its recorded split afterward. A different split on a later row indicates leakage.
- **Line 73:** `raise ValueError("A true plate appears in both train and test.")`
  - Rejects a plate appearing in both training and test data, helping prevent artificially optimistic evaluation.
- **Line 74:** `seen_images.add(identity)`
  - Adds this validated image ID to the set so later duplicates can be caught.
- **Line 75:** `except ValueError as error:`
  - Catches ValueError raised inside the try block and names the exception error.
- **Line 76:** `raise ValueError(f"{path}:{reader.line_num}: {error}") from error`
  - Raises a more informative error including the file path, CSV row number and original message. from error preserves the cause.
- **Line 77:** `yield split, condition, (outcome(read, truth), outcome(read, alternative))`
  - Yields one image's split, condition, and paired same-plate/different-plate outcomes. The next iteration resumes the loop.

## 6. Creating count tables: empty_counts (lines 80–81)

Imagine 2 rows (hypotheses) and 4 columns (comparison outcomes). Every cell starts at 0.

- **Line 80:** `def empty_counts():`
  - Defines a function that constructs a fresh count table with no observations.
- **Line 81:** `return {hypothesis: dict.fromkeys(OUTCOMES, 0) for hypothesis in HYPOTHESES}`
  - Uses a dictionary comprehension to create one dictionary per hypothesis. dict.fromkeys gives each of the four outcomes an initial count of zero.

## 7. Calculating the likelihood ratio: estimate (lines 84–99)

This is the mathematical heart of your research. Read the example below and then follow each step in the actual code.

Example: Suppose the chosen outcome is an exact read in a particular condition. In the training data, 80 of 100 same-plate comparisons and 4 of 100 different-plate comparisons were exact. Both have at least 30 comparisons and at least one observed exact event. With four outcomes and the 0.5 pseudocount:

- P(exact | same plate, condition) = (80 + 0.5) / (100 + 4 × 0.5) = 80.5 / 102.
- P(exact | different plate, condition) = (4 + 0.5) / (100 + 4 × 0.5) = 4.5 / 102.
- LR = (80.5 / 102) / (4.5 / 102) ≈ 17.89.

This example is invented for instruction. An LR of 17.89 says that the observed comparison outcome is approximately 17.89 times as likely under the same-plate hypothesis as under the specified different-plate hypothesis, for that condition. It is **not** the probability that a candidate is the true plate. The prior here is a pseudocount, not the prior probability of guilt or identity.

- **Line 84:** `def estimate(counts, event, minimum):`
  - Defines the key LR function. counts is a count table, event is a specific outcome, and minimum is the required sample size.
- **Line 85:** `totals = [sum(counts[hypothesis].values()) for hypothesis in HYPOTHESES]`
  - Sums the four outcome counts separately for each hypothesis. Produces a list [same-plate total, different-plate total].
- **Line 86:** `hits = [counts[hypothesis][event] for hypothesis in HYPOTHESES]`
  - Looks up the count for the chosen event under each hypothesis, producing [same-plate hits, different-plate hits].
- **Line 87:** `result = {`
  - Starts a dictionary containing the calculation and supporting evidence.
- **Line 88:** `"lr": None,`
  - Initially sets lr to None (no numeric LR yet).
- **Line 89:** `"trial_counts": dict(zip(HYPOTHESES, totals)),`
  - Pairs the hypothesis names with the total counts using zip, then creates a dictionary from the pairs.
- **Line 90:** `"observed_outcome_counts": dict(zip(HYPOTHESES, hits)),`
  - Similarly pairs each hypothesis with the observed count for the chosen outcome.
- **Line 91:** `}`
  - Closes the result dictionary.
- **Line 92:** `if min(totals) < minimum:`
  - Checks if the smaller of the two training totals is below the required minimum.
- **Line 93:** `return dict(result, reason="Insufficient training comparisons for this condition.")`
  - Returns the original result plus a reason, leaving lr as None rather than reporting a poorly supported number.
- **Line 94:** `if min(hits) == 0:`
  - Checks if either hypothesis has zero observed examples of this outcome.
- **Line 95:** `return dict(result, reason="This outcome was unobserved under at least one hypothesis.")`
  - Abstains for unobserved outcomes, even though smoothing could produce a numerical value.
- **Line 96:** `probabilities = [(n + PRIOR) / (total + PRIOR * len(OUTCOMES))`
  - Starts the smoothed probability calculation: (event count + 0.5) / (total count + 0.5 times 4).
- **Line 97:** `for n, total in zip(hits, totals)]`
  - Runs the calculation once for each count/total pair, giving one probability per hypothesis.
- **Line 98:** `return dict(result, lr=probabilities[0] / probabilities[1],`
  - Returns a dictionary extending result. The LR is probability under same_plate divided by probability under different_plate.
- **Line 99:** `estimated_probabilities=dict(zip(HYPOTHESES, probabilities)))`
  - Adds the two estimated probabilities by hypothesis so the reader can inspect the numerator and denominator.

## 8. Testing the model: evaluate (lines 102–124)

The held-out test set checks performance on plates not used in training. The conditional and pooled baseline models are evaluated on the same supported comparisons.

- **Line 102:** `def evaluate(model, trials):`
  - Defines evaluate, which measures how well the fitted models perform using held-out trials.
- **Line 103:** `losses = {name: [[], []] for name in ("conditional", "pooled")}`
  - Builds a dictionary for the conditional and pooled models. Each has two initially empty lists for same- and different-plate losses.
- **Line 104:** `scored_by_condition = defaultdict(lambda: {"total_comparisons": 0, "scored_comparisons": 0})`
  - Creates a default coverage record for each new condition. A lambda is a small anonymous function that makes the record.
- **Line 105:** `for condition, events in trials:`
  - Loops through test images, each containing a condition and two comparison outcomes.
- **Line 106:** `for index, event in enumerate(events):`
  - enumerate supplies both the comparison index and event. Index 0 corresponds to same_plate and index 1 to different_plate.
- **Line 107:** `coverage = scored_by_condition[condition]`
  - Retrieves the coverage dictionary for this image's condition.
- **Line 108:** `coverage["total_comparisons"] += 1`
  - Adds 1 to the number of attempted comparisons. += means add to the existing value.
- **Line 109:** `available = model["conditions"].get(condition, empty_counts())`
  - Finds the condition-specific counts, or uses zero counts if that condition was absent in training.
- **Line 110:** `conditional = estimate(available, event, model["minimum"])["lr"]`
  - Calls estimate on condition-specific counts and extracts its LR from the returned dictionary.
- **Line 111:** `pooled = estimate(model["pooled"], event, model["minimum"])["lr"]`
  - Calls estimate on pooled counts that ignore lighting and blur, extracting the baseline LR.
- **Line 112:** `if conditional is None or pooled is None:`
  - Checks whether either model abstained from this comparison.
- **Line 113:** `continue`
  - Skips to the next comparison if either LR is missing so both models are compared on the same supported cases.
- **Line 114:** `coverage["scored_comparisons"] += 1`
  - Adds one to the number of successfully scored comparisons.
- **Line 115:** `for name, lr in (("conditional", conditional), ("pooled", pooled)):`
  - Loops over both models, unpacking each model name and its LR.
- **Line 116:** `losses[name][index].append(math.log2(1 + (1 / lr if index == 0 else lr)))`
  - Appends the base-2 logarithmic loss. Same-plate loss is log2(1+1/LR); different-plate loss is log2(1+LR). Predictions favoring the wrong hypothesis receive larger penalties.
- **Line 117:** `return {`
  - Starts the dictionary of evaluation results.
- **Line 118:** `"test_images": len(trials),`
  - Records the number of held-out images, not the number of comparisons.
- **Line 119:** `"scored_by_hypothesis": dict(zip(HYPOTHESES, map(len, losses["conditional"]))),`
  - Uses map(len, ...) to count entries in each hypothesis's loss list, then associates those counts with hypothesis names.
- **Line 120:** `"coverage_by_condition": dict(scored_by_condition),`
  - Converts the condition-coverage defaultdict to an ordinary dictionary.
- **Line 121:** `**{name + "_Cllr": (sum(sum(values) / len(values) for values in classes) / 2`
  - Starts a dictionary comprehension computing Cllr: average each hypothesis's loss, then give the two hypothesis averages equal weight.
- **Line 122:** `if all(classes) else None)`
  - Uses None when a hypothesis has no scored comparisons, avoiding division by zero.
- **Line 123:** `for name, classes in losses.items()},`
  - Computes this metric for each model. The ** unpacks the generated metric keys into the evaluation dictionary.
- **Line 124:** `}`
  - Closes and returns the evaluation dictionary.

## 9. Training the model: fit (lines 127–151)

The model learns by counting outcomes in each condition, not by training a neural network. The OCR reader is separate from this LR model.

- **Line 127:** `def fit(args):`
  - Defines fit, the function that builds and tests the likelihood-ratio model from supplied data.
- **Line 128:** `if args.minimum < 1 or not args.reader.strip() or not args.population.strip():`
  - Checks that the sample-count minimum is positive and that the reader and reference-population descriptions are not blank.
- **Line 129:** `raise ValueError("Specify a positive minimum and nonempty reader and population descriptions.")`
  - Rejects invalid training settings.
- **Line 130:** `conditions = defaultdict(empty_counts)`
  - Makes a dictionary that starts a fresh empty count table whenever a new image-quality condition is encountered.
- **Line 131:** `pooled, test = empty_counts(), []`
  - Creates one pooled count table and an empty list for held-out test images.
- **Line 132:** `for split, condition, events in read_trials(args.csv):`
  - Loops over the validated CSV records from read_trials, unpacking three values from each record.
- **Line 133:** `if split == "test":`
  - Checks whether the current record belongs to the test split.
- **Line 134:** `test.append((condition, events))`
  - Adds the test comparison data to the test list instead of using it to fit the model.
- **Line 135:** `continue`
  - Skips the remaining loop body, so test data never increments training counts.
- **Line 136:** `for hypothesis, event in zip(HYPOTHESES, events):`
  - Pairs each hypothesis with its corresponding comparison outcome.
- **Line 137:** `conditions[condition][hypothesis][event] += 1`
  - Increments the event count within the appropriate condition and hypothesis by one.
- **Line 138:** `pooled[hypothesis][event] += 1`
  - Also increments that event in the pooled table, ignoring the condition.
- **Line 139:** `if not conditions or not test:`
  - Checks whether the dataset lacks any training condition or any test records.
- **Line 140:** `raise ValueError("Provide at least one train and one test image with separate true plates.")`
  - Rejects such a dataset because both fitting and held-out evaluation require data.
- **Line 141:** `model = {`
  - Starts a dictionary containing the fitted model.
- **Line 142:** `"schema": 1,`
  - Stores the model-file schema version, allowing future versions to be distinguished.
- **Line 143:** `"reader": args.reader,`
  - Records the OCR reader description provided by the user.
- **Line 144:** `"population": args.population,`
  - Records the different-plate reference population description provided by the user.
- **Line 145:** `"minimum": args.minimum,`
  - Records the minimum number of comparisons used for LR estimation.
- **Line 146:** `"conditions": dict(conditions),`
  - Stores all condition-specific count tables, converted to an ordinary dictionary.
- **Line 147:** `"pooled": pooled,`
  - Stores the baseline count table that pools all image conditions.
- **Line 148:** `}`
  - Closes the model dictionary.
- **Line 149:** `model["evaluation"] = evaluate(model, test)`
  - Runs evaluation on the held-out observations and adds the resulting metrics to the model.
- **Line 150:** `args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")`
  - Converts the model to readable JSON with two-space indentation and a final newline, then writes it to the selected model file (replacing its contents if it exists).
- **Line 151:** `return model["evaluation"]`
  - Returns the evaluation metrics for printing in the terminal.

## 10. Reading a photo with OpenALPR: openalpr_read (lines 154–175)

This section calls an external OCR program. The current repository uses OpenALPR for this workflow, not Fast Plate OCR.

- **Line 154:** `def openalpr_read(image, country):`
  - Defines a function that obtains a plate string using the external OpenALPR command-line program.
- **Line 155:** `if not image.is_file():`
  - Checks whether the supplied image path points to a file.
- **Line 156:** `raise ValueError(f"Image does not exist: {image}")`
  - Raises an error if the image cannot be found.
- **Line 157:** `try:`
  - Begins a try block around the external OCR operation and JSON processing.
- **Line 158:** `run = subprocess.run(`
  - Starts a call to subprocess.run, which launches an external command.
- **Line 159:** `["alpr", "-c", country, "-n", "1", "-j", str(image.resolve())],`
  - Builds the command: alpr, country setting, one top candidate, JSON mode, and the absolute image path. It passes arguments separately, not through a shell.
- **Line 160:** `check=True, capture_output=True, text=True, timeout=30,`
  - Requires successful exit status, captures output as text, and limits the command to 30 seconds.
- **Line 161:** `)`
  - Finishes the subprocess call and stores its result in run.
- **Line 162:** `results = json.loads(run.stdout)["results"]`
  - Parses the program's output as JSON and extracts the results field.
- **Line 163:** `if not isinstance(results, list):`
  - Checks that results is actually a list.
- **Line 164:** `raise ValueError("Expected a list of OpenALPR results.")`
  - Raises an error for an unexpected results format.
- **Line 165:** `if len(results) > 1:`
  - Checks whether multiple plates were detected.
- **Line 166:** `raise ValueError("Multiple plates detected. Use an image of a single target vehicle.")`
  - Rejects such an image because this workflow assumes one target plate.
- **Line 167:** `return normalize_plate(results[0]["plate"]) if results else ""`
  - Returns the cleaned first plate text if a result exists, otherwise an empty string for no detection.
- **Line 168:** `except FileNotFoundError as error:`
  - Catches FileNotFoundError, which here commonly indicates the external executable could not be found.
- **Line 169:** `raise ValueError("Install OpenALPR and put the alpr executable on PATH.") from error`
  - Explains that OpenALPR must be installed and accessible on the operating system's PATH.
- **Line 170:** `except subprocess.CalledProcessError as error:`
  - Catches an error when the OpenALPR command exits unsuccessfully.
- **Line 171:** `raise ValueError(f"OpenALPR failed for {image}: {error.stderr.strip()}") from error`
  - Reports the image path and external program's error message.
- **Line 172:** `except subprocess.TimeoutExpired as error:`
  - Catches an error when the command exceeds its time limit.
- **Line 173:** `raise ValueError(f"OpenALPR timed out for {image}.") from error`
  - Reports that OpenALPR timed out on the image.
- **Line 174:** `except (KeyError, TypeError, json.JSONDecodeError) as error:`
  - Catches missing JSON keys, incorrect types and invalid JSON syntax.
- **Line 175:** `raise ValueError(f"Unexpected OpenALPR JSON output for {image}.") from error`
  - Reports a clearer error instead of exposing an obscure JSON-processing problem.

## 11. Scoring an image: score_image (lines 178–180)

This short wrapper reuses the normal scoring logic instead of duplicating it.

- **Line 178:** `def score_image(args):`
  - Defines a wrapper for scoring an image rather than a manually entered OCR string.
- **Line 179:** `args.read = openalpr_read(args.image, args.country)`
  - Calls OpenALPR and stores the returned OCR text in args.read.
- **Line 180:** `return score(args)`
  - Passes the updated arguments to the same score function used by manual text scoring.

## 12. Scoring text: score (lines 183–199)

Loads previously fitted counts and uses estimate to obtain an LR for the requested comparison.

- **Line 183:** `def score(args):`
  - Defines score, whose job is to calculate the LR for one comparison.
- **Line 184:** `model = json.loads(args.model.read_text(encoding="utf-8"))`
  - Reads the model file as UTF-8 text and parses the JSON into a Python object.
- **Line 185:** `if model.get("schema") != 1:`
  - Checks the version number of the model file. get returns None if the key is absent.
- **Line 186:** `raise ValueError("Unsupported model file schema.")`
  - Rejects unsupported model-file formats.
- **Line 187:** `read = normalize_plate(args.read, allow_empty=True)`
  - Normalizes the OCR string, allowing a failed read.
- **Line 188:** `candidate = normalize_plate(args.candidate)`
  - Normalizes the candidate plate string, requiring nonempty valid characters.
- **Line 189:** `condition = condition_key(args.lighting, args.blur)`
  - Builds the image-quality lookup key from supplied lighting and blur labels.
- **Line 190:** `event = outcome(read, candidate)`
  - Classifies the OCR/candidate comparison into one of the four outcomes.
- **Line 191:** `return {`
  - Begins the returned dictionary of evidence and calculation details.
- **Line 192:** `"ocr_read": read,`
  - Stores the normalized OCR read.
- **Line 193:** `"candidate": candidate,`
  - Stores the normalized candidate string.
- **Line 194:** `"condition": condition,`
  - Reports the selected image-quality condition.
- **Line 195:** `"outcome": event,`
  - Reports the comparison outcome.
- **Line 196:** `"reader": model["reader"],`
  - Copies the reader description from the trained model.
- **Line 197:** `"population": model["population"],`
  - Copies the reference-population description for interpreting the LR.
- **Line 198:** `**estimate(model["conditions"].get(condition, empty_counts()), event, model["minimum"]),`
  - Calls estimate with matching condition counts (or fresh zero counts), then uses ** to merge its LR, counts, and probabilities or abstention reason into this output.
- **Line 199:** `}`
  - Closes the returned dictionary.

## 13. Generating practice data: demo (lines 202–227)

These made-up probabilities are solely for demonstrating the code. They are not measured real-world ALPR accuracy.

- **Line 202:** `def demo(args):`
  - Defines demo, which produces synthetic data for learning how to use the model (not real recognition results).
- **Line 203:** `rng = random.Random(42)`
  - Creates a pseudorandom generator with a fixed seed, 42, so repeated runs produce the same simulated values.
- **Line 204:** `rates = {("bright", "sharp"): (0.94, 0.03, 0.02),`
  - Starts a dictionary: bright/sharp images have example probabilities for correct, one-edit and other reads, respectively.
- **Line 205:** `("bright", "blurry"): (0.70, 0.15, 0.06),`
  - Adds example probabilities for bright/blurry images; the leftover probability is no read.
- **Line 206:** `("dim", "sharp"): (0.80, 0.10, 0.04),`
  - Adds example probabilities for dim/sharp images.
- **Line 207:** `("dim", "blurry"): (0.51, 0.23, 0.10)}`
  - Adds example probabilities for dim/blurry images and closes the dictionary.
- **Line 208:** `with args.csv.open("x", newline="", encoding="utf-8") as stream:`
  - Opens a new CSV file for exclusive creation with x mode, so the demo cannot overwrite an existing file.
- **Line 209:** `writer = csv.writer(stream)`
  - Creates a CSV writer that writes rows to the file stream.
- **Line 210:** `writer.writerow(FIELDS)`
  - Writes the tuple of required field names as the CSV header.
- **Line 211:** `for index in range(1600):`
  - Repeats the simulated image process 1,600 times, using indices 0 through 1599.
- **Line 212:** `lighting, blur = list(rates)[index % len(rates)]`
  - Uses the remainder operator % to cycle through the four condition keys evenly. Unpacks the selected key into lighting and blur.
- **Line 213:** `truth = f"T{index:04d}A"`
  - Creates a fake true plate such as T0000A. The format :04d displays the index as a four-digit, zero-padded integer.
- **Line 214:** `alternative = (truth[:-1] + "B" if rng.random() < 0.3 else f"ZX{index:04d}")`
  - Chooses a similar candidate ending in B about 30% of the time; otherwise creates a different plate starting with ZX. The choice is synthetic and does not use the OCR result.
- **Line 215:** `p_correct, p_one_edit, p_other_read = rates[(lighting, blur)]`
  - Looks up the three example probabilities for the selected condition and unpacks them into variables.
- **Line 216:** `draw = rng.random()`
  - Draws a number uniformly from 0 up to (but not including) 1 for the simulated OCR outcome.
- **Line 217:** `if draw < p_correct:`
  - Checks whether the random draw falls inside the probability interval assigned to a correct read.
- **Line 218:** `read = truth`
  - Sets the OCR result equal to the true plate.
- **Line 219:** `elif draw < p_correct + p_one_edit:`
  - Otherwise checks whether the draw falls within the next interval, assigned to a one-edit read.
- **Line 220:** `read = truth[:-1] + "B"`
  - Simulates one substitution by replacing the final character with B.
- **Line 221:** `elif draw < p_correct + p_one_edit + p_other_read:`
  - Otherwise checks the next cumulative probability interval, assigned to other reads.
- **Line 222:** `read = "BAD999"`
  - Simulates an unrelated OCR string, BAD999.
- **Line 223:** `else:`
  - Covers the remaining probability mass, which is assigned to no read.
- **Line 224:** `read = ""`
  - Uses an empty string to represent that no plate was read.
- **Line 225:** `writer.writerow((index, truth, read, alternative, lighting, blur,`
  - Starts writing one row of the simulated dataset in the same order as FIELDS.
- **Line 226:** `"train" if index < 1200 else "test"))`
  - Adds train for the first 1,200 records and test for the remaining 400, then finishes writing the row.
- **Line 227:** `return {"synthetic": True, "images_simulated": 1600, "csv": str(args.csv)}`
  - Returns a summary identifying the dataset as synthetic, reporting image count and file path.

## 14. Terminal commands: main (lines 230–259)

This connects the commands demo, fit, score, and score-image to functions. You don't need to memorize all this syntax at first.

- **Line 230:** `def main():`
  - Defines main, the command-line interface that connects typed commands to functions in this file.
- **Line 231:** `parser = argparse.ArgumentParser(description=__doc__)`
  - Creates a command-line argument parser and uses the file's opening docstring (__doc__) as its description.
- **Line 232:** `commands = parser.add_subparsers(required=True)`
  - Creates required subcommands: the user must choose an operation.
- **Line 233:** `command = commands.add_parser("demo", help="Generate a synthetic comparison CSV.")`
  - Registers the demo subcommand and its help message.
- **Line 234:** `command.add_argument("csv", type=Path)`
  - Requires the output CSV path for demo and converts the argument into a Path object.
- **Line 235:** `command.set_defaults(run=demo)`
  - Links the demo subcommand to the demo function by storing it as run.
- **Line 236:** `command = commands.add_parser("fit", help="Fit and evaluate on separate plate identities.")`
  - Registers the fit subcommand, which estimates a model and evaluates it on separate plate identities.
- **Line 237:** `command.add_argument("csv", type=Path)`
  - Requires the input CSV pathname for fit.
- **Line 238:** `command.add_argument("model", type=Path)`
  - Requires the output model pathname.
- **Line 239:** `command.add_argument("--reader", required=True)`
  - Requires a named --reader option documenting the OCR system.
- **Line 240:** `command.add_argument("--population", required=True)`
  - Requires a named --population option describing the alternative-plate reference population.
- **Line 241:** `command.add_argument("--minimum", type=int, default=30)`
  - Adds --minimum as an integer option, defaulting to 30 when omitted.
- **Line 242:** `command.set_defaults(run=fit)`
  - Links this subcommand to the fit function.
- **Line 243:** `text_score = commands.add_parser("score", help="Estimate the LR for an OCR read and candidate.")`
  - Registers the score subcommand for scoring a manually supplied OCR string.
- **Line 244:** `text_score.add_argument("--read", required=True)`
  - Requires --read, the OCR text to compare.
- **Line 245:** `text_score.set_defaults(run=score)`
  - Links manual scoring to the score function.
- **Line 246:** `image_score = commands.add_parser("score-image", help="Run OpenALPR and score a single image.")`
  - Registers score-image for reading an image through OpenALPR before scoring it.
- **Line 247:** `image_score.add_argument("image", type=Path)`
  - Requires the input image path.
- **Line 248:** `image_score.add_argument("--country", default="us", choices=("us", "eu"))`
  - Sets the country option to us by default and limits the accepted values to us or eu.
- **Line 249:** `image_score.set_defaults(run=score_image)`
  - Links image scoring to the score_image function.
- **Line 250:** `for command in (text_score, image_score):`
  - Loops over both scoring subcommands to add the same shared arguments to each.
- **Line 251:** `command.add_argument("model", type=Path)`
  - Requires the fitted model's file path.
- **Line 252:** `command.add_argument("--candidate", required=True)`
  - Requires the candidate plate string.
- **Line 253:** `command.add_argument("--lighting", required=True)`
  - Requires the lighting label.
- **Line 254:** `command.add_argument("--blur", required=True)`
  - Requires the blur label.
- **Line 255:** `args = parser.parse_args()`
  - Reads the actual terminal command and creates args, a namespace containing the supplied options and chosen run function.
- **Line 256:** `try:`
  - Begins a try block to handle common user and file errors.
- **Line 257:** `print(json.dumps(args.run(args), indent=2))`
  - Runs the chosen function (args.run(args)), serializes its return value as indented JSON, and prints it to the terminal.
- **Line 258:** `except (OSError, ValueError) as error:`
  - Catches operating system or value errors raised while executing a command.
- **Line 259:** `parser.error(str(error))`
  - Uses parser.error to print a user-friendly command-line error and exit with a nonzero status.

## 15. Starting the program (lines 262–263)

Python uses this special pattern to distinguish running the script from importing its functions.

- **Line 262:** `if __name__ == "__main__":`
  - Checks whether Python is executing this file directly rather than importing it into another script.
- **Line 263:** `main()`
  - Calls main only when this is the directly executed script.

## Practice using the real functions

Open the VS Code terminal in the project folder. These commands import only the functions you need, so main() does not run automatically.

```bash
python -c "from alpr_lr import normalize_plate; print(normalize_plate(' ab123 '))"
python -c "from alpr_lr import outcome; print(outcome('ABC123', 'ABC124'))"
python -c "from alpr_lr import condition_key; print(condition_key('dim', 'blurry'))"
python -c "from alpr_lr import empty_counts; print(empty_counts())"
```

Expected outputs, in order: AB123, one_edit, dim/blurry, and a nested dictionary of zero counts.

### Try it yourself

- Predict what happens when the read is empty.
- Predict the outcome for `ABC123` versus `AB123`. Test your prediction.
- Predict the outcome for `ABC123` versus `ABC999`.
- Create a tiny dictionary of counts for each hypothesis and pass it to estimate. Try raising minimum: why might the model return no LR?
- Explain why fitting on the test split would give a misleading result.

### Run the complete demo

Use Python 3.10 or newer. Use fresh output filenames; the demo refuses to overwrite an existing CSV. The fit command writes (and may overwrite) its model output.

```bash
python alpr_lr.py demo learning_demo.csv
python alpr_lr.py fit learning_demo.csv learning_model.json --reader "Simulated reader" --population "Synthetic plate pairs"
python alpr_lr.py score learning_model.json --read T1234A --candidate T1234A --lighting dim --blur blurry
```

Focus on the output's lr, condition, trial_counts and observed_outcome_counts. If lr is null, inspect reason: abstention is intentional.

**Research reminder:** the demonstration is not an empirical ALPR study. Real validation requires independently verified true plates, consistent quality labels and OCR settings, defensible alternative-candidate sampling, and independent test data.
