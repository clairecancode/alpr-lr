"""Estimate full-plate likelihood ratios conditional on image quality."""
import argparse
import csv
import json
import math
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

CONDITIONS = ("lighting", "blur")
OUTCOMES = ("exact", "one_edit", "two_or_more_edits", "no_read")
HYPOTHESES = ("same_plate", "different_plate")
FIELDS = ("image_id", "true_plate", "ocr_read", "different_candidate",
          "lighting", "blur", "split")
PRIOR = 0.5


def normalize_plate(value, *, allow_empty=False):
    plate = value.strip().upper()
    if (plate or not allow_empty) and not re.fullmatch(r"[A-Z0-9]+", plate):
        raise ValueError(f"Expected uppercase letters and digits after normalization: {value!r}")
    return plate


def outcome(read, candidate):
    if not read:
        return "no_read"
    if read == candidate:
        return "exact"
    if len(read) == len(candidate):
        one_edit = sum(left != right for left, right in zip(read, candidate)) == 1
    elif abs(len(read) - len(candidate)) == 1:
        shorter, longer = sorted((read, candidate), key=len)
        one_edit = any(shorter == longer[:i] + longer[i + 1:] for i in range(len(longer)))
    else:
        one_edit = False
    return "one_edit" if one_edit else "two_or_more_edits"


def condition_key(lighting, blur):
    labels = tuple(value.strip().lower() for value in (lighting, blur))
    if any(not re.fullmatch(r"[a-z0-9_-]+", value) for value in labels):
        raise ValueError("Lighting and blur labels must use letters, digits, underscores or hyphens.")
    return "/".join(labels)


def read_trials(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        seen_images, splits_by_plate = set(), {}
        for row in reader:
            try:
                if any(row[field] is None for field in FIELDS):
                    raise ValueError("Incomplete CSV row.")
                identity = row["image_id"].strip()
                truth = normalize_plate(row["true_plate"])
                alternative = normalize_plate(row["different_candidate"])
                read = normalize_plate(row["ocr_read"], allow_empty=True)
                split = row["split"].strip().lower()
                condition = condition_key(*(row[field] for field in CONDITIONS))
                if not identity or identity in seen_images:
                    raise ValueError("Each image_id must be present and unique.")
                if split not in ("train", "test"):
                    raise ValueError("Split must be train or test.")
                if truth == alternative:
                    raise ValueError("The different candidate must differ from the true plate text.")
                if splits_by_plate.setdefault(truth, split) != split:
                    raise ValueError("A true plate appears in both train and test.")
                seen_images.add(identity)
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
            yield split, condition, (outcome(read, truth), outcome(read, alternative))


def empty_counts():
    return {hypothesis: dict.fromkeys(OUTCOMES, 0) for hypothesis in HYPOTHESES}


def estimate(counts, event, minimum):
    totals = [sum(counts[hypothesis].values()) for hypothesis in HYPOTHESES]
    hits = [counts[hypothesis][event] for hypothesis in HYPOTHESES]
    result = {
        "lr": None,
        "trial_counts": dict(zip(HYPOTHESES, totals)),
        "observed_outcome_counts": dict(zip(HYPOTHESES, hits)),
    }
    if min(totals) < minimum:
        return dict(result, reason="Insufficient training comparisons for this condition.")
    if min(hits) == 0:
        return dict(result, reason="This outcome was unobserved under at least one hypothesis.")
    probabilities = [(n + PRIOR) / (total + PRIOR * len(OUTCOMES))
                     for n, total in zip(hits, totals)]
    return dict(result, lr=probabilities[0] / probabilities[1],
                estimated_probabilities=dict(zip(HYPOTHESES, probabilities)))


def evaluate(model, trials):
    losses = {name: [[], []] for name in ("conditional", "pooled")}
    scored_by_condition = defaultdict(lambda: {"total_comparisons": 0, "scored_comparisons": 0})
    for condition, events in trials:
        for index, event in enumerate(events):
            coverage = scored_by_condition[condition]
            coverage["total_comparisons"] += 1
            available = model["conditions"].get(condition, empty_counts())
            conditional = estimate(available, event, model["minimum"])["lr"]
            pooled = estimate(model["pooled"], event, model["minimum"])["lr"]
            if conditional is None or pooled is None:
                continue
            coverage["scored_comparisons"] += 1
            for name, lr in (("conditional", conditional), ("pooled", pooled)):
                losses[name][index].append(math.log2(1 + (1 / lr if index == 0 else lr)))
    return {
        "test_images": len(trials),
        "scored_by_hypothesis": dict(zip(HYPOTHESES, map(len, losses["conditional"]))),
        "coverage_by_condition": dict(scored_by_condition),
        **{name + "_Cllr": (sum(sum(values) / len(values) for values in classes) / 2
                             if all(classes) else None)
           for name, classes in losses.items()},
    }


def fit(args):
    if args.minimum < 1 or not args.reader.strip() or not args.population.strip():
        raise ValueError("Specify a positive minimum and nonempty reader and population descriptions.")
    conditions = defaultdict(empty_counts)
    pooled, test = empty_counts(), []
    for split, condition, events in read_trials(args.csv):
        if split == "test":
            test.append((condition, events))
            continue
        for hypothesis, event in zip(HYPOTHESES, events):
            conditions[condition][hypothesis][event] += 1
            pooled[hypothesis][event] += 1
    if not conditions or not test:
        raise ValueError("Provide at least one train and one test image with separate true plates.")
    model = {
        "schema": 1,
        "reader": args.reader,
        "population": args.population,
        "minimum": args.minimum,
        "conditions": dict(conditions),
        "pooled": pooled,
    }
    model["evaluation"] = evaluate(model, test)
    args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    return model["evaluation"]


def openalpr_read(image, country):
    if not image.is_file():
        raise ValueError(f"Image does not exist: {image}")
    try:
        run = subprocess.run(
            ["alpr", "-c", country, "-n", "1", "-j", str(image.resolve())],
            check=True, capture_output=True, text=True, timeout=30,
        )
        results = json.loads(run.stdout)["results"]
        if not isinstance(results, list):
            raise ValueError("Expected a list of OpenALPR results.")
        if len(results) > 1:
            raise ValueError("Multiple plates detected. Use an image of a single target vehicle.")
        return normalize_plate(results[0]["plate"]) if results else ""
    except FileNotFoundError as error:
        raise ValueError("Install OpenALPR and put the alpr executable on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"OpenALPR failed for {image}: {error.stderr.strip()}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"OpenALPR timed out for {image}.") from error
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unexpected OpenALPR JSON output for {image}.") from error


def score_image(args):
    args.read = openalpr_read(args.image, args.country)
    return score(args)


def score(args):
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model.get("schema") != 1:
        raise ValueError("Unsupported model file schema.")
    read = normalize_plate(args.read, allow_empty=True)
    candidate = normalize_plate(args.candidate)
    condition = condition_key(args.lighting, args.blur)
    event = outcome(read, candidate)
    return {
        "ocr_read": read,
        "candidate": candidate,
        "condition": condition,
        "outcome": event,
        "reader": model["reader"],
        "population": model["population"],
        **estimate(model["conditions"].get(condition, empty_counts()), event, model["minimum"]),
    }


def demo(args):
    rng = random.Random(42)
    rates = {("bright", "sharp"): (0.94, 0.03, 0.02),
             ("bright", "blurry"): (0.70, 0.15, 0.06),
             ("dim", "sharp"): (0.80, 0.10, 0.04),
             ("dim", "blurry"): (0.51, 0.23, 0.10)}
    with args.csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for index in range(1600):
            lighting, blur = list(rates)[index % len(rates)]
            truth = f"T{index:04d}A"
            alternative = (truth[:-1] + "B" if rng.random() < 0.3 else f"ZX{index:04d}")
            p_correct, p_one_edit, p_other_read = rates[(lighting, blur)]
            draw = rng.random()
            if draw < p_correct:
                read = truth
            elif draw < p_correct + p_one_edit:
                read = truth[:-1] + "B"
            elif draw < p_correct + p_one_edit + p_other_read:
                read = "BAD999"
            else:
                read = ""
            writer.writerow((index, truth, read, alternative, lighting, blur,
                             "train" if index < 1200 else "test"))
    return {"synthetic": True, "images_simulated": 1600, "csv": str(args.csv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("demo", help="Generate a synthetic comparison CSV.")
    command.add_argument("csv", type=Path)
    command.set_defaults(run=demo)
    command = commands.add_parser("fit", help="Fit and evaluate on separate plate identities.")
    command.add_argument("csv", type=Path)
    command.add_argument("model", type=Path)
    command.add_argument("--reader", required=True)
    command.add_argument("--population", required=True)
    command.add_argument("--minimum", type=int, default=30)
    command.set_defaults(run=fit)
    text_score = commands.add_parser("score", help="Estimate the LR for an OCR read and candidate.")
    text_score.add_argument("--read", required=True)
    text_score.set_defaults(run=score)
    image_score = commands.add_parser("score-image", help="Run OpenALPR and score a single image.")
    image_score.add_argument("image", type=Path)
    image_score.add_argument("--country", default="us", choices=("us", "eu"))
    image_score.set_defaults(run=score_image)
    for command in (text_score, image_score):
        command.add_argument("model", type=Path)
        command.add_argument("--candidate", required=True)
        command.add_argument("--lighting", required=True)
        command.add_argument("--blur", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
