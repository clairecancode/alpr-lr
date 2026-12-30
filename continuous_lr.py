"""Research prototype: quality-dependent full-plate LRs with exhaustive comparisons."""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from alpr_lr import normalize_plate, outcome

FEATURES = ("sharpness", "brightness", "resolution", "contrast")
EVENTS = ("exact", "one_edit", "two_or_more_edits")
HYPOTHESES = ("same_plate", "different_plate")
FIELDS = ("image_id", "true_plate", "ocr_read", *FEATURES, "split")


def quality(values):
    """Check raw image measurements, then transform the skewed features."""
    s, b, r, c = map(float, values)
    if not all(map(math.isfinite, (s, b, r, c))):
        raise ValueError("Quality measurements must be finite.")
    if s < 0 or not 0 <= b <= 255 or r < 1 or not 0 <= c <= 127.5:
        raise ValueError("Invalid quality measurements; use uint8 grayscale crops.")
    return np.array([math.log1p(s), b, math.log(r), c])


def read_images(path):
    """One row per image; reject plate identities shared between splits."""
    groups = defaultdict(list)
    seen, plate_splits = set(), {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError("Required columns: " + ",".join(FIELDS))
        for row in reader:
            image_id = row["image_id"].strip()
            truth = normalize_plate(row["true_plate"])
            read = normalize_plate(row["ocr_read"], allow_empty=True)
            split = row["split"].strip().lower()
            if not image_id or image_id in seen:
                raise ValueError("Each image_id must be unique and nonempty.")
            if split not in ("train", "test"):
                raise ValueError("split must be train or test.")
            if plate_splits.setdefault(truth, split) != split:
                raise ValueError("A true plate is present in both splits.")
            seen.add(image_id)
            groups[split].append((image_id, truth, read, quality(row[k] for k in FEATURES)))
    for split in ("train", "test"):
        if len({row[1] for row in groups[split]}) < 2:
            raise ValueError("Each split needs at least two distinct plate texts.")
    return groups


def comparisons(images):
    """Compare every OCR read with every unique plate within its own split.

    Aggregate outcomes rather than storing millions of repeated feature rows.
    The negative distribution for each image has total weight one.
    """
    plates = sorted({row[1] for row in images})
    for identity, truth, read, x in images:
        same = Counter({outcome(read, truth): 1})
        different = Counter(outcome(read, candidate) for candidate in plates if candidate != truth)
        yield identity, truth, x, same, different


def samples(trials, index):
    """Use successful reads only; preserve exhaustive outcome frequencies."""
    data, labels, weights = [], [], []
    counts = Counter()
    support = defaultdict(set)
    for trial in trials:
        _, truth, x, _, _ = trial
        events = trial[3 + index]
        total = sum(events.values())
        for event, count in events.items():
            if event == "no_read":
                continue
            data.append(x)
            labels.append(event)
            weights.append(count / total)
            counts[event] += count
            support[event].add(truth)
    return data, labels, weights, counts, {k: len(v) for k, v in support.items()}


def fit_distribution(trials, index, scaler, regularization):
    data, labels, weights, counts, support = samples(trials, index)
    if len(set(labels)) != len(EVENTS):
        raise ValueError(f"{HYPOTHESES[index]}: need all three read outcomes in training; "
                         "collect more data rather than inventing rare events.")
    # Each image has equal total weight, not one independent observation per negative pair.
    model = LogisticRegression(C=regularization, max_iter=2000, solver="lbfgs")
    model.fit(scaler.transform(data), labels, sample_weight=weights)
    totals = Counter()
    for label, weight in zip(labels, weights):
        totals[label] += weight
    return {"classes": model.classes_.tolist(), "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(), "raw_pairs": dict(counts),
            "distinct_true_plates": support,
            "pooled": {event: totals[event] / sum(totals.values()) for event in EVENTS}}


def probabilities(model, x, index):
    """Convert the stored regression coefficients into softmax probabilities."""
    params = model["models"][HYPOTHESES[index]]
    standardized = (x - np.array(model["mean"])) / np.array(model["scale"])
    scores = np.array(params["coef"]) @ standardized + np.array(params["intercept"])
    exp = np.exp(scores - scores.max())
    return dict(zip(params["classes"], (exp / exp.sum()).tolist()))


def estimate(model, event, x):
    """Return LR conditional on a successful read; an empty read is uninformative."""
    if event == "no_read":
        return {"lr": 1.0, "pooled_lr": 1.0, "reason": "No recognized text; no comparison."}
    if np.any(x < np.array(model["minimum_features"])) or np.any(x > np.array(model["maximum_features"])):
        return {"lr": None, "reason": "Outside the marginal training feature ranges."}
    for params in model["models"].values():
        if params["distinct_true_plates"].get(event, 0) < model["minimum_support"]:
            return {"lr": None, "reason": "Too few distinct training plates for this outcome."}
    p, q = (probabilities(model, x, index)[event] for index in (0, 1))
    baseline = [model["models"][h]["pooled"][event] for h in HYPOTHESES]
    if min(p, q) <= 0:
        return {"lr": None, "reason": "Numerical probability underflow."}
    ratio = p / q
    if not math.isfinite(ratio) or ratio <= 0:
        return {"lr": None, "reason": "Numerical ratio overflow or underflow."}
    return {"lr": ratio, "same_probability_given_read": p,
            "different_probability_given_read": q, "pooled_lr": baseline[0] / baseline[1]}


def evaluate(model, trials):
    """Compare both models on identical supported held-out outcomes."""
    losses = {name: [0., 0.] for name in ("continuous", "pooled")}
    covered, total = [0., 0.], [0., 0.]
    raw_pairs = [0, 0]
    for _, _, x, same, different in trials:
        for i, events in enumerate((same, different)):
            n = sum(events.values())
            raw_pairs[i] += n
            for event, count in events.items():
                w = count / n
                total[i] += w
                result = estimate(model, event, x)
                if result["lr"] is None:
                    continue
                covered[i] += w
                for name, lr in (("continuous", result["lr"]), ("pooled", result["pooled_lr"])):
                    # logaddexp avoids overflow for very small or very large LRs.
                    losses[name][i] += w * float(np.logaddexp(0, (-1 if i == 0 else 1) * math.log(lr))) / math.log(2)
    return {"test_images": len(trials), "raw_pairs": dict(zip(HYPOTHESES, raw_pairs)),
            "weighted_coverage": {h: covered[i] / total[i] for i, h in enumerate(HYPOTHESES)},
            **{name + "_Cllr": sum(values[i] / covered[i] for i in (0, 1)) / 2
               if all(covered) else None for name, values in losses.items()}}


def fit(args):
    if args.minimum_support < 1 or args.regularization <= 0:
        raise ValueError("Positive support and regularization required.")
    if not args.reader.strip() or not args.population.strip():
        raise ValueError("Describe the OCR reader and reference population.")
    groups = read_images(args.csv)
    train, test = (list(comparisons(groups[s])) for s in ("train", "test"))
    # Fit preprocessing on training images only, never on held-out images.
    x = np.array([row[3] for row in groups["train"] if row[2]])
    if not len(x):
        raise ValueError("No successful OCR reads in training.")
    scaler = StandardScaler().fit(x)
    model = {"schema": "continuous-v1", "features": list(FEATURES),
             "reader": args.reader, "population": args.population,
             "minimum_support": args.minimum_support, "regularization_C": args.regularization,
             "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
             "minimum_features": x.min(axis=0).tolist(), "maximum_features": x.max(axis=0).tolist(),
             "training_images": len(train), "models": {}}
    for i, hypothesis in enumerate(HYPOTHESES):
        model["models"][hypothesis] = fit_distribution(train, i, scaler, args.regularization)
    model["evaluation"] = evaluate(model, test)
    with args.model.open("x", encoding="utf-8") as f:
        json.dump(model, f, indent=2, allow_nan=False)
    return model["evaluation"]


def score(args):
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model.get("schema") != "continuous-v1":
        raise ValueError("Expected a continuous-v1 model.")
    read = normalize_plate(args.read, allow_empty=True)
    candidate = normalize_plate(args.candidate)
    x = quality(getattr(args, k) for k in FEATURES)
    event = outcome(read, candidate)
    return {"outcome": event, "reader": model["reader"], "population": model["population"],
            **estimate(model, event, x)}


def demo(args):
    """Synthetic near-neighbor plates; never treat the results as field data."""
    rng = random.Random(42)
    with args.csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for group in range(160):
            for char in "ABC":
                truth = f"T{group:04d}{char}"
                sharp = rng.uniform(20, 1300)
                bright = rng.uniform(35, 200)
                width = rng.randint(80, 300)
                contrast = rng.uniform(12, 70)
                p = .35 + .45 * sharp / 1300
                draw = rng.random()
                read = (truth if draw < p else truth[:-1] + rng.choice([c for c in "ABC" if c != char])
                        if draw < p + .14 else "BAD999" if draw < .94 else "")
                writer.writerow((truth, truth, read, sharp, bright, width, contrast,
                                 "train" if group < 120 else "test"))
    return {"synthetic": True, "images": 480, "csv": str(args.csv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    d = commands.add_parser("demo")
    d.add_argument("csv", type=Path)
    d.set_defaults(run=demo)
    f = commands.add_parser("fit")
    f.add_argument("csv", type=Path)
    f.add_argument("model", type=Path)
    f.add_argument("--reader", required=True)
    f.add_argument("--population", required=True)
    f.add_argument("--minimum-support", type=int, default=10)
    f.add_argument("--regularization", type=float, default=1.0)
    f.set_defaults(run=fit)
    s = commands.add_parser("score")
    s.add_argument("model", type=Path)
    s.add_argument("--read", required=True)
    s.add_argument("--candidate", required=True)
    for k in FEATURES:
        s.add_argument("--" + k, required=True, type=float)
    s.set_defaults(run=score)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
