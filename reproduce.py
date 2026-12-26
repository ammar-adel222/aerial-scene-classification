"""Rebuild the FCIS Exp24 submission with NumPy. No GPU required."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "4")
from pathlib import Path
import csv, hashlib, json
import numpy as np

REFERENCE = "9d88008b9b3d6e13b780d751fbf9494b1a7f1f6064187a00cf5e9d0b071e4737"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def retrieve(train, query, labels, classes):
    # PCA via covariance eigendecomposition, matching Exp22's covariance_eigh.
    """Fit only on gallery images. Return Exp22 and Exp24 votes in that order."""
    training_features = train.astype(np.float64)
    center = training_features.mean(axis=0)
    cov = (
        training_features.T @ training_features
        - len(training_features) * np.outer(center, center)
    ) / (len(training_features) - 1)
    values, vectors = np.linalg.eigh(cov)
    return tuple(
        vote(training_features, query, labels, classes, center, values, vectors, size)
        for size in (256, 768)
    )


def vote(training_features, query, labels, classes, center, values, vectors, size):
    """Whiten both sets in the same PCA space and weight five neighbors by cosine."""
    scale = np.sqrt(values[-size:])
    assert scale.min() > 0
    axes = vectors[:, -size:]

    def transform(x):
        return unit(((x @ axes) - (center @ axes)) / scale)

    gallery = transform(training_features)
    queries = transform(query)
    probabilities = np.zeros((len(queries), classes))
    for start in range(0, len(queries), 256):
        similarities = queries[start : start + 256] @ gallery.T
        neighbor_indices = np.argpartition(similarities, -5, axis=1)[:, -5:]
        i = np.arange(len(neighbor_indices))[:, None]
        selected = similarities[i, neighbor_indices]
        weights = np.exp((selected - selected.max(axis=1, keepdims=True)) / 0.07)
        weights /= weights.sum(axis=1, keepdims=True)
        np.add.at(probabilities, (start + i, labels[neighbor_indices]), weights)
    return probabilities


def reproduce(cache, output, verify=True):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    with np.load(cache, allow_pickle=False) as d:
        ids, x, y, fold, groups, classes = [
            d[k] for k in ("ids", "features", "y", "fold", "groups", "classes")
        ]
        cnn, eff, dino = [d[k] for k in ("convnext", "efficientnet", "dino")]
    n = len(y)
    assert n == 11476 and len(set(ids)) == len(ids) == 12576 and len(classes) == 11
    assert x.shape == (len(ids), 1536) and np.isfinite(x).all()
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    assert len(groups) == len(fold) == n and set(fold) == set(range(5))
    assert set(y) == set(range(len(classes)))
    for p in (cnn, eff, dino):
        assert (
            p.shape == (len(ids), len(classes))
            and (p >= 0).all()
            and np.allclose(p.sum(1), 1, atol=1e-5)
        )
    base = 0.45 * cnn + 0.45 * eff + 0.10 * dino
    knn = np.zeros(base.shape, dtype=float)
    votes_256 = np.zeros_like(knn)
    # Passes 0-4 hold out one fold. Pass 5 searches all training images for test queries.
    for k in range(6):
        fit = np.flatnonzero(fold != k)
        query = np.flatnonzero(fold == k) if k < 5 else np.arange(n, len(ids))
        if k < 5:
            assert set(groups[fit]).isdisjoint(groups[query])
        votes_256[query], knn[query] = retrieve(x[fit], x[query], y[fit], len(classes))
        print(
            "Finished",
            f"validation fold {k}" if k < 5 else "test retrieval",
            flush=True,
        )
    assert np.allclose(knn.sum(1), 1)
    final = 0.70 * base + 0.30 * knn
    pred = final.argmax(1)
    exp22 = 0.70 * base + 0.30 * votes_256
    old = exp22.argmax(1)
    delta = (pred[:n] == y).astype(int) - (old[:n] == y)
    report = dict(
        dimensions=768,
        k=5,
        temperature=0.07,
        whitening=1.0,
        exp10_errors=int(sum(base[:n].argmax(1) != y)),
        knn768_errors=int(sum(knn[:n].argmax(1) != y)),
        exp22_errors=int(sum(old[:n] != y)),
        exp24_errors=int(sum(pred[:n] != y)),
        accuracy=float(np.mean(pred[:n] == y)),
        fixed_vs_exp22=int(sum(delta == 1)),
        broken_vs_exp22=int(sum(delta == -1)),
        net_per_fold_vs_exp22=[int(delta[fold == k].sum()) for k in range(5)],
        test_changes_vs_exp22=int(sum(pred[n:] != old[n:])),
    )
    with (output / "changes_vs_exp22.csv").open(
        "w", newline="", encoding="utf8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "fold", "truth", "exp22", "exp24"])
        for i in np.flatnonzero(pred != old):
            writer.writerow(
                [
                    ids[i],
                    fold[i] if i < n else "test",
                    classes[y[i]] if i < n else "",
                    classes[old[i]],
                    classes[pred[i]],
                ]
            )
    path = output / "submission.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "label"])
        writer.writerows(zip(ids[n:], classes[pred[n:]]))
    report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["matches_original"] = report["sha256"] == REFERENCE
    np.savez_compressed(
        output / "probabilities.npz",
        ids=ids,
        classes=classes,
        exp10=base,
        knn=knn,
        exp22=exp22,
        exp24=final,
    )
    print(json.dumps(report, indent=2))
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if verify:
        assert (
            report["matches_original"]
            and report["exp22_errors"] == 79
            and report["exp24_errors"] == 72
        ), "Replay differs from archived result"
    return report


if __name__ == "__main__":
    import argparse

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=here / "cache" / "exp24_inputs.npz"
    )
    parser.add_argument("--output", type=Path, default=here / "replay")
    parser.add_argument(
        "--fresh", action="store_true", help="Allow differences after retraining"
    )
    args = parser.parse_args()
    reproduce(args.cache, args.output, not args.fresh)
