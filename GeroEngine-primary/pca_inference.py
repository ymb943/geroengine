"""Frozen, unwhitened LOPO PCA. The replay input is numeric NPZ, never an estimator."""
from __future__ import annotations
from io import BytesIO
import numpy as np


def panel(blob, inputs):
    """Retain the original cell order used by each age-specific projection."""
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        x, labels, ids = data["X"], data["mouse_id"], data["cell_id"]
    if (x.ndim != 2 or x.dtype != np.float32 or labels.shape != (len(x),)
            or ids.shape != labels.shape or set(labels) != set(inputs) or not np.isfinite(x).all()):
        raise ValueError("Unexpected primary PCA inputs")
    for donor, (rows, barcodes) in inputs.items():
        keep = labels == donor
        if not np.array_equal(ids[keep], barcodes) or not np.array_equal(x[keep], rows):
            raise ValueError("Donor order or expression differs from primary inputs")
    return x, labels


def basis(blob, width):
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        if sorted(data.files) != ["components", "mean"]:
            raise ValueError("Unexpected PCA file members")
        mean, components = data["mean"], data["components"]
    if (mean.shape != (width,) or components.shape != (100, width)
            or mean.dtype != np.float32 or components.dtype != mean.dtype
            or not np.isfinite(mean).all() or not np.isfinite(components).all()):
        raise ValueError("Expected finite FP32 PCA(100) parameters")
    gram = components.astype(np.float64)
    if np.max(np.abs(gram @ gram.T - np.eye(100))) > 1e-4:
        raise ValueError("Non-orthonormal PCA directions")
    return mean, components


def predict(data, older, younger, old, young, weights):
    """Compute one shift from the five training mice, then predict in both directions."""
    x, labels = data
    old_group, young_group = tuple(older), tuple(younger)
    if (len(old_group) != 4 or len(young_group) != 3 or old not in old_group
            or young not in young_group or len(set(old_group + young_group)) != 7
            or set(labels) != set(old_group + young_group)):
        raise ValueError("Invalid held-out pair")
    mean, axes = basis(weights, x.shape[1])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # Match the original dense sklearn transform and inverse_transform with whiten=False.
        offset = mean.reshape(1, -1) @ axes.T

        def project(rows):
            return rows @ axes.T - offset

        def group_mean(group, held):
            keep = np.isin(labels, [mouse for mouse in group if mouse != held])
            retained = labels[keep]
            z = project(x[keep])
            # The original project used obs['mouse.id'].unique() (first appearance).
            mouse_means = [z[retained == m].mean(axis=0) for m in dict.fromkeys(retained)]
            return np.stack(mouse_means).mean(axis=0)

        delta = group_mean(old_group, old) - group_mean(young_group, young)
        output = {}
        for direction, donor, shift in (("forward", young, delta), ("reverse", old, -delta)):
            y = np.clip((project(x[labels == donor]) + shift) @ axes + mean, 0, None)
            if y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError("Unexpected PCA output")
            output["pca", direction] = y
    return output, delta

