"""CPU inference for a verified frozen GeroEngine fold, using only NumPy.

The caller checks file digests, panel order and fold identity. Only arrays and
in-memory numeric NPZ/NPY payloads cross this interface. VAE inference uses the
posterior mean and running normalization statistics, with dropout disabled.
"""
from __future__ import annotations

from io import BytesIO

import numpy as np


def _matrix(values, width):
    x = np.asarray(values, order="C")
    if (x.ndim != 2 or not len(x) or x.shape[1] != width or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()):
        raise ValueError("Expected a finite, nonempty cells-by-features matrix")
    return x


def _panel(genes):
    genes = list(genes)
    if (not genes or any(not isinstance(g, str) or not g.strip() for g in genes)
            or len(set(genes)) != len(genes)):
        raise ValueError("Expected a unique, nonempty ordered gene panel")
    return genes


def load_vae(vae_bytes, n_genes):
    """Read schema 1. Each dense weight has shape (output width, input width)."""
    blocks = ("enc0", "enc1", "dec0", "dec1")
    names = {"schema", "mean_weight", "mean_bias", "final_weight", "final_bias"}
    names.update(f"{layer}_{field}" for layer in blocks
                 for field in ("weight", "bias", "mean", "var", "gamma", "beta", "eps", "slope"))
    archive = np.load(BytesIO(vae_bytes), allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError("Expected a VAE NPZ archive")
    with archive:
        if len(archive.files) != len(names) or set(archive.files) != names:
            raise ValueError("Unexpected VAE archive members")
        w = {name: archive[name] for name in names}
    for name, a in w.items():
        dtype = np.float64 if name.endswith(("_slope", "_eps")) else np.float32
        if name == "schema":
            dtype = np.int64
        if (not isinstance(a, np.ndarray) or a.dtype != dtype or not a.size
                or not np.isfinite(a).all()):
            raise ValueError(f"Invalid VAE parameter {name}")
    if w["schema"].shape != () or w["schema"].item() != 1:
        raise ValueError("Unsupported VAE schema")

    hidden, latent = w["enc0_bias"].size, w["mean_bias"].size
    layers = (("enc0", n_genes, hidden), ("enc1", hidden, hidden), ("mean", hidden, latent),
              ("dec0", latent, hidden), ("dec1", hidden, hidden), ("final", hidden, n_genes))
    for name, n_in, n_out in layers:
        if (w[name + "_weight"].shape != (n_out, n_in)
                or w[name + "_bias"].shape != (n_out,)):
            raise ValueError(f"Invalid dense layer {name}")
        if name in blocks:
            eps, slope = w[name + "_eps"], w[name + "_slope"]
            if (any(w[name + "_" + key].shape != (n_out,) for key in ("mean", "var", "gamma", "beta"))
                    or np.any(w[name + "_var"] < 0) or eps.shape != () or eps <= 0
                    or slope.shape != () or not 0 < slope < 1):
                raise ValueError(f"Invalid normalization or activation in {name}")
    return w


def _dense(x, w, name):
    return x @ w[name + "_weight"].T + w[name + "_bias"]


def _block(x, w, name):
    y = _dense(x, w, name)
    variance = w[name + "_var"] + w[name + "_eps"].astype(y.dtype)
    y = (y - w[name + "_mean"]) / np.sqrt(variance)
    y = y * w[name + "_gamma"] + w[name + "_beta"]
    return np.where(y >= 0, y, y * w[name + "_slope"].astype(y.dtype))


def _network(x, weights, first, second, last):
    entry = weights[first + "_weight"]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        x = _matrix(x, entry.shape[1]).astype(entry.dtype, copy=False)
        x = _block(x, weights, first)
        x = _block(x, weights, second)
        y = _dense(x, weights, last)
    return _matrix(y, weights[last + "_bias"].size)


def encode(x, weights):
    """Return deterministic latent means."""
    return _network(x, weights, "enc0", "enc1", "mean")


def decode(z, weights):
    """Return the final linear output before clipping."""
    return _network(z, weights, "dec0", "dec1", "final")


def predict(inputs, genes, older, younger, old, young, vae_bytes, als_bytes):
    """Return VAE and ALS predictions in both directions in source cell order."""
    return predict_precision(inputs, genes, older, younger, old, young, vae_bytes,
                             als_bytes, dtype="float32")


def predict_precision(inputs, genes, older, younger, old, young, vae_bytes, als_bytes,
                      dtype="float64"):
    """Select the VAE arithmetic precision. ALS retains native array promotion."""
    if dtype not in ("float32", "float64"):
        raise ValueError("VAE arithmetic requires float32 or float64")
    n = len(_panel(genes))
    older, younger = tuple(older), tuple(younger)
    order = older + younger
    if (min(len(older), len(younger)) < 2 or old not in older or young not in younger
            or len(set(order)) != len(order) or set(inputs) != set(order)):
        raise ValueError("Invalid donor groups or held-out pair")
    matrix = {}
    for donor in order:
        data, ids = inputs[donor]
        matrix[donor] = _matrix(data, n)
        if len(ids) != len(matrix[donor]) or len(set(ids)) != len(ids):
            raise ValueError("Invalid donor cell identifiers")

    vector = np.load(BytesIO(als_bytes), allow_pickle=False)
    if not isinstance(vector, np.ndarray):
        vector.close()
        raise ValueError("Expected a single stored ALS vector")
    if (vector.shape not in ((n,), (1, n)) or vector.dtype.kind not in "fiu"
            or not np.isfinite(vector).all()):
        raise ValueError("Invalid ALS vector")
    w = load_vae(vae_bytes, n)
    if dtype == "float64":
        w = {k: a.astype(np.float64) if a.dtype == np.float32 else a for k, a in w.items()}

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # Match the original input conversion even for the double precision control.
        z = {d: encode(x.astype(np.float32, copy=False), w) for d, x in matrix.items()}

        def group_mean(donors, held):
            # Equal weight per training donor, independent of cell count.
            return np.stack([z[d].mean(axis=0) for d in donors if d != held]).mean(axis=0)

        delta = group_mean(older, old) - group_mean(younger, young)
        result = {
            ("vae", "forward"): np.maximum(decode(z[young] + delta, w), 0),
            ("vae", "reverse"): np.maximum(decode(z[old] - delta, w), 0),
            ("als", "forward"): np.clip(matrix[young] + vector, 0, None),
            ("als", "reverse"): np.clip(matrix[old] - vector, 0, None),
        }
    for key, y in result.items():
        source = young if key[1] == "forward" else old
        if _matrix(y, n).shape != matrix[source].shape:
            raise ValueError("Prediction rows differ from source rows")
    return result


def _pearson(x, y):
    def unit(v):
        v = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v).all() or v.min() == v.max():
            raise ArithmeticError("Constant or nonfinite expression or shift vector")
        centered = v - v.mean()
        centered /= np.max(np.abs(centered))
        return centered / np.linalg.norm(centered)

    r = np.dot(unit(x), unit(y))
    if not np.isfinite(r):
        raise ArithmeticError("Nonfinite Pearson result")
    return float(np.clip(r, -1, 1))


def score(pred, source, target):
    """Return squared gene-mean Pearson and signed shift Pearson.

    Reduce C-contiguous cells in the input precision, including FP32 VAE
    predictions. Widen only after forming the shifts for stable correlations.
    """
    if np.ndim(source) != 2 or np.shape(source)[1] < 2:
        raise ValueError("Correlation needs at least two genes")
    width = np.shape(source)[1]
    pred, source, target = (_matrix(a, width) for a in (pred, source, target))
    if pred.shape != source.shape:
        raise ValueError("Prediction and source cell counts differ")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        p, s, t = (x.mean(axis=0) for x in (pred, source, target))
        return _pearson(p, t) ** 2, _pearson(p - s, t - s)


def _csv_mean(x):
    """Approximate a native-dtype CSV write and float64 read, column by column.

    FP32 shortest decimals differ from direct binary widening. Chunk conversion
    to bound temporary strings. Binary64 already round-trips to itself. Parser
    rounding and reductions can differ at the last digits across libraries.
    """
    means = np.empty(x.shape[1], dtype=np.float64)
    step = max(1, 131072 // len(x))
    for start in range(0, x.shape[1], step):
        block = x[:, start:start + step]
        values = np.asarray(block, dtype=np.float64, order="F")
        if x.dtype.kind == "f" and x.dtype.itemsize < 8:
            nonzero = block != 0
            values[nonzero] = block[nonzero].astype(str).astype(np.float64)
        means[start:start + step] = values.mean(axis=0)
    return means


def top_genes(pred, source, genes, direction):
    """Rank up to 100 genes per sign along the aging axis. Ties keep panel order."""
    genes = _panel(genes)
    source, pred = (_matrix(a, len(genes)) for a in (source, pred))
    if pred.shape != source.shape or direction not in ("forward", "reverse"):
        raise ValueError("Invalid prediction shape or direction")
    sign = 1 if direction == "forward" else -1
    change = sign * (_csv_mean(pred) - _csv_mean(source)) / np.log(2)
    if not np.isfinite(change).all():
        raise ValueError("Nonfinite mean expression shift")

    def ranked(v):
        positive = np.flatnonzero(v > 0)
        order = np.argsort(-v[positive], kind="stable")
        return [genes[i] for i in positive[order[:100]]]

    return {"up": ranked(change), "down": ranked(-change)}
