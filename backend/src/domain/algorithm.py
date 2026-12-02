"""Discover different-density folding geometries, then test neighborhood support."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import OPTICS
from sklearn.preprocessing import RobustScaler

from src.domain.numeric import matrix, number


FIELDS = ("span_mm", "collapsed_mm", "arc_after_open_mm", "edge_offset_mm")
SEED = 21663
REF_LIMIT = 420
MIN_NEIGHBORS = 7
REACHABILITY_CEILING = 0.85


def _validate_geometry(span, collapsed, arc):
    if np.any(arc < span) or np.any(collapsed > span):
        raise ValueError(
            "Check paper geometry: the arc cannot be shorter than the span or the folded height exceed it."
        )


def _feature_matrix(measurements):
    span, collapsed, arc, offset = measurements.T
    _validate_geometry(span, collapsed, arc)
    return np.column_stack((span, 100 * collapsed / span, 100 * (arc - span) / span, offset))


def evaluate_partition(rows, xi, fit_idx, holdout_idx):
    """Fit OPTICS on ``fit_idx`` and score every row; holdout metrics use ``holdout_idx``.

    The split is supplied by the caller so that two parameter arms share the exact
    same fitting sample and held-out sample, and re-fits after a holdout swap keep
    the original fitting sample untouched.
    """
    measurements = matrix(rows, FIELDS)
    span = measurements[:, 0]
    values = _feature_matrix(measurements)
    fit_idx = np.asarray(fit_idx, dtype=int)
    holdout_idx = np.asarray(holdout_idx, dtype=int)
    if len(np.unique(values[fit_idx], axis=0)) < 2 * MIN_NEIGHBORS:
        raise ValueError("Collect more different folding signatures before estimating neighborhood structure.")

    scaled = RobustScaler().fit(values[fit_idx]).transform(values)
    optics = OPTICS(
        min_samples=MIN_NEIGHBORS, max_eps=REACHABILITY_CEILING, min_cluster_size=0.11,
        cluster_method="xi", xi=xi,
    )
    optics.fit(scaled[fit_idx])
    core_labels = sorted(
        (int(label) for label in set(optics.labels_) if label >= 0),
        key=lambda label: (
            np.median(values[fit_idx[optics.labels_ == label], 0]),
            label,
        ),
    )
    if len(core_labels) < 2:
        raise ValueError("OPTICS did not separate multiple geometry families; check input or extraction settings.")

    support = []
    metadata = []
    for ordinal, label in enumerate(core_labels, 1):
        mask = optics.labels_ == label
        members = fit_idx[mask]
        radius = max(0.075, float(np.quantile(optics.core_distances_[mask], 0.9) * 1.45))
        distances = cdist(scaled, scaled[members])
        nearest = distances.min(axis=1)
        support.append(nearest / radius)
        center = np.median(scaled[members], axis=0)
        exemplar = int(members[np.linalg.norm(scaled[members] - center, axis=1).argmin()])
        metadata.append({
            "fold_family": f"F{ordinal}", "fit_members": len(members), "radius": number(radius),
            "exemplar_id": rows[exemplar]["id"], "span_median_mm": number(np.median(span[members])),
        })
    ratios = np.column_stack(support)
    assignments = ratios.argmin(axis=1)
    deviations = ratios.min(axis=1)
    records = []
    for i, row in enumerate(rows):
        candidate_family = metadata[assignments[i]]
        on_family = deviations[i] <= 1.0
        records.append({
            "id": row["id"], "template_series": row["template_series"],
            "fold_family": candidate_family["fold_family"] if on_family else "unassigned",
            "closest_family": candidate_family["fold_family"], "family_exemplar_id": candidate_family["exemplar_id"],
            "is_exemplar": row["id"] == candidate_family["exemplar_id"],
            "edge_offset_mm": row["edge_offset_mm"], "arc_after_open_mm": row["arc_after_open_mm"],
            "support_ratio": number(deviations[i]), "review": not on_family,
        })
    holdout_supported = deviations[holdout_idx] <= 1.0 if len(holdout_idx) else np.array([], dtype=bool)
    return {
        "metrics": {
            "holdout_supported_share": number(float(np.mean(holdout_supported))) if len(holdout_idx) else 0.0,
            "optics_fit_noise_share": number(np.mean(optics.labels_ < 0)),
            "extracted_families": len(core_labels),
        },
        "diagnostics": {
            "fit_rows": len(fit_idx), "holdout_rows": len(holdout_idx), "seed": SEED, "xi": xi,
            "min_neighbors": MIN_NEIGHBORS, "reachability_ceiling": REACHABILITY_CEILING, "families": metadata,
        },
        "records": records,
    }


def evaluate(rows, params):
    measurements = matrix(rows, FIELDS)
    span, collapsed, arc, offset = measurements.T
    _validate_geometry(span, collapsed, arc)
    ordered = np.array(sorted(range(len(rows)), key=lambda i: rows[i]["id"]))
    shuffled = np.random.default_rng(SEED).permutation(ordered)
    holdout = shuffled[::5]
    reference = np.delete(shuffled, np.s_[::5])[:REF_LIMIT]
    return evaluate_partition(rows, params.xi, reference, holdout)
