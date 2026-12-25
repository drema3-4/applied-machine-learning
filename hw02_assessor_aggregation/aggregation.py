"""Binary label aggregation. Rows are items and columns are individual votes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Votes:
    worker: Ints
    label: Ints

    def __post_init__(self) -> None:
        if self.worker.shape != self.label.shape or self.label.ndim != 2:
            raise ValueError("Expected equally shaped matrices")
        if not self.label.size or np.any(self.worker < 0):
            raise ValueError("Empty votes or negative worker ID")
        if not np.isin(self.label, [0, 1]).all():
            raise ValueError("Labels must be binary")
        if np.any(np.diff(np.sort(self.worker, axis=1), axis=1) == 0):
            raise ValueError("Duplicate worker on the same item")

    @property
    def size(self) -> int:
        return int(self.worker.max()) + 1

    def subset(self, columns: Ints) -> "Votes":
        return Votes(
            np.take_along_axis(self.worker, columns, axis=1),
            np.take_along_axis(self.label, columns, axis=1),
        )


def majority(votes: Votes) -> Floats:
    return votes.label.mean(axis=1)


def weighted(votes: Votes, weights: Floats) -> Floats:
    return np.average(votes.label, weights=weights, axis=1)


def peer_weights(votes: Votes) -> Floats:
    """Compare a worker to the other voters, excluding the current item."""
    worker, label = votes.worker, votes.label
    margin = 2 * label - 1
    others = margin.sum(axis=1, keepdims=True) - margin
    # When peers tie, neither possible answer gives evidence about reliability.
    valid = (others != 0).astype(float)
    agree = (others * margin > 0).astype(float)

    def remaining(values: Floats) -> Floats:
        total = np.bincount(worker.ravel(), weights=values.ravel())
        return total[worker] - values

    return (remaining(agree) + 1) / (remaining(valid) + 2)


def control_weights(votes: Votes, index: Ints, answers: Ints) -> Floats:
    """Use only the supplied control answers to estimate worker accuracy."""
    workers = votes.worker[index].ravel()
    right = (votes.label[index] == answers[:, None]).ravel()
    counts = np.bincount(workers, minlength=votes.size)
    hits = np.bincount(workers, weights=right, minlength=votes.size)
    return ((hits + 1) / (counts + 2))[votes.worker]


def dawid_skene(
    votes: Votes, *, tol: float = 1e-7, max_iter: int = 5000
) -> tuple[Floats, int]:
    """Estimate P(true class = 1) and the number of EM steps."""
    p = majority(votes)
    # Flatten the (worker, observed label) pair into a single bin index.
    bins = 2 * votes.worker + votes.label
    for step in range(1, max_iter + 1):
        log_scores = []
        for prob in (1 - p, p):
            # M step: expected counts per worker and observed label for
            # this latent class. A pseudocount avoids log(0) for rare errors.
            counts = (
                np.bincount(
                    bins.ravel(),
                    weights=np.repeat(prob, bins.shape[1]),
                    minlength=2 * votes.size,
                ).reshape(-1, 2)
                + 1
            )
            likelihood = counts / counts.sum(axis=1, keepdims=True)
            prior = (prob.sum() + 1) / (len(prob) + 2)
            log_scores.append(
                np.log(prior) + np.log(likelihood.ravel()[bins]).sum(axis=1)
            )

        # E step: normalize in log space to avoid multiplying small numbers.
        updated = np.exp(log_scores[1] - np.logaddexp(*log_scores))
        if np.max(np.abs(updated - p)) < tol:
            return updated, step
        p = updated
    raise RuntimeError(f"Dawid-Skene did not converge in {max_iter} steps")


def is_tie(scores: Floats) -> Mask:
    return np.isclose(scores, 0.5, atol=1e-12, rtol=0)


def predict(scores: Floats, tie_breaks: Ints) -> Ints:
    return np.where(is_tie(scores), tie_breaks, scores > 0.5)
