"""Win-probability models and the metrics they are judged on.

The test seasons are scored once, at the end. Settings are chosen on the validation season.
States within one chase are strongly correlated, so every interval resamples whole matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, MONOTONE

EPS = 1e-6


def _logit_design(X: np.ndarray) -> np.ndarray:
    """Features for the logistic baseline: the state plus the usual curvature terms."""
    rn, bl, wl, tg, rr, intl = (X[:, i] for i in range(6))
    return np.column_stack([rn, bl, wl, tg, rr, intl, np.log1p(rn), np.log1p(bl), wl ** 2, rr * wl, np.log1p(rr)])


@dataclass
class Fitted:
    name: str
    model: object
    kind: str  # "target_only" | "logistic" | "gbm"
    iso: IsotonicRegression | None = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "target_only":
            p = self.model.predict_proba(X[:, [3, 5]])[:, 1]
        elif self.kind == "logistic":
            p = self.model.predict_proba(_logit_design(X))[:, 1]
        else:
            p = self.model.predict_proba(X)[:, 1]
        if self.iso is not None:
            p = self.iso.predict(p)
        return np.clip(p, EPS, 1 - EPS)


def fit_target_only(X, y) -> Fitted:
    """Pre-chase baseline: the chance a target of this size is chased, held for the whole innings."""
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[:, [3, 5]], y)
    return Fitted("Target only (before the chase starts)", m, "target_only")


def fit_logistic(X, y) -> Fitted:
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(_logit_design(X), y)
    return Fitted("Logistic regression", m, "logistic")


def fit_gbm(X, y, Xv, yv, monotone: bool, seed: int) -> tuple[Fitted, dict]:
    """Gradient boosting; the number of trees and leaf size are picked on the validation season."""
    cst = [MONOTONE[f] for f in FEATURES] if monotone else None
    best = None
    for leaves in (15, 31, 63):
        for lr in (0.05, 0.1):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=400,
                                               min_samples_leaf=200, l2_regularization=1.0,
                                               monotonic_cst=cst, early_stopping=False, random_state=seed)
            m.fit(X, y)
            # pick the stage with the best validation log loss
            losses = [log_loss(yv, np.clip(p[:, 1], EPS, 1 - EPS)) for p in m.staged_predict_proba(Xv)]
            k = int(np.argmin(losses))
            if best is None or losses[k] < best[0]:
                best = (losses[k], leaves, lr, k + 1)
    _, leaves, lr, n_iter = best
    m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=n_iter,
                                       min_samples_leaf=200, l2_regularization=1.0, monotonic_cst=cst,
                                       early_stopping=False, random_state=seed).fit(X, y)
    name = "Gradient boosting, monotone constraints" if monotone else "Gradient boosting, unconstrained"
    return Fitted(name, m, "gbm"), {"max_leaf_nodes": leaves, "learning_rate": lr, "trees": n_iter,
                                    "validation_log_loss": round(best[0], 5)}


def recalibrate(f: Fitted, Xv, yv) -> Fitted:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(f.predict(Xv), yv)
    return Fitted(f.name + " + isotonic recalibration", f.model, f.kind, iso)


# ---------------------------------------------------------------- metrics

def log_loss(y, p) -> float:
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins: the average gap between predicted and observed."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def calibration_line(y, p) -> tuple[float, float]:
    """Intercept and slope of a logistic fit of the outcome on logit(p). Perfect calibration: 0 and 1."""
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def reliability(y, p, bins: int = 10) -> list[dict]:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": b, "n": int(m.sum()), "predicted": float(p[m].mean()), "observed": float(y[m].mean())})
    return out


def scores(y, p) -> dict:
    a, s = calibration_line(y, p)
    return {"log_loss": log_loss(y, p), "brier": brier(y, p), "ece": ece(y, p), "auc": float(roc_auc_score(y, p)),
            "calibration_intercept": a, "calibration_slope": s}


def match_bootstrap(match_ids: np.ndarray, y, p_a, p_b, reps: int, seed: int) -> dict:
    """95% intervals for log loss and Brier of model a minus model b, resampling whole matches."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(match_ids, return_inverse=True)
    ll_a = -(y * np.log(p_a) + (1 - y) * np.log(1 - p_a))
    ll_b = -(y * np.log(p_b) + (1 - y) * np.log(1 - p_b))
    br_a, br_b = (p_a - y) ** 2, (p_b - y) ** 2
    n_per = np.bincount(inv)
    sums = {k: np.bincount(inv, weights=v) for k, v in
            {"ll_a": ll_a, "ll_b": ll_b, "br_a": br_a, "br_b": br_b}.items()}
    d_ll, d_br = [], []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        n = (w * n_per).sum()
        d_ll.append(((w * sums["ll_a"]).sum() - (w * sums["ll_b"]).sum()) / n)
        d_br.append(((w * sums["br_a"]).sum() - (w * sums["br_b"]).sum()) / n)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"log_loss_diff": float(np.mean(ll_a) - np.mean(ll_b)), "log_loss_diff_ci": q(d_ll),
            "brier_diff": float(np.mean(br_a) - np.mean(br_b)), "brier_diff_ci": q(d_br), "matches": len(uniq)}


def monotonicity_audit(f: Fitted, X: np.ndarray, seed: int, n: int = 20000) -> dict:
    """How often does the model say a worse position is better for the chasing side?

    From sampled states: lose one more wicket, or need four more runs. Either should never raise the
    chasing side's probability. Counts rises of more than one percentage point.
    """
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), size=min(n, len(X)), replace=False)]
    p0 = f.predict(Xs)
    lose = Xs[Xs[:, 2] > 1].copy()
    p_lose0 = f.predict(lose)
    lose[:, 2] -= 1
    more = Xs.copy()
    more[:, 0] += 4
    more[:, 4] = more[:, 0] * 6 / more[:, 1]
    return {"states": len(Xs),
            "wicket_lost_raises_p": float(np.mean(f.predict(lose) - p_lose0 > 0.01)),
            "more_runs_needed_raises_p": float(np.mean(f.predict(more) - p0 > 0.01))}
