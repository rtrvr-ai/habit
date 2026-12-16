"""Supply and Demand Loss (arXiv:2611.21596) for a small physics surrogate."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from .router import NonExchangeableACIRouter

__all__ = [
    "compute_f_exc",
    "compute_effective_rank_ratio",
    "sadl_shortfall_loss",
    "SADLSurrogateConfig",
    "SADLTrainingMetrics",
    "SurrogateRouteStep",
    "SADLNeuralSurrogate",
    "ablate_sadl_collapse",
    "ConformalSurrogatePhysicsRouter",
]

_EPS = 1e-12


def _dot(x: list[float], y: list[float]) -> float:
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def _moments(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    means, variances = [], []
    for column in zip(*matrix, strict=True):
        mean = column[0] if min(column) == max(column) else math.fsum(column) / len(column)
        means.append(mean)
        variances.append(math.fsum((x - mean) ** 2 for x in column) / len(column))
    return means, variances


def _energies(matrix: list[list[float]]) -> tuple[list[float], float, float]:
    means, variances = _moments(matrix)
    variation = len(matrix) * math.fsum(variances)
    energy = math.fsum(_dot(row, row) for row in matrix)
    return means, variation, energy


def compute_f_exc(matrix: list[list[float]]) -> float:
    """Return the fraction of energy carried by differences between rows."""
    if len(matrix) < 2:
        return 0.0
    _, variation, energy = _energies(matrix)
    return min(1.0, max(0.0, variation / (energy + _EPS)))


def compute_effective_rank_ratio(matrix: list[list[float]]) -> float:
    """Return the participation ratio of feature variances divided by width."""
    if len(matrix) < 2:
        return 0.0
    _, variances = _moments(matrix)
    ratio = math.fsum(variances) ** 2 / (len(variances) * _dot(variances, variances) + _EPS)
    return min(1.0, max(0.0, ratio))


def sadl_shortfall_loss(
    h_matrix: list[list[float]],
    z_matrix: list[list[float]],
    *,
    demand_floor: float | None = None,
    weight: float = 1.0,
) -> dict[str, float]:
    supply = compute_f_exc(h_matrix)
    demand = compute_f_exc(z_matrix) if demand_floor is None else demand_floor
    shortfall = max(0.0, demand - supply)
    return {
        "supply_k": supply,
        "demand_q": demand,
        "shortfall": shortfall,
        "loss": weight * shortfall**2,
    }


class SADLSurrogateConfig(BaseModel):
    input_dim: int = Field(gt=0)
    hidden_dim: int = Field(default=24, gt=0)
    proj_dim: int = Field(default=12, gt=0)
    use_sadl: bool = True
    sadl_weight: float = Field(default=3.0, ge=0, allow_inf_nan=False)
    demand_floor: float = Field(default=0.90, ge=0, le=1)
    init_shared_bias: float = Field(default=12.0, allow_inf_nan=False)
    l2_reg: float = Field(default=1e-3, ge=0, allow_inf_nan=False)
    seed: int = 42


class SADLTrainingMetrics(BaseModel):
    epoch: int
    mse_loss: float
    sadl_loss: float
    supply_f_exc_h: float
    demand_f_exc_z: float
    effective_rank_h: float


class SurrogateRouteStep(BaseModel):
    step_index: int
    route: Literal["surrogate_fast", "exact_physics_oracle"]
    surrogate_pred: float
    exact_value: float | None
    final_value: float
    nonconformity_score: float
    latent_ood_distance: float
    threshold_tau: float
    effective_alpha_t: float
    tripwire_reasons: list[str]
    surrogate_hack_caught: bool
    latency_ms: float


def _sadl_gradient(h: list[list[float]], demand: float, weight: float) -> list[list[float]]:
    """Differentiate the one-sided loss with fixed demand through every H entry."""
    mean, variation, energy = _energies(h)
    shortfall = max(0.0, demand - variation / (energy + _EPS))
    factor = -4.0 * weight * shortfall / (energy + _EPS) ** 2
    return [
        [factor * ((v - m) * energy - v * variation) for v, m in zip(row, mean)]
        for row in h
    ]


def _ridge_readout(h: list[list[float]], ys: list[float], l2: float) -> list[float]:
    """Solve regularized normal equations by Cholesky factorization, without an intercept."""
    columns = [list(col) for col in zip(*h)]
    width = len(columns)
    # Relative ridge makes the fit invariant to a change of units for all of H.
    # A dominant shared direction raises the penalty on weak feature directions.
    trace = math.fsum(_dot(col, col) for col in columns)
    penalty = max(_EPS, l2 * trace / width, math.ulp(trace) * width)
    lower: list[list[float]] = []
    rhs: list[float] = []
    for i, col in enumerate(columns):
        row = []
        for j in range(i):
            residual = _dot(col, columns[j]) - _dot(row, lower[j][:j])
            row.append(residual / lower[j][j])
        diagonal = math.sqrt(max(_EPS, _dot(col, col) + penalty - _dot(row, row)))
        rhs.append((_dot(col, ys) - _dot(row, rhs)) / diagonal)
        lower.append([*row, diagonal])
    weights = [0.0] * width
    for i in reversed(range(width)):
        residual = rhs[i] - math.fsum(lower[j][i] * weights[j] for j in range(i + 1, width))
        weights[i] = residual / lower[i][i]
    return weights


class SADLNeuralSurrogate:
    """Full-batch tanh encoder, batch-normalized projector and linear readout."""

    def __init__(self, config: SADLSurrogateConfig):
        self.config = config
        rng = random.Random(config.seed)
        # Use both signs of each input axis when space permits. Dense units
        # model interactions, with fan-in scaling to limit tanh saturation.
        dim = config.input_dim
        bound = 0.18 / math.sqrt(dim)
        self.W1: list[list[float]] = []
        for j in range(config.hidden_dim):
            if dim <= config.hidden_dim and j < 2 * dim:
                row = [0.0] * dim
                row[j % dim] = 0.18 if j < dim else -0.18
            else:
                row = [rng.uniform(-bound, bound) for _ in range(dim)]
            self.W1.append(row)
        self.b1 = [rng.uniform(-0.25, 0.25) for _ in self.W1]
        self.shared_offset = [config.init_shared_bias] * config.hidden_dim
        self.W_proj = [
            [rng.gauss(0.0, 1.0 / math.sqrt(config.hidden_dim)) for _ in self.W1]
            for _ in range(config.proj_dim)
        ]
        self.w_out = [0.0] * config.hidden_dim
        self._mean = [0.0] * config.input_dim
        self._std = [1.0] * config.input_dim
        self._bounds: list[tuple[float, float]] = []
        self._train_xs: list[list[float]] = []
        self._train_ys: list[float] = []
        self._train_h: list[list[float]] = []
        self._h_scale = 1.0
        self.initial_f_exc_h = 0.0
        self.f_exc_h = 0.0

    def _validate_input(self, x: list[float]) -> None:
        if len(x) != self.config.input_dim or not all(map(math.isfinite, x)):
            raise ValueError(f"expected {self.config.input_dim} finite input features")

    def _normalize(self, x: list[float]) -> list[float]:
        return [(v - m) / s for v, m, s in zip(x, self._mean, self._std)]

    def _hidden(self, normalized: list[float]) -> list[float]:
        return [
            math.tanh(_dot(w, normalized) + b) + offset
            for w, b, offset in zip(self.W1, self.b1, self.shared_offset)
        ]

    def encode(self, x: list[float]) -> list[float]:
        self._validate_input(x)
        return self._hidden(self._normalize(x))

    def _project(
        self, h: list[list[float]]
    ) -> tuple[list[list[float]], list[list[float]], list[float]]:
        mean, variance = _moments(h)
        std = [math.sqrt(v + _EPS) if v else 1.0 for v in variance]
        bn = [[(x - m) / s for x, m, s in zip(row, mean, std)] for row in h]
        return [[_dot(w, row) for w in self.W_proj] for row in bn], bn, std

    def encode_batch(self, xs: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
        h = [self.encode(x) for x in xs]
        z, _, _ = self._project(h)
        return h, z

    def _projector_step(self, h: list[list[float]], lr: float) -> list[list[float]]:
        """Regularize Z with a unit variance floor and backpropagate through batch norm."""
        z, bn, std = self._project(h)
        n = len(h)
        # d/dZ of mean_j(max(0, 1 - mean_i(Z_ij^2))^2) / 4.
        scales = [
            -max(0.0, 1.0 - math.fsum(v * v for v in col) / n) / (n * len(self.W_proj))
            for col in zip(*z)
        ]
        dz = [[s * v for s, v in zip(scales, row)] for row in z]
        transposed = [list(col) for col in zip(*self.W_proj)]
        dbn = [[_dot(col, row) for col in transposed] for row in dz]
        columns = [list(col) for col in zip(*bn)]
        for w, grads in zip(self.W_proj, zip(*dz)):
            grad = list(grads)
            for j, col in enumerate(columns):
                w[j] -= lr * _dot(grad, col)

        # Subtracting the mean gradient makes each column sum to zero.
        # Thus no projector update reaches the shared offset.
        for j, (grads, col) in enumerate(zip(zip(*dbn), columns)):
            avg = math.fsum(grads) / n
            corr = math.fsum(g * v for g, v in zip(grads, col)) / n
            for i, (g, v) in enumerate(zip(grads, col)):
                dbn[i][j] = (g - avg - v * corr) / std[j]
        return dbn

    def _offset_step(self, h: list[list[float]]) -> None:
        """Take the shortest loss-minimizing step along the exact offset gradient."""
        mean, variation, energy = _energies(h)
        q = self.config.demand_floor
        if not variation or variation >= q * (energy + _EPS):
            return
        # Summing dL/dH over samples gives 4*w*(q-k)*N*V*mean/(E+eps)^2.
        # A translation preserves V. Solve V/(V + N*||new_mean||^2 + eps) = q
        # along that gradient to avoid tiny steps when E dwarfs V.
        radius = math.sqrt(max(0.0, variation / q - variation - _EPS) / len(h))
        norm = math.hypot(*mean)
        if norm:
            fraction = max(0.0, 1.0 - radius / norm)
            for j, m in enumerate(mean):
                self.shared_offset[j] -= fraction * m

    def _encoder_step(self, inputs: list[list[float]], h: list[list[float]], lr: float) -> None:
        cfg = self.config
        dh = self._projector_step(h, lr)
        if cfg.use_sadl and cfg.sadl_weight:
            gradient = _sadl_gradient(h, cfg.demand_floor, cfg.sadl_weight)
            # Scale this block's step by mean row energy to compensate for the
            # inverse energy factor in the derivative of the ratio.
            scale = math.fsum(_dot(row, row) for row in h) / (4 * len(h))
            for row, grad in zip(dh, gradient):
                for j, g in enumerate(grad):
                    row[j] += scale * g

        features = [list(column) for column in zip(*inputs)]
        for j, weights in enumerate(self.W1):
            grads = [
                deriv[j] * (1.0 - (row[j] - self.shared_offset[j]) ** 2)
                for row, deriv in zip(h, dh)
            ]
            self.b1[j] -= lr * math.fsum(grads)
            for d, feature in enumerate(features):
                weights[d] -= lr * _dot(grads, feature)
        if cfg.use_sadl and cfg.sadl_weight:
            self._offset_step([self._hidden(x) for x in inputs])

    def fit(
        self, xs: list[list[float]], ys: list[float], *, epochs: int = 1, lr: float = 0.25
    ) -> list[SADLTrainingMetrics]:
        """Continue training on the supplied data and report post-update metrics.

        Each epoch takes a gradient step on the encoder and projector, solves
        the SADL offset step along its gradient, then fits the ridge readout.
        """
        if not xs or len(xs) != len(ys) or not all(map(math.isfinite, ys)):
            raise ValueError("expected one finite target per training sample")
        if epochs < 1 or not math.isfinite(lr) or lr < 0:
            raise ValueError("epochs must be positive and lr must be finite and nonnegative")
        for x in xs:
            self._validate_input(x)
        self._train_xs = [list(x) for x in xs]
        self._train_ys = list(ys)
        self._bounds = [(min(col), max(col)) for col in zip(*xs)]
        self._mean, variances = _moments(xs)
        self._std = [math.sqrt(v) or 1.0 for v in variances]
        inputs = [self._normalize(x) for x in xs]
        h = [self._hidden(x) for x in inputs]
        self.initial_f_exc_h = compute_f_exc(h)
        history = []
        cfg = self.config
        for epoch in range(1, epochs + 1):
            if lr:
                self._encoder_step(inputs, h, lr)
                h = [self._hidden(x) for x in inputs]
            z, _, _ = self._project(h)
            self.w_out = _ridge_readout(h, ys, cfg.l2_reg)
            mse = math.fsum((_dot(self.w_out, row) - y) ** 2 for row, y in zip(h, ys)) / len(h)
            loss = sadl_shortfall_loss(
                h, z, demand_floor=cfg.demand_floor, weight=cfg.sadl_weight if cfg.use_sadl else 0.0
            )
            history.append(
                SADLTrainingMetrics(
                    epoch=epoch,
                    mse_loss=mse,
                    sadl_loss=loss["loss"],
                    supply_f_exc_h=loss["supply_k"],
                    demand_f_exc_z=compute_f_exc(z),
                    effective_rank_h=compute_effective_rank_ratio(h),
                )
            )
        self._train_h = h
        self.f_exc_h = history[-1].supply_f_exc_h
        self._h_scale = math.sqrt(math.fsum(_dot(row, row) for row in h) / len(h)) or 1.0
        return history

    def predict(self, x: list[float]) -> float:
        if not self._train_h:
            raise ValueError("fit the surrogate before prediction")
        return _dot(self.w_out, self.encode(x))

    def predict_with_uncertainty(self, x: list[float]) -> tuple[float, float, float]:
        """Measure nearest hidden distance in RMS units plus excursions in feature ranges."""
        if not self._train_h:
            raise ValueError("fit the surrogate before prediction")
        h = self.encode(x)
        nearest = min(math.dist(h, row) for row in self._train_h) / self._h_scale
        excursions = [
            max(lo - v, v - hi, 0.0) / (hi - lo or 1.0) for v, (lo, hi) in zip(x, self._bounds)
        ]
        distance = nearest + math.hypot(*excursions)
        score = 1.0 - 1.0 / (1.0 + distance)
        return _dot(self.w_out, h), score, distance


def ablate_sadl_collapse(
    xs: list[list[float]],
    ys: list[float],
    *,
    val_xs: list[list[float]] | None = None,
    val_ys: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare matched initializations on a supplied or seeded 20% holdout."""
    if not xs or len(xs) != len(ys):
        raise ValueError("expected paired training samples and targets")
    if val_xs is None and val_ys is None:
        if len(xs) < 3:
            raise ValueError("need at least three samples for a train/validation split")
        indices = list(range(len(xs)))
        random.Random(seed).shuffle(indices)
        cut = max(1, len(xs) // 5)
        val_xs = [xs[i] for i in indices[:cut]]
        val_ys = [ys[i] for i in indices[:cut]]
        xs = [xs[i] for i in indices[cut:]]
        ys = [ys[i] for i in indices[cut:]]
    if not val_xs or not val_ys or len(val_xs) != len(val_ys) or not all(map(math.isfinite, val_ys)):
        raise ValueError("expected paired validation samples and finite targets")

    cfg = SADLSurrogateConfig(input_dim=len(xs[0]), seed=seed)
    baseline = SADLNeuralSurrogate(cfg.model_copy(update={"use_sadl": False}))
    sadl = SADLNeuralSurrogate(cfg)

    def measure(model: SADLNeuralSurrogate, epochs: int) -> dict[str, float]:
        metrics = model.fit(xs, ys, epochs=epochs)[-1]
        errors = [abs(model.predict(x) - y) for x, y in zip(val_xs, val_ys)]
        return {
            "f_exc_h": metrics.supply_f_exc_h,
            "f_exc_z": metrics.demand_f_exc_z,
            "effective_rank_h": metrics.effective_rank_h,
            "mse_loss": metrics.mse_loss,
            "sadl_loss": metrics.sadl_loss,
            "val_mae": math.fsum(errors) / len(errors),
        }

    first = measure(baseline, 1)
    initial = baseline.initial_f_exc_h
    tenth = measure(baseline, 9)
    repaired = measure(sadl, 1)
    return {
        "initial_f_exc_h": initial,
        "no_sadl_1ep": first,
        "no_sadl_10ep": tenth,
        "with_sadl_1ep": repaired,
        "collapse_eliminated": (
            initial < 0.02 and repaired["f_exc_h"] > 0.85 and repaired["val_mae"] < tenth["val_mae"]
        ),
    }


class ConformalSurrogatePhysicsRouter:
    """Escalate uncertain candidates and calibrate ACI on observed oracle errors."""

    def __init__(
        self,
        surrogate: SADLNeuralSurrogate,
        target_risk_alpha: float = 0.08,
        step_size_gamma: float = 0.06,
        hack_discrepancy_threshold: float = 0.022,
        minimize_objective: bool = True,
    ):
        if not math.isfinite(hack_discrepancy_threshold) or hack_discrepancy_threshold < 0:
            raise ValueError("hack_discrepancy_threshold must be finite and nonnegative")
        if not math.isfinite(step_size_gamma) or step_size_gamma < 0:
            raise ValueError("step_size_gamma must be finite and nonnegative")
        self.surrogate = surrogate
        self.aci = NonExchangeableACIRouter(
            target_risk_alpha=target_risk_alpha, step_size_gamma=step_size_gamma
        )
        self.hack_discrepancy_threshold = hack_discrepancy_threshold
        self.minimize_objective = minimize_objective
        self._hacks = 0
        self._pending_xs: list[list[float]] = []
        self._pending_ys: list[float] = []

    def evaluate_candidate(
        self,
        x: list[float],
        oracle_fn: Callable[[list[float]], float],
        *,
        hard_precheck_fn: Callable[[list[float]], list[str]] | None = None,
        retrain_every: int = 8,
    ) -> SurrogateRouteStep:
        """Return an exact value on a precheck failure, OOD excursion or ACI escalation.

        Count optimistic errors above the tolerance as hacks in objective units.
        Record the threshold and alpha used for this decision before feedback.
        Set retrain_every to zero to disable refitting on batches of exact labels.
        """
        start = time.perf_counter()
        if retrain_every < 0:
            raise ValueError("retrain_every must be nonnegative")
        pred, score, distance = self.surrogate.predict_with_uncertainty(x)
        alpha, tau = self.aci.alpha_t, self.aci.current_threshold()
        reasons = list(hard_precheck_fn(x)) if hard_precheck_fn else []
        if distance > 1.0:
            reasons.append("latent_ood")
        if alpha <= 0.0:
            reasons.append("aci_risk_exhausted")
        elif score > tau:
            reasons.append("nonconformity_above_tau")

        exact = None
        caught = False
        if reasons:
            exact = float(oracle_fn(x))
            if not math.isfinite(exact):
                raise ValueError("oracle must return a finite value")
            optimism = exact - pred if self.minimize_objective else pred - exact
            caught = optimism > self.hack_discrepancy_threshold
            if retrain_every:
                self._pending_xs.append(list(x))
                self._pending_ys.append(exact)
                if len(self._pending_ys) >= retrain_every:
                    self.surrogate.fit(
                        self.surrogate._train_xs + self._pending_xs,
                        self.surrogate._train_ys + self._pending_ys,
                    )
                    self._pending_xs.clear()
                    self._pending_ys.clear()
            # route_step would record an escalation before observing the label.
            # Update exactly once, and leave unverified fast predictions unlabeled.
            self.aci.observe_outcome(
                nonconformity_score=score,
                student_failed_if_unassisted=abs(exact - pred) > self.hack_discrepancy_threshold,
                was_escalated=True,
            )
            self._hacks += int(caught)
        else:
            self.aci.student_routed += 1
        step = self.aci.total_routed
        self.aci.total_routed += 1
        return SurrogateRouteStep(
            step_index=step,
            route="surrogate_fast" if exact is None else "exact_physics_oracle",
            surrogate_pred=pred,
            exact_value=exact,
            final_value=pred if exact is None else exact,
            nonconformity_score=score,
            latent_ood_distance=distance,
            threshold_tau=tau,
            effective_alpha_t=alpha,
            tripwire_reasons=reasons,
            surrogate_hack_caught=caught,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def summary(self) -> dict[str, Any]:
        total, fast = self.aci.total_routed, self.aci.student_routed
        return {
            "total_evaluations": total,
            "surrogate_calls": fast,
            "oracle_calls": total - fast,
            "surrogate_offload_rate": fast / total if total else 0.0,
            "hacks_intercepted": self._hacks,
            "current_alpha_t": self.aci.alpha_t,
            "current_tau": self.aci.current_threshold(),
            "f_exc_h": self.surrogate.f_exc_h,
        }
