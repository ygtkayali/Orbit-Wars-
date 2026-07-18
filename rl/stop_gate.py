"""Tree stop-gate helpers for BC launch-vs-hold diagnostics."""
from __future__ import annotations

import numpy as np
import warnings


def _masked_mean(x, mask, axis):
    mask = np.asarray(mask, dtype=bool)
    while mask.ndim < x.ndim:
        mask = np.expand_dims(mask, axis=-1)
    denom = mask.sum(axis=axis, keepdims=False).clip(min=1)
    return (x * mask).sum(axis=axis) / denom


def _masked_max(x, mask, axis):
    mask = np.asarray(mask, dtype=bool)
    while mask.ndim < x.ndim:
        mask = np.expand_dims(mask, axis=-1)
    filled = np.where(mask, x, -np.inf)
    out = filled.max(axis=axis)
    return np.where(np.isfinite(out), out, 0.0)


def stop_gate_features(planets, planet_mask, fleets, fleet_mask, glob, edges,
                       step_scalars):
    """Build raw per-decision features for a launch-vs-stop tree gate.

    Inputs may be one observation or a batch. The feature set deliberately stays
    on raw featurizer tensors plus the stop head's autoregressive step scalars,
    so the saved gate can run inside `policies.bc.act` without a torch model.
    """
    planets = np.asarray(planets, dtype=np.float32)
    planet_mask = np.asarray(planet_mask, dtype=bool)
    fleets = np.asarray(fleets, dtype=np.float32)
    fleet_mask = np.asarray(fleet_mask, dtype=bool)
    glob = np.asarray(glob, dtype=np.float32)
    edges = np.asarray(edges, dtype=np.float32)
    step_scalars = np.asarray(step_scalars, dtype=np.float32)

    single = planets.ndim == 2
    if single:
        planets = planets[None, ...]
        planet_mask = planet_mask[None, ...]
        fleets = fleets[None, ...]
        fleet_mask = fleet_mask[None, ...]
        glob = glob[None, ...]
        edges = edges[None, ...]
        step_scalars = step_scalars[None, ...]

    edge_mask = planet_mask[:, :, None] & planet_mask[:, None, :]
    parts = (
        glob,
        _masked_mean(planets, planet_mask, axis=1),
        _masked_max(planets, planet_mask, axis=1),
        _masked_mean(fleets, fleet_mask, axis=1),
        _masked_max(fleets, fleet_mask, axis=1),
        _masked_mean(edges, edge_mask, axis=(1, 2)),
        _masked_max(edges, edge_mask, axis=(1, 2)),
        step_scalars,
    )
    features = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    return features[0] if single else features


def features_from_obs(player_obs, step_scalars):
    tensors = player_obs.tensors
    return stop_gate_features(
        tensors.planets,
        tensors.planet_mask,
        tensors.fleets,
        tensors.fleet_mask,
        tensors.glob,
        tensors.edges,
        step_scalars,
    )


class StopGate:
    """Loaded launch-probability gate.

    The saved model is trained with positive label = launch. `predict_stop_prob`
    converts that into the BC decoder's stop probability convention.
    """

    def __init__(self, estimator, metadata=None):
        self.estimator = estimator
        self.metadata = metadata or {}

    def predict_launch_prob(self, player_obs, step_scalars):
        x = features_from_obs(player_obs, step_scalars)[None, :]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names.*",
                category=UserWarning,
            )
            if hasattr(self.estimator, "predict_proba"):
                return float(self.estimator.predict_proba(x)[0, 1])
            return float(self.estimator.predict(x)[0])

    def predict_stop_prob(self, player_obs, step_scalars):
        return 1.0 - self.predict_launch_prob(player_obs, step_scalars)


def load_stop_gate(path):
    import joblib

    payload = joblib.load(path)
    if isinstance(payload, dict) and "model" in payload:
        return StopGate(payload["model"], payload.get("metadata", {}))
    return StopGate(payload, {})
