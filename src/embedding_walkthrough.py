"""embedding_walkthrough.py -- concrete JEPA representation-space example.

The README asks for an example embedding, not an abstract formula. This module
builds one from an actual trained model: a single query/answer pair, the latent
state `z`, the transition after calling the next rung, and a plain-language
reading of what each block of the vector is doing.

Run:  python src/embedding_walkthrough.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import data as D
import models as Mo
import pipeline as P
import experiments as X


def build_example(preset: str = "quick", seed: int = 0, task=D.TASKS[0]) -> dict:
    cfg = X._cfg(preset, headroom=1.5, detectability=0.9, seed=seed)
    b = P.build_world(cfg)
    te = b["ds"]["test"]
    idx = int(np.flatnonzero(te["task"] == D.TASKS.index(task))[0])
    m = b["model"]

    q = te["q"][idx:idx + 1]
    r0 = te["R"][idx:idx + 1, D.LADDER[0]]
    r1 = te["R"][idx:idx + 1, D.LADDER[1]]
    z0 = m.state(q, r0)[0]
    z1 = m.state(q, r1)[0]
    z_hat = m.transition(q, r0, D.LADDER[1])[0]
    recon = m.reconstruct(q, r0)[0]

    # Faithful first-order attribution: gradient of the delta-head output with
    # respect to the latent state at this exact point, times the state value.
    # (The head is an MLP, so first-layer weights alone are not an attribution.)
    emb_m = m.P["emb"][D.LADDER[1]:D.LADDER[1] + 1]
    dz_dz = jax.grad(lambda zz: Mo.delta_head(
        m.P["dh"], zz[None, :], emb_m)[0])(jnp.asarray(z0))
    contribution = np.asarray(z0) * np.asarray(dz_dz)
    top = np.argsort(-np.abs(contribution))[:8]

    return dict(
        category=D.TASK_LABELS[task],
        model_name=D.MODEL_NAMES[D.LADDER[0]],
        next_model=D.MODEL_NAMES[D.LADDER[1]],
        query_vector_dim=int(len(q[0])),
        response_vector_dim=int(len(r0[0])),
        latent_dim=m.d_lat,
        embedding_dim=m.d_emb,
        query_first8=_round(q[0][:8]),
        response_first8=_round(r0[0][:8]),
        z_current_first8=_round(z0[:8]),
        z_after_next_first8=_round(z1[:8]),
        z_predicted_first8=_round(z_hat[:8]),
        prediction_error_l2=float(np.linalg.norm(z_hat - z1)),
        reconstruction_l2=float(np.linalg.norm(recon - r0[0])),
        predicted_gain=float(m.delta(q, r0, D.LADDER[1])[0]),
        true_gain=float(te["Q"][idx, D.LADDER[1]] - te["Q"][idx, D.LADDER[0]]),
        energy=float(m.energy(q, r0, D.LADDER[1])[0]),
        top_contributing_dims=[
            dict(dim=int(i), z=_round(float(z0[i])),
                 d_delta_d_z=_round(float(dz_dz[i])),
                 contribution=_round(float(contribution[i])))
            for i in top
        ],
        decode_note=("The decoder part of stage 1 reconstructs r from z; the state is "
                     "therefore not just a scalar quality estimate."),
    )


def _round(x, n=3):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_round(v, n) for v in x]
    return round(float(x), n)


def main():
    import json
    ex = build_example()
    print(json.dumps(ex, indent=2))


if __name__ == "__main__":
    main()
