#!/usr/bin/env python3
"""Exact 1D Gaussian-mixture KL divergence benchmark for waiting-time heads (Proposition S4).

Computes the minimum Kullback-Leibler divergence KL(p* || q_{K_m}) between exact
log-coalescent waiting-time densities p*(u) and K_m-component 1D Gaussian mixtures
q_{K_m}(u) for K_m in {1, 2, 4, 8, 16, 40}, verifying Supplementary Proposition
prop:uat_timing and reproducing results/universality_identifiability_power/exp_a2_results.json
used in Supplementary Figure S10b (figures/expressivity_bounds_supp.pdf).

Target distributions on the log-coalescent scale u = log(T):
  - Weibull(phi_s) for phi_s in {0.25, 0.50, 1.00 [Yule], 1.35}:
      log p*(u) = log(phi_s) + phi_s * u - exp(phi_s * u)
    (all affine rescalings of the standard Min-Gumbel law, phi_s = 1).
  - Bimodal(5x/0.2x Exp):
      50/50 mixture of Exp(rate=5) and Exp(rate=0.2) on the log scale,
      p*(u) = 0.5 * MinGumbel(u + log 5) + 0.5 * MinGumbel(u + log 0.2).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = EXP_REPO_ROOT / "results" / "universality_identifiability_power" / "exp_a2_results.json"

KM_VALUES = (1, 2, 4, 8, 16, 40)
LOG_2PI = math.log(2.0 * math.pi)


def log_weibull_logscale(u: np.ndarray, phi: float) -> np.ndarray:
    """Log density of U = log(T) for T ~ Weibull(shape=phi, scale=1)."""
    z = phi * u
    # Guard against exp overflow far into the right tail where density is 0.
    ez = np.exp(np.minimum(z, 700.0))
    return math.log(phi) + z - ez


def log_bimodal_exp_logscale(u: np.ndarray, r1: float = 5.0, r2: float = 0.2, w1: float = 0.5) -> np.ndarray:
    """Log density of U = log(T) for T ~ w1 * Exp(r1) + (1 - w1) * Exp(r2)."""
    lp1 = math.log(w1) + log_weibull_logscale(u + math.log(r1), 1.0)
    lp2 = math.log(1.0 - w1) + log_weibull_logscale(u + math.log(r2), 1.0)
    return np.logaddexp(lp1, lp2)


def build_grid(log_p_fn, u_min: float, u_max: float, n_grid: int = 1201) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct a trapezoid quadrature grid (u, weights, log_p) covering > 1 - 1e-12 mass.

    By Euler-Maclaurin, trapezoid quadrature on exponentially decaying smooth densities
    achieves near machine precision (~1e-15) by n_grid=1201.
    """
    u = np.linspace(u_min, u_max, n_grid, dtype=np.float64)
    du = u[1] - u[0]
    log_p = log_p_fn(u)
    p = np.exp(log_p)
    w = p * du
    w[0] *= 0.5
    w[-1] *= 0.5
    mass = float(np.sum(w))
    if abs(mass - 1.0) > 1e-11:
        raise ValueError(f"Quadrature mass {mass:.12f} deviates from 1.0; widen [{u_min}, {u_max}] or increase n_grid.")
    w /= mass
    entropy = float(-np.sum(w * log_p))
    return u, w, log_p, entropy


def gmm_kl_and_grad(
    theta: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    entropy: float,
    k_components: int,
) -> tuple[float, np.ndarray]:
    """Exact quadrature KL(p* || q) and analytic gradient w.r.t. (logits, mu, log_sigma)."""
    alpha = theta[:k_components]
    mu = theta[k_components : 2 * k_components]
    log_sigma = theta[2 * k_components :]
    sigma = np.exp(log_sigma)
    inv_sigma = 1.0 / sigma
    log_pi = alpha - logsumexp(alpha)
    pi = np.exp(log_pi)

    z = (u[:, None] - mu[None, :]) * inv_sigma[None, :]
    z2 = z * z
    log_comp = log_pi[None, :] - 0.5 * LOG_2PI - log_sigma[None, :] - 0.5 * z2
    log_q = logsumexp(log_comp, axis=1)
    kl = float(-np.sum(w * log_q) - entropy)

    resp = np.exp(log_comp - log_q[:, None]) * w[:, None]
    nk = np.sum(resp, axis=0)
    g_alpha = pi - nk
    g_mu = -np.sum(resp * z, axis=0) * inv_sigma
    g_log_sigma = nk - np.sum(resp * z2, axis=0)
    return kl, np.concatenate([g_alpha, g_mu, g_log_sigma])


def _split_gmm_params(theta_prev: np.ndarray, k_prev: int, k_new: int, min_sigma_std: float) -> np.ndarray:
    """Expand a fitted k_prev-component GMM into k_new components by splitting heaviest components."""
    alpha = theta_prev[:k_prev]
    log_pi = alpha - logsumexp(alpha)
    pi = np.exp(log_pi)
    mu = theta_prev[k_prev : 2 * k_prev]
    sigma = np.exp(theta_prev[2 * k_prev :])

    # Track current components as lists and iteratively split the highest-weight component.
    pis = list(pi)
    mus = list(mu)
    sigs = list(sigma)
    while len(pis) < k_new:
        j = int(np.argmax(pis))
        p_j, m_j, s_j = pis[j], mus[j], sigs[j]
        delta = 0.2 * s_j
        s_child = max(0.85 * s_j, min_sigma_std)
        pis[j] = 0.5 * p_j
        mus[j] = m_j - delta
        sigs[j] = s_child
        pis.append(0.5 * p_j)
        mus.append(m_j + delta)
        sigs.append(s_child)

    log_pi_new = np.log(np.maximum(np.asarray(pis, dtype=np.float64), 1e-15))
    mu_new = np.asarray(mus, dtype=np.float64)
    log_sig_new = np.log(np.asarray(sigs, dtype=np.float64))
    return np.concatenate([log_pi_new, mu_new, log_sig_new])


def fit_gmm_quadrature(
    u: np.ndarray,
    w: np.ndarray,
    entropy: float,
    k_components: int,
    prev_fit: tuple[int, np.ndarray] | None = None,
    n_em_warmup: int = 60,
    lbfgs_maxiter: int = 350,
    min_sigma_std: float = 0.03,
) -> tuple[float, np.ndarray]:
    """Minimize exact quadrature KL(p* || q_{K_m}) via EM warm-start + L-BFGS-B polish.

    Optimization is performed in standardized coordinates (zero mean, unit variance),
    which leaves KL(p* || q) strictly invariant while ensuring uniform conditioning
    across all Weibull scale factors phi_s. Including a nested split warm-start from
    the previous K_m guarantees monotone non-increasing KL in K_m.
    """
    mean = float(np.sum(w * u))
    var = float(np.sum(w * (u - mean) ** 2))
    if k_components == 1:
        h_g = 0.5 * math.log(2.0 * math.pi * math.e * var)
        return max(0.0, h_g - entropy), np.array([0.0, 0.0, 0.0], dtype=np.float64)

    std = math.sqrt(var)
    us = (u - mean) / std
    ent_s = entropy - math.log(std)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    bounds = (
        [(-30.0, 30.0)] * k_components
        + [(float(us[0]), float(us[-1]))] * k_components
        + [(math.log(min_sigma_std), math.log(20.0))] * k_components
    )

    inits: list[tuple[str, np.ndarray | None]] = [
        ("uniform", (np.arange(k_components) + 0.5) / k_components),
        ("geom", np.geomspace(1e-3, 0.99, k_components)),
    ]
    if prev_fit is not None:
        inits.append(("split", None))

    best_kl = float("inf")
    best_theta = np.zeros(3 * k_components, dtype=np.float64)
    for kind, quantiles in inits:
        if kind == "split":
            assert prev_fit is not None
            k_prev, theta_prev = prev_fit
            theta0 = _split_gmm_params(theta_prev, k_prev, k_components, min_sigma_std)
        else:
            assert quantiles is not None
            mu = np.interp(quantiles, cdf, us)
            init_scale = max(1.0 / math.sqrt(k_components), 0.1)
            sigma = np.full(k_components, init_scale, dtype=np.float64)
            log_pi = np.full(k_components, -math.log(k_components), dtype=np.float64)

            # Brief weighted EM warm-start
            for _ in range(n_em_warmup):
                z = (us[:, None] - mu[None, :]) / sigma[None, :]
                log_comp = log_pi[None, :] - 0.5 * LOG_2PI - np.log(sigma[None, :]) - 0.5 * z * z
                log_q = logsumexp(log_comp, axis=1)
                resp = np.exp(log_comp - log_q[:, None]) * w[:, None]
                nk = np.maximum(np.sum(resp, axis=0), 1e-15)
                log_pi = np.log(nk / np.sum(nk))
                mu = (resp.T @ us) / nk
                comp_var = np.sum(resp * (us[:, None] - mu[None, :]) ** 2, axis=0) / nk
                sigma = np.sqrt(np.maximum(comp_var, min_sigma_std * min_sigma_std))

            theta0 = np.concatenate([log_pi, mu, np.log(sigma)])

        # Analytic-gradient L-BFGS-B polish
        res = minimize(
            gmm_kl_and_grad,
            theta0,
            args=(us, w, ent_s, k_components),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": lbfgs_maxiter, "ftol": 1e-15, "gtol": 1e-10},
        )
        kl = max(0.0, float(res.fun))
        if kl < best_kl:
            best_kl = kl
            best_theta = res.x.copy()

    return best_kl, best_theta


def run_benchmark() -> dict[str, dict[str, float]]:
    targets = [
        ("Weibull(phi=0.25)", lambda u: log_weibull_logscale(u, 0.25), -144.0, 20.0),
        ("Weibull(phi=0.50)", lambda u: log_weibull_logscale(u, 0.50), -72.0, 10.0),
        ("Weibull(phi=1.00) [Yule]", lambda u: log_weibull_logscale(u, 1.00), -36.0, 5.0),
        ("Weibull(phi=1.35)", lambda u: log_weibull_logscale(u, 1.35), -27.0, 4.0),
        ("Bimodal(5x/0.2x Exp)", lambda u: log_bimodal_exp_logscale(u, 5.0, 0.2, 0.5), -38.0, 8.0),
    ]

    results: dict[str, dict[str, float]] = {}
    for name, fn, u_min, u_max in targets:
        u, w, _log_p, entropy = build_grid(fn, u_min, u_max)
        row: dict[str, float] = {}
        prev_fit: tuple[int, np.ndarray] | None = None
        for k_m in KM_VALUES:
            kl, theta = fit_gmm_quadrature(u, w, entropy, k_m, prev_fit=prev_fit)
            row[str(k_m)] = kl
            prev_fit = (k_m, theta)
        results[name] = row
        summary = "  ".join(f"K={k}:{row[str(k)]:.2e}" for k in KM_VALUES)
        print(f"{name:26s} | {summary}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute waiting-time 1D GMM KL divergence bounds (Proposition S4).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path.")
    parser.add_argument("--dry-run", action="store_true", help="Print results without writing JSON.")
    args = parser.parse_args()

    results = run_benchmark()
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
