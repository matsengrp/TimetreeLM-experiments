"""Weibull-dwell Semi-Markov Constant-R0 Anagenetic Speed-Heterogeneity Viral BD model.

Strictly non-Markovian (for k_weibull != 1) heterochronous viral phylodynamics model
living in the same (R_0, rho, tau) plane as constant-rate BD, generating strongly
non-neutral ranked tree shapes while possessing an exact analytical 1D congruence curve C
in (R_0, rho, tau) at fixed calendar-time dwell scale eta_dwell = 1 / q_0.

Model dynamics:
  - Two speed states s in {0, 1} with relative speeds r = (r_0, r_1), default (1.0, 6.0).
  - In state s with dwell-age a >= 0:
      birth rate            lambda_s = R_0 * gamma_0 * r_s
      serial sampling rate  psi_s    = rho * gamma_0 * r_s  (with removal)
      unsampled removal     mu_s     = (1 - rho) * gamma_0 * r_s
      total removal rate    gamma_s  = gamma_0 * r_s,  where gamma_0 = 1 / tau
      switching hazard      h_w(a)   = (k_w / eta_dwell) * (a / eta_dwell)^(k_w - 1)
  - Switching toggles s -> 1 - s and resets dwell-age a -> 0.
  - Strictly anagenetic speciation: at birth, BOTH daughters inherit the parent's current
    state s and dwell-age a, with independent conditional remaining Weibull dwell times
    t_rem = (a^k_w - eta_dwell^k_w * log(U))^(1/k_w) - a.
  - Root starts at t = 0 in s_0 ~ Uniform{0, 1}, a_0 = 0.
  - Stops immediately at the n-th sampled tip (conditioned on reaching n sampled tips).

Exact 1D congruence curve C (parameterized by c > 0 with alpha(c) = 1 + (1/c - 1)*R_0 > 0
and c * rho <= alpha(c)), holding (r_0, r_1, k_w, q_0 = 1/eta_dwell) fixed in calendar time:
    R_0'(c) = (R_0 / c) / alpha(c),
    rho'(c) = (c * rho) / alpha(c),
    tau'(c) = tau_0 / alpha(c),
    q_tilde'(c) = q_0 * tau'(c) = q_tilde_0 / alpha(c).
Equivalently, with A = lambda_0 - gamma_0 and B = lambda_0 * psi_0 invariant:
    lambda_0'(rho') = 0.5 * (A + sqrt(A^2 + 4*B / rho')),
    gamma_0'(rho')  = lambda_0'(rho') - A,
    R_0'(rho')      = lambda_0'(rho') / gamma_0'(rho'),
    tau'(rho')      = 1 / gamma_0'(rho').
"""

from __future__ import annotations

import heapq
import math
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp

# Ensure timetreelm is importable
_TIMETREELM_ROOT = Path(
    os.environ.get(
        "TIMETREELM_ROOT",
        os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
    )
)
if str(_TIMETREELM_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_TIMETREELM_ROOT / "src"))

from timetreelm.phylodynamics import (
    SimulatedTimetree,
    _prune_and_build_timetree,
    bd_prob_reach_n,
)

# Default model structural constants (fixed in calendar time)
DEFAULT_R_SPEEDS: tuple[float, float] = (1.0, 6.0)
DEFAULT_K_WEIBULL: float = 2.0
DEFAULT_Q0: float = 0.50  # eta_dwell = 2.0 calendar time units (mean dwell ~ 1.77)

# Focal base point matching Figure 2b
FOCAL_R0: float = 2.5
FOCAL_TAU: float = 5.0
FOCAL_RHO: float = 0.25

# Training prior box for dimensionless parameters (R_0, rho, q_tilde = q_0 * tau)
# Verified to strictly enclose the entire congruence curve C for rho' in [0.05, 0.65]
# (R0 in [1.52, 4.10], tau in [1.75, 10.32], q_tilde in [0.87, 5.16])
# AND the full 21x21 profile grid with tau in [1.0, 12.0] at q_0 = 0.50 (q_tilde in [0.50, 6.00]).
TRAIN_R0_BOUNDS: tuple[float, float] = (1.05, 5.0)
TRAIN_RHO_BOUNDS: tuple[float, float] = (0.02, 0.90)
TRAIN_QTILDE_BOUNDS: tuple[float, float] = (0.30, 7.50)


def congruent_point_from_c(
    c: float,
    r0_base: float = FOCAL_R0,
    tau_base: float = FOCAL_TAU,
    rho_base: float = FOCAL_RHO,
    q0: float = DEFAULT_Q0,
) -> tuple[float, float, float, float]:
    """Return (R_0', tau', rho', q_tilde') along exact congruence curve C for parameter c > 0."""
    if c <= 0.0:
        raise ValueError(f"c must be positive, got {c}")
    alpha = 1.0 + (1.0 / c - 1.0) * r0_base
    if alpha <= 0.0:
        raise ValueError(f"Invalid c={c}: alpha(c)={alpha} <= 0")
    rho_p = (c * rho_base) / alpha
    if rho_p > 1.0 + 1e-12:
        raise ValueError(f"Invalid c={c}: rho'(c)={rho_p} > 1")
    r0_p = (r0_base / c) / alpha
    tau_p = tau_base / alpha
    qtilde_p = q0 * tau_p
    return r0_p, tau_p, rho_p, qtilde_p


def congruent_point_from_rho(
    rho_p: float,
    r0_base: float = FOCAL_R0,
    tau_base: float = FOCAL_TAU,
    rho_base: float = FOCAL_RHO,
    q0: float = DEFAULT_Q0,
) -> tuple[float, float, float, float]:
    """Return (R_0', tau', rho', q_tilde') along exact congruence curve C for target rho' in (0, 1]."""
    if not (0.0 < rho_p <= 1.0):
        raise ValueError(f"rho_p must be in (0, 1], got {rho_p}")
    gam_base = 1.0 / tau_base
    lam_base = r0_base * gam_base
    psi_base = rho_base * gam_base
    A = lam_base - gam_base
    B = lam_base * psi_base
    lam_p = 0.5 * (A + math.sqrt(A * A + 4.0 * B / rho_p))
    gam_p = lam_p - A
    r0_p = lam_p / gam_p
    tau_p = 1.0 / gam_p
    qtilde_p = q0 * tau_p
    return r0_p, tau_p, rho_p, qtilde_p


def congruence_tangent_3d(
    r0_base: float = FOCAL_R0,
    tau_base: float = FOCAL_TAU,
    rho_base: float = FOCAL_RHO,
) -> np.ndarray:
    """Exact analytical tangent d(R_0, tau, rho)/drho at (r0_base, tau_base, rho_base)."""
    eps = 1e-6
    p_plus = np.array(congruent_point_from_rho(rho_base + eps, r0_base, tau_base, rho_base)[:3])
    p_minus = np.array(congruent_point_from_rho(rho_base - eps, r0_base, tau_base, rho_base)[:3])
    return (p_plus - p_minus) / (2.0 * eps)


def simulate_weibull_speed_bd(
    r0: float,
    infectious_period: float,
    sampling_proba: float,
    q_switch: float,
    n_tips: int,
    *,
    r_speeds: tuple[float, float] = DEFAULT_R_SPEEDS,
    k_weibull: float = DEFAULT_K_WEIBULL,
    max_trials: int = 500,
    max_events: int = 500_000,
    rng: np.random.Generator | None = None,
) -> SimulatedTimetree:
    """Exact event-queue simulator for Weibull-dwell Semi-Markov Speed-Heterogeneity Viral BD.

    Args:
        r0: Basic reproduction number R_0 = lambda_s / gamma_s (constant across states).
        infectious_period: Base infectious period tau = 1 / gamma_0.
        sampling_proba: Sampling probability upon removal rho = psi_s / gamma_s.
        q_switch: Calendar-time inverse Weibull dwell scale q_0 = 1 / eta_dwell (> 0).
            At unit timescale tau = 1, q_switch equals dimensionless q_tilde = q_0 * tau.
        n_tips: Number of serially sampled tips at which simulation stops immediately.
        r_speeds: Pair of positive relative speed multipliers (r_0, r_1).
        k_weibull: Weibull dwell shape parameter (k=1 is Markovian; k=2 is Semi-Markov).
        max_trials: Maximum independent restart attempts to reach n_tips sampled tips.
        max_events: Safety cap on total events per trial.
        rng: NumPy random Generator.

    Returns:
        SimulatedTimetree conditioned on reaching n_tips sampled tips.
    """
    if r0 <= 0.0 or infectious_period <= 0.0 or q_switch <= 0.0:
        raise ValueError("r0, infectious_period, and q_switch must be positive")
    if not (0.0 < sampling_proba <= 1.0):
        raise ValueError(f"sampling_proba must be in (0, 1], got {sampling_proba}")
    if k_weibull <= 0.0:
        raise ValueError(f"k_weibull must be positive, got {k_weibull}")
    if n_tips < 2:
        raise ValueError(f"n_tips must be >= 2, got {n_tips}")
    if rng is None:
        rng = np.random.default_rng()

    gamma0 = 1.0 / infectious_period
    bd_rate0 = (r0 + 1.0) * gamma0 * r_speeds[0]
    bd_rate1 = (r0 + 1.0) * gamma0 * r_speeds[1]
    inv_bd_rates = (1.0 / bd_rate0, 1.0 / bd_rate1)
    p_trans = r0 / (r0 + 1.0)

    eta = 1.0 / q_switch
    eta_k = eta**k_weibull
    inv_k = 1.0 / k_weibull
    is_markov = abs(k_weibull - 1.0) < 1e-12
    is_k2 = abs(k_weibull - 2.0) < 1e-12

    heappush = heapq.heappush
    heappop = heapq.heappop
    _random = rng.random
    _log = math.log
    _sqrt = math.sqrt

    for trial in range(1, max_trials + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        stop_time = [0.0]
        sampled = [False]

        # Root starts at t = 0 in s_0 ~ Uniform{0, 1}, dwell-age a_0 = 0
        s0 = 0 if _random() < 0.5 else 1
        state = [s0]
        dwell_start = [0.0]

        # Schedule root's first event: min(t_sw, t_bd)
        u_sw = 1.0 - _random()
        e_sw = -_log(u_sw)
        if is_markov:
            t_sw = eta * e_sw
        elif is_k2:
            t_sw = eta * _sqrt(e_sw)
        else:
            t_sw = eta * (e_sw**inv_k)
        u_bd = 1.0 - _random()
        t_bd = -_log(u_bd) * inv_bd_rates[s0]

        heap: list[tuple[float, int, int]] = []
        if t_sw < t_bd:
            heappush(heap, (t_sw, 0, 0))
        else:
            heappush(heap, (t_bd, 1, 0))

        n_sampled = 0
        t = 0.0
        n_ev = 0

        while heap and n_sampled < n_tips and n_ev < max_events:
            t, ev_type, u = heappop(heap)
            n_ev += 1

            if ev_type == 0:
                # Anagenetic speed switch: s -> 1 - s, reset dwell-age a -> 0
                new_s = 1 - state[u]
                state[u] = new_s
                dwell_start[u] = t

                e_sw = -_log(1.0 - _random())
                if is_markov:
                    t_sw = t + eta * e_sw
                elif is_k2:
                    t_sw = t + eta * _sqrt(e_sw)
                else:
                    t_sw = t + eta * (e_sw**inv_k)
                t_bd = t - _log(1.0 - _random()) * inv_bd_rates[new_s]
                if t_sw < t_bd:
                    heappush(heap, (t_sw, 0, u))
                else:
                    heappush(heap, (t_bd, 1, u))
            else:
                # BD event (birth or removal)
                stop_time[u] = t
                if _random() < p_trans:
                    # Strictly anagenetic speciation: both daughters inherit (s, dwell_start)
                    su = state[u]
                    ds_u = dwell_start[u]
                    age = t - ds_u
                    if is_markov:
                        age_k = age
                    elif is_k2:
                        age_k = age * age
                    else:
                        age_k = age**k_weibull
                    inv_r = inv_bd_rates[su]

                    c1 = len(parent)
                    c2 = c1 + 1
                    parent.append(u)
                    parent.append(u)
                    left.append(-1)
                    left.append(-1)
                    right.append(-1)
                    right.append(-1)
                    stop_time.append(t)
                    stop_time.append(t)
                    sampled.append(False)
                    sampled.append(False)
                    state.append(su)
                    state.append(su)
                    dwell_start.append(ds_u)
                    dwell_start.append(ds_u)
                    left[u] = c1
                    right[u] = c2

                    # Daughter 1 independent competing risks from (su, age)
                    e_sw1 = -_log(1.0 - _random())
                    if is_markov:
                        t_sw1 = t + eta * e_sw1
                    elif is_k2:
                        t_sw1 = ds_u + _sqrt(age_k + eta_k * e_sw1)
                    else:
                        t_sw1 = ds_u + ((age_k + eta_k * e_sw1) ** inv_k)
                    t_bd1 = t - _log(1.0 - _random()) * inv_r
                    if t_sw1 < t_bd1:
                        heappush(heap, (t_sw1, 0, c1))
                    else:
                        heappush(heap, (t_bd1, 1, c1))

                    # Daughter 2 independent competing risks from (su, age)
                    e_sw2 = -_log(1.0 - _random())
                    if is_markov:
                        t_sw2 = t + eta * e_sw2
                    elif is_k2:
                        t_sw2 = ds_u + _sqrt(age_k + eta_k * e_sw2)
                    else:
                        t_sw2 = ds_u + ((age_k + eta_k * e_sw2) ** inv_k)
                    t_bd2 = t - _log(1.0 - _random()) * inv_r
                    if t_sw2 < t_bd2:
                        heappush(heap, (t_sw2, 0, c2))
                    else:
                        heappush(heap, (t_bd2, 1, c2))
                else:
                    # Removal (sampled with probability sampling_proba)
                    if _random() < sampling_proba:
                        sampled[u] = True
                        n_sampled += 1

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, stop_time, sampled, n_tips, t, trial
            )

    raise RuntimeError(
        f"Weibull speed-BD failed to reach {n_tips} sampled tips after {max_trials} trials "
        f"(r0={r0}, tau={infectious_period}, rho={sampling_proba}, q={q_switch}, k={k_weibull})"
    )


def markov_speed_bd_unlabeled_log_density(
    sim_tree: SimulatedTimetree,
    *,
    r0: float,
    infectious_period: float,
    sampling_proba: float,
    q_switch: float,
    r_speeds: tuple[float, float] = DEFAULT_R_SPEEDS,
    condition_on_n: bool = True,
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> float:
    """Exact 2-state DOP853 ODE log-density for the k_weibull = 1.0 Markovian special case.

    Integrates the backward-in-time extinction probabilities (p0_0, p0_1) and branch
    likelihoods (D_0, D_1) via DOP853 with per-node log-rescaling. Used for Unit Test 1
    (verifying exact congruence invariance to <= 1e-12 and exact parity with Stadler BD
    when r_speeds = (1.0, 1.0)).
    """
    n_tips = sim_tree.n_tips
    n_nodes = 2 * n_tips - 1
    times = np.asarray(sim_tree.event_times, dtype=np.float64)
    t_end = float(times[-1])
    u_times = t_end - times  # backward time from last tip (u = 0 at t_end, u = t_end at origin)

    # Reconstruct children list from EventSequence + last_parent
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for step in range(1, sim_tree.seq.m):
        p = sim_tree.seq.parents[step - 1]
        children[p].append(step)
    children[sim_tree.last_parent].append(n_nodes - 1)

    gam0 = 1.0 / infectious_period
    r0_s, r1_s = float(r_speeds[0]), float(r_speeds[1])
    lam = np.array([r0 * gam0 * r0_s, r0 * gam0 * r1_s], dtype=np.float64)
    gam = np.array([gam0 * r0_s, gam0 * r1_s], dtype=np.float64)
    psi = sampling_proba * gam
    mu = (1.0 - sampling_proba) * gam
    tot = lam + gam
    q = float(q_switch)

    # First integrate p0(u) on [0, t_end] once with dense output!
    def rhs_p0(_u: float, y: np.ndarray) -> np.ndarray:
        p0, p1 = y[0], y[1]
        dp0 = mu[0] - (tot[0] + q) * p0 + lam[0] * p0 * p0 + q * p1
        dp1 = mu[1] - (tot[1] + q) * p1 + lam[1] * p1 * p1 + q * p0
        return np.array([dp0, dp1], dtype=np.float64)

    sol_p0 = solve_ivp(
        rhs_p0,
        (0.0, t_end),
        np.array([1.0, 1.0], dtype=np.float64),
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not sol_p0.success:
        raise RuntimeError(f"DOP853 p0 integration failed: {sol_p0.message}")
    p0_fn = sol_p0.sol

    def propagate_branch(d_init: np.ndarray, u_start: float, u_end: float) -> np.ndarray:
        if u_end <= u_start:
            return d_init.copy()

        def rhs_d(u: float, y: np.ndarray) -> np.ndarray:
            p_u = p0_fn(u)
            d0, d1 = y[0], y[1]
            dd0 = (-(tot[0] + q) + 2.0 * lam[0] * p_u[0]) * d0 + q * d1
            dd1 = (-(tot[1] + q) + 2.0 * lam[1] * p_u[1]) * d1 + q * d0
            return np.array([dd0, dd1], dtype=np.float64)

        sol = solve_ivp(
            rhs_d,
            (u_start, u_end),
            d_init,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"DOP853 branch integration failed: {sol.message}")
        return sol.y[:, -1]

    # Post-order traversal (ranks are in strictly increasing forward time, so reverse order is post-order!)
    d_node: list[np.ndarray] = [np.zeros(2, dtype=np.float64) for _ in range(n_nodes)]
    log_scale = 0.0

    for v in range(n_nodes - 1, -1, -1):
        ch = children[v]
        if not ch:
            # Sampled tip at u_times[v]
            d_v = psi.copy()
        else:
            c1, c2 = ch[0], ch[1]
            d1 = propagate_branch(d_node[c1], u_times[c1], u_times[v])
            d2 = propagate_branch(d_node[c2], u_times[c2], u_times[v])
            # Factor of 2 per internal branching node for unlabeled ranked tree orientation
            d_v = 2.0 * lam * d1 * d2

        s = float(np.max(np.abs(d_v)))
        if s <= 0.0 or not math.isfinite(s):
            return float("-inf")
        d_node[v] = d_v / s
        log_scale += math.log(s)

    # Propagate along root stem from MRCA (u_times[0]) to origin (u = t_end)
    d_origin = propagate_branch(d_node[0], u_times[0], t_end)
    root_val = 0.5 * (float(d_origin[0]) + float(d_origin[1]))
    if root_val <= 0.0 or not math.isfinite(root_val):
        return float("-inf")
    log_p = log_scale + math.log(root_val)

    if condition_on_n:
        # Exact probability of reaching n_tips samples depends only on (R_0, rho)!
        p_reach = bd_prob_reach_n(r0, sampling_proba, n_tips)
        log_p -= math.log(p_reach)
    return log_p


def tree_summary_stats(sim_tree: SimulatedTimetree) -> dict[str, float]:
    """Compute exact heterochronous tree-shape and timing summary statistics."""
    times = sim_tree.event_times
    n_tips = sim_tree.n_tips
    n_nodes = 2 * n_tips - 1

    # Tip times: nodes where events[step-1] == -1 plus the forced final leaf
    tip_times = [float(times[-1])]
    for idx, ev in enumerate(sim_tree.seq.events):
        if ev == -1:
            tip_times.append(float(times[idx + 1]))
    tip_ages = float(times[-1]) - np.asarray(tip_times, dtype=np.float64)

    # Exact binary tree children (parent < child in rank order)
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for step in range(1, sim_tree.seq.m):
        children[sim_tree.seq.parents[step - 1]].append(step)
    children[sim_tree.last_parent].append(n_nodes - 1)

    # Exact post-order clade sizes, Colless index, and cherry fraction
    clade_tips = [0] * n_nodes
    colless_sum = 0
    n_cherries = 0
    for v in range(n_nodes - 1, -1, -1):
        ch = children[v]
        if not ch:
            clade_tips[v] = 1
        else:
            s1 = clade_tips[ch[0]]
            s2 = clade_tips[ch[1]]
            clade_tips[v] = s1 + s2
            colless_sum += abs(s1 - s2)
            if s1 == 1 and s2 == 1:
                n_cherries += 1

    c_norm = (
        float(2.0 * colless_sum) / float((n_tips - 1) * (n_tips - 2))
        if n_tips > 2
        else 0.0
    )

    return {
        "tree_height": float(times[-1]),
        "root_stem": float(times[0]),
        "mean_waiting_time": float(np.mean(sim_tree.waiting_times)),
        "mean_tip_age": float(np.mean(tip_ages)),
        "colless_norm": c_norm,
        "cherry_frac": float(n_cherries) / float(n_tips),
    }


def check_prior_box_coverage(
    r0_base: float = FOCAL_R0,
    tau_base: float = FOCAL_TAU,
    rho_base: float = FOCAL_RHO,
    q0: float = DEFAULT_Q0,
    rho_curve_range: tuple[float, float] = (0.05, 0.65),
    r0_grid_range: tuple[float, float] = (1.20, 4.60),
    tau_grid_range: tuple[float, float] = (1.0, 12.0),
    train_r0: tuple[float, float] = TRAIN_R0_BOUNDS,
    train_rho: tuple[float, float] = TRAIN_RHO_BOUNDS,
    train_qtilde: tuple[float, float] = TRAIN_QTILDE_BOUNDS,
) -> dict[str, object]:
    """Analytically verify that the training prior box encloses C AND the 2D profile grid."""
    rho_pts = np.linspace(rho_curve_range[0], rho_curve_range[1], 200)
    curve = np.array(
        [congruent_point_from_rho(float(rp), r0_base, tau_base, rho_base, q0) for rp in rho_pts]
    )
    c_r0_min, c_r0_max = float(curve[:, 0].min()), float(curve[:, 0].max())
    c_tau_min, c_tau_max = float(curve[:, 1].min()), float(curve[:, 1].max())
    c_rho_min, c_rho_max = float(curve[:, 2].min()), float(curve[:, 2].max())
    c_qt_min, c_qt_max = float(curve[:, 3].min()), float(curve[:, 3].max())

    grid_qt_min = q0 * tau_grid_range[0]
    grid_qt_max = q0 * tau_grid_range[1]

    curve_inside = (
        train_r0[0] < c_r0_min
        and c_r0_max < train_r0[1]
        and train_rho[0] < c_rho_min
        and c_rho_max < train_rho[1]
        and train_qtilde[0] < c_qt_min
        and c_qt_max < train_qtilde[1]
        and tau_grid_range[0] < c_tau_min
        and c_tau_max < tau_grid_range[1]
    )
    grid_inside = (
        train_r0[0] < r0_grid_range[0]
        and r0_grid_range[1] < train_r0[1]
        and train_rho[0] < rho_curve_range[0]
        and rho_curve_range[1] < train_rho[1]
        and train_qtilde[0] < grid_qt_min
        and grid_qt_max < train_qtilde[1]
    )

    return {
        "train_box": {"R0": list(train_r0), "rho": list(train_rho), "q_tilde": list(train_qtilde)},
        "curve_ranges": {
            "R0": [c_r0_min, c_r0_max],
            "tau": [c_tau_min, c_tau_max],
            "rho": [c_rho_min, c_rho_max],
            "q_tilde": [c_qt_min, c_qt_max],
        },
        "profile_grid_ranges": {
            "R0": list(r0_grid_range),
            "rho": list(rho_curve_range),
            "tau": list(tau_grid_range),
            "q_tilde": [grid_qt_min, grid_qt_max],
        },
        "curve_strictly_inside_train_box_and_tau_grid": bool(curve_inside),
        "profile_grid_strictly_inside_train_box": bool(grid_inside),
    }
