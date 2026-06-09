import numpy as np
from scipy.optimize import least_squares

from seqfit_models import (
    rotate_xy,
    make_grid,
    normalize_sta,
    ori_error_deg,
    ori_loss,
)


def single_gabor(
    X,
    Y,
    amp,
    x0,
    y0,
    sig,
    theta,
    freq,
    phase,
):
    X0 = X - x0
    Y0 = Y - y0

    Xr, Yr = rotate_xy(X0, Y0, theta)

    env = np.exp(
        -(Xr**2 + Yr**2) / (2 * sig**2)
    )

    carrier = np.cos(
        2 * np.pi * freq * Xr + phase
    )

    return amp * env * carrier


def model_eval(p, X, Y, spec):
    amp = p[0]
    baseline = p[1]
    x0 = p[2]
    y0 = p[3]

    idx = 4

    X0 = X - x0
    Y0 = Y - y0

    # ============================================================
    # Two-Gabor special model
    # ============================================================

    if spec.get("two_gabor", False):

        sig1 = np.exp(p[idx])
        theta1 = p[idx + 1]
        log_freq1 = p[idx + 2]
        phase1 = p[idx + 3]
        idx += 4

        freq1 = np.exp(log_freq1)

        g1 = single_gabor(
            X,
            Y,
            amp,
            x0,
            y0,
            sig1,
            theta1,
            freq1,
            phase1,
        )

        amp2 = p[idx]
        x02 = p[idx + 1]
        y02 = p[idx + 2]
        sig2 = np.exp(p[idx + 3])

        if spec.get("second_gabor_free_ori", False):
            theta2 = p[idx + 4]
            log_freq2 = p[idx + 5]
            phase2 = p[idx + 6]
            idx += 7
        else:
            theta2 = theta1
            log_freq2 = p[idx + 4]
            phase2 = p[idx + 5]
            idx += 6

        freq2 = np.exp(log_freq2)

        g2 = single_gabor(
            X,
            Y,
            amp2,
            x02,
            y02,
            sig2,
            theta2,
            freq2,
            phase2,
        )

        return g1 + g2 + baseline

    # ============================================================
    # Standard one-component models
    # ============================================================

    if spec["circular"]:
        sigx = sigy = np.exp(p[idx])
        idx += 1

        theta_carrier = p[idx]
        theta_env = theta_carrier
        idx += 1

    else:
        sigx = np.exp(p[idx])
        sigy = np.exp(p[idx + 1])
        idx += 2

        theta_carrier = p[idx]
        idx += 1

        if spec.get("free_env_angle", False):
            theta_env = p[idx]
            idx += 1
        else:
            theta_env = theta_carrier

    log_freq = p[idx]
    phase = p[idx + 1]
    idx += 2

    freq = np.exp(log_freq)

    Xe, Ye = rotate_xy(X0, Y0, theta_env)

    center = np.exp(
        -(Xe**2 / (2 * sigx**2) + Ye**2 / (2 * sigy**2))
    )

    envelope = center

    # -----------------------------
    # DoG surround
    # -----------------------------

    if spec.get("dog", False):

        surround_scale = np.exp(p[idx])
        surround_weight = p[idx + 1]
        idx += 2

        if spec.get("offset_surround", False):
            dx_s = p[idx]
            dy_s = p[idx + 1]
            idx += 2
        else:
            dx_s = 0.0
            dy_s = 0.0

        Xs0 = X - (x0 + dx_s)
        Ys0 = Y - (y0 + dy_s)

        Xs, Ys = rotate_xy(Xs0, Ys0, theta_env)

        sigx_s = sigx * surround_scale
        sigy_s = sigy * surround_scale

        surround = np.exp(
            -(Xs**2 / (2 * sigx_s**2) + Ys**2 / (2 * sigy_s**2))
        )

        envelope = center - surround_weight * surround

    # -----------------------------
    # Carrier
    # -----------------------------

    Xc, _ = rotate_xy(X0, Y0, theta_carrier)

    carrier = np.cos(
        2 * np.pi * freq * Xc + phase
    )

    pred = amp * envelope * carrier + baseline

    # -----------------------------
    # Additive broad Gaussian
    # -----------------------------

    if spec.get("additive_gaussian", False):

        amp_g = p[idx]
        broad_scale = np.exp(p[idx + 1])
        idx += 2

        sigx_b = sigx * broad_scale
        sigy_b = sigy * broad_scale

        broad = np.exp(
            -(Xe**2 / (2 * sigx_b**2) + Ye**2 / (2 * sigy_b**2))
        )

        pred = pred + amp_g * broad

    return pred


def extract_prediction_axis(p, spec):
    idx = 4

    if spec.get("two_gabor", False):
        theta1 = p[idx + 1]
        carrier_axis = np.rad2deg(theta1) % 180
        carrier_bar = (carrier_axis + 90) % 180
        return carrier_bar

    if spec["circular"]:
        idx += 1
        theta_carrier = p[idx]
        idx += 1

    else:
        idx += 2
        theta_carrier = p[idx]
        idx += 1

        if spec.get("free_env_angle", False):
            idx += 1

    carrier_axis = np.rad2deg(theta_carrier) % 180
    carrier_bar = (carrier_axis + 90) % 180

    return carrier_bar


def bounds_and_p0(spec, rng):
    lb = [-5, -2, -5, -5]
    ub = [5, 2, 5, 5]
    p0 = [
        rng.normal(1, 0.5),
        0,
        rng.normal(0, 1),
        rng.normal(0, 1),
    ]

    # ============================================================
    # Two-Gabor special model
    # ============================================================

    if spec.get("two_gabor", False):

        # First Gabor:
        # sig1, theta1, log_freq1, phase1
        lb += [
            np.log(0.8),
            -np.pi,
            np.log(0.01),
            -2 * np.pi,
        ]

        ub += [
            np.log(12),
            np.pi,
            np.log(0.5),
            2 * np.pi,
        ]

        p0 += [
            np.log(rng.uniform(1.5, 5)),
            rng.uniform(-np.pi, np.pi),
            np.log(rng.uniform(0.03, 0.25)),
            rng.uniform(-np.pi, np.pi),
        ]

        # Second Gabor:
        # amp2, x02, y02, sig2
        lb += [
            -5,
            -6,
            -6,
            np.log(0.8),
        ]

        ub += [
            5,
            6,
            6,
            np.log(12),
        ]

        p0 += [
            rng.normal(0, 0.5),
            rng.normal(0, 1.5),
            rng.normal(0, 1.5),
            np.log(rng.uniform(1.5, 6)),
        ]

        if spec.get("second_gabor_free_ori", False):

            lb += [
                -np.pi,
                np.log(0.01),
                -2 * np.pi,
            ]

            ub += [
                np.pi,
                np.log(0.5),
                2 * np.pi,
            ]

            p0 += [
                rng.uniform(-np.pi, np.pi),
                np.log(rng.uniform(0.03, 0.25)),
                rng.uniform(-np.pi, np.pi),
            ]

        else:
            # same orientation, own freq and phase
            lb += [
                np.log(0.01),
                -2 * np.pi,
            ]

            ub += [
                np.log(0.5),
                2 * np.pi,
            ]

            p0 += [
                np.log(rng.uniform(0.03, 0.25)),
                rng.uniform(-np.pi, np.pi),
            ]

        return np.array(lb), np.array(ub), np.array(p0)

    # ============================================================
    # Standard one-component models
    # ============================================================

    if spec["circular"]:
        lb += [np.log(0.8), -np.pi]
        ub += [np.log(12), np.pi]
        p0 += [
            np.log(rng.uniform(1.5, 5)),
            rng.uniform(-np.pi, np.pi),
        ]

    else:
        lb += [np.log(0.8), np.log(0.8), -np.pi]
        ub += [np.log(12), np.log(12), np.pi]
        p0 += [
            np.log(rng.uniform(1.5, 5)),
            np.log(rng.uniform(1.5, 5)),
            rng.uniform(-np.pi, np.pi),
        ]

        if spec.get("free_env_angle", False):
            lb += [-np.pi]
            ub += [np.pi]
            p0 += [
                rng.uniform(-np.pi, np.pi)
            ]

    # Carrier frequency and phase
    lb += [np.log(0.01), -2 * np.pi]
    ub += [np.log(0.5), 2 * np.pi]
    p0 += [
        np.log(rng.uniform(0.03, 0.25)),
        rng.uniform(-np.pi, np.pi),
    ]

    # DoG surround
    if spec.get("dog", False):

        lb += [np.log(1.05), -3]
        ub += [np.log(5.0), 3]
        p0 += [
            np.log(rng.uniform(1.2, 3.0)),
            rng.uniform(0.1, 1.5),
        ]

        if spec.get("offset_surround", False):
            lb += [-6, -6]
            ub += [6, 6]
            p0 += [
                rng.normal(0, 1.5),
                rng.normal(0, 1.5),
            ]

    # Additive Gaussian
    if spec.get("additive_gaussian", False):

        lb += [-5, np.log(1.05)]
        ub += [5, np.log(6.0)]
        p0 += [
            rng.normal(0, 0.5),
            np.log(rng.uniform(1.5, 4.0)),
        ]

    return np.array(lb), np.array(ub), np.array(p0)


def combined_residuals(p, X, Y, target, true_ori, spec, lambda_ori):
    pred = model_eval(p, X, Y, spec)

    img_resid = (pred - target).ravel()

    pred_ori = extract_prediction_axis(p, spec)
    o_loss = ori_loss(pred_ori, true_ori)

    ori_resid = np.array([
        np.sqrt(lambda_ori) * np.sqrt(o_loss)
    ])

    return np.concatenate([img_resid, ori_resid])


def fit_one_model(
    sta,
    true_ori,
    spec,
    lambda_ori=50.0,
    n_init=20,
    max_nfev=2500,
):
    H, W = sta.shape
    X, Y = make_grid(H, W)
    target = normalize_sta(sta)

    rng = np.random.default_rng()

    best = None
    best_total = np.inf

    for _ in range(n_init):
        lb, ub, p0 = bounds_and_p0(spec, rng)
        p0 = np.clip(p0, lb, ub)

        res = least_squares(
            combined_residuals,
            p0,
            bounds=(lb, ub),
            args=(X, Y, target, true_ori, spec, lambda_ori),
            max_nfev=max_nfev,
            loss="soft_l1",
        )

        pred = model_eval(res.x, X, Y, spec)
        img_rss = np.sum((pred - target) ** 2)

        pred_ori = extract_prediction_axis(res.x, spec)
        err = ori_error_deg(pred_ori, true_ori)

        total = img_rss + lambda_ori * ((err / 90.0) ** 2)

        if total < best_total:
            best_total = total
            best = {
                "params": res.x,
                "pred": pred,
                "img_rss": img_rss,
                "ori_err": err,
                "pred_ori": pred_ori,
                "total_loss": total,
            }

    ss_res = np.sum((target - best["pred"]) ** 2)
    ss_tot = np.sum((target - np.mean(target)) ** 2)

    best["R2"] = 1 - ss_res / (ss_tot + 1e-9)

    return best