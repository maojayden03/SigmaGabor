import numpy as np


def ori_error_deg(pred, true):
    return np.abs((pred - true + 90) % 180 - 90)


def ori_loss(pred, true):
    err = ori_error_deg(pred, true)
    return (err / 90.0) ** 2


def normalize_sta(sta):
    sta = sta.astype(float)
    sta = sta - np.nanmean(sta)
    sta = sta / (np.nanstd(sta) + 1e-6)
    return sta


def make_grid(H, W):
    y, x = np.mgrid[0:H, 0:W]
    x = x - (W - 1) / 2
    y = y - (H - 1) / 2
    return x, y


def rotate_xy(x, y, theta):
    ct = np.cos(theta)
    st = np.sin(theta)

    xp = ct * x + st * y
    yp = -st * x + ct * y

    return xp, yp


MODEL_LADDER = [
    {
        "name": "M1_circular_gabor",
        "kind": "gabor",
        "circular": True,
        "free_env_angle": False,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M2_parallel_elliptical_gabor",
        "kind": "gabor",
        "circular": False,
        "free_env_angle": False,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M3_free_elliptical_gabor",
        "kind": "gabor",
        "circular": False,
        "free_env_angle": True,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M4_circular_dogxcos",
        "kind": "dogxcos",
        "circular": True,
        "free_env_angle": False,
        "dog": True,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M5_offset_circular_dogxcos",
        "kind": "dogxcos",
        "circular": True,
        "free_env_angle": False,
        "dog": True,
        "offset_surround": True,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M6_parallel_elliptical_dogxcos",
        "kind": "dogxcos",
        "circular": False,
        "free_env_angle": False,
        "dog": True,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": False,
    },
    {
        "name": "M7_gabor_plus_broad_gaussian",
        "kind": "gabor_plus_gaussian",
        "circular": True,
        "free_env_angle": False,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": True,
        "two_gabor": False,
    },
    {
        "name": "M8_two_circular_gabors_same_ori",
        "kind": "two_gabor",
        "circular": True,
        "free_env_angle": False,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": True,
        "second_gabor_free_ori": False,
    },
    {
        "name": "M9_two_circular_gabors_free_ori",
        "kind": "two_gabor",
        "circular": True,
        "free_env_angle": False,
        "dog": False,
        "offset_surround": False,
        "additive_gaussian": False,
        "two_gabor": True,
        "second_gabor_free_ori": True,
    },
]