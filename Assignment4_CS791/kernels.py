import numpy as np

def _sq_dist_matrix(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    aa = np.sum(a * a, axis=1).reshape(-1, 1)
    bb = np.sum(b * b, axis=1).reshape(1, -1)
    return aa + bb - 2 * np.dot(a, b.T)

def rbf_kernel(x1, x2, length_scale=1.0, sigma_f=1.0):
    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    sqdist = _sq_dist_matrix(x1 / length_scale, x2 / length_scale)
    return (sigma_f ** 2) * np.exp(-0.5 * sqdist)

def matern_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, nu=1.5):
    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    dists = np.sqrt(np.maximum(_sq_dist_matrix(x1, x2), 0.0))
    scaled = np.sqrt(3.0) * dists / length_scale
    return (sigma_f ** 2) * (1.0 + scaled) * np.exp(-scaled)

def rational_quadratic_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, alpha=1.0):
    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    sqdist = _sq_dist_matrix(x1, x2)
    return (sigma_f ** 2) * (1.0 + 0.5 * sqdist / (alpha * (length_scale ** 2))) ** (-alpha)
