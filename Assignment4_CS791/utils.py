import random
import time
import numpy as np
import torch

def seed_everything(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def _safe_cholesky(A, jitter=1e-10, max_tries=5):
    jitter_val = jitter
    for i in range(max_tries):
        try:
            return np.linalg.cholesky(A + jitter_val * np.eye(A.shape[0]))
        except np.linalg.LinAlgError:
            jitter_val *= 10
    return np.linalg.cholesky(A + jitter_val * np.eye(A.shape[0]))

def log_marginal_likelihood(x_train, y_train, kernel_func, length_scale, sigma_f, noise=1e-4):
    X = np.asarray(x_train)
    y = np.asarray(y_train).reshape(-1, 1)
    n = X.shape[0]
    K = kernel_func(X, X, length_scale=length_scale, sigma_f=sigma_f)
    K = np.asarray(K, dtype=float)
    K += (noise + 1e-12) * np.eye(n)

    try:
        L = _safe_cholesky(K)
    except np.linalg.LinAlgError:
        return -1e25

    v = np.linalg.solve(L, y)
    alpha = np.linalg.solve(L.T, v)

    log_det_K = 2.0 * np.sum(np.log(np.diag(L)))
    ll = -0.5 * float(y.T.dot(alpha)) - 0.5 * log_det_K - (n / 2.0) * np.log(2 * np.pi)
    return float(ll)

def optimize_hyperparameters(x_train, y_train, kernel_func, noise=1e-4,
                             length_scale_grid=None, sigma_f_grid=None):
    if length_scale_grid is None:
        length_scale_grid = np.logspace(-1, 1, 8)
    if sigma_f_grid is None:
        sigma_f_grid = np.logspace(-1, 1, 8)

    best_ll = -np.inf
    best_ls = None
    best_sf = None

    X = np.asarray(x_train)
    y = np.asarray(y_train).reshape(-1, 1)

    for ls in length_scale_grid:
        for sf in sigma_f_grid:
            try:
                ll = log_marginal_likelihood(X, y, kernel_func, ls, sf, noise=noise)
            except Exception:
                ll = -1e25
            if ll > best_ll:
                best_ll = ll
                best_ls = ls
                best_sf = sf

    if best_ls is None:
        best_ls, best_sf = 1.0, 1.0
    return best_ls, best_sf

def gaussian_process_predict(x_train, y_train, x_test, kernel_func, length_scale=1.0, sigma_f=1.0, noise=1e-4):
    X = np.asarray(x_train)
    y = np.asarray(y_train).reshape(-1, 1)
    Xs = np.atleast_2d(x_test)
    n = X.shape[0]
    ns = Xs.shape[0]

    K = kernel_func(X, X, length_scale=length_scale, sigma_f=sigma_f)
    K = np.asarray(K, dtype=float)
    K += (noise + 1e-12) * np.eye(n)

    Ks = kernel_func(X, Xs, length_scale=length_scale, sigma_f=sigma_f)
    Kss = kernel_func(Xs, Xs, length_scale=length_scale, sigma_f=sigma_f)

    try:
        L = _safe_cholesky(K)
        v = np.linalg.solve(L, y)
        alpha = np.linalg.solve(L.T, v)

        mu_s = Ks.T.dot(alpha)

        v2 = np.linalg.solve(L, Ks)
        cov_s = Kss - v2.T.dot(v2)

    except np.linalg.LinAlgError:
        K_inv = np.linalg.pinv(K)
        alpha = K_inv.dot(y)
        mu_s = Ks.T.dot(alpha)
        cov_s = Kss - Ks.T.dot(K_inv).dot(Ks)

    cov_s = np.asarray(cov_s, dtype=float)
    var_s = np.maximum(np.diag(cov_s).reshape(-1, 1), 1e-12)
    sigma_s = np.sqrt(var_s)

    return mu_s.reshape(-1, 1), sigma_s.reshape(-1, 1)
