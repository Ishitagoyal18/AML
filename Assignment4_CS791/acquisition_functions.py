import numpy as np
from scipy.stats import norm

def expected_improvement(mu, sigma, f_best, xi=0.01):
    mu = np.asarray(mu).reshape(-1)
    sigma = np.asarray(sigma).reshape(-1)
    f_best = float(f_best)
    improvement = mu - f_best - xi
    ei = np.zeros_like(mu)
    mask = sigma > 0
    z = np.zeros_like(mu)
    z[mask] = improvement[mask] / sigma[mask]
    ei[mask] = improvement[mask] * norm.cdf(z[mask]) + sigma[mask] * norm.pdf(z[mask])
    ei = ei.reshape(-1, 1)
    return ei

def probability_of_improvement(mu, sigma, f_best, xi=0.01):
    mu = np.asarray(mu).reshape(-1)
    sigma = np.asarray(sigma).reshape(-1)
    f_best = float(f_best)
    pi = np.zeros_like(mu)
    mask = sigma > 0
    z = np.zeros_like(mu)
    z[mask] = (mu[mask] - f_best - xi) / sigma[mask]
    pi[mask] = norm.cdf(z[mask])
    pi = pi.reshape(-1, 1)
    return pi
