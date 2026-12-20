import math
import numpy as np

def ols_inference(X: np.ndarray, y: np.ndarray) -> tuple:
    n, p = X.shape

    D = np.column_stack([np.ones(n), X])

    coef = np.linalg.lstsq(D, y, rcond=None)[0]

    residuals = y - D @ coef
    rss = residuals @ residuals

    sigma2 = rss / (n - p - 1)

    cov = sigma2 * np.linalg.inv(D.T @ D)

    se = np.sqrt(np.diag(cov))

    t = coef / se

    p_values = np.array([
        2 * (1 - 0.5 * (1 + math.erf(abs(x) / math.sqrt(2))))
        for x in t
    ])

    return coef, se, t, p_values