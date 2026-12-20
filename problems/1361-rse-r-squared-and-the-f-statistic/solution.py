import numpy as np

def model_fit_stats(X: np.ndarray, y: np.ndarray) -> tuple:
    n, p = X.shape

    D = np.column_stack([np.ones(n), X])
    coef = np.linalg.lstsq(D, y, rcond=None)[0]

    residuals = y - D @ coef
    rss = residuals @ residuals

    if np.isclose(rss, 0, atol=1e-12):
        return 0.0, 1.0, float('inf')

    tss = np.sum((y - y.mean()) ** 2)

    rse = np.sqrt(rss / (n - p - 1))
    r2 = 1 - rss / tss
    f_stat = ((tss - rss) / p) / (rss / (n - p - 1))

    return float(rse), float(r2), float(f_stat)