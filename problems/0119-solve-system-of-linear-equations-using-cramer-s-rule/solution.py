import numpy as np

def cramers_rule(A, b):
    a = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    d = np.linalg.det(a)

    if np.isclose(d, 0):
        return -1

    n = len(b)
    ans = []

    for i in range(n):
        temp = a.copy()
        temp[:, i] = b

        di = np.linalg.det(temp)
        ans.append(di / d)

    return np.array(ans)