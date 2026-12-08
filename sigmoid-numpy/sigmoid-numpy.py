import numpy as np


def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    arr = np.asarray(x, dtype=np.float64)

    # Numerically stable vectorized calculation to prevent exp() overflow
    result = np.empty_like(arr, dtype=np.float64)
    pos_mask = arr >= 0
    neg_mask = ~pos_mask

    result[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
    exp_pos = np.exp(arr[neg_mask])
    result[neg_mask] = exp_pos / (1.0 + exp_pos)

    if arr.ndim == 0:
        return float(result.item())
    return result