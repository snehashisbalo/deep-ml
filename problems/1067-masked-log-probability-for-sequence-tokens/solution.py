import numpy as np

def masked_avg_logprob(logits, labels, selection_mask):
    if np.sum(selection_mask) == 0:
        return 0.0
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = logits - np.log(
        np.sum(np.exp(logits), axis=-1, keepdims=True)
    )

    selected = np.take_along_axis(
        log_probs, labels[..., None], axis=-1
    ).squeeze(-1)

    return float(np.sum(selected * selection_mask) / np.sum(selection_mask))