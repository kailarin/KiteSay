"""Calibrate vowel-presence evidence with matched omissions and insertions."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from phone_probe import SYMBOLS, VOWELS


def link_features(left, right, left_hits, right_hits, probabilities, result):
    longer, shorter, hits, sign = (left, right, left_hits, 1) if len(left) > len(right) else (
        right, left, right_hits, -1)
    width = len(longer)-len(shorter)
    if width not in (1, 2) or len(hits) != len(longer):
        return None
    # Repeated portions do not determine a unique acoustic location.
    indices = [i for i in range(len(shorter)+1) if longer[:i]+longer[i+width:] == shorter
               and longer[i:i+width] == "je"[-width:]]
    if len(indices) != 1:
        return None
    i = indices[0]
    if not 0 < i < len(shorter):
        return None
    if width == 2 and longer[i-1] not in VOWELS:
        return None
    def center(k):
        return round(float(np.mean(hits[k])))
    a, b = center(i-1), center(i+width)
    c = center(i+width-1)
    values = probabilities[:, SYMBOLS.index("e")]
    inside = values[max(a+1, c-2):min(b, c+3)]
    return dict(sign=sign, width=width, position=i,
                values=[float(np.clip(sign*result["forward_gap"]/8, -3, 3)),
                        float(np.clip(sign*result["best_gap"]/8, -3, 3)),
                        float(values[c]), float(inside.max()), float(inside.mean()),
                        min(b-a, 10)/10, min(b-c, 6)/6, min(c-a, 6)/6,
                        float(probabilities[a+1:b, SYMBOLS.index("j")].max())])


def fit(rows):
    x = np.array([r["values"] + [1.] for r in rows])
    y = np.array([r["sign"] for r in rows])
    if min(sum(y == 1), sum(y == -1)) < 40:
        raise ValueError("too few positive or negative examples")
    weights = np.where(y == 1, .5 / sum(y == 1), .5 / sum(y == -1))
    def loss(w):
        z = -y * (x @ w)
        return (weights @ np.logaddexp(0, z) + .0005 * (w[:-1] @ w[:-1]),
                x.T @ (-y * weights * expit(z)) + .001 * np.r_[w[:-1], 0.])
    solution = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not solution.success or not np.isfinite(solution.fun):
        raise ValueError(solution.message)
    return solution.x.tolist()


def refine(result, evidence, calibration):
    if not calibration or not evidence or "reason" in result:
        return
    score = float(expit(np.dot(evidence["values"]+[1.], calibration[str(evidence["width"])])))
    result["link_support"] = round(score, 5)
    present, absent = ("reference", "alternative") if evidence["sign"] == 1 else ("alternative", "reference")
    # Retain strong decisions only if the calibrated model does not contradict them.
    if (result["verdict"] == absent and score > .5) or (result["verdict"] == present and score < .5):
        result.update(verdict="uncertain", reason="ambiguous_link")
    elif result["verdict"] == "uncertain" and score >= .97 and evidence["values"][2] >= .90:
        if min(evidence["values"][:2]) <= -.5:
            return
        result.update(verdict=present, method="calibrated_link")


def load_calibration(path, checkpoint, manifest=None):
    import json
    from train import digest

    data = json.loads(path.read_text())
    if (checkpoint is None or data["checkpoint"] != digest(checkpoint)
            or (manifest and data["manifest"] != digest(manifest)) or data["version"] != 1):
        raise ValueError("incompatible vowel calibration")
    for width in ("1", "2"):
        weights = np.asarray(data["weights"][width], dtype=float)
        if weights.shape != (10,) or not np.isfinite(weights).all():
            raise ValueError("invalid calibration weights")
    return data["weights"]
