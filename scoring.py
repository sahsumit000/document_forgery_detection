"""Combine individual detector scores into one verdict."""

WEIGHTS = {"ela": 0.25, "copy_move": 0.30, "noise": 0.25, "metadata": 0.20}


def combine(scores):
    weighted = sum(WEIGHTS[k] * scores.get(k, 0.0) for k in WEIGHTS)
    strongest = max(scores.values()) if scores else 0.0
    final = round(0.5 * weighted + 0.5 * strongest, 1)
    if final < 20:
        verdict = "LIKELY GENUINE"
    elif final < 45:
        verdict = "POSSIBLY TAMPERED - manual review advised"
    elif final < 70:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LIKELY FORGED"
    return final, verdict
