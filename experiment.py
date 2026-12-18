"""Analyze prespecified binary endpoints from a completed randomized A/B test."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

ARMS = ("control", "treatment")
SRM_ALPHA = 0.001


def wilson(successes, observations, alpha):
    if not 0 <= successes <= observations or observations < 1 or not 0 < alpha < 1:
        raise ValueError("Wilson interval requires valid binomial counts and alpha")
    proportion = successes / observations
    z = -NormalDist().inv_cdf(alpha / 2)
    denominator = 1 + z**2 / observations
    center = (proportion + z**2 / (2 * observations)) / denominator
    radius = (
        z * math.sqrt(proportion * (1 - proportion) / observations + z**2 / (4 * observations**2))
        / denominator
    )
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == observations else min(1.0, center + radius)
    return lower, upper


def risk_difference(control_yes, control_n, treatment_yes, treatment_n, *, alpha):
    c_lo, c_hi = wilson(control_yes, control_n, alpha)
    t_lo, t_hi = wilson(treatment_yes, treatment_n, alpha)
    control, treatment = control_yes / control_n, treatment_yes / treatment_n
    effect = treatment - control
    pooled = (control_yes + treatment_yes) / (control_n + treatment_n)
    minimum_expected = min(control_n, treatment_n) * min(pooled, 1 - pooled)
    if pooled in {0, 1}:
        p_value = 1.0
    elif minimum_expected >= 5:
        standard_error = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
        p_value = math.erfc(abs(effect) / (standard_error * math.sqrt(2)))
    else:
        p_value = None
    return {
        "control_rate": control,
        "treatment_rate": treatment,
        "difference": effect,
        "ci_low": max(-1.0, effect - math.hypot(treatment - t_lo, c_hi - control)),
        "ci_high": min(1.0, effect + math.hypot(t_hi - treatment, control - c_lo)),
        "p_value": p_value,
        "large_sample_test_supported": minimum_expected >= 5,
    }


def holm(p_values):
    """Return adjusted p-values in input order."""
    if any(not 0 <= value <= 1 for value in p_values):
        raise ValueError("p-values must be between zero and one")
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, min(1.0, p_values[index] * (len(p_values) - rank)))
        adjusted[index] = running
    return adjusted


def analyze(records, metrics, alpha, treatment_share):
    if (
        not metrics or len(set(metrics)) != len(metrics)
        or {"unit_id", "arm"}.intersection(metrics)
        or not 0 < alpha < 1 or not 0 < treatment_share < 1
    ):
        raise ValueError("Provide unique endpoint names and alpha and allocation between 0 and 1")
    counts = dict.fromkeys(ARMS, 0)
    values = {metric: {arm: [] for arm in ARMS} for metric in metrics}
    seen = set()
    for row in records:
        unit_id, arm = (row.get("unit_id") or "").strip(), (row.get("arm") or "").strip()
        if not unit_id or arm not in ARMS:
            raise ValueError("Every row needs a unit_id and an arm of control or treatment")
        if unit_id in seen:
            raise ValueError(f"Duplicate assignment ID: {unit_id}")
        seen.add(unit_id)
        counts[arm] += 1
        for metric in metrics:
            if metric not in row:
                raise ValueError(f"Missing endpoint column: {metric}")
            outcome = row[metric]
            if outcome in {"0", "1"}:
                values[metric][arm].append(int(outcome))
            elif outcome != "":
                raise ValueError(f"Endpoint {metric} must contain 0, 1, or a blank")
    if not all(counts.values()):
        raise ValueError("Both arms must have assigned units")
    total = sum(counts.values())
    expected_treatment = treatment_share * total
    expected_control = total - expected_treatment
    allocation_supported = min(expected_control, expected_treatment) >= 5
    srm_p = (
        math.erfc(
            abs(counts["treatment"] - expected_treatment)
            / math.sqrt(2 * total * treatment_share * (1 - treatment_share))
        )
        if allocation_supported else None
    )
    reasons = []
    allocation_mismatch = srm_p is not None and srm_p < SRM_ALPHA
    if allocation_mismatch:
        reasons.append("sample ratio mismatch")
    if not allocation_supported:
        reasons.append("expected allocation counts below five")
    effects = {}
    for metric, by_arm in values.items():
        observed = {arm: len(by_arm[arm]) for arm in ARMS}
        successes = {arm: sum(by_arm[arm]) for arm in ARMS}
        missing = {arm: counts[arm] - observed[arm] for arm in ARMS}
        if any(missing.values()):
            reasons.append(f"{metric}: missing endpoint values")
        result = (
            risk_difference(
                successes["control"], observed["control"],
                successes["treatment"], observed["treatment"], alpha=alpha,
            )
            if all(observed.values()) else None
        )
        effects[metric] = {**(result or {}), "observed": observed, "missing": missing,
                           "successes": successes}
    adjusted = holm([
        effect["p_value"] if effect.get("large_sample_test_supported") else 1.0
        for effect in effects.values()
    ])
    for effect, p_value in zip(effects.values(), adjusted, strict=True):
        eligible = effect.get("large_sample_test_supported", False)
        effect["holm_p_value"] = p_value if eligible else None
        effect["statistically_detected"] = bool(not reasons and eligible and p_value < alpha)
    return {
        "method": "fixed-horizon binary endpoint analysis",
        "alpha": alpha,
        "interval": "marginal Newcombe-Wilson score interval",
        "multiplicity": "Holm adjustment across all declared endpoints",
        "allocation": {
            "observed": counts, "planned_treatment_share": treatment_share,
            "srm_p_value": srm_p, "mismatch": allocation_mismatch, "srm_alpha": SRM_ALPHA,
        },
        "metrics": effects,
        "diagnostics": {"can_interpret": not reasons, "reasons": reasons},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--metric", action="append", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--treatment-share", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.output and args.output.exists() and args.output.samefile(args.input):
            raise ValueError("Input and output must be different files")
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"unit_id", "arm", *args.metric}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"Required columns: {', '.join(sorted(required))}")
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("CSV header contains duplicate columns")
            report = analyze(reader, args.metric, args.alpha, args.treatment_share)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
