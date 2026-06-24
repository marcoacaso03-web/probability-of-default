#!/usr/bin/env python3
"""
Prediction script for the Probability of Default model.

Accepts a JSON string representing a single customer's features,
loads the saved model, and outputs the probability of default with
a risk label.

Usage:
    python scripts/predict.py '{"feature1": value1, "feature2": value2, ...}'
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.trainer import load_model


# ---------------------------------------------------------------------------
# Risk labelling
# ---------------------------------------------------------------------------

def _risk_label(prob: float) -> str:
    """Assign a risk label based on probability thresholds.

    Parameters
    ----------
    prob : float
        Probability of default.

    Returns
    -------
    str
        ``"LOW"``, ``"MEDIUM"``, or ``"HIGH"``.
    """
    if prob < 0.3:
        return "LOW"
    elif prob <= 0.6:
        return "MEDIUM"
    else:
        return "HIGH"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict Probability of Default for a single customer"
    )
    parser.add_argument(
        "json_input",
        type=str,
        help="JSON string with customer features, e.g. '{\"checking_status\": \"A11\", ...}'",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="outputs/models/pd_model.pkl",
        help="Path to the saved model .pkl file",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (default 0.5)",
    )
    args = parser.parse_args()

    # Parse input
    try:
        features = json.loads(args.json_input)
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": f"Invalid JSON input: {exc}"}, indent=2))
        sys.exit(1)

    # Load model
    pipeline = load_model(args.model_path)

    # Predict
    input_df = pd.DataFrame([features])
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    label = _risk_label(prob)

    result = {
        "probability_of_default": round(prob, 3),
        "risk_label": label,
        "threshold_used": args.threshold,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
