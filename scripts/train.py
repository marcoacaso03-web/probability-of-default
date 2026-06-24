#!/usr/bin/env python3
"""
End-to-end training pipeline for the Probability of Default model.

Usage:
    python scripts/train.py [--test-size 0.2] [--random-state 42] [--output-dir outputs]
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_data
from src.data.preprocessor import build_preprocessor, split_data
from src.models.trainer import build_pipeline, load_model, save_model, train
from src.models.evaluator import run_full_evaluation
from src.explainability.shap_explainer import plot_shap_summary, plot_shap_waterfall

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Probability of Default model"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Test set fraction"
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # 1. Load data
    logger.info("Step 1/7: Loading data…")
    df = load_data()

    # 2. Split data
    logger.info("Step 2/7: Splitting data…")
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=args.test_size, random_state=args.random_state
    )

    # 3. Build preprocessor
    logger.info("Step 3/7: Building preprocessor…")
    preprocessor = build_preprocessor(X_train)

    # 4. Train model
    logger.info("Step 4/7: Training model…")
    pipeline = build_pipeline(preprocessor)
    pipeline = train(pipeline, X_train, y_train)

    # 5. Save model
    logger.info("Step 5/7: Saving model…")
    model_path = output_dir / "models" / "pd_model.pkl"
    save_model(pipeline, model_path)

    # 6. Evaluate
    logger.info("Step 6/7: Running evaluation…")
    metrics = run_full_evaluation(pipeline, X_test, y_test, output_dir)

    # 7. SHAP analysis
    logger.info("Step 7/7: Running SHAP analysis…")
    plot_shap_summary(
        pipeline, X_test, output_dir / "plots" / "shap_summary.png"
    )
    plot_shap_waterfall(
        pipeline, X_test, index=0, save_path=output_dir / "plots" / "shap_waterfall.png"
    )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
