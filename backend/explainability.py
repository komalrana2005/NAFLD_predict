"""SHAP-based explanations for NAFLD model predictions.

The clinical explanation uses a model-agnostic SHAP permutation explainer over
the fitted classifier.  Image explanations use SHAP GradientExplainer, so they
should be requested explicitly from the UI rather than on every upload.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataset.clinical import FEATURE_COLUMNS


def clinical_shap_values(model, patient_data: dict) -> pd.DataFrame:
    """Return per-feature SHAP contributions toward the NAFLD class.

    The classifier sees preprocessed values. A zero vector is a useful clinical
    reference because the saved preprocessing pipeline standardizes each
    feature; it represents the training-set median/mean reference profile.
    """
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - guarded by requirements
        raise RuntimeError("SHAP is not installed. Run: pip install -r requirements.txt") from exc

    input_frame = pd.DataFrame([patient_data])[FEATURE_COLUMNS]
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(input_frame)
    background = np.zeros((1, transformed.shape[1]))

    # Permutation SHAP works with every classifier supported by this project,
    # including SVM, KNN and XGBoost.
    explainer = shap.Explainer(
        classifier.predict_proba,
        shap.maskers.Independent(background),
        feature_names=FEATURE_COLUMNS,
        algorithm="permutation",
    )
    values = explainer(transformed, max_evals=2 * len(FEATURE_COLUMNS) + 1)
    contributions = np.asarray(values.values)
    # SHAP returns either (samples, features, classes) or a list-like class axis.
    if contributions.ndim == 3:
        contributions = contributions[0, :, 1]
    else:
        contributions = contributions[0]

    explanation = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Value": input_frame.iloc[0].to_numpy(),
            "SHAP value": contributions,
        }
    )
    explanation["Impact"] = np.where(
        explanation["SHAP value"] >= 0,
        "Raises NAFLD likelihood",
        "Lowers NAFLD likelihood",
    )
    return explanation.reindex(explanation["SHAP value"].abs().sort_values(ascending=False).index)
