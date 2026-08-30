"""
FaceInvest Model - Programmatic Usage Example

This script demonstrates how to use the trained FaceInvest model
in your own Python code to make predictions.
"""

import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch import nn


class TabularMLP(nn.Module):
    """Multi-Layer Perceptron for structured project data."""

    def __init__(self, input_size: int, hidden_size: int = 128, dropout_rate: float = 0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


class FaceInvestPredictor:
    """
    Easy-to-use interface for making predictions with the FaceInvest model.

    Example:
        >>> predictor = FaceInvestPredictor()
        >>> features = {
        ...     "log_usd_goal": 4.0,  # $10,000
        ...     "campaign_duration_days": 30,
        ...     "prep_duration_days": 30,
        ...     "blurb_length": 200,
        ...     "name_length": 30,
        ...     "blurb_word_count": 40,
        ...     "image_pixels": 2048,
        ...     "is_man": 1.0,
        ...     "country": "US",
        ...     "category_name": "Technology"
        ... }
        >>> probability = predictor.predict(features)
        >>> print(f"Success probability: {probability:.1%}")
    """

    def __init__(self, project_root: Path = None):
        """
        Initialize the predictor by loading the model.

        Args:
            project_root: Path to the faceinvest project directory.
                         If None, uses current working directory.
        """
        if project_root is None:
            project_root = Path.cwd()
        else:
            project_root = Path(project_root)

        self.models_dir = project_root / "models"

        if not self.models_dir.exists():
            raise FileNotFoundError(f"Models directory not found at {self.models_dir}")

        self._load_model()
        self._load_preprocessor()
        self._load_metadata()

    def _load_model(self):
        """Load the trained neural network model."""
        model_path = self.models_dir / "best_tabular_mlp.pth"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}")

        # Create model with correct input size
        # This will be set after loading metadata
        self.model = None
        self.model_path = model_path

    def _load_preprocessor(self):
        """Load the preprocessing pipeline."""
        preprocessor_path = self.models_dir / "preprocessor.pkl"

        if not preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}")

        with open(preprocessor_path, "rb") as f:
            self.preprocessor = pickle.load(f)

    def _load_metadata(self):
        """Load model metadata and initialize the model."""
        metadata_path = self.models_dir / "metadata.pkl"

        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")

        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        # Now initialize model with correct input size
        self.model = TabularMLP(input_size=self.metadata["input_size"])
        self.model.load_state_dict(
            torch.load(self.model_path, weights_only=True)
        )
        self.model.eval()

    def predict(self, features: Dict[str, float]) -> float:
        """
        Make a prediction for a single project.

        Args:
            features: Dictionary with the following keys:
                - log_usd_goal: Log₁₀ of funding goal in USD
                - campaign_duration_days: Campaign length (days)
                - prep_duration_days: Preparation time (days)
                - blurb_length: Description character count
                - name_length: Title character count
                - blurb_word_count: Description word count
                - image_pixels: Creator image pixels
                - is_man: Creator gender (1.0=male, 0.0=female)
                - country: Country code (e.g., "US", "GB", "CA")
                - category_name: Project category (e.g., "Technology")

        Returns:
            Probability of success (float between 0 and 1)

        Raises:
            ValueError: If required features are missing
        """
        # Validate input
        numeric_features = self.metadata["numeric_features"]
        categorical_features = self.metadata["categorical_features"]
        required_features = set(numeric_features + categorical_features)
        provided_features = set(features.keys())

        if not required_features.issubset(provided_features):
            missing = required_features - provided_features
            raise ValueError(f"Missing required features: {missing}")

        # Create DataFrame
        columns = numeric_features + categorical_features
        df = pd.DataFrame([features], columns=columns)

        # Apply preprocessing
        X = self.preprocessor.transform(df).astype("float32")

        # Make prediction
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X))
            probability = torch.sigmoid(logits).numpy()[0]

        return float(probability)

    def predict_batch(self, features_list: list[Dict]) -> np.ndarray:
        """
        Make predictions for multiple projects.

        Args:
            features_list: List of feature dictionaries

        Returns:
            Array of probabilities
        """
        probabilities = []
        for features in features_list:
            prob = self.predict(features)
            probabilities.append(prob)
        return np.array(probabilities)

    def get_model_info(self) -> Dict:
        """Get information about the model."""
        return {
            "validation_auc": self.metadata["best_val_auc"],
            "test_auc": self.metadata["test_auc"],
            "training_samples": self.metadata["train_size"],
            "validation_samples": self.metadata["val_size"],
            "test_samples": self.metadata["test_size"],
            "numeric_features": self.metadata["numeric_features"],
            "categorical_features": self.metadata["categorical_features"],
            "input_size": self.metadata["input_size"],
        }


# ============================================================================
# EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Example 1: Single prediction
    print("=" * 70)
    print("FaceInvest Model - Usage Examples")
    print("=" * 70)
    print()

    # Initialize predictor
    print("1. Loading model...")
    predictor = FaceInvestPredictor()
    print("   ✓ Model loaded successfully!")
    print()

    # Get model info
    print("2. Model Information:")
    info = predictor.get_model_info()
    for key, value in info.items():
        print(f"   • {key}: {value}")
    print()

    # Example 1: Conservative project
    print("3. Example Predictions:")
    print()

    print("   Example A: Conservative Technology Project")
    print("   ─" * 35)
    features_a = {
        "log_usd_goal": 3.0,  # $1,000
        "campaign_duration_days": 30,
        "prep_duration_days": 60,
        "blurb_length": 300,
        "name_length": 40,
        "blurb_word_count": 50,
        "image_pixels": 2048,
        "is_man": 1.0,
        "country": "US",
        "category_name": "Technology",
    }
    prob_a = predictor.predict(features_a)
    print(f"   Goal: ${10 ** features_a['log_usd_goal']:,.0f}")
    print(f"   Duration: {features_a['campaign_duration_days']} days")
    print(f"   Prep Time: {features_a['prep_duration_days']} days")
    print(f"   → Success Probability: {prob_a:.1%}")
    print(f"   → Outlook: {'🟢 HIGH' if prob_a >= 0.7 else '🟡 MODERATE' if prob_a >= 0.5 else '🔴 LOW'}")
    print()

    print("   Example B: Ambitious Technology Project")
    print("   ─" * 35)
    features_b = {
        "log_usd_goal": 5.5,  # $316,000
        "campaign_duration_days": 45,
        "prep_duration_days": 30,
        "blurb_length": 150,
        "name_length": 25,
        "blurb_word_count": 25,
        "image_pixels": 1024,
        "is_man": 0.0,  # Female
        "country": "GB",
        "category_name": "Hardware",
    }
    prob_b = predictor.predict(features_b)
    print(f"   Goal: ${10 ** features_b['log_usd_goal']:,.0f}")
    print(f"   Duration: {features_b['campaign_duration_days']} days")
    print(f"   Prep Time: {features_b['prep_duration_days']} days")
    print(f"   → Success Probability: {prob_b:.1%}")
    print(f"   → Outlook: {'🟢 HIGH' if prob_b >= 0.7 else '🟡 MODERATE' if prob_b >= 0.5 else '🔴 LOW'}")
    print()

    # Example 3: Batch prediction
    print("   Example C: Batch Prediction (5 projects)")
    print("   ─" * 35)

    batch_features = [
        {
            "log_usd_goal": 4.0,
            "campaign_duration_days": 30,
            "prep_duration_days": 30,
            "blurb_length": 200,
            "name_length": 30,
            "blurb_word_count": 40,
            "image_pixels": 2048,
            "is_man": 1.0,
            "country": "US",
            "category_name": "Technology",
        },
        {
            "log_usd_goal": 4.5,
            "campaign_duration_days": 45,
            "prep_duration_days": 14,
            "blurb_length": 150,
            "name_length": 20,
            "blurb_word_count": 25,
            "image_pixels": 1500,
            "is_man": 0.0,
            "country": "US",
            "category_name": "Software",
        },
        {
            "log_usd_goal": 3.5,
            "campaign_duration_days": 20,
            "prep_duration_days": 7,
            "blurb_length": 80,
            "name_length": 15,
            "blurb_word_count": 15,
            "image_pixels": 512,
            "is_man": 1.0,
            "country": "CA",
            "category_name": "Product Design",
        },
        {
            "log_usd_goal": 5.0,
            "campaign_duration_days": 60,
            "prep_duration_days": 120,
            "blurb_length": 500,
            "name_length": 50,
            "blurb_word_count": 80,
            "image_pixels": 4096,
            "is_man": 0.0,
            "country": "GB",
            "category_name": "Hardware",
        },
        {
            "log_usd_goal": 3.2,
            "campaign_duration_days": 25,
            "prep_duration_days": 5,
            "blurb_length": 100,
            "name_length": 18,
            "blurb_word_count": 20,
            "image_pixels": 800,
            "is_man": 1.0,
            "country": "AU",
            "category_name": "Technology",
        },
    ]

    probabilities = predictor.predict_batch(batch_features)
    for i, (features, prob) in enumerate(zip(batch_features, probabilities), 1):
        goal = 10 ** features["log_usd_goal"]
        print(f"   Project {i}: ${goal:,.0f} in {features['country']} " + 
              f"→ {prob:.1%} success")

    print()
    print("=" * 70)
    print("For more information, see README.md or run the Streamlit app:")
    print("  streamlit run app.py")
    print("=" * 70)
