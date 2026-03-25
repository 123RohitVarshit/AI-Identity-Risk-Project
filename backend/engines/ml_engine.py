# backend/engines/ml_engine.py
import joblib
import numpy as np
import json
from typing import Dict
from config.settings import settings
import os

# EXACT feature order from your training notebook
FEATURES = [
    "hour_sin", "hour_cos", "hour_deviation", "is_weekend", "is_offhours",
    "new_device", "country_change", "impossible_travel",
    "failed_norm", "resource_sensitivity", "privilege_gap", "login_velocity",
    "multi_attack_flag", "hour_x_newdev", "fail_x_newdev",
]


class MLEngine:
    """Singleton — loads models once at startup, runs inference per request."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load_models(self):
        if self._loaded:
            return

        model_dir = settings.MODEL_DIR

        # ── Load model_meta.json for calibration values ──────────────────
        meta_path = os.path.join(model_dir, "model_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            # Isolation Forest calibration — score_samples reference range
            self.iso_ref_min = meta.get("iso_ref_min", -0.5)  # most normal
            self.iso_ref_max = meta.get("iso_ref_max",  0.5)  # most anomalous
            self.model_version = meta.get("version", "unknown")
            print(f"✅ model_meta.json loaded (version={self.model_version}, "
                  f"iso_ref=[{self.iso_ref_min:.4f}, {self.iso_ref_max:.4f}])")
        else:
            # Safe fallback — scores will be approximate
            self.iso_ref_min = -0.5
            self.iso_ref_max  =  0.5
            self.model_version = "unknown"
            print("⚠️ model_meta.json not found — using fallback IF calibration")

        # ── Scaler ────────────────────────────────────────────────────────
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"✅ Scaler loaded (expects {self.scaler.n_features_in_} features)")
        else:
            self.scaler = None
            print("⚠️ Scaler not found")

        # ── Isolation Forest ─────────────────────────────────────────────
        iso_path = os.path.join(model_dir, "iso_forest.pkl")
        if os.path.exists(iso_path):
            self.iso_forest = joblib.load(iso_path)
            print("✅ Isolation Forest loaded")
        else:
            self.iso_forest = None
            print("⚠️ Isolation Forest not found")

        # ── XGBoost ──────────────────────────────────────────────────────
        xgb_path = os.path.join(model_dir, "xgb_model.pkl")
        if os.path.exists(xgb_path):
            self.xgb_model = joblib.load(xgb_path)
            print("✅ XGBoost model loaded")
        else:
            self.xgb_model = None
            print("⚠️ XGBoost model not found")

        # ── Random Forest ─────────────────────────────────────────────────
        rf_path = os.path.join(model_dir, "rf_model.pkl")
        if os.path.exists(rf_path):
            self.rf_model = joblib.load(rf_path)
            print("✅ Random Forest loaded")
        else:
            self.rf_model = None
            print("⚠️ Random Forest not found")

        self._loaded = True
        print(f"✅ All models loaded (v{self.model_version}). "
              f"Using {len(FEATURES)} features.")

    def predict(self, features: Dict) -> Dict[str, float]:
        """
        Run all models. `features` keys must match FEATURES list.
        Returns individual scores on 0-100 scale.
        """
        self.load_models()

        # Build array in EXACT order
        feature_array = np.array(
            [[features.get(f, 0.0) for f in FEATURES]]
        )

        # Scale
        if self.scaler:
            feature_array_scaled = self.scaler.transform(feature_array)
        else:
            feature_array_scaled = feature_array

        scores: Dict[str, float] = {}

        # Isolation Forest — calibrated min-max normalization from model_meta.json
        # score_samples: more negative = more anomalous, more positive = more normal
        # iso_ref_min = most-normal sample score seen in training
        # iso_ref_max = most-anomalous sample score seen in training
        if self.iso_forest:
            score_sample = self.iso_forest.score_samples(feature_array_scaled)[0]
            # Normalize: ref_min (most normal) → 0, ref_max (most anomalous) → 100
            ref_normal   = self.iso_ref_max   # high score_sample = normal
            ref_anomalous = self.iso_ref_min  # low score_sample = anomalous
            denom = ref_anomalous - ref_normal
            if denom != 0:
                iso_score = (score_sample - ref_normal) / denom * 100
            else:
                iso_score = 50.0
            scores["isolation_forest"] = float(np.clip(iso_score, 0, 100))

        # XGBoost
        if self.xgb_model:
            prob = self.xgb_model.predict_proba(feature_array_scaled)[0][1]
            scores["xgboost"] = float(prob * 100)

        # Random Forest
        if self.rf_model:
            prob = self.rf_model.predict_proba(feature_array_scaled)[0][1]
            scores["random_forest"] = float(prob * 100)

        return scores


ml_engine = MLEngine()