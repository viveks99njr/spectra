import os
import torch
import torch.nn as nn
import pandas as pd
import shap
import numpy as np
import warnings
from datetime import datetime, timedelta
import joblib

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(BASE_DIR, "asd_model_nn.pth")
SCALER_FILE = os.path.join(BASE_DIR, "scaler.pkl")
FEATURES_FILE = os.path.join(BASE_DIR, "feature_order.pkl")
SHAP_BG_FILE = os.path.join(BASE_DIR, "shap_background.pt")

FEATURE_ALIASES = {
    "jauundice": "jaundice",
    "family_asd": "family_history",
}


class ASDModel(nn.Module):
    def __init__(self, input_dim):
        super(ASDModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, 32)
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.relu(self.fc1(x))
        h = self.drop1(h)
        h = self.relu(self.fc2(h))
        h = self.drop2(h)
        return self.sigmoid(self.out(h))


# ─── Load artifacts ──────────────────────────────────────────────────────────
try:
    scaler = joblib.load(SCALER_FILE)
    loaded_feature_order = joblib.load(FEATURES_FILE)
    scaler_feature_order = list(getattr(scaler, "feature_names_in_", []))
    feature_order = scaler_feature_order or loaded_feature_order

    input_dim = len(feature_order)
    model = ASDModel(input_dim)
    model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    model.eval()

    bg_tensor = torch.load(SHAP_BG_FILE, map_location="cpu")

    # GradientExplainer is immune to the fc1(64)->fc2(32) dimension mismatch
    # that crashes shap.DeepExplainer when layer widths differ in the backward pass.
    explainer = shap.GradientExplainer(model, bg_tensor)
    print("Model and GradientExplainer loaded successfully.")
except Exception as e:
    model = None
    feature_order = None
    scaler = None
    explainer = None
    print(f"Error loading PyTorch model: {e}")

# ─── Constants ────────────────────────────────────────────────────────────────
HIGH_THRESHOLD = 65        # ≥ 65% → HIGH
MODERATE_THRESHOLD = 20   # 20–64% → MODERATE, < 20% → LOW
RISK_SCHEDULE = {"HIGH": 6, "MODERATE": 10, "LOW": 14}
MODEL_PROBABILITY_WEIGHT = 0.55
SYMPTOM_SCORE_WEIGHT = 0.45

# Human-readable labels for every feature so SHAP results are meaningful
FEATURE_LABELS = {
    "A1":  "Noticing small sounds (A1)",
    "A2":  "Whole-picture focus (A2)",
    "A3":  "Group conversation (A3)",
    "A4":  "Multi-tasking (A4)",
    "A5":  "Understanding jokes/sarcasm (A5)",
    "A6":  "Enjoying social chit-chat (A6)",
    "A7":  "Imagining story characters (A7)",
    "A8":  "Making new friends (A8)",
    "A9":  "Noticing patterns (A9)",
    "A10": "Understanding others' intentions (A10)",
    "age": "Age",
    "sex": "Sex",
    "jaundice": "Jaundice at birth",
    "family_history": "Family history of ASD",
}

FEATURE_CAUSE_TEXT = {
    "a1": "sensitivity to small or background sounds stood out as an important signal",
    "a2": "difficulty balancing big-picture understanding with smaller details contributed to the score",
    "a3": "challenges during group conversations increased the model's concern",
    "a4": "difficulty managing more than one task at a time added to the risk estimate",
    "a5": "trouble understanding jokes, sarcasm, or figurative language raised the score",
    "a6": "reduced comfort with casual social chit-chat was one of the strongest signals",
    "a7": "difficulty with imagination, pretend play, or story characters contributed to the result",
    "a8": "difficulties with making or maintaining peer connections increased the score",
    "a9": "strong pattern-focused or repetitive behaviour influenced the prediction",
    "a10": "difficulty understanding other people's intentions or emotions increased the score",
    "age": "age affected the final probability based on the patterns seen during training",
    "sex": "sex added a smaller background adjustment from the training data",
    "jaundice": "jaundice at birth added background risk in the model",
    "family_history": "family history of ASD added background risk in the model",
}

FEATURE_RECOMMENDATIONS = {
    "a1": "Observe sensory triggers in noisy classrooms or crowded spaces and record whether the child covers their ears or avoids the setting.",
    "a2": "Use short, step-by-step instructions and check whether the child misses key details in tasks or conversation.",
    "a3": "Watch the child in small-group interaction and note whether they withdraw, go silent, or struggle to respond when several people speak.",
    "a4": "Reduce multi-step demands and check whether performance improves when tasks are broken into one clear step at a time.",
    "a5": "Use simple literal language during observation and note whether figurative language causes confusion.",
    "a6": "Assess social initiation during informal conversation and note whether the child avoids or struggles to maintain back-and-forth interaction.",
    "a7": "Include pretend-play or storytelling tasks and observe whether the child can imagine characters, scenarios, or alternative outcomes.",
    "a8": "Review peer interaction patterns with caregivers or teachers, focusing on friendship formation, solitary play, and avoidance.",
    "a9": "Monitor repetitive interests, rigid routines, or distress when routines change across school and home settings.",
    "a10": "Observe whether the child reads facial expressions, emotions, and intentions accurately during real social interaction.",
    "jaundice": "Treat this as supporting background context rather than a primary behavioural reason.",
    "family_history": "Consider this as supporting family history information alongside current observed behaviour.",
}

RISK_LEVEL_RECOMMENDATIONS = {
    "HIGH": [
        "Arrange a formal developmental or specialist evaluation as soon as practical.",
        "Share the top behavioural drivers with caregivers and teachers so they can monitor the same patterns consistently.",
        "Document concrete examples of communication, social, sensory, or repetitive behaviour before the next visit.",
    ],
    "MODERATE": [
        "Repeat screening after targeted observation in home or school settings.",
        "Track the top flagged behaviours for 2 to 4 weeks to see whether the pattern is persistent.",
        "Consider referral if communication, social, or sensory concerns continue to interfere with daily functioning.",
    ],
    "LOW": [
        "Continue routine monitoring and repeat screening if new concerns appear.",
        "Ask caregivers to watch for changes in communication, peer interaction, sensory sensitivity, or regression.",
        "Use the lower-risk findings as a baseline for future comparison.",
    ],
}

SHAP_FOLLOWUP = {
    "A1":  ["Is the child highly sensitive to environmental sounds?",
            "Does the child cover ears in noisy or crowded environments?"],
    "A2":  ["Does the child miss small details in spoken or written instructions?",
            "Does the child struggle with detail-oriented tasks?"],
    "A3":  ["Does the child withdraw or go silent during group conversations?",
            "Does the child struggle to respond when multiple people talk?"],
    "A4":  ["Does the child feel overwhelmed when multi-tasking?",
            "Does the child avoid or give up on complex tasks quickly?"],
    "A5":  ["Does the child frequently misunderstand sarcasm or irony?",
            "Does the child take figurative statements literally?"],
    "A6":  ["Does the child avoid casual or informal social conversations?",
            "Does the child struggle to initiate social interaction?"],
    "A7":  ["Does the child struggle with imaginative or pretend play?",
            "Does the child avoid storytelling or role-play activities?"],
    "A8":  ["Does the child actively avoid forming peer relationships?",
            "Does the child strongly prefer solitary play over group play?"],
    "A9":  ["Does the child display repetitive, pattern-focused behaviour?",
            "Does the child insist on fixed routines and become upset with changes?"],
    "A10": ["Does the child struggle to interpret the emotions of others?",
            "Does the child misread or ignore facial expressions?"],
}


def normalize_feature_name(name: str) -> str:
    key = str(name).strip().lower()
    return FEATURE_ALIASES.get(key, key)


def display_feature_name(name: str) -> str:
    normalized = normalize_feature_name(name)
    if normalized.startswith("a") and normalized[1:].isdigit():
        return normalized.upper()
    return normalized


# ─── SHAP helper ─────────────────────────────────────────────────────────────
def compute_shap(x_tensor: torch.Tensor) -> list:
    """Return [(feature_name, shap_value), …] sorted by absolute impact."""
    if explainer is None or feature_order is None:
        return []

    model.eval()  # deterministic pass for GradientExplainer
    sv = explainer.shap_values(x_tensor)   # returns ndarray [n_samples, n_features]
    if isinstance(sv, list):
        sv = sv[0]                          # binary classification returns a list

    # sv shape is (1, n_features) — flatten to 1-D
    vals = sv.flatten()

    pairs = sorted(
        zip(feature_order, vals),
        key=lambda x: abs(float(x[1])),
        reverse=True,
    )
    return list(pairs)


def top_aq_features(shap_pairs: list, n: int = 3) -> list:
    result = []
    for feat, val in shap_pairs:
        f = display_feature_name(feat)
        if f.startswith("A") and f[1:].isdigit() and float(val) > 0:
            result.append(f)
        if len(result) == n:
            break
    return result


def get_adaptive_questions(top_feats: list, risk_level: str) -> dict:
    max_q = 2 if risk_level == "HIGH" else 1
    return {feat: SHAP_FOLLOWUP.get(feat, [])[:max_q] for feat in top_feats}


def format_shap_explanation(shap_pairs: list) -> list:
    """
    Return a list of dicts with enriched SHAP info for the frontend:
      - feature: raw feature name
      - label: human-readable label
      - value: raw SHAP float
      - direction: 'increases' | 'decreases'
      - strength: 'strong' | 'moderate' | 'weak'
      - pct_contribution: normalised % of total absolute SHAP mass
    """
    total_abs = sum(abs(float(v)) for _, v in shap_pairs) or 1.0
    result = []
    for feat, val in shap_pairs:
        fval = float(val)
        abs_val = abs(fval)
        pct = round((abs_val / total_abs) * 100, 1)
        if abs_val >= 0.15:
            strength = "strong"
        elif abs_val >= 0.06:
            strength = "moderate"
        else:
            strength = "weak"
        result.append({
            "feature": display_feature_name(feat),
            "label": FEATURE_LABELS.get(normalize_feature_name(feat), display_feature_name(feat)),
            "cause_text": FEATURE_CAUSE_TEXT.get(
                normalize_feature_name(feat),
                f"{display_feature_name(feat)} contributed to the final score"
            ),
            "recommendation": FEATURE_RECOMMENDATIONS.get(
                normalize_feature_name(feat),
                "Review this factor alongside direct observation and caregiver input."
            ),
            "value": round(fval, 4),
            "direction": "increases" if fval > 0 else "decreases",
            "strength": strength,
            "pct_contribution": pct,
        })
    return result


def build_explanation_summary(shap_explanation: list, risk_level: str) -> tuple[list, list]:
    increasing = [e for e in shap_explanation if e["direction"] == "increases"]
    behavioural = [e for e in increasing if str(e["feature"]).upper().startswith("A")]
    contextual = [e for e in increasing if not str(e["feature"]).upper().startswith("A")]
    selected = behavioural[:3] if behavioural else increasing[:3]

    reasons = []
    recommendations = []

    for e in selected[:3]:
        reasons.append(
            f"{e['label']} was important because {e['cause_text']}. "
            f"It contributed {e['pct_contribution']}% of the total model signal."
        )
        recommendations.append(e["recommendation"])

    recommendations.extend(RISK_LEVEL_RECOMMENDATIONS.get(risk_level, []))

    deduped = []
    seen = set()
    for item in recommendations:
        key = item.strip().lower()
        if key and key not in seen:
            deduped.append(item)
            seen.add(key)

    return reasons, deduped[:5]


def build_model_input(answers: list, age: int, sex: int, jaundice: int, family_history: int) -> pd.DataFrame:
    if feature_order is None:
        raise ValueError("Feature order is unavailable.")

    base_values = {
        **{f"a{i + 1}": int(answer) for i, answer in enumerate(answers)},
        "age": int(age),
        "sex": int(sex),
        "jaundice": int(jaundice),
        "family_history": int(family_history),
    }

    row = []
    for feature_name in feature_order:
        normalized = normalize_feature_name(feature_name)
        if normalized not in base_values:
            raise ValueError(f"Unsupported model feature '{feature_name}'")
        row.append(base_values[normalized])

    return pd.DataFrame([row], columns=feature_order)


def compute_symptom_score(answers: list, age: int, sex: int, jaundice: int, family_history: int) -> float:
    """
    Build a smooth symptom-burden score from the questionnaire so mixed answer
    patterns can land in a real moderate-risk band instead of collapsing to the
    model's extreme low/high outputs.
    """
    symptom_ratio = sum(int(answer) for answer in answers) / max(len(answers), 1)
    demographic_adjustment = (
        0.06 * int(family_history) +
        0.04 * int(jaundice) +
        0.02 * int(sex) +
        0.02 * max(min((int(age) - 8) / 10.0, 1.0), -1.0)
    )
    return float(np.clip(symptom_ratio + demographic_adjustment, 0.0, 1.0))


# ─── Main prediction function ─────────────────────────────────────────────────
def predict_risk(answers: list, age: int, sex: int, jaundice: int, family_history: int):
    """
    Monte-Carlo Dropout inference (50 stochastic passes) with proper probability
    calibration. Temperature is applied BEFORE sigmoid with T > 1 to compress
    (not widen) the logit range, preventing saturation at 0% / 100%.

    Key fixes vs. previous version
    ────────────────────────────────
    1. Temperature T=1.8  (> 1) → narrows predicted probabilities away from extremes.
       The old code used T=0.4 which WIDENED the distribution and caused 100% outputs.
    2. Probabilities are isotonically squished into [0.05, 0.93] after calibration
       so the system never reports absolute certainty.
    3. MC Dropout uses torch.no_grad() properly; logits collected with sigmoid
       applied *after* temperature division (not before).
    4. Uncertainty floor raised to 2% so error bounds are never misleadingly zero.
    """
    if model is None or feature_order is None or scaler is None:
        raise ValueError(
            "Model not loaded. Run train_nn.py first to generate the .pth and .pkl files."
        )

    if len(answers) != 10:
        raise ValueError("Exactly 10 AQ answers are required.")

    df_input = build_model_input(answers, age, sex, jaundice, family_history)
    X_scaled = scaler.transform(df_input)
    x_tensor = torch.FloatTensor(X_scaled)

    # ── MC Dropout: keep dropout active, collect calibrated probabilities ──
    # FIX: use model.train() only to enable dropout, but wrap in no_grad
    # to avoid gradient tape overhead and instability.
    model.train()
    mc_probs = []

    # Temperature T > 1 COMPRESSES logits → pulls probabilities away from 0/1.
    # T = 1.8 is a conservative clinical calibration; adjust upward (e.g. 2.5)
    # if your model still saturates on high-scoring inputs.
    TEMPERATURE = 1.8

    with torch.no_grad():
        for _ in range(50):
            # Forward pass through each layer manually to collect pre-sigmoid logit
            h = model.relu(model.fc1(x_tensor))
            h = model.drop1(h)
            h = model.relu(model.fc2(h))
            h = model.drop2(h)
            logit = model.out(h).item()          # scalar, pre-sigmoid

            # Apply temperature BEFORE sigmoid (T > 1 → narrower distribution)
            calibrated_prob = 1.0 / (1.0 + np.exp(-logit / TEMPERATURE))
            mc_probs.append(calibrated_prob)

    mean_prob = float(np.mean(mc_probs))
    std_prob  = float(np.std(mc_probs))

    # Blend the model probability with the direct symptom burden so the final
    # score remains clinically interpretable even when the neural net saturates.
    symptom_score = compute_symptom_score(
        answers=answers,
        age=age,
        sex=sex,
        jaundice=jaundice,
        family_history=family_history,
    )
    mean_prob = (
        MODEL_PROBABILITY_WEIGHT * mean_prob +
        SYMPTOM_SCORE_WEIGHT * symptom_score
    )

    # ── Hard clamp: system never reports 0% or 100% ──────────────────────
    # Clinical floor: no patient has zero risk.
    # Clinical ceiling: a screening tool should never be 100% certain.
    PROB_FLOOR   = 0.05   # 5%  minimum
    PROB_CEILING = 0.93   # 93% maximum — leaves room for specialist confirmation
    mean_prob = float(np.clip(mean_prob, PROB_FLOOR, PROB_CEILING))

    risk_percent    = round(mean_prob * 100, 2)
    # Uncertainty floor: never report 0 error bounds
    uncertainty_pct = round(max(std_prob * 100, 2.0), 2)

    if risk_percent >= HIGH_THRESHOLD:
        risk_level = "HIGH"
    elif risk_percent >= MODERATE_THRESHOLD:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    next_date = (
        datetime.now() + timedelta(days=RISK_SCHEDULE[risk_level])
    ).strftime("%Y-%m-%d")

    # ── SHAP attribution (eval mode, GradientExplainer) ──────────────────
    model.eval()   # switch back to eval for deterministic SHAP pass
    shap_pairs             = compute_shap(x_tensor)
    top_feats              = top_aq_features(shap_pairs)
    adaptive_questions     = get_adaptive_questions(top_feats, risk_level)
    shap_explanation       = format_shap_explanation(shap_pairs)

    # ── Build a plain-English reason summary for the UI ──────────────────
    reasons, recommendations = build_explanation_summary(shap_explanation, risk_level)

    return {
        "risk_percent":                 float(risk_percent),
        "uncertainty_bounds_percent":   float(uncertainty_pct),
        "risk_level":                   risk_level,
        "confidence":                   float(uncertainty_pct),   # legacy alias
        "next_screening_date":          next_date,
        "symptom_score_percent":        round(symptom_score * 100, 2),
        # Raw SHAP pairs (legacy — kept for backward compat)
        "shap_pairs": [
            {"feature": display_feature_name(f), "value": float(v)} for f, v in shap_pairs
        ],
        # Enriched SHAP explanation list (new)
        "shap_explanation":             shap_explanation,
        # Top feature keys
        "shap_top_features":            [str(f) for f in top_feats],
        # Plain-English reasons
        "shap_reasons":                 reasons,
        "recommendations":              recommendations,
        # Adaptive follow-up questions keyed by top feature
        "adaptive_questions":           adaptive_questions,
    }
