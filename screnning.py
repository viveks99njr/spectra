import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # non-interactive backend (safe for all OS)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
import joblib
 
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
 
warnings.filterwarnings("ignore")
 
# ─────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────
RECORDS_FILE   = "records.json"
MODEL_FILE     = "asd_model.pkl"
FEATURES_FILE  = "feature_order.pkl"
REPORT_DIR     = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)
 
HIGH_THRESHOLD     = 70
MODERATE_THRESHOLD = 30
 
RISK_SCHEDULE = {"HIGH": 6, "MODERATE": 10, "LOW": 14}
 
AQ10_QUESTIONS = [
    ("A1",  "Does the child notice small sounds others do not?"),
    ("A2",  "Does the child miss important details or become overly focused on one part of a task?"),
    ("A3",  "Does the child struggle to manage multiple conversations in a group?"),
    ("A4",  "Does the child struggle to do more than one thing at once?"),
    ("A5",  "Does the child struggle to understand jokes or sarcasm?"),
    ("A6",  "Does the child avoid or struggle with casual social chit-chat?"),
    ("A7",  "Does the child struggle to imagine story characters or pretend-play situations?"),
    ("A8",  "Does the child find it difficult to make new friends?"),
    ("A9",  "Does the child constantly notice patterns in things?"),
    ("A10", "Does the child struggle to understand others' intentions?"),
]
 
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
 
RISK_FOLLOWUP = {
    "HIGH": [
        ("eye_contact",       "Avoids eye contact consistently?"),
        ("name_response",     "Fails to respond to their own name?"),
        ("repetitive_motion", "Repetitive body movements observed (hand-flapping, rocking)?"),
        ("meltdowns",         "Frequent emotional meltdowns over small changes?"),
    ],
    "MODERATE": [
        ("social_avoidance",      "Occasional social avoidance or withdrawal?"),
        ("communication_delay",   "Noticeable communication or speech delay?"),
        ("sensory_sensitivity",   "Unusual sensitivity to light, sound, or textures?"),
    ],
    "LOW": [
        ("behavior_change", "Any recent or sudden changes in behaviour?"),
        ("regression",      "Has the child lost any previously mastered skills?"),
    ],
}
 
# ─────────────────────────────────────────────────────────────────
# UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────
def banner(title: str, width: int = 60) -> None:
    """Print a formatted section banner."""
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print(f"{'═' * width}")
 
 
def convert_numpy(obj):
    """JSON-serialise numpy scalars and arrays."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")
 
 
def yn_to_int(answer: str) -> int:
    return 1 if answer.strip().lower() in {"yes", "y"} else 0
 
 
def safe_input(prompt: str) -> int:
    """Validated yes/no input — returns 1 or 0."""
    while True:
        raw = input(f"  {prompt} (yes/no): ").strip().lower()
        if raw in {"yes", "y", "no", "n"}:
            return yn_to_int(raw)
        print("  ⚠  Please enter 'yes' or 'no'.")
 
 
def load_records() -> dict:
    """Load existing records or return empty dict."""
    if not os.path.exists(RECORDS_FILE):
        return {}
    try:
        with open(RECORDS_FILE, "r",encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, IOError):
        print("  ⚠  records.json was corrupted — starting fresh.")
        return {}
 
 
def save_records(records: dict) -> None:
    """Atomically save records to JSON."""
    tmp = RECORDS_FILE + ".tmp"
    with open(tmp, "w",encoding="utf-8") as fh:
        json.dump(records, fh, indent=4, default=convert_numpy)
    os.replace(tmp, RECORDS_FILE)       # atomic on POSIX; safe on Windows
 
 
# ─────────────────────────────────────────────────────────────────
# MODEL TRAINING  (called only when model files are absent)
# ─────────────────────────────────────────────────────────────────
def train_and_save_model() -> None:
    """
    Train an XGBoost model on the Kaggle ASD dataset.
    Applies SMOTE for class imbalance + 5-fold CV for evaluation.
    Saves model + feature order to disk.
    """
    banner("TRAINING MODEL")
 
    # ── Load data ──────────────────────────────────────────────
    dataset_path = "autism_dataset.csv"
    if not os.path.exists(dataset_path):
        # Fallback: try alternate common filenames
        for alt in ["train.csv", "asd_data.csv", "data.csv"]:
            if os.path.exists(alt):
                dataset_path = alt
                break
        else:
            raise FileNotFoundError(
                "No dataset CSV found. Expected 'autism_screening.csv' in the working directory."
            )
 
    df = pd.read_csv(dataset_path)
    print(f"  Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
 
    # ── Clean column names ─────────────────────────────────────
    # Keep case (XGBoost is case-sensitive) and fix the 'jauundice' typo in CSV
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    if "Jauundice" in df.columns:
        df.rename(columns={"Jauundice": "Jaundice"}, inplace=True)
    if "Family_ASD" in df.columns:
        df.rename(columns={"Family_ASD": "Family_History"}, inplace=True)
 
    # ── Identify target column ─────────────────────────────────
    target_candidates = ["class/asd", "class", "asd", "label", "target"]
    target_col = next((c for c in df.columns if c.lower() in target_candidates), None)
    if target_col is None:
        raise ValueError(f"Could not find target column. Available: {df.columns.tolist()}")
 
    # ── Encode categoricals ────────────────────────────────────
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))
 
    # ── Drop low-value / leakage columns ──────────────────────
    drop_cols = {"result", "used_app_before", target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]
 
    X = df[feature_cols].copy()
    y = df[target_col].copy()
 
    print(f"  Features selected ({len(feature_cols)}): {feature_cols}")
    print(f"  Class distribution before SMOTE: {dict(y.value_counts())}")
 
    # ── SMOTE oversampling ─────────────────────────────────────
    try:
        smote = SMOTE(random_state=42, k_neighbors=min(5, y.value_counts().min() - 1))
        X_res, y_res = smote.fit_resample(X, y)
        print(f"  Class distribution after  SMOTE: {dict(pd.Series(y_res).value_counts())}")
    except ValueError:
        print("  ⚠  SMOTE skipped (too few minority samples) — using sample weights instead.")
        X_res, y_res = X, y
 
    # ── Train/test split ───────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )
 
    # ── Sample weights (additional guard against imbalance) ────
    weights = compute_sample_weight("balanced", y_train)
 
    # ── XGBoost with tuned hyperparameters ────────────────────
    model = XGBClassifier(
        n_estimators      = 300,
        max_depth         = 5,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        min_child_weight  = 3,
        gamma             = 0.1,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = (y_train == 0).sum() / max((y_train == 1).sum(), 1),
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1,
    )
 
    # ── 5-fold stratified cross-validation ────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_res, y_res, cv=cv, scoring="roc_auc")
    print(f"\n  5-Fold CV ROC-AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
 
    # ── Final fit on training set ──────────────────────────────
    model.fit(X_train, y_train, sample_weight=weights)
 
    # ── Evaluate on held-out test set ──────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
 
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
 
    print(f"\n  Test Accuracy : {acc * 100:.2f}%")
    print(f"  Test ROC-AUC  : {auc:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["No ASD", "ASD"]))
 
    # ── Confusion matrix plot ──────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No ASD", "ASD"]).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved → {REPORT_DIR}/confusion_matrix.png")
 
    # ── Save artefacts ─────────────────────────────────────────
    joblib.dump(model,        MODEL_FILE)
    joblib.dump(feature_cols, FEATURES_FILE)
    print(f"\n  Model saved   → {MODEL_FILE}")
    print(f"  Features saved→ {FEATURES_FILE}")
 
 
# ─────────────────────────────────────────────────────────────────
# SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────
def compute_shap(model, df_input: pd.DataFrame, feature_order: list) -> list:
    """
    Return a list of (feature_name, shap_value) sorted by absolute impact.
    """
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(df_input)
    # For binary classifiers shap may return list-of-arrays; take class-1
    if isinstance(sv, list):
        sv = sv[1]
    pairs = sorted(
        zip(feature_order, sv[0]),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return pairs
 
 
def top_aq_features(shap_pairs: list, n: int = 3) -> list:
    """Return names of the top-n AQ features with positive SHAP values."""
    result = []
    for feat, val in shap_pairs:
        if feat.upper().startswith("A") and feat[1:].isdigit() and val > 0:
            result.append(feat.upper())
        if len(result) == n:
            break
    return result
 
 
def plot_shap_bar(shap_pairs: list, child_id: str) -> str:
    """Save a horizontal SHAP importance bar chart and return the filepath."""
    top = shap_pairs[:10]
    features = [p[0] for p in reversed(top)]
    values   = [p[1] for p in reversed(top)]
    colours  = ["#E05252" if v > 0 else "#5294E0" for v in values]
 
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(features, values, color=colours, edgecolor="white", height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP Value  (→ increases risk  |  ← decreases risk)", fontsize=10)
    ax.set_title(f"Feature Contributions — {child_id}", fontsize=12, fontweight="bold")
    ax.tick_params(labelsize=9)
 
    red_patch  = mpatches.Patch(color="#E05252", label="Increases ASD risk")
    blue_patch = mpatches.Patch(color="#5294E0", label="Decreases ASD risk")
    ax.legend(handles=[red_patch, blue_patch], fontsize=9)
 
    plt.tight_layout()
    path = os.path.join(REPORT_DIR, f"shap_{child_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
 
 
# ─────────────────────────────────────────────────────────────────
# RISK TREND GRAPH
# ─────────────────────────────────────────────────────────────────
def plot_risk_trend(history: list, child_id: str) -> str:
    """Plot longitudinal risk trend and return the saved filepath."""
    if len(history) < 2:
        return ""
 
    dates  = [e["timestamp"] for e in history]
    risks  = [e["risk_percent"] for e in history]
    levels = [e["risk_level"]   for e in history]
 
    colour_map = {"HIGH": "#E05252", "MODERATE": "#E0A252", "LOW": "#52C07E"}
    point_colours = [colour_map.get(l, "#888888") for l in levels]
 
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, risks, color="#444444", linewidth=1.5, zorder=1)
    ax.scatter(dates, risks, c=point_colours, s=80, zorder=2, edgecolors="white", linewidths=0.8)
 
    ax.axhline(HIGH_THRESHOLD,     color="#E05252", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(MODERATE_THRESHOLD, color="#E0A252", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.fill_between(range(len(dates)), HIGH_THRESHOLD,     100, alpha=0.05, color="#E05252")
    ax.fill_between(range(len(dates)), MODERATE_THRESHOLD, HIGH_THRESHOLD, alpha=0.05, color="#E0A252")
    ax.fill_between(range(len(dates)), 0, MODERATE_THRESHOLD, alpha=0.05, color="#52C07E")
 
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels([d[:10] for d in dates], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Risk %", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title(f"Longitudinal Risk Trend — {child_id}", fontsize=12, fontweight="bold")
 
    for patch, label, colour in [
        (mpatches.Patch, "HIGH  (≥70%)",      "#E05252"),
        (mpatches.Patch, "MODERATE (30–70%)", "#E0A252"),
        (mpatches.Patch, "LOW  (<30%)",        "#52C07E"),
    ]:
        pass
    handles = [
        mpatches.Patch(color="#E05252", label="HIGH  (≥70%)"),
        mpatches.Patch(color="#E0A252", label="MODERATE (30–70%)"),
        mpatches.Patch(color="#52C07E", label="LOW (<30%)"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper left")
    plt.tight_layout()
 
    path = os.path.join(REPORT_DIR, f"trend_{child_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
 
 
# ─────────────────────────────────────────────────────────────────
# TEXT REPORT
# ─────────────────────────────────────────────────────────────────
def generate_text_report(
    child_id: str,
    observer: str,
    risk_percent: float,
    risk_level: str,
    confidence: float,
    next_date,
    shap_pairs: list,
    top_features: list,
    adaptive_responses: dict,
    followup_data: dict,
    previous_risk,
    shap_img: str,
    trend_img: str,
) -> str:
    """Write a plain-text PDF-ready screening report and return filepath."""
    lines = []
    sep = "─" * 60
    lines += [
        "AUTISM RISK SCREENING REPORT",
        sep,
        f"Child ID       : {child_id}",
        f"Observer       : {observer}",
        f"Timestamp      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sep,
        "PREDICTION SUMMARY",
        sep,
        f"Risk Probability  : {risk_percent:.2f}%",
        f"Risk Level        : {risk_level}",
        f"Model Confidence  : {confidence:.2f}%",
        f"Next Screening    : {next_date}",
    ]
    if previous_risk is not None:
        delta = round(risk_percent - previous_risk, 2)
        direction = "↑ INCREASED" if delta > 0 else "↓ DECREASED"
        lines.append(f"Change vs. Last   : {delta:+.2f}%  {direction}")
        if delta > 20:
            lines.append("⚠  ALERT: Rapid risk escalation detected — consult a specialist.")
    lines += [
        sep,
        "TOP CONTRIBUTING FEATURES (SHAP)",
        sep,
    ]
    for feat, val in shap_pairs[:10]:
        direction = "→ RISK UP" if val > 0 else "→ RISK DOWN"
        lines.append(f"  {feat:<10}  SHAP={val:+.4f}   {direction}")
 
    lines += [
        sep,
        "ADAPTIVE FOLLOW-UP RESPONSES",
        sep,
    ]
    for feat, responses in adaptive_responses.items():
        lines.append(f"  {feat}:")
        for ans in responses:
            lines.append(f"    {'Yes' if ans else 'No'}")
 
    lines += [
        sep,
        "RISK-BASED FOLLOW-UP",
        sep,
    ]
    for key, val in followup_data.items():
        lines.append(f"  {key:<28}: {'Yes' if val else 'No'}")
 
    lines += [
        sep,
        "DISCLAIMER",
        sep,
        "This tool is intended to assist — not replace — professional",
        "clinical diagnosis. Please consult a qualified specialist for",
        "a formal evaluation.",
        sep,
    ]
 
    if shap_img:
        lines.append(f"SHAP Chart  : {shap_img}")
    if trend_img:
        lines.append(f"Trend Chart : {trend_img}")
 
    report_path = os.path.join(
        REPORT_DIR, f"report_{child_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    )
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return report_path
 
 
# ─────────────────────────────────────────────────────────────────
# SCREENING SESSION
# ─────────────────────────────────────────────────────────────────
def run_screening(model, feature_order: list, records: dict) -> dict:
    """
    Conduct one full screening session.
    Returns the updated records dict.
    """
    banner("AUTISM LONGITUDINAL SCREENING SYSTEM  v2.0")
 
    # ── Basic details ──────────────────────────────────────────
    child_id = input("  Enter Child ID           : ").strip()
    observer = input("  Observer (Parent/Teacher): ").strip().capitalize()
 
    if not child_id:
        print("  ⚠  Child ID cannot be empty.")
        return records
 
    # ── AQ-10 Core Questions ───────────────────────────────────
    banner("AQ-10 CORE BEHAVIOURAL SCREENING")
    answers = []
    for code, question in AQ10_QUESTIONS:
        ans = safe_input(f"[{code}] {question}")
        answers.append(ans)
 
    # ── Additional demographic features ───────────────────────
    banner("DEMOGRAPHIC INFORMATION")
    while True:
        try:
            age = int(input("  Age (years): ").strip())
            if 0 < age < 120:
                break
            print("  ⚠  Please enter a realistic age.")
        except ValueError:
            print("  ⚠  Please enter a whole number.")
 
    sex      = yn_to_int(input("  Sex — Male? (yes/no): ").strip())
    jaundice = safe_input("Jaundice at birth?")
    family   = safe_input("Family history of ASD?")
 
    # ── Build model input ──────────────────────────────────────
    raw_input = answers + [age, sex, jaundice, family]
    df_input  = pd.DataFrame([raw_input], columns=feature_order)
 
    # ── Prediction ─────────────────────────────────────────────
    # Raw probability from XGBoost
    raw_prob = model.predict_proba(df_input)[0][1]

    # Temperature scaling (T > 1 compresses logits → keeps probs away from 0/1).
    # T=1.8 is a standard conservative clinical calibration value.
    import math
    T = 1.8
    if raw_prob > 0 and raw_prob < 1:
        logit = math.log(raw_prob / (1 - raw_prob))
        calibrated_logit = logit / T
        prob = 1.0 / (1.0 + math.exp(-calibrated_logit))
    else:
        prob = raw_prob

    # Hard clamp: never report 0% or 100% — a screening tool should
    # never claim absolute certainty in either direction.
    PROB_FLOOR   = 0.05   # clinical minimum — no patient has zero risk
    PROB_CEILING = 0.93   # reserve room for specialist confirmation
    prob = max(PROB_FLOOR, min(PROB_CEILING, prob))

    risk_percent = float(round(prob * 100, 2))
    # Confidence = distance from the 50% decision boundary, scaled to 0-100
    confidence   = float(round(abs(0.5 - prob) * 200, 2))
 
    if risk_percent >= HIGH_THRESHOLD:
        risk_level = "HIGH"
    elif risk_percent >= MODERATE_THRESHOLD:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"
 
    next_date = datetime.now().date() + timedelta(days=RISK_SCHEDULE[risk_level])
 
    # ── SHAP Explainability ────────────────────────────────────
    banner("SHAP EXPLAINABILITY")
    print("  Computing feature contributions…")
    shap_pairs  = compute_shap(model, df_input, feature_order)
    top_feats   = top_aq_features(shap_pairs)
    shap_img    = plot_shap_bar(shap_pairs, child_id)
    print(f"  SHAP chart saved → {shap_img}")
 
    # Compute total absolute SHAP mass for percentage display
    total_abs = sum(abs(v) for _, v in shap_pairs) or 1.0
    FEATURE_LABELS = {
        "a1": "Noticing small sounds (A1)", "a2": "Whole-picture focus (A2)",
        "a3": "Group conversation (A3)", "a4": "Multi-tasking (A4)",
        "a5": "Understanding jokes/sarcasm (A5)", "a6": "Enjoying social chit-chat (A6)",
        "a7": "Imagining story characters (A7)", "a8": "Making new friends (A8)",
        "a9": "Noticing patterns (A9)", "a10": "Understanding others intentions (A10)",
        "age": "Age", "sex": "Sex", "jaundice": "Jaundice at birth",
        "family_history": "Family history of ASD",
    }
    print("\n  Top contributing features (SHAP):")
    print(f"  {'Feature':<32} {'Direction':<12} {'Signal%':>8}  Bar")
    print(f"  {chr(45)*70}")
    for feat, val in shap_pairs[:8]:
        label     = FEATURE_LABELS.get(str(feat).lower(), str(feat))
        bar_len   = int(abs(val) / total_abs * 400)
        bar       = chr(9608) * min(bar_len, 30)
        direction = "RISK UP  " if val > 0 else "RISK DOWN"
        pct       = abs(val) / total_abs * 100
        print(f"  {label:<32} {direction}  {pct:6.1f}%  {bar}")
    print()
 
    # ── Adaptive Follow-up (SHAP-guided) ──────────────────────
    banner("ADAPTIVE FOLLOW-UP QUESTIONS")
    adaptive_responses = {}
    max_q = 2 if risk_level == "HIGH" else 1
 
    for feat in top_feats:
        print(f"\n  — Follow-up for {feat} —")
        adaptive_responses[feat] = []
        for q in SHAP_FOLLOWUP.get(feat, [])[:max_q]:
            adaptive_responses[feat].append(safe_input(q))
 
    # ── Risk-level Follow-up ───────────────────────────────────
    banner(f"RISK-BASED FOLLOW-UP  [{risk_level}]")
    followup_data = {}
    for key, question in RISK_BASED_QUESTIONS(risk_level):
        followup_data[key] = safe_input(question)
 
    # ── Longitudinal storage ───────────────────────────────────
    if child_id not in records:
        records[child_id] = []
 
    previous_risk = records[child_id][-1]["risk_percent"] if records[child_id] else None
 
    entry = {
        "timestamp"           : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "observer"            : observer,
        "risk_percent"        : risk_percent,
        "risk_level"          : risk_level,
        "confidence"          : confidence,
        "next_screening_date" : str(next_date),
        "answers"             : answers,
        "age"                 : age,
        "sex"                 : sex,
        "jaundice"            : jaundice,
        "family_history"      : family,
        "shap_top_features"   : top_feats,
        "adaptive_responses"  : adaptive_responses,
        "followup"            : followup_data,
    }
    records[child_id].append(entry)
    save_records(records)
 
    # ── Risk trend graph ───────────────────────────────────────
    trend_img = plot_risk_trend(records[child_id], child_id)
    if trend_img:
        print(f"\n  Trend chart saved → {trend_img}")
 
    # ── Text report ────────────────────────────────────────────
    report_path = generate_text_report(
        child_id, observer, risk_percent, risk_level, confidence,
        next_date, shap_pairs, top_feats, adaptive_responses,
        followup_data, previous_risk, shap_img, trend_img,
    )
 
    # ── Console summary ────────────────────────────────────────
    banner("RESULT SUMMARY")
    print(f"  Risk Probability  : {risk_percent:.2f}%")
    print(f"  Risk Level        : {risk_level}")
    print(f"  Model Confidence  : {confidence:.2f}%")
    print(f"  Next Screening    : {next_date}")
 
    if previous_risk is not None:
        delta = round(risk_percent - previous_risk, 2)
        tag   = "↑ INCREASED" if delta > 0 else "↓ DECREASED"
        print(f"\n  Change vs. last   : {delta:+.2f}%  {tag}")
        if delta > 20:
            print("  ⚠  ALERT: Rapid risk escalation — please consult a specialist.")
 
    print(f"\n  Report saved      → {report_path}")
    print(f"  Records updated   → {RECORDS_FILE}")
    print(f"\n  ─ Screening complete. Next session: {next_date} ─\n")
 
    return records
 
 
def RISK_BASED_QUESTIONS(level: str):
    """Return follow-up (key, question) pairs for the given risk level."""
    return RISK_FOLLOWUP.get(level, [])
 
 
# ─────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────
def main():
    # Force retraining once to resolve the feature name mismatch
    RETRAIN_FOR_CASE = True
    if RETRAIN_FOR_CASE or not (os.path.exists(MODEL_FILE) and os.path.exists(FEATURES_FILE)):
        print("\n  Updating model to resolve feature name/case mismatch…")
        train_and_save_model()
 
    # Step 2 — Load model & features
    model         = joblib.load(MODEL_FILE)
    feature_order = joblib.load(FEATURES_FILE)
 
    # Step 3 — Load existing records
    records = load_records()
 
    # Step 4 — Run screening loop
    while True:
        records = run_screening(model, feature_order, records)
        again = input("  Screen another child? (yes/no): ").strip().lower()
        if again not in {"yes", "y"}:
            print("\n  ── Session ended. Goodbye! ──\n")
            break
 
 
if __name__ == "__main__":
    main()
