"""
app.py — HealthBot AI Flask Backend
Endpoints:
  GET  /api/health          → server status
  GET  /api/symptoms        → list of all 132 symptoms
  GET  /api/metrics         → model performance metrics
  POST /api/predict         → { symptoms: [...] } → disease + medicines + precautions
  GET  /api/diseases        → all disease names
"""
import os, json, time, re
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

# ── NLTK (graceful fallback if offline) ──────────────────────────────────────
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    for res in ['wordnet','stopwords','punkt']:
        try: nltk.data.find(f'corpora/{res}')
        except LookupError: nltk.download(res, quiet=True)
    lemmatizer = WordNetLemmatizer()
    STOP_WORDS  = set(stopwords.words('english'))
    NLP_ENABLED = True
except Exception:
    NLP_ENABLED = False

# ── Paths ────────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, 'models')
DATA_DIR  = os.path.join(BASE, 'data')

# ── Load saved artifacts ─────────────────────────────────────────────────────
def load_or_abort(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{name}' not found. Run:  python backend/train.py  first.")
    return joblib.load(path)

dt_model = load_or_abort(os.path.join(MODEL_DIR, 'decision_tree.pkl'), 'decision_tree.pkl')
svc_model = load_or_abort(os.path.join(MODEL_DIR, 'svc.pkl'),           'svc.pkl')
le        = load_or_abort(os.path.join(MODEL_DIR, 'label_encoder.pkl'), 'label_encoder.pkl')

with open(os.path.join(DATA_DIR, 'symptoms.json'))       as f: ALL_SYMPTOMS = json.load(f)
with open(os.path.join(DATA_DIR, 'recommendations.json')) as f: RECOMMENDATIONS = json.load(f)
with open(os.path.join(DATA_DIR, 'metrics.json'))         as f: METRICS = json.load(f)

SYMPTOM_INDEX = {s: i for i, s in enumerate(ALL_SYMPTOMS)}

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ── NLP helpers ───────────────────────────────────────────────────────────────
def _normalise(token: str) -> str:
    """Lowercase, strip punctuation, lemmatise if NLTK available."""
    token = token.lower().strip()
    token = re.sub(r'[^a-z_ ]', '', token)
    token = token.replace(' ', '_')
    if NLP_ENABLED:
        token = lemmatizer.lemmatize(token)
    return token

def symptoms_to_vector(symptom_list: list) -> np.ndarray:
    """Map a list of symptom strings to the 132-dim binary feature vector."""
    vec = np.zeros(len(ALL_SYMPTOMS), dtype=int)
    for sym in symptom_list:
        norm = _normalise(sym)
        if norm in SYMPTOM_INDEX:
            vec[SYMPTOM_INDEX[norm]] = 1
        else:
            # fuzzy substring match
            for known in ALL_SYMPTOMS:
                if norm in known or known in norm:
                    vec[SYMPTOM_INDEX[known]] = 1
                    break
    return vec

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'nlp_enabled': NLP_ENABLED,
        'models_loaded': True,
        'symptom_count': len(ALL_SYMPTOMS)
    })

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    q = request.args.get('q', '').lower()
    results = [s for s in ALL_SYMPTOMS if q in s] if q else ALL_SYMPTOMS
    return jsonify({'symptoms': results, 'total': len(results)})

@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    return jsonify({'diseases': list(le.classes_)})

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    return jsonify(METRICS)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True) or {}
    symptoms = data.get('symptoms', [])

    if not symptoms:
        return jsonify({'error': 'No symptoms provided. Send {"symptoms": ["fever","headache",...]}'}), 400
    if len(symptoms) < 2:
        return jsonify({'error': 'Please provide at least 2 symptoms for a reliable prediction.'}), 400

    vec = symptoms_to_vector(symptoms)
    if vec.sum() == 0:
        return jsonify({'error': 'None of the provided symptoms were recognised. Try using symptom names from /api/symptoms.'}), 400

    t0 = time.perf_counter()

    # Decision Tree prediction
    dt_pred_idx  = dt_model.predict(vec.reshape(1, -1))[0]
    dt_proba     = dt_model.predict_proba(vec.reshape(1, -1))[0]
    dt_conf      = float(np.max(dt_proba))
    dt_disease   = le.inverse_transform([dt_pred_idx])[0]

    # SVC prediction
    svc_pred_idx = svc_model.predict(vec.reshape(1, -1))[0]
    svc_proba    = svc_model.predict_proba(vec.reshape(1, -1))[0]
    svc_conf     = float(np.max(svc_proba))
    svc_disease  = le.inverse_transform([svc_pred_idx])[0]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    # Select best model
    if svc_conf >= dt_conf:
        final_disease = svc_disease
        final_conf    = svc_conf
        winning_model = 'SVC (RBF)'
    else:
        final_disease = dt_disease
        final_conf    = dt_conf
        winning_model = 'Decision Tree'

    # Feature importance (Decision Tree)
    importances = dt_model.feature_importances_
    top_features = sorted(
        [(ALL_SYMPTOMS[i], round(float(importances[i]), 4)) for i in np.where(vec == 1)[0] if importances[i] > 0],
        key=lambda x: -x[1]
    )[:5]

    rec = RECOMMENDATIONS.get(final_disease, {
        'medicines': ['Consult a physician'],
        'precautions': ['Seek professional medical advice']
    })

    return jsonify({
        'prediction': {
            'disease':     final_disease,
            'confidence':  round(final_conf * 100, 1),
            'model_used':  winning_model,
            'inference_ms': elapsed_ms
        },
        'alternatives': {
            'decision_tree': {'disease': dt_disease, 'confidence': round(dt_conf*100,1)},
            'svc':           {'disease': svc_disease, 'confidence': round(svc_conf*100,1)}
        },
        'recommendations': rec,
        'top_symptoms': top_features,
        'symptoms_matched': int(vec.sum()),
        'symptoms_provided': symptoms
    })

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n[HealthBot AI] Backend starting...")
    print(f"  Models   : Decision Tree + SVC (RBF)")
    print(f"  Symptoms : {len(ALL_SYMPTOMS)}")
    print(f"  NLP      : {'NLTK enabled' if NLP_ENABLED else 'basic'}")
    print(f"  Endpoints:")
    print(f"    GET  http://localhost:5000/api/health")
    print(f"    GET  http://localhost:5000/api/symptoms")
    print(f"    GET  http://localhost:5000/api/metrics")
    print(f"    POST http://localhost:5000/api/predict")
    print(f"  Frontend : open frontend/index.html\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
