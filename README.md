# HealthBot AI — Disease Detection & Medicine Recommendation

> AI-powered health bot using NLP + Machine Learning (Decision Tree & SVC) for symptom-based disease prediction and medicine recommendation.  
> **Mohan Babu University, Dept. of CSE** — Academic Research Project

---

## Project Structure

```
Dis/
├── backend/                        ← Python Flask REST API
│   ├── app.py                      ← Main Flask server (port 5000)
│   ├── train.py                    ← Model training script (run once)
│   ├── requirements.txt            ← Python dependencies
│   ├── models/
│   │   ├── decision_tree.pkl       ← Trained Decision Tree model
│   │   ├── svc.pkl                 ← Trained SVC (RBF) model
│   │   └── label_encoder.pkl       ← Disease label encoder
│   └── data/
│       ├── symptoms.json           ← 130 symptom features
│       ├── recommendations.json    ← Disease → medicines & precautions
│       └── metrics.json            ← Model performance metrics
│
├── frontend/                       ← Static HTML/CSS/JS website
│   ├── index.html                  ← Home page
│   ├── about.html                  ← About & team
│   ├── features.html               ← Feature overview & model comparison
│   ├── checker.html                ← Live symptom checker (calls API)
│   ├── dashboard.html              ← Performance charts (calls API)
│   ├── contact.html                ← Contact form
│   ├── css/
│   │   └── style.css               ← Global design system
│   └── js/
│       ├── main.js                 ← Shared: theme, nav, API badge, toasts
│       ├── checker.js              ← Symptom selection + POST /api/predict
│       └── dashboard.js            ← Chart.js charts from GET /api/metrics
│
├── main.tex                        ← IEEE conference paper (LaTeX source)
├── references.bib                  ← Bibliography
├── main.pdf                        ← Compiled research paper
├── generate_viz.py                 ← Script to regenerate chart images
├── parse_pdfs.py                   ← PDF text extraction utility
├── accuracy_comparison.png         ← Model accuracy chart (for paper)
├── confusion_matrix.png            ← Confusion matrix (for paper)
├── loss_curve.png                  ← Training loss curve (for paper)
├── symptom_importance.png          ← Feature importance chart (for paper)
├── system_architecture.png         ← Architecture diagram (for paper)
└── workflow_diagram.png            ← Preprocessing pipeline diagram (for paper)
```

---

## Quick Start

### 1. Install backend dependencies
```bash
pip install -r backend/requirements.txt
```

### 2. Train the ML models (run once)
```bash
python backend/train.py
```
This generates `backend/models/*.pkl` and `backend/data/*.json`.

### 3. Start the Flask backend
```bash
python backend/app.py
# API running at http://localhost:5000
```

### 4. Serve the frontend
```bash
python -m http.server 3030 --directory frontend
# Open http://localhost:3030 in browser
```

---

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/api/health` | Server status, NLP & model status |
| `GET`  | `/api/symptoms?q=` | Searchable list of all 130 symptoms |
| `GET`  | `/api/metrics` | Model accuracy, precision, recall, F1 |
| `POST` | `/api/predict` | `{ "symptoms": ["fever", "cough"] }` → prediction + medicines |

### Example: POST /api/predict
```json
// Request
{ "symptoms": ["high_fever", "chills", "joint_pain", "vomiting"] }

// Response
{
  "prediction": {
    "disease": "Dengue",
    "confidence": 94.2,
    "model_used": "SVC (RBF)",
    "inference_ms": 0.38
  },
  "alternatives": {
    "decision_tree": { "disease": "Dengue", "confidence": 89.1 },
    "svc":           { "disease": "Dengue", "confidence": 94.2 }
  },
  "recommendations": {
    "medicines": ["Paracetamol", "IV Fluids", "Electrolytes"],
    "precautions": ["Use mosquito repellent", "Full-sleeve clothing", ...]
  },
  "top_symptoms": [["high_fever", 0.25], ["joint_pain", 0.18], ...],
  "symptoms_matched": 4
}
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.11, Flask 3.0, Flask-CORS |
| **ML Models** | scikit-learn (DecisionTreeClassifier, SVC/RBF) |
| **NLP** | NLTK (tokenisation, lemmatisation, stopwords) |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (ES6+) |
| **Charts** | Chart.js 4.4 |
| **Paper** | LaTeX (IEEEtran), BibTeX |

---

## Model Performance

| Metric | Decision Tree | SVC (RBF) ★ |
|--------|--------------|-------------|
| Accuracy | 86.8% | **96.7%** |
| Weighted Precision | ~86% | ~96% |
| Inference Time | 0.15 ms | 0.42 ms |
| Disease Classes | 41 | 41 |
| Symptom Features | 130 | 130 |

---

## Team

| Name | Role |
|------|------|
| Dr. N.V. Chinna Samy | Professor & Project Guide |
| N D Adithya | UG Scholar |
| Noorbash Shaik Rasheed | UG Scholar |
| Manukonda Satyanarayana Reddy | UG Scholar |
| Manoj Nasina | UG Scholar |

> **Medical Disclaimer:** This system provides preliminary AI-generated guidance for educational purposes only. It is not a substitute for professional medical diagnosis or treatment.
