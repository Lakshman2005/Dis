// checker.js — API-connected Symptom Checker
// Calls GET /api/symptoms to load tags, POST /api/predict for results

let allSymptoms   = [];
let selectedSymptoms = new Set();
let filteredSymptoms = [];

const searchInput  = document.getElementById('symptomSearch');
const symptomGrid  = document.getElementById('symptomGrid');
const selectedList = document.getElementById('selectedList');
const selectedCount= document.getElementById('selectedCount');
const predictBtn   = document.getElementById('predictBtn');
const resultSection= document.getElementById('resultSection');
const loaderSection= document.getElementById('loaderSection');

// ── Fetch symptom list from API ───────────────────────────────────────────────
async function loadSymptoms() {
  symptomGrid.innerHTML = '<p style="color:var(--text-secondary);font-size:0.85rem;padding:8px;">Loading symptoms from API…</p>';
  try {
    const res  = await fetch(`${window.API_BASE}/symptoms`);
    const data = await res.json();
    allSymptoms      = data.symptoms;
    filteredSymptoms = [...allSymptoms];
    renderSymptoms();
  } catch {
    // Fallback: basic symptom list if API offline
    allSymptoms = ['itching','skin_rash','fever','chills','joint_pain','stomach_pain',
      'vomiting','fatigue','weight_loss','cough','high_fever','breathlessness','sweating',
      'headache','nausea','loss_of_appetite','back_pain','diarrhoea','mild_fever',
      'chest_pain','dizziness','cramps','muscle_pain','runny_nose','congestion',
      'burning_micturition','abdominal_pain','constipation','yellowish_skin','dark_urine'];
    filteredSymptoms = [...allSymptoms];
    renderSymptoms();
    showToast('⚠️ API offline — using fallback symptom list', 'error');
  }
}

// ── Render symptom chips ──────────────────────────────────────────────────────
function renderSymptoms() {
  symptomGrid.innerHTML = '';
  filteredSymptoms.forEach(sym => {
    const tag = document.createElement('div');
    tag.className = 'symptom-tag' + (selectedSymptoms.has(sym) ? ' selected' : '');
    tag.textContent = sym.replace(/_/g, ' ');
    tag.addEventListener('click', () => toggleSymptom(sym));
    symptomGrid.appendChild(tag);
  });
}

function toggleSymptom(sym) {
  selectedSymptoms.has(sym) ? selectedSymptoms.delete(sym) : selectedSymptoms.add(sym);
  renderSymptoms();
  renderSelected();
}

function renderSelected() {
  selectedList.innerHTML = '';
  selectedCount.textContent = selectedSymptoms.size;

  if (selectedSymptoms.size === 0) {
    selectedList.innerHTML = '<span style="color:var(--text-secondary);font-size:0.85rem;">No symptoms selected yet.</span>';
  } else {
    selectedSymptoms.forEach(sym => {
      const chip = document.createElement('div');
      chip.className = 'sel-chip';
      chip.innerHTML = `${sym.replace(/_/g,' ')} <span class="remove" data-sym="${sym}">×</span>`;
      chip.querySelector('.remove').addEventListener('click', e => {
        selectedSymptoms.delete(e.target.dataset.sym);
        renderSymptoms(); renderSelected();
      });
      selectedList.appendChild(chip);
    });
  }
  predictBtn.disabled = selectedSymptoms.size < 2;
}

// ── Search ────────────────────────────────────────────────────────────────────
searchInput.addEventListener('input', () => {
  const q = searchInput.value.toLowerCase().replace(/ /g,'_');
  filteredSymptoms = allSymptoms.filter(s => s.includes(q));
  renderSymptoms();
});

// ── Predict (POST /api/predict) ───────────────────────────────────────────────
predictBtn.addEventListener('click', async () => {
  if (selectedSymptoms.size < 2) return;
  resultSection.style.display = 'none';
  loaderSection.style.display = 'block';
  predictBtn.disabled = true;

  try {
    const res  = await fetch(`${window.API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symptoms: [...selectedSymptoms] })
    });
    const data = await res.json();

    if (!res.ok) {
      showToast('⚠️ ' + (data.error || 'Prediction failed'), 'error');
      loaderSection.style.display = 'none';
      predictBtn.disabled = false;
      return;
    }

    loaderSection.style.display = 'none';
    renderResult(data);
    resultSection.style.display = 'block';
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch {
    loaderSection.style.display = 'none';
    predictBtn.disabled = false;
    showToast('❌ Cannot reach backend API. Is it running on port 5000?', 'error');
  } finally {
    predictBtn.disabled = false;
  }
});

// ── Render Result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const p = data.prediction;
  document.getElementById('resultDisease').textContent = p.disease;
  document.getElementById('resultConf').textContent =
    `Confidence: ${p.confidence}% · Model: ${p.model_used} · ${p.inference_ms}ms`;

  // Alternative model comparison
  const altEl = document.getElementById('altModels');
  if (altEl && data.alternatives) {
    altEl.innerHTML = `
      <span style="color:var(--text-secondary);font-size:0.8rem;">
        🌳 DT: <b style="color:var(--accent)">${data.alternatives.decision_tree.disease}</b> (${data.alternatives.decision_tree.confidence}%)
        &nbsp;|&nbsp;
        🧮 SVC: <b style="color:var(--accent2)">${data.alternatives.svc.disease}</b> (${data.alternatives.svc.confidence}%)
      </span>`;
  }

  const rec = data.recommendations;
  document.getElementById('medList').innerHTML =
    (rec.medicines || []).map(m => `<li>${m}</li>`).join('');
  document.getElementById('precList').innerHTML =
    (rec.precautions || []).map(p => `<li>${p}</li>`).join('');

  const topEl = document.getElementById('importantSymptoms');
  if (topEl) {
    topEl.textContent = data.top_symptoms.length
      ? data.top_symptoms.map(([s]) => s.replace(/_/g,' ')).join(', ')
      : [...selectedSymptoms].slice(0,5).map(s=>s.replace(/_/g,' ')).join(', ');
  }

  const matchEl = document.getElementById('symptomsMatched');
  if (matchEl) matchEl.textContent = `${data.symptoms_matched} of ${data.symptoms_provided.length} symptoms matched`;
}

// ── Reset ─────────────────────────────────────────────────────────────────────
document.getElementById('resetBtn').addEventListener('click', () => {
  selectedSymptoms.clear();
  searchInput.value = '';
  filteredSymptoms = [...allSymptoms];
  renderSymptoms(); renderSelected();
  resultSection.style.display = 'none';
});

// ── Init ─────────────────────────────────────────────────────────────────────
renderSelected();
loadSymptoms();
