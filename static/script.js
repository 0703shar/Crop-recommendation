// ---------------------------------------------------------------------
// Furrow — frontend logic
// ---------------------------------------------------------------------

const form = document.getElementById('recommend-form');
const submitBtn = document.getElementById('submit-btn');

const emptyState = document.getElementById('results-empty');
const loadingState = document.getElementById('results-loading');
const resultsList = document.getElementById('results-list');
const resultsSub = document.getElementById('results-sub');

// Sync each slider's live numeric readout as it moves
document.querySelectorAll('input[type="range"]').forEach((slider) => {
  const valueEl = document.getElementById('val-' + slider.name);
  slider.addEventListener('input', () => {
    valueEl.textContent = formatNumber(slider.value, slider.step);
  });
});

function formatNumber(value, step) {
  const n = parseFloat(value);
  if (step && parseFloat(step) < 1) return n.toFixed(1);
  return Math.round(n).toString();
}

function setState(state) {
  emptyState.classList.add('hidden');
  loadingState.classList.add('hidden');
  resultsList.classList.add('hidden');
  if (state === 'empty') emptyState.classList.remove('hidden');
  if (state === 'loading') loadingState.classList.remove('hidden');
  if (state === 'results') resultsList.classList.remove('hidden');
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  const formData = new FormData(form);
  const payload = {};
  formData.forEach((value, key) => { payload[key] = value; });

  submitBtn.disabled = true;
  submitBtn.textContent = 'Analyzing…';
  setState('loading');

  try {
    const res = await fetch('/api/recommend', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || 'Something went wrong.');
    }

    renderResults(data.recommendations);
  } catch (err) {
    renderError(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Analyze field';
  }
});

function renderError(message) {
  resultsSub.textContent = 'Could not complete the analysis.';
  resultsList.innerHTML = `<li class="error-banner">${escapeHtml(message)}</li>`;
  setState('results');
}

function renderResults(recs) {
  resultsSub.textContent = `${recs.length} candidate crop${recs.length === 1 ? '' : 's'}, ranked by expected profit per hectare.`;
  resultsList.innerHTML = '';

  recs.forEach((r, i) => {
    const li = document.createElement('li');
    li.className = 'result-card' + (i === 0 ? ' best' : '');

    const profitClass = r.z_profit < 0 ? 'profit-value negative' : 'profit-value';
    const suitabilityPct = Math.round(r.suitability_prob * 100);

    const chips = r.explanation_top_features.map(
      (f) => `<span class="feature-chip">${escapeHtml(f.feature)}</span>`
    ).join('');

    li.innerHTML = `
      <div class="result-top">
        <div>
          <div class="result-name-row">
            <span class="rank-num">${i + 1}</span>
            <span class="crop-name">${escapeHtml(r.crop)}</span>
            ${i === 0 ? '<span class="best-tag">BEST BET</span>' : ''}
          </div>
          <div class="suitability-bar" style="width:220px;">
            <div class="suitability-fill" style="width:${suitabilityPct}%;"></div>
          </div>
        </div>
        <div class="profit-figure">
          <div class="${profitClass}">${formatCurrency(r.z_profit)}</div>
          <div class="profit-label">Expected profit / ha</div>
        </div>
      </div>

      <div class="result-details">
        <div class="metric-grid">
          <div class="metric-item">
            <div class="metric-label">Suitability</div>
            <div class="metric-value">${suitabilityPct}%</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Predicted yield</div>
            <div class="metric-value">${r.predicted_yield_t_ha} t/ha</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Forecast price</div>
            <div class="metric-value">${formatCurrency(r.price_forecast)}</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Input cost</div>
            <div class="metric-value">${formatCurrency(r.estimated_cost)}</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Expected revenue</div>
            <div class="metric-value">${formatCurrency(r.expected_revenue)}</div>
          </div>
        </div>
        <div class="top-features">
          Features that most influenced the suitability model:
          <div class="feature-chips">${chips}</div>
        </div>
      </div>
    `;

    li.querySelector('.result-top').addEventListener('click', () => {
      li.classList.toggle('expanded');
    });

    resultsList.appendChild(li);
  });

  setState('results');
  if (recs.length) resultsList.children[0].classList.add('expanded');
}

function formatCurrency(n) {
  const sign = n < 0 ? '-' : '';
  return sign + '₹' + Math.abs(n).toFixed(2);
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}
