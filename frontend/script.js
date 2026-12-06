const form = document.getElementById('predictionForm');
const submitBtn = document.getElementById('submitBtn');
const resultEmpty = document.getElementById('resultEmpty');
const resultOutput = document.getElementById('resultOutput');

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = 'Running model…';
  const values = Object.fromEntries(new FormData(form).entries());
  for (const key of Object.keys(values)) values[key] = Number(values[key]);
  try {
    const response = await fetch('/api/predict', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(values)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed');
    resultEmpty.classList.add('hidden');
    resultOutput.classList.remove('hidden','risk');
    if (data.prediction === 1) resultOutput.classList.add('risk');
    document.getElementById('resultTitle').textContent =
      data.prediction ? 'Risk pattern detected' : 'No risk pattern detected';
    document.getElementById('resultMessage').textContent = data.message;
    document.getElementById('probability').textContent = data.probability + '%';
    document.getElementById('probBar').style.width = data.probability + '%';
    document.getElementById('resultIcon').textContent = data.prediction ? '!' : '♥';
  } catch (error) {
    alert(error.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = 'Run DNN Prediction <b>→</b>';
  }
});

async function loadMetrics() {
  try {
    const res = await fetch('/api/metrics');
    const data = await res.json();
    document.getElementById('accuracy').textContent = data.accuracy + '%';
    document.getElementById('samples').textContent = data.test_samples;
    document.getElementById('matrix').innerHTML = data.confusion_matrix.flat()
      .map(v => `<div>${v}</div>`).join('');
  } catch (e) { console.error(e); }
}
document.querySelectorAll('.nav').forEach(button => {
  button.addEventListener('click', () => {
    document.querySelectorAll('.nav').forEach(b => b.classList.remove('active'));
    button.classList.add('active');
    const analytics = button.dataset.view === 'analytics';
    document.getElementById('predictView').classList.toggle('hidden', analytics);
    document.getElementById('analyticsView').classList.toggle('hidden', !analytics);
    if (analytics) loadMetrics();
  });
});
