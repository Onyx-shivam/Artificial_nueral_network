"""
Neural predictor: Flask app that serves ANN_.pkl (a Keras Sequential model).

The pickle is read with a restricted unpickler and the network is evaluated with
NumPy, so the app does not need TensorFlow. That keeps the Render build small
and fast, and it fits inside the free instance's memory.

Files that must sit next to this app.py:
    ANN_.pkl           your model (the name is case-sensitive on Render)
    scaler.pkl         optional, only if you scaled the inputs when you trained
"""

import io
import json
import math
import os
import pickle
import zipfile

import h5py
import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ANN_.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")  # optional

# ----------------------------------------------------------------------------
# EDIT THIS SECTION: names, labels and the two outcomes shown on the page
# ----------------------------------------------------------------------------
APP_TITLE = "Customer churn predictor"
POSITIVE_LABEL = "Likely to leave"   # shown when probability >= THRESHOLD
NEGATIVE_LABEL = "Likely to stay"    # shown when probability <  THRESHOLD
THRESHOLD = 0.5

# Order matches the training columns. Dropdown values are the numbers the model
# was trained on (Geography and Gender use LabelEncoder's alphabetical order).
FEATURES = [
    {"name": "CreditScore", "label": "Credit score", "hint": "e.g. 650"},
    {"name": "Geography", "label": "Country",
     "options": {"0": "France", "1": "Germany", "2": "Spain"}},
    {"name": "Gender", "label": "Gender", "options": {"0": "Female", "1": "Male"}},
    {"name": "Age", "label": "Age", "hint": "e.g. 38"},
    {"name": "Tenure", "label": "Tenure (years)", "hint": "e.g. 5"},
    {"name": "Balance", "label": "Account balance", "hint": "e.g. 60000"},
    {"name": "NumOfProducts", "label": "Number of products", "hint": "e.g. 2"},
    {"name": "HasCrCard", "label": "Has a credit card", "options": {"1": "Yes", "0": "No"}},
    {"name": "IsActiveMember", "label": "Is an active member", "options": {"1": "Yes", "0": "No"}},
    {"name": "EstimatedSalary", "label": "Estimated salary", "hint": "e.g. 70000"},
]
# ----------------------------------------------------------------------------


# ---------------------------- model loading ---------------------------------
class _SequentialStub:
    """Stands in for keras Sequential while unpickling: returns the raw archive."""

    @staticmethod
    def _unpickle_model(archive_bytes):
        return archive_bytes


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "keras.src.models.sequential" and name == "Sequential":
            return _SequentialStub
        if module == "builtins" and name == "getattr":
            return getattr
        if module in ("io", "_io") and name == "BytesIO":
            return io.BytesIO
        raise pickle.UnpicklingError(f"Blocked unexpected object: {module}.{name}")


def _activate(name, x):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    if name in ("linear", None):
        return x
    if name == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    raise ValueError(f"Activation '{name}' is not supported by this app")


def load_network(path):
    with open(path, "rb") as fh:
        raw = _RestrictedUnpickler(fh).load()
    archive = zipfile.ZipFile(io.BytesIO(raw.getvalue() if hasattr(raw, "getvalue") else raw))
    config = json.loads(archive.read("config.json"))
    weights = h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r")

    layers = []
    for layer in config["config"]["layers"]:
        kind, cfg = layer["class_name"], layer["config"]
        if kind in ("InputLayer", "Dropout"):
            continue
        if kind != "Dense":
            raise ValueError(f"Layer type '{kind}' is not supported by this app")
        group = weights[f"layers/{cfg['name']}/vars"]
        kernel = np.array(group["0"], dtype=np.float64)
        bias = np.array(group["1"], dtype=np.float64) if cfg.get("use_bias", True) else 0.0
        layers.append((kernel, bias, cfg.get("activation")))
    return layers


def load_scaler(path):
    if not os.path.exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception as exc:  # the app still runs without it
        print(f"Could not load scaler.pkl: {exc}")
        return None


NETWORK = load_network(MODEL_PATH)
SCALER = load_scaler(SCALER_PATH)
N_INPUTS = NETWORK[0][0].shape[0]
ARCHITECTURE = " \u2192 ".join(
    [str(N_INPUTS)] + [str(k.shape[1]) for k, _, _ in NETWORK]
)

if len(FEATURES) != N_INPUTS:
    raise RuntimeError(
        f"The model expects {N_INPUTS} inputs but FEATURES lists {len(FEATURES)}."
    )


def predict_probability(values):
    x = np.array(values, dtype=np.float64).reshape(1, -1)
    if SCALER is not None:
        x = SCALER.transform(x)
    for kernel, bias, activation in NETWORK:
        x = _activate(activation, x @ kernel + bias)
    return float(x.ravel()[0])


# ------------------------------- web app ------------------------------------
app = Flask(__name__)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Sora:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --ink: #0b0820;
    --ink-2: #14103a;
    --indigo: #6a63ff;
    --violet: #9b6bff;
    --aqua: #2ee6c8;
    --rose: #ff5c93;
    --text: #ece9ff;
    --muted: #a39fcf;
    --line: rgba(255, 255, 255, 0.09);
    --glass: rgba(22, 17, 58, 0.58);
  }
  * { box-sizing: border-box; }
  html { color-scheme: dark; }
  body {
    margin: 0;
    min-height: 100vh;
    font-family: "DM Sans", system-ui, sans-serif;
    color: var(--text);
    background:
      radial-gradient(900px 600px at 12% -10%, rgba(106, 99, 255, 0.45), transparent 60%),
      radial-gradient(800px 560px at 100% 8%, rgba(46, 230, 200, 0.22), transparent 60%),
      radial-gradient(900px 700px at 70% 110%, rgba(255, 92, 147, 0.22), transparent 60%),
      linear-gradient(180deg, var(--ink), var(--ink-2));
    background-attachment: fixed;
    -webkit-font-smoothing: antialiased;
  }
  #net { position: fixed; inset: 0; z-index: 0; pointer-events: none; }
  .wrap { position: relative; z-index: 1; max-width: 1120px; margin: 0 auto; padding: 56px 24px 48px; }

  header { max-width: 640px; margin-bottom: 36px; }
  h1 {
    font-family: "Sora", sans-serif;
    font-weight: 700;
    font-size: clamp(2.2rem, 5.2vw, 3.6rem);
    line-height: 1.06;
    letter-spacing: -0.02em;
    margin: 0 0 16px;
    background: linear-gradient(100deg, #ffffff 10%, #c9c4ff 55%, var(--aqua) 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  header p { margin: 0; color: var(--muted); font-size: 1.05rem; line-height: 1.6; max-width: 52ch; }

  .layout { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 24px; align-items: start; }
  .card {
    background: var(--glass);
    border: 1px solid var(--line);
    border-radius: 24px;
    padding: 28px;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 30px 80px rgba(4, 2, 24, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }

  form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px 16px; }
  .field { display: flex; flex-direction: column; gap: 7px; }
  .lbl { font-size: 0.9rem; font-weight: 500; color: #d6d2ff; }
  input, select {
    width: 100%;
    font: inherit;
    color: var(--text);
    background: rgba(8, 6, 30, 0.6);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 13px 14px;
    transition: border-color 0.2s, box-shadow 0.2s, background 0.2s;
  }
  input::placeholder { color: #6f6a9e; }
  input:hover, select:hover { border-color: rgba(155, 107, 255, 0.45); }
  input:focus-visible, select:focus-visible, button:focus-visible {
    outline: none;
    border-color: var(--aqua);
    box-shadow: 0 0 0 3px rgba(46, 230, 200, 0.28);
  }
  select option { background: var(--ink-2); }

  .actions { grid-column: 1 / -1; display: flex; gap: 12px; margin-top: 6px; }
  button {
    font: inherit; font-weight: 600; cursor: pointer; border: 0; border-radius: 14px; padding: 15px 22px;
    transition: transform 0.15s, box-shadow 0.2s, opacity 0.2s;
  }
  .primary {
    flex: 1;
    color: #08051c;
    background: linear-gradient(120deg, var(--aqua), #7cf0dc 40%, #b9a8ff);
    box-shadow: 0 12px 34px rgba(46, 230, 200, 0.28);
  }
  .primary:hover { transform: translateY(-2px); box-shadow: 0 16px 40px rgba(46, 230, 200, 0.4); }
  .primary:disabled { opacity: 0.6; cursor: progress; transform: none; }
  .ghost { color: var(--text); background: rgba(255, 255, 255, 0.06); border: 1px solid var(--line); }
  .ghost:hover { background: rgba(255, 255, 255, 0.11); }

  .result { position: sticky; top: 24px; text-align: center; }
  .ring { position: relative; width: 210px; height: 210px; margin: 6px auto 20px; }
  .ring svg { width: 100%; height: 100%; transform: rotate(-90deg); overflow: visible; }
  .ring .track { fill: none; stroke: rgba(255, 255, 255, 0.08); stroke-width: 10; }
  .ring .bar {
    fill: none; stroke: var(--violet); stroke-width: 10; stroke-linecap: round;
    stroke-dasharray: 326.7; stroke-dashoffset: 326.7;
    transition: stroke-dashoffset 1.1s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.4s;
    filter: drop-shadow(0 0 8px currentColor);
  }
  .ring .value {
    position: absolute; inset: 0; display: grid; place-content: center;
    font-family: "Sora", sans-serif; font-weight: 700; font-size: 2.6rem; letter-spacing: -0.02em;
  }
  .ring .value small { display: block; font-family: "DM Sans", sans-serif; font-weight: 400; font-size: 0.8rem; color: var(--muted); letter-spacing: 0; }
  .verdict { font-family: "Sora", sans-serif; font-weight: 600; font-size: 1.35rem; margin: 0 0 8px; }
  .detail { margin: 0; color: var(--muted); line-height: 1.55; font-size: 0.95rem; }
  .result.is-positive .bar { stroke: var(--aqua); color: var(--aqua); }
  .result.is-positive .verdict { color: var(--aqua); }
  .result.is-negative .bar { stroke: var(--rose); color: var(--rose); }
  .result.is-negative .verdict { color: var(--rose); }
  .error { color: #ffb3c9; }
  .arch { margin-top: 22px; padding-top: 18px; border-top: 1px solid var(--line); font-size: 0.85rem; color: var(--muted); }
  .arch b { color: var(--text); font-weight: 600; }

  @media (max-width: 900px) {
    .layout { grid-template-columns: 1fr; }
    .result { position: static; }
  }
  @media (max-width: 560px) {
    .wrap { padding: 36px 16px 32px; }
    form { grid-template-columns: 1fr; }
    .card { padding: 22px 18px; border-radius: 20px; }
    .actions { flex-direction: column-reverse; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
  }
</style>
</head>
<body>
<canvas id="net" aria-hidden="true"></canvas>
<main class="wrap">
  <header>
    <h1>{{ title }}</h1>
    <p>Enter the customer's details and the neural network returns the chance that they leave.</p>
  </header>

  <div class="layout">
    <section class="card" aria-label="Inputs">
      <form id="form" novalidate>
        {% for f in features %}
        <label class="field">
          <span class="lbl">{{ f.label }}</span>
          {% if f.options %}
          <select name="{{ f.name }}" required>
            <option value="" disabled selected>Select an option</option>
            {% for value, text in f.options.items() %}
            <option value="{{ value }}">{{ text }}</option>
            {% endfor %}
          </select>
          {% else %}
          <input type="number" inputmode="decimal" step="{{ f.step or 'any' }}" name="{{ f.name }}"
                 placeholder="{{ f.hint or '' }}" required>
          {% endif %}
        </label>
        {% endfor %}
        <div class="actions">
          <button type="button" class="ghost" id="reset">Clear values</button>
          <button type="submit" class="primary" id="go">Predict</button>
        </div>
      </form>
    </section>

    <aside class="card result" id="result" aria-live="polite">
      <div class="ring">
        <svg viewBox="0 0 120 120"><circle class="track" cx="60" cy="60" r="52"/><circle class="bar" id="bar" cx="60" cy="60" r="52"/></svg>
        <div class="value"><span id="pct">--</span><small>probability</small></div>
      </div>
      <p class="verdict" id="verdict">Waiting for input</p>
      <p class="detail" id="detail">Fill in every field and select Predict to see the result.</p>
      <p class="arch">Network layers: <b>{{ arch }}</b></p>
    </aside>
  </div>
</main>

<script>
  const POS = {{ pos|tojson }}, NEG = {{ neg|tojson }}, THRESHOLD = {{ threshold|tojson }};
  const form = document.getElementById('form'), go = document.getElementById('go');
  const box = document.getElementById('result'), bar = document.getElementById('bar');
  const pct = document.getElementById('pct'), verdict = document.getElementById('verdict'), detail = document.getElementById('detail');
  const CIRC = 326.7;
  let pulse = 0, pulseColor = '46,230,200';

  function setResult(p) {
    const positive = p >= THRESHOLD;
    box.classList.remove('is-positive', 'is-negative');
    box.classList.add(positive ? 'is-positive' : 'is-negative');
    bar.style.strokeDashoffset = CIRC * (1 - p);
    pct.textContent = (p * 100).toFixed(1) + '%';
    verdict.classList.remove('error');
    verdict.textContent = positive ? POS : NEG;
    detail.textContent = 'The model puts the chance of this customer leaving at ' + (p * 100).toFixed(1) + '%. The cut-off is ' + (THRESHOLD * 100).toFixed(0) + '%.';
    pulseColor = positive ? '46,230,200' : '255,92,147';
    pulse = 1;
  }

  function setError(message) {
    box.classList.remove('is-positive', 'is-negative');
    bar.style.strokeDashoffset = CIRC;
    pct.textContent = '--';
    verdict.textContent = 'Check your input';
    verdict.classList.add('error');
    detail.textContent = message;
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {};
    for (const el of form.elements) { if (el.name) payload[el.name] = el.value; }
    go.disabled = true; go.textContent = 'Predicting...';
    try {
      const res = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const data = await res.json();
      if (!res.ok) setError(data.error || 'Something went wrong. Try again.');
      else setResult(data.probability);
    } catch (err) {
      setError('The server did not respond. Check your connection and try again.');
    } finally { go.disabled = false; go.textContent = 'Predict'; }
  });

  document.getElementById('reset').addEventListener('click', () => {
    form.reset();
    box.classList.remove('is-positive', 'is-negative');
    bar.style.strokeDashoffset = CIRC;
    pct.textContent = '--';
    verdict.classList.remove('error');
    verdict.textContent = 'Waiting for input';
    detail.textContent = 'Fill in every field and select Predict to see the result.';
  });

  /* Background: a drifting neural network that lights up when a result arrives */
  const cv = document.getElementById('net'), ctx = cv.getContext('2d');
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W, H, nodes = [], dpr = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    W = window.innerWidth; H = window.innerHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    cv.style.width = W + 'px'; cv.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(Math.min(95, (W * H) / 15000));
    nodes = Array.from({ length: n }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.28, vy: (Math.random() - 0.5) * 0.28,
      r: 1.2 + Math.random() * 1.8
    }));
    if (still) draw();
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    const reach = 150;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j], dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy);
        if (d < reach) {
          const k = 1 - d / reach;
          ctx.strokeStyle = pulse > 0.02
            ? 'rgba(' + pulseColor + ',' + (k * (0.18 + pulse * 0.6)).toFixed(3) + ')'
            : 'rgba(155,140,255,' + (k * 0.2).toFixed(3) + ')';
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
    }
    for (const n of nodes) {
      ctx.fillStyle = pulse > 0.02 ? 'rgba(' + pulseColor + ',' + (0.55 + pulse * 0.45) + ')' : 'rgba(205,198,255,0.65)';
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r + pulse * 1.2, 0, Math.PI * 2); ctx.fill();
    }
  }

  function tick() {
    for (const n of nodes) {
      n.x += n.vx; n.y += n.vy;
      if (n.x < -10 || n.x > W + 10) n.vx *= -1;
      if (n.y < -10 || n.y > H + 10) n.vy *= -1;
    }
    draw();
    pulse *= 0.965;
    if (!document.hidden) requestAnimationFrame(tick);
  }

  window.addEventListener('resize', resize);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !still) requestAnimationFrame(tick); });
  resize();
  if (!still) requestAnimationFrame(tick);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        PAGE,
        title=APP_TITLE,
        features=FEATURES,
        arch=ARCHITECTURE,
        pos=POSITIVE_LABEL,
        neg=NEGATIVE_LABEL,
        threshold=THRESHOLD,
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    values = []
    for feature in FEATURES:
        raw = data.get(feature["name"])
        if raw is None or str(raw).strip() == "":
            return jsonify(error=f"Enter a value for {feature['label']}."), 400
        try:
            number = float(raw)
        except (TypeError, ValueError):
            return jsonify(error=f"{feature['label']} must be a number."), 400
        if not math.isfinite(number):
            return jsonify(error=f"{feature['label']} must be a finite number."), 400
        values.append(number)

    probability = predict_probability(values)
    return jsonify(
        probability=probability,
        label=POSITIVE_LABEL if probability >= THRESHOLD else NEGATIVE_LABEL,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
