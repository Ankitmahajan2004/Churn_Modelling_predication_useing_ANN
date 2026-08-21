import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

MODEL_PATH = "ANN.pkl"
model = None

# Attempt model loading
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ANN Neural Prediction Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        :root {
            --bg: #0b0f19;
            --surface: rgba(18, 24, 38, 0.75);
            --border: rgba(255, 255, 255, 0.08);
            --primary: #6366f1;
            --secondary: #06b6d4;
            --accent: #f43f5e;
            --text: #f8fafc;
            --text-dim: #94a3b8;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        body {
            background-color: var(--bg);
            background-image: 
                radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(244, 63, 94, 0.12) 0px, transparent 50%);
            color: var(--text);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
        }

        .dashboard {
            width: 100%;
            max-width: 1100px;
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 2rem;
            animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @media (max-width: 960px) {
            .dashboard {
                grid-template-columns: 1fr;
            }
        }

        .panel {
            background: var(--surface);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 2.2rem;
            box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        h1 {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(135deg, #a5b4fc, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.3rem;
        }

        h2 {
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.3rem;
        }

        p.desc {
            color: var(--text-dim);
            font-size: 0.85rem;
            margin-bottom: 1.5rem;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
        }

        .field {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
        }

        label {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--text-dim);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        input, select {
            background: rgba(11, 15, 25, 0.75);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.7rem 0.9rem;
            color: var(--text);
            font-size: 0.9rem;
            outline: none;
            transition: all 0.2s ease;
        }

        input:focus, select:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
        }

        button {
            margin-top: 1.5rem;
            width: 100%;
            padding: 0.95rem;
            border: none;
            border-radius: 14px;
            background: linear-gradient(135deg, var(--primary), #4338ca);
            color: #ffffff;
            font-weight: 700;
            font-size: 0.95rem;
            cursor: pointer;
            transition: all 0.2s ease;
            box-shadow: 0 10px 20px -5px rgba(99, 102, 241, 0.4);
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 25px -5px rgba(99, 102, 241, 0.5);
        }

        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }

        .output-card {
            align-items: center;
            text-align: center;
        }

        .status-badge {
            margin: 1rem 0;
            padding: 0.65rem 1.6rem;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 1.05rem;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border);
            display: inline-block;
            transition: all 0.3s ease;
        }

        .chart-box {
            position: relative;
            width: 100%;
            height: 230px;
            margin: 1rem 0;
        }

        .metric-tile {
            width: 100%;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem;
            display: flex;
            justify-content: space-around;
        }

        .metric-tile div span {
            display: block;
            font-size: 0.72rem;
            color: var(--text-dim);
            text-transform: uppercase;
        }

        .metric-tile div strong {
            font-size: 1.15rem;
            color: var(--text);
        }

        .error-msg {
            color: var(--accent);
            font-size: 0.85rem;
            margin-top: 0.5rem;
            display: none;
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<div class="dashboard">
    <div class="panel">
        <div>
            <h1>Deep Learning Classifier</h1>
            <p class="desc">Feed customer parameters into the trained Artificial Neural Network.</p>
        </div>
        
        <form id="annForm">
            <div class="form-grid">
                <div class="field">
                    <label>Age</label>
                    <input type="number" id="f1" name="Age" value="30" step="any" required>
                </div>
                <div class="field">
                    <label>Gender</label>
                    <select id="f2" name="Gender">
                        <option value="0">Female (0)</option>
                        <option value="1">Male (1)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Tenure (Months)</label>
                    <input type="number" id="f3" name="Tenure" value="24" step="any" required>
                </div>
                <div class="field">
                    <label>Usage Frequency</label>
                    <input type="number" id="f4" name="Usage Frequency" value="15" step="any" required>
                </div>
                <div class="field">
                    <label>Support Calls</label>
                    <input type="number" id="f5" name="Support Calls" value="2" step="any" required>
                </div>
                <div class="field">
                    <label>Payment Delay</label>
                    <input type="number" id="f6" name="Payment Delay" value="1" step="any" required>
                </div>
                <div class="field">
                    <label>Subscription Type</label>
                    <select id="f7" name="Subscription Type">
                        <option value="0">Basic (0)</option>
                        <option value="1">Standard (1)</option>
                        <option value="2">Premium (2)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Contract Length</label>
                    <select id="f8" name="Contract Length">
                        <option value="0">Monthly (0)</option>
                        <option value="1">Quarterly (1)</option>
                        <option value="2">Annual (2)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Total Spend</label>
                    <input type="number" id="f9" name="Total Spend" value="500" step="any" required>
                </div>
                <div class="field">
                    <label>Last Interaction</label>
                    <input type="number" id="f10" name="Last Interaction" value="7" step="any" required>
                </div>
            </div>
            <button type="submit" id="submitBtn">Run ANN Inference</button>
            <div id="errorText" class="error-msg"></div>
        </form>
    </div>

    <div class="panel output-card">
        <div>
            <h2>Inference Analytics</h2>
            <p class="desc">Real-time output probability & classification</p>
            <div class="status-badge" id="outputBadge">Awaiting Input</div>
        </div>

        <div class="chart-box">
            <canvas id="outputChart"></canvas>
        </div>

        <div class="metric-tile">
            <div>
                <span>Class 0 Probability</span>
                <strong id="p0Val">50.0%</strong>
            </div>
            <div>
                <span>Class 1 Probability</span>
                <strong id="p1Val">50.0%</strong>
            </div>
        </div>
    </div>
</div>

<script>
    const ctx = document.getElementById('outputChart').getContext('2d');
    const outputChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Class 0 (Retain)', 'Class 1 (Churn)'],
            datasets: [{
                data: [50, 50],
                backgroundColor: ['#06b6d4', '#f43f5e'],
                borderColor: '#121826',
                borderWidth: 3,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 600, easing: 'easeOutCubic' },
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 12 } }
                }
            },
            cutout: '72%'
        }
    });

    document.getElementById('annForm').addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const btn = document.getElementById('submitBtn');
        const errDiv = document.getElementById('errorText');
        errDiv.style.display = 'none';
        btn.disabled = true;
        btn.innerText = 'Calculating...';

        const features = [
            parseFloat(document.getElementById('f1').value),
            parseFloat(document.getElementById('f2').value),
            parseFloat(document.getElementById('f3').value),
            parseFloat(document.getElementById('f4').value),
            parseFloat(document.getElementById('f5').value),
            parseFloat(document.getElementById('f6').value),
            parseFloat(document.getElementById('f7').value),
            parseFloat(document.getElementById('f8').value),
            parseFloat(document.getElementById('f9').value),
            parseFloat(document.getElementById('f10').value)
        ];

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ features: features })
            });

            const data = await response.json();
            
            if (!response.ok || data.error) {
                throw new Error(data.error || 'Server error occurred');
            }

            const p1 = Number(data.probability_class_1);
            const p0 = Number(data.probability_class_0);
            const predClass = data.prediction;

            const badge = document.getElementById('outputBadge');
            badge.innerText = `Prediction: Class ${predClass}`;
            badge.style.color = predClass === 1 ? '#f43f5e' : '#06b6d4';
            badge.style.borderColor = predClass === 1 ? 'rgba(244, 63, 94, 0.4)' : 'rgba(6, 182, 212, 0.4)';
            badge.style.background = predClass === 1 ? 'rgba(244, 63, 94, 0.08)' : 'rgba(6, 182, 212, 0.08)';

            document.getElementById('p0Val').innerText = (p0 * 100).toFixed(1) + '%';
            document.getElementById('p1Val').innerText = (p1 * 100).toFixed(1) + '%';

            outputChart.data.datasets[0].data = [p0 * 100, p1 * 100];
            outputChart.update();

        } catch (err) {
            errDiv.innerText = `Error: ${err.message}`;
            errDiv.style.display = 'block';
        } finally {
            btn.disabled = false;
            btn.innerText = 'Run ANN Inference';
        }
    });
</script>

</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "ANN model is not loaded on the server."}), 500

    try:
        payload = request.get_json(force=True)
        raw_features = payload.get("features", [])

        if len(raw_features) != 10:
            return jsonify({"error": f"Expected 10 features, got {len(raw_features)}"}), 400

        input_array = np.array([raw_features], dtype=np.float32)

        # Predict using Keras model
        raw_output = model.predict(input_array, verbose=0)
        p1 = float(raw_output[0][0])
        
        # Clamp bounds for numerical safety
        p1 = max(0.0, min(1.0, p1))
        p0 = 1.0 - p1
        prediction = 1 if p1 >= 0.5 else 0

        return jsonify({
            "prediction": prediction,
            "probability_class_1": round(p1, 4),
            "probability_class_0": round(p0, 4)
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
