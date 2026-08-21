import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Load the trained Keras ANN Model
MODEL_PATH = "ANN.pkl"
model = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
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
            --surface: rgba(18, 24, 38, 0.7);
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
            padding: 2.5rem 1rem;
        }

        .dashboard {
            width: 100%;
            max-width: 1120px;
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 2rem;
            animation: slideUp 0.7s cubic-bezier(0.16, 1, 0.3, 1);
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
            transition: border-color 0.3s ease;
        }

        .panel:hover {
            border-color: rgba(99, 102, 241, 0.3);
        }

        h1 {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(135deg, #a5b4fc, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.4rem;
        }

        h2 {
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.4rem;
        }

        p.desc {
            color: var(--text-dim);
            font-size: 0.88rem;
            margin-bottom: 1.8rem;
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
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--text-dim);
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        input, select {
            background: rgba(11, 15, 25, 0.7);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.7rem 0.9rem;
            color: var(--text);
            font-size: 0.9rem;
            outline: none;
            transition: all 0.25s ease;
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
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            box-shadow: 0 10px 20px -5px rgba(99, 102, 241, 0.4);
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 25px -5px rgba(99, 102, 241, 0.5);
        }

        button:active {
            transform: translateY(0);
        }

        .output-card {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            justify-content: space-between;
        }

        .status-badge {
            margin: 1.2rem 0;
            padding: 0.75rem 1.6rem;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 1.1rem;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border);
            display: inline-block;
            transition: all 0.3s ease;
        }

        .chart-box {
            position: relative;
            width: 100%;
            height: 240px;
            margin-top: 1rem;
        }

        .metric-tile {
            width: 100%;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem;
            margin-top: 1rem;
            display: flex;
            justify-content: space-around;
        }

        .metric-tile div span {
            display: block;
            font-size: 0.75rem;
            color: var(--text-dim);
            text-transform: uppercase;
        }

        .metric-tile div strong {
            font-size: 1.2rem;
            color: var(--text);
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(24px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<div class="dashboard">
    <!-- Input Form -->
    <div class="panel">
        <h1>Deep Learning Classifier</h1>
        <p class="desc">Feed customer parameters into the trained Artificial Neural Network.</p>
        
        <form id="annForm">
            <div class="form-grid">
                <div class="field">
                    <label>Age</label>
                    <input type="number" name="f1" value="34" required>
                </div>
                <div class="field">
                    <label>Gender</label>
                    <select name="f2">
                        <option value="0">Female (0)</option>
                        <option value="1">Male (1)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Tenure (Months)</label>
                    <input type="number" name="f3" value="24" required>
                </div>
                <div class="field">
                    <label>Usage Frequency</label>
                    <input type="number" name="f4" value="12" required>
                </div>
                <div class="field">
                    <label>Support Calls</label>
                    <input type="number" name="f5" value="1" required>
                </div>
                <div class="field">
                    <label>Payment Delay</label>
                    <input type="number" name="f6" value="0" required>
                </div>
                <div class="field">
                    <label>Subscription Type</label>
                    <select name="f7">
                        <option value="0">Basic (0)</option>
                        <option value="1">Standard (1)</option>
                        <option value="2">Premium (2)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Contract Length</label>
                    <select name="f8">
                        <option value="0">Monthly (0)</option>
                        <option value="1">Quarterly (1)</option>
                        <option value="2">Annual (2)</option>
                    </select>
                </div>
                <div class="field">
                    <label>Total Spend</label>
                    <input type="number" step="0.01" name="f9" value="650.00" required>
                </div>
                <div class="field">
                    <label>Last Interaction</label>
                    <input type="number" name="f10" value="7" required>
                </div>
            </div>
            <button type="submit">Run ANN Inference</button>
        </form>
    </div>

    <!-- Output Section -->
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
            labels: ['Probability Class 0', 'Probability Class 1'],
            datasets: [{
                data: [0.5, 0.5],
                backgroundColor: ['#06b6d4', '#f43f5e'],
                borderColor: '#121826',
                borderWidth: 3,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 900,
                easing: 'easeOutQuart'
            },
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
        const formData = new FormData(this);
        const features = [];
        
        for (let i = 1; i <= 10; i++) {
            features.push(parseFloat(formData.get(`f${i}`)));
        }

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ features })
            });

            const data = await response.json();
            
            if (data.error) {
                document.getElementById('outputBadge').innerText = "Prediction Failed";
                return;
            }

            const p1 = data.probability;
            const p0 = 1 - p1;
            const predClass = data.prediction;

            const badge = document.getElementById('outputBadge');
            badge.innerText = `Prediction: Class ${predClass}`;
            badge.style.color = predClass === 1 ? '#f43f5e' : '#06b6d4';
            badge.style.borderColor = predClass === 1 ? 'rgba(244, 63, 94, 0.4)' : 'rgba(6, 182, 212, 0.4)';

            document.getElementById('p0Val').innerText = (p0 * 100).toFixed(1) + '%';
            document.getElementById('p1Val').innerText = (p1 * 100).toFixed(1) + '%';

            outputChart.data.datasets[0].data = [p0, p1];
            outputChart.update();

        } catch (err) {
            console.error(err);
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
        return jsonify({"error": "ANN.pkl not loaded"}), 500

    try:
        payload = request.get_json()
        raw_features = payload.get("features", [])
        
        if len(raw_features) != 10:
            return jsonify({"error": f"Expected 10 features, got {len(raw_features)}"}), 400

        input_data = np.array([raw_features], dtype=np.float32)
        
        # ANN output with sigmoid layer
        raw_output = model.predict(input_data, verbose=0)
        p1 = float(raw_output[0][0])
        prediction = 1 if p1 >= 0.5 else 0

        return jsonify({
            "prediction": prediction,
            "probability": round(p1, 4)
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
