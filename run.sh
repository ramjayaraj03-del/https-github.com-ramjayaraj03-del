#!/bin/bash
# ============================================================
#  Telecom Churn Predictor — One-Click Launcher
#  Usage: bash run.sh
# ============================================================

echo ""
echo "📡 Telecom Churn Prediction App"
echo "================================"

# 1. Check Python
if ! command -v python3 &>/dev/null; then
    echo "❌ Python3 not found. Install Python 3.9+ and try again."
    exit 1
fi
echo "✅ Python: $(python3 --version)"

# 2. Create virtual environment (first time only)
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# 3. Activate venv
source venv/bin/activate
echo "✅ Virtual environment activated"

# 4. Install packages
echo "📥 Installing packages..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "✅ Packages ready"

# 5. Check CSV exists
if [ ! -f "telecom_churn.csv" ]; then
    echo "❌ telecom_churn.csv not found in this folder!"
    echo "   Put telecom_churn.csv next to app.py and re-run."
    exit 1
fi
echo "✅ Dataset found"

# 6. Launch
echo ""
echo "🚀 Starting app at http://localhost:8501"
echo "   Press Ctrl+C to stop"
echo ""
streamlit run app.py --server.port 8501 --server.headless false
