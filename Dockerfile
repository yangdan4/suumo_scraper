FROM python:3.9-slim

WORKDIR /app

# Install system deps for geopy/numpy/lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./

# Data lives on a persistent volume mounted at /data
ENV DATA_DIR=/data

# Streamlit config — headless, no telemetry, fixed port
ENV STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "dashboard.py", "--server.address=0.0.0.0"]
