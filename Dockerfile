FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

COPY pyproject.toml README.md streamlit_app.py ./
COPY .streamlit ./.streamlit
COPY configs ./configs
COPY data/synthetic_presets.json ./data/synthetic_presets.json
COPY data/real_benchmark_results.json ./data/real_benchmark_results.json
COPY data/reply_benchmark_results.json ./data/reply_benchmark_results.json
COPY src ./src
COPY app_pages ./app_pages

RUN pip install --no-cache-dir -e .

EXPOSE 7860

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
