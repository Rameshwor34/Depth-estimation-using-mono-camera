FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip uninstall -y opencv-python opencv-contrib-python || true \
    && pip install --no-cache-dir --force-reinstall opencv-python-headless

COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
COPY .streamlit ./.streamlit

RUN mkdir -p backend/data/uploads backend/data/outputs_2d \
    backend/data/outputs_3d backend/data/temp \
    && chown -R app:app /app

USER app

EXPOSE 8000 8501

CMD ["streamlit", "run", "frontend/app.py", "--server.runOnSave=true"]
