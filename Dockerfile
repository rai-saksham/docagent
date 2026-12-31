FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m appuser && mkdir -p data .cache && chown -R appuser data .cache
ENV HF_HOME=/app/.cache
USER appuser
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address", "0.0.0.0"]