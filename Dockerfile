FROM python:3.10

WORKDIR /app

# Install dependencies first so this layer is cached across code changes
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . /app

# Streamlit default port (Render overrides this via $PORT)
ENV PORT=8501
EXPOSE 8501

# Run Streamlit (Render-compatible).
# Shell form so $PORT is expanded; falls back to 8501 locally.
CMD python -m streamlit run app/web-app-new.py \
    --server.port=${PORT:-8501} \
    --server.address=0.0.0.0 \
    --server.headless=true
