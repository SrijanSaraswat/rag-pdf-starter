# RAG PDF Starter Dockerfile
FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF & FAISS
RUN apt-get update && apt-get install -y build-essential libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose FastAPI and Streamlit ports
EXPOSE 8000 8501

# Default command: run API & Streamlit together
CMD bash -lc "uvicorn backend.app:app --host 0.0.0.0 --port 8000 &               streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 0.0.0.0"
