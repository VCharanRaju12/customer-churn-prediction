FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Single-container mode: start API + Streamlit together
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port 8000 & \
     API_URL=http://localhost:8000 streamlit run app/streamlit_app.py \
     --server.headless true --server.address 0.0.0.0 --server.port 8501"]
