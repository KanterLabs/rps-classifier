FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python model_artifact.py

ENV PORT=8080
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
CMD ["sh", "-c", "exec streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true"]
