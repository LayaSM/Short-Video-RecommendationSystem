FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
# CPU-only torch: the default Linux wheel bundles several GB of CUDA libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY configs configs
COPY src src
EXPOSE 8000
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
