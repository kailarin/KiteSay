FROM python:3.14-slim-bookworm

WORKDIR /app

COPY requirements-cpu.txt ./
RUN pip install --no-cache-dir -r requirements-cpu.txt

COPY bench/ ./bench/
COPY models/ ./models/

ENTRYPOINT ["python", "-I", "bench/run_bench.py", "--provider", "cpu", "--out", "/results"]
