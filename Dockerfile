FROM python:3.11.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends g++ make libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/fpsbench
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements-cpu.txt
COPY . .
RUN python scripts/bootstrap.py --cpu-only && python -m pytest -q
ENV OMP_NUM_THREADS=1
CMD ["python", "bench/benchmark.py", "--n", "512", "--m", "64"]
