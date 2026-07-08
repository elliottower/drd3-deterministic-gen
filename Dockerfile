FROM python:3.11-slim

RUN pip install --no-cache-dir \
    numpy pandas scipy tqdm \
    rdkit vina meeko gemmi \
    pytest

WORKDIR /workspace
ENV PYTHONPATH=/workspace
