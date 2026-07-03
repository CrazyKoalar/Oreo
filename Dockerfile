FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY logger.py .
COPY src ./src
COPY private_agent.py ./
COPY static ./static
COPY config.yaml .
COPY workflows ./workflows
COPY prompts ./prompts

# ComfyUI generated images output
RUN mkdir -p /app/outputs

EXPOSE 8000

CMD ["uvicorn", "src.server.oreo_server:app", "--host", "0.0.0.0", "--port", "8000"]
