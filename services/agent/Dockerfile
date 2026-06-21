FROM python:3.12-slim

WORKDIR /app

COPY services/agent/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY packages/core ./packages/core
RUN pip install --no-cache-dir ./packages/core

COPY packages/agent ./packages/agent
RUN pip install --no-cache-dir ./packages/agent

COPY services/agent ./services/agent
COPY config ./config
COPY params.yaml .

EXPOSE 8080

CMD ["uvicorn", "services.agent.main:app", "--host", "0.0.0.0", "--port", "8080"]