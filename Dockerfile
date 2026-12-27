FROM node:22-alpine AS frontend
WORKDIR /src/web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/data/torch-cache
WORKDIR /app
COPY requirements.txt requirements-baselines.txt ./
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --retries 5 --timeout 90 --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY deeprig/requirements.txt deeprig/requirements.txt
COPY web/requirements.txt web/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --retries 5 --timeout 90 -r requirements.txt
COPY . .
COPY --from=frontend /src/web/dist /app/web/dist
EXPOSE 8000 8765
CMD ["python", "-m", "uvicorn", "deeprig.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
