FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir .
USER nobody
CMD ["uvicorn", "--factory", "gateway.app:from_env", "--host", "0.0.0.0", "--port", "8000"]
