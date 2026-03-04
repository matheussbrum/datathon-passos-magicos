FROM python:3.11-slim

LABEL maintainer="Passos Mágicos ML Team"
LABEL description="API de Predição de Defasagem Escolar - Associação Passos Mágicos"

WORKDIR /app

# Instala dependências do sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o projeto
COPY src/ ./src/
COPY app/ ./app/
COPY data.xlsx .

# Cria diretórios de logs
RUN mkdir -p app/logs

# Treina o modelo na imagem
RUN python src/train.py

# Expõe a porta da API
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Inicia a API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
