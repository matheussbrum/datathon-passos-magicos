# 🌟 Passos Mágicos — Predição de Risco de Defasagem Escolar

> **Datathon FIAP PósTech — Machine Learning Engineering**  
> Associação Passos Mágicos | Dados PEDE 2022–2024

---

## 1. Visão Geral do Projeto

### Objetivo
Desenvolver um modelo preditivo capaz de **estimar o risco de defasagem escolar** de cada estudante atendido pela Associação Passos Mágicos — ONG que transforma a vida de crianças e jovens de baixa renda por meio da educação.

A defasagem ocorre quando o aluno está cursando uma fase aquém do esperado para sua idade, sendo um indicador crítico de risco de abandono escolar.

### Problema de Negócio
Com dados de 3.030 estudantes (anos 2022, 2023 e 2024), o modelo identifica proativamente quais alunos precisam de intervenção pedagógica/psicossocial prioritária, permitindo à equipe da Passos Mágicos alocar recursos de forma inteligente.

### Solução Proposta
Pipeline completa de Machine Learning com deploy via API REST:

```
Dados (XLSX) → Pré-processamento → Feature Engineering →
Treinamento (CV) → Seleção de Modelo → API FastAPI →
Docker → Deploy → Monitoramento de Drift
```

### Stack Tecnológica
| Componente | Tecnologia |
|---|---|
| Linguagem | Python 3.11 |
| ML | scikit-learn, pandas, numpy |
| API | FastAPI + Uvicorn |
| Serialização | joblib |
| Testes | pytest + pytest-cov |
| Empacotamento | Docker |
| Deploy | Local / Cloud Run / Heroku |
| Monitoramento | Logging JSON + endpoint /monitor/drift |

---

## 2. Estrutura do Projeto

```
passos-magicos/
│
├── app/                        # Código da API
│   ├── main.py                 # Arquivo principal (FastAPI app)
│   ├── routes.py               # Rotas e endpoints (/predict, /monitor)
│   ├── model/
│   │   └── model.joblib        # Modelo serializado
│   └── logs/
│       ├── api.log             # Log da aplicação
│       └── predictions.jsonl   # Log de predições (para drift)
│
├── src/                        # Pipeline de ML
│   ├── preprocessing.py        # Limpeza e preparação dos dados
│   ├── feature_engineering.py  # Engenharia de features
│   ├── train.py                # Treinamento e seleção do modelo
│   ├── evaluate.py             # Métricas e avaliação
│   └── utils.py                # Funções auxiliares
│
├── tests/                            # Testes unitários
│   ├── test_preprocessing.py         # Testes de pré-processamento
│   ├── test_model.py                 # Testes de features e modelo
│   └── test_evaluate_utils_train.py  # Testes de Evaluate, Utils e Train do modelo
│
│
├── Dockerfile                  # Empacotamento da API
├── requirements.txt            # Dependências do projeto
├── conftest.py                 # Configuração pytest
├── data.xlsx                   # Dataset PEDE 2022–2024
└── README.md                   # Esta documentação
```

---

## 3. Pipeline de Machine Learning

### 3.1 Pré-processamento dos Dados (`src/preprocessing.py`)
- Carregamento das 3 abas do Excel (PEDE2022, PEDE2023, PEDE2024)
- Normalização de nomes de colunas entre os anos
- Remoção de registros sem target (Defasagem)
- Preenchimento de valores nulos: **mediana** para numéricas, **moda** para categóricas
- Criação do target binário: `1` = defasagem (Defasagem < 0), `0` = sem defasagem

### 3.2 Engenharia de Features (`src/feature_engineering.py`)
| Feature | Descrição |
|---|---|
| `Fase_num` | Fase educacional codificada ordinalmente (ALFA=0 ... Fase 8=8) |
| `Pedra_num` | Classificação da pedra codificada (Ametista=1 ... Ágata=4) |
| `Genero_bin` | Gênero binário (Feminino=1, Masculino=0) |
| `Escola_publica` | Escola pública=1, outra=0 |
| `Idade` | Idade do aluno |
| `anos_no_programa` | Tempo de participação na Passos Mágicos |
| `IAA` | Índice de Auto Avaliação |
| `IEG` | Índice de Engajamento |
| `IPS` | Índice Psicossocial |
| `IDA` | Índice de Aprendizagem |
| `Media_cognitiva` | Média de IAA + IEG + IDA |
| `Media_notas` | Média de Matemática + Português + Inglês |


### 3.3 Treinamento e Seleção (`src/train.py`)
- **Split**: 80% treino / 20% teste, estratificado
- **Validação cruzada**: StratifiedKFold (5 folds), métrica F1-Macro
- **Candidatos avaliados**: RandomForest, GradientBoosting, LogisticRegression
- **Modelo selecionado**: GradientBoosting (F1-Macro CV = 0.8376)

### 3.4 Métricas de Avaliação (`src/evaluate.py`)

**Métrica Principal: F1-Macro**

A F1-Macro é escolhida porque:
1. O dataset é ligeiramente desbalanceado (55% com defasagem / 45% sem)
2. Pondera igualmente as duas classes — não ignora falsos negativos (alunos em risco não identificados)
3. É mais rigorosa que accuracy em cenários de desequilíbrio

**Resultados no Test Set (606 amostras):**

| Métrica | Valor |
|---|---|
| F1-Macro | **0.8234** |
| F1 (classe defasagem) | 0.8531 |
| Precision | 0.8140 |
| Recall | **0.8961** (alto recall = poucos falsos negativos) |
| ROC-AUC | **0.9157** |

O recall de 89.6% na classe "Com Defasagem" significa que o modelo identifica corretamente 9 em cada 10 alunos em risco real — essencial para o impacto social da Passos Mágicos.

---

## 4. Instruções de Deploy

### Pré-requisitos
- Python 3.11+
- Docker (opcional, para deploy containerizado)

### 4.1 Instalação Local

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/passos-magicos-ml.git
cd passos-magicos-ml

# Instale dependências
pip install -r requirements.txt

# Treine o modelo
python src/train.py

# Suba a API
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4.2 Deploy com Docker

```bash
# Build da imagem (já treina o modelo internamente)
docker build -t passos-magicos-api .

# Run
docker run -p 8000:8000 passos-magicos-api

# Com volume para persistir logs
docker run -p 8000:8000 -v $(pwd)/logs:/app/app/logs passos-magicos-api
```

### 4.3 Treinar, Validar e Testar

```bash
# Treinar o modelo
python src/train.py

# Rodar testes unitários
pytest tests/ -v --cov=src --cov-report=term-missing

# Verificar cobertura mínima (80%)
pytest tests/ --cov=src --cov-fail-under=80
```

---

## 5. Exemplos de Chamadas à API

A API estará disponível em `http://localhost:8000`

### Documentação interativa (Swagger)
Acesse: `http://localhost:8000/docs`

### 5.1 Predição via cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "ra": "RA-999",
    "fase": "Fase 3",
    "pedra": "Topázio",
    "genero": "Masculino",
    "instituicao": "Pública",
    "idade": 14,
    "ano_ingresso": 2019,
    "ano_ref": 2024,
    "iaa": 6.5,
    "ieg": 5.8,
    "ips": 7.0,
    "ida": 5.5,
    "mat": 6.0,
    "por": 5.5,
    "ing": 4.0
  }'
```

**Resposta esperada:**
```json
{
  "ra": "RA-999",
  "defasagem_prevista": 0,
  "probabilidade_defasagem": 0.079,
  "risco": "BAIXO",
  "descricao": "Estudante com baixo risco de defasagem. Manter acompanhamento regular."
}
```

### 5.2 Predição via Python

```python
import requests

payload = {
    "ra": "RA-888",
    "fase": "Fase 5",
    "pedra": "Ágata",
    "genero": "Feminino",
    "instituicao": "Escola Pública",
    "idade": 16,
    "ano_ingresso": 2018,
    "ano_ref": 2024,
    "iaa": 8.5,
    "ieg": 8.0,
    "ips": 7.5,
    "ida": 8.0,
    "mat": 8.5,
    "por": 8.0,
    "ing": 7.5
}

response = requests.post("http://localhost:8000/predict", json=payload)
print(response.json())
# {'ra': 'RA-888', 'defasagem_prevista': 0, 'probabilidade_defasagem': 0.1823,
#  'risco': 'BAIXO', 'descricao': 'Estudante com baixo risco...'}
```

### 5.3 Outros Endpoints

```bash
# Informações do modelo em produção
GET http://localhost:8000/model/info

# Últimas predições (monitoramento)
GET http://localhost:8000/monitor/predictions?limit=50

# Resumo de drift
GET http://localhost:8000/monitor/drift

# Health check
GET http://localhost:8000/health
```

---

## 6. Monitoramento Contínuo

Cada predição é registrada automaticamente em `app/logs/predictions.jsonl`:

```json
{
  "timestamp": "2024-03-03T22:00:00.000Z",
  "ra": "RA-999",
  "features": {"fase": "Fase 3", "pedra": "Topázio", ...},
  "prediction": 0,
  "probability": 0.079
}
```

O endpoint `/monitor/drift` retorna estatísticas agregadas para detectar deriva no modelo:
- Taxa de defasagem prevista ao longo do tempo
- Distribuição das probabilidades
- Contagem por nível de risco (ALTO/MÉDIO/BAIXO)

---

## 7. Interpretação dos Níveis de Risco

| Risco | Probabilidade | Ação Recomendada |
|---|---|---|
| 🔴 ALTO | ≥ 70% | Intervenção prioritária imediata |
| 🟡 MÉDIO | 40–69% | Acompanhamento intensificado |
| 🟢 BAIXO | < 40% | Acompanhamento regular |

---

## 8. Exemplos de Teste Validados

Os exemplos abaixo foram validados contra o modelo treinado e produzem os níveis de risco esperados. Use-os para testar o endpoint `/predict` via Swagger (`http://localhost:8000/docs`) ou cURL.

---

### 🟢 BAIXO risco — Exemplo 1
**Perfil:** Aluna jovem, fase inicial, recém-ingressa no programa, ótimo desempenho.
```json
{
  "ra": "RA-B01",
  "fase": "ALFA",
  "pedra": "Ametista",
  "genero": "Feminino",
  "instituicao": "Pública",
  "idade": 7,
  "ano_ingresso": 2024,
  "ano_ref": 2024,
  "iaa": 9.0,
  "ieg": 8.5,
  "ips": 8.0,
  "ida": 8.5,
  "mat": 9.0,
  "por": 8.5,
  "ing": 7.5
}
```
**Resposta esperada:** `probabilidade ≈ 0.11 | risco: BAIXO`

---

### 🟢 BAIXO risco — Exemplo 2
**Perfil:** Aluno em fase plenamente compatível com a idade, bom desempenho acadêmico.
```json
{
  "ra": "RA-B02",
  "fase": "Fase 2",
  "pedra": "Topázio",
  "genero": "Masculino",
  "instituicao": "Pública",
  "idade": 11,
  "ano_ingresso": 2022,
  "ano_ref": 2024,
  "iaa": 8.5,
  "ieg": 8.0,
  "ips": 7.5,
  "ida": 8.0,
  "mat": 8.0,
  "por": 7.5,
  "ing": 7.0
}
```
**Resposta esperada:** `probabilidade ≈ 0.29 | risco: BAIXO`

---

### 🟡 MÉDIO risco — Exemplo 3
**Perfil:** Aluna mais velha em fase inicial, ingressou recentemente mas com notas fracas — sinal de alerta moderado.
```json
{
  "ra": "RA-M01",
  "fase": "Fase 2",
  "pedra": "Ametista",
  "genero": "Feminino",
  "instituicao": "Pública",
  "idade": 16,
  "ano_ingresso": 2023,
  "ano_ref": 2024,
  "iaa": 4.5,
  "ieg": 4.0,
  "ips": 5.0,
  "ida": 4.5,
  "mat": 4.5,
  "por": 5.0,
  "ing": 4.0
}
```
**Resposta esperada:** `probabilidade ≈ 0.54 | risco: MÉDIO`

---

### 🟡 MÉDIO risco — Exemplo 4
**Perfil:** Aluno com leve defasagem etária, indicadores intermediários — merece acompanhamento.
```json
{
  "ra": "RA-M02",
  "fase": "Fase 3",
  "pedra": "Ametista",
  "genero": "Masculino",
  "instituicao": "Pública",
  "idade": 17,
  "ano_ingresso": 2023,
  "ano_ref": 2024,
  "iaa": 5.0,
  "ieg": 4.5,
  "ips": 5.5,
  "ida": 5.0,
  "mat": 5.0,
  "por": 5.5,
  "ing": 4.5
}
```
**Resposta esperada:** `probabilidade ≈ 0.50 | risco: MÉDIO`

---


### 🔴 ALTO risco — Exemplo 6
**Perfil:** Aluna com 8 anos no programa sem progressão adequada de fase, indicadores muito baixos em todas as dimensões.
```json
{
  "ra": "RA-A02",
  "fase": "Fase 2",
  "pedra": "Ametista",
  "genero": "Feminino",
  "instituicao": "Pública",
  "idade": 18,
  "ano_ingresso": 2016,
  "ano_ref": 2024,
  "iaa": 2.8,
  "ieg": 2.5,
  "ips": 3.5,
  "ida": 2.9,
  "mat": 2.5,
  "por": 3.0,
  "ing": 2.0
}
```
**Resposta esperada:** `probabilidade ≈ 0.80 | risco: ALTO`

---

## 9. Comportamento do Modelo — Observações Importantes

### O fator dominante é a relação idade × fase, não apenas as notas

Durante os testes, identificou-se que o modelo aprendeu um padrão central dos dados históricos da Passos Mágicos: **a defasagem é primariamente um fenômeno de progressão etária**, não apenas de desempenho acadêmico.

Os três fatores com maior peso nas predições são, em ordem:

1. **Pedra** — a classificação de nível do aluno é o indicador mais forte. Alunos com Pedra Ametista em idades avançadas concentram os maiores riscos.
2. **Idade** — quanto mais velho o aluno em relação à fase que cursa, maior o risco previsto.
3. **Média cognitiva** (IAA + IEG + IDA) — afeta o resultado mas tem peso secundário frente aos dois primeiros.

### Por que um aluno com notas altas pode sair como ALTO risco?

Um aluno de 17 anos na Fase 6 com notas 9.0 pode ser classificado como ALTO risco porque, nos dados históricos, esse perfil — **Pedra Ágata + fase intermediária + muitos anos no programa** — está associado a defasagem em relação à fase esperada para a idade. O modelo capturou que o ritmo de progressão de fases importa tanto quanto o desempenho nas avaliações.

### Regra prática para interpretar os resultados

| Perfil | Tendência |
|---|---|
| Idade baixa + fase inicial + ingresso recente | 🟢 BAIXO, independente das notas |
| Idade alta + fase inicial + Ametista | 🔴 ALTO, mesmo com notas medianas |
| Idade alta + ingresso recente (1–2 anos) | 🟡 MÉDIO — o modelo pondera o pouco tempo no programa |
| Muitos anos no programa + pouca progressão de fase | 🔴 ALTO — sinal mais forte de defasagem crônica |