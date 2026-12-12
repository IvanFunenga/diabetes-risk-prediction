# Previsão do risco de diabetes

Classificação do risco de desenvolver diabetes em três classes (Low, Moderate, High)
a partir de dados demográficos, de estilo de vida e clínicos.
Projeto de Aprendizagem Computacional 2026-27, DEI-FCTUC.

## Dados

- **Origem:** [Diabetes Risk Prediction (Kaggle)](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction), dataset sintético.
- **Tamanho:** 15 000 pacientes, 17 features + identificador + alvo.
- **Classes:** Low 60%, Moderate 25%, High 15%.
- Os dados não estão no repositório: descarregar do Kaggle para `data/raw/diabetes_risk.csv` (nunca editado).

## Como reproduzir

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
pip install -e .
```

## Resultados

_Por preencher._ Tabela final com baselines, modelos e métricas (média ± desvio padrão).

## Estrutura

```
data/raw/        dataset original (não versionado)
data/splits/     índices do split treino/validação/teste
notebooks/       um notebook por tema (EDA, seleção, classificadores…)
src/ac_project/  código partilhado (config, dados, features, avaliação)
results/         results.csv: uma linha por configuração testada
reports/         EXPERIMENTS.md (caderno de laboratório) e figuras
report/          relatório (LaTeX, Springer LNCS)
tests/           testes (pytest)
AI_USAGE.md      declaração de uso de IA generativa
```
