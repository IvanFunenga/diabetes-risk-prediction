# Previsão do risco de diabetes

Projeto da disciplina de Aprendizagem Computacional (DEI-FCTUC, 2026-27).

## Problema

O objetivo é prever se alguém tem risco **baixo, médio ou alto** de ter diabetes.

- **Quem usaria o modelo e para quê:** apoio ao rastreio, para identificar os pacientes com risco alto e encaminhá-los para acompanhamento.
- **Instância (objeto):** um paciente; 15 000 no total.
- **Espaço de interpretação:** Ω = {Low, Moderate, High}, c = 3
- **Tipo de tarefa:** classificação supervisionada multiclasse (o dataset tem rótulos).
- **Custos dos erros:** os erros não custam todos o mesmo. É melhor dizer que o risco é mais alto do que realmente é do que o contrário. O pior erro é um paciente com risco real **High** ser previsto como **Low**.

## Dados

- **Origem:** [Diabetes Risk Prediction](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction), de Mansi Aggarwal (Kaggle).
- **Licença:** CC0, domínio público.
- **Dados sintéticos:** foram gerados artificialmente (contexto de cidades indianas) e podem não refletir dados reais.
- **Tamanho:** 15 000 pacientes × 19 colunas, no ficheiro `diabetes_risk.csv`.
- **Valores em falta:** segundo a autora, a coluna `alcohol_consumption` tem valores em falta intencionais.
- **Colunas que não são features:** `patient_id` (identificador) e `diabetes_risk` (o alvo).
- **Features:** D = 17
  - numéricas (9): `age`, `bmi`, `hours_sleep_per_night`, `stress_level` (1–10), `fasting_blood_sugar`, `hba1c_level`, `blood_pressure_systolic`, `blood_pressure_diastolic`, `waist_circumference_cm`
  - categóricas nominais (5): `gender`, `city` (18 cidades), `family_history_diabetes`, `diet_type`, `smoking_status`
  - categóricas ordinais (3): `physical_activity_level`, `alcohol_consumption`, `income_bracket`
  - por decidir na fase de encoding: `smoking_status` (nominal ou ordinal?) e `city` (18 valores com one-hot pesam no rácio N/D)

Os dados não estão no repositório. Descarrega o CSV do Kaggle para `data/raw/diabetes_risk.csv` e não o edites.

## Como reproduzir

_(a preencher quando houver código)_
