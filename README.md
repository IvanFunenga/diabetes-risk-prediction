# Previsão do risco de diabetes

Projeto da disciplina de Aprendizagem Computacional (DEI-FCTUC, 2026-27).

📄 **Relatório:** [`reports/relatorio/relatorio.pdf`](reports/relatorio/relatorio.pdf) (fonte LaTeX em [`reports/relatorio/main.tex`](reports/relatorio/main.tex))

> **Summary (EN):** 3-class diabetes risk prediction (Low / Moderate / High) on a synthetic Kaggle dataset (15 000 patients). Ten classifiers (minimum distance, Fisher LDA, Gaussian Bayes, kNN, SVMs, trees, Random Forest, AdaBoost) were compared under a leakage-free protocol (stratified held-out test used once, repeated 5×3 CV, everything inside `Pipeline`). All strong models converge to macro-F1 ≈ 0.745; learning curves and error analysis indicate the ceiling comes from class overlap in the data, not from the models. Final model: linear SVM, macro-F1 0.745 [0.727; 0.765] on the test set.

## Problema

O objetivo é prever se alguém tem risco **baixo, médio ou alto** de ter diabetes.

- **Quem usaria o modelo e para quê:** apoio ao rastreio, para identificar os pacientes com risco alto e encaminhá-los para acompanhamento.
- **Instância (objeto):** um paciente; 15 000 no total.
- **Espaço de interpretação:** Ω = {Low, Moderate, High}, c = 3
- **Tipo de tarefa:** classificação supervisionada multiclasse (o dataset tem rótulos).
- **Custos dos erros:** os erros não custam todos o mesmo. É melhor dizer que o risco é mais alto do que realmente é do que o contrário. O pior erro é um paciente com risco real **High** ser previsto como **Low**.
- **Métrica principal:** F1-macro (cada classe pesa o mesmo; a accuracy engana com classes 60/25/15). **Secundárias:** BACC, SS da classe High (controla o pior erro), SP, PR e ROC-AUC (one-vs-rest).

## Dados

- **Origem:** [Diabetes Risk Prediction](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction), de Mansi Aggarwal (Kaggle).
- **Licença:** CC0, domínio público.
- **Dados sintéticos:** foram gerados artificialmente (contexto de cidades indianas) e não refletem dados reais. O rótulo **não segue os critérios clínicos**: 78,6% dos pacientes Low têm glicemia em jejum ≥ 126 mg/dL, o limiar de diabetes da ADA.
- **Tamanho:** 15 000 pacientes × 19 colunas. Classes: Low 60%, Moderate 25%, High 15%.
- **Colunas que não são features:** `patient_id` (identificador) e `diabetes_risk` (o alvo).
- **Features:** D = 17
  - numéricas (9): `age`, `bmi`, `hours_sleep_per_night`, `stress_level` (1–10), `fasting_blood_sugar`, `hba1c_level`, `blood_pressure_systolic`, `blood_pressure_diastolic`, `waist_circumference_cm`
  - categóricas (8): `gender`, `city`, `family_history_diabetes`, `diet_type`, `smoking_status`, `physical_activity_level`, `alcohol_consumption`, `income_bracket`
- **Valores em falta:** só em `alcohol_consumption` (25%), `smoking_status` (3%) e `income_bracket` (3%), na mesma proporção nas três classes → tratados como categoria "Unknown".

Os dados não estão no repositório. Descarrega o CSV do Kaggle para `data/raw/diabetes_risk.csv` e não o edites.

## Abordagem

1. **Protocolo** (notebook 2.0): teste de 20% (3000 pacientes) estratificado, seed 42, separado uma vez e guardado em `data/splits/test_ids.csv`; usado **uma única vez**, no fim. Todas as decisões usam validação cruzada estratificada **5-fold × 3 repetições** no treino (15 resultados → média ± dp).
2. **Análise exploratória** (3.0), só no treino: valores em falta, outliers, poder discriminante de cada feature.
3. **Pré-processamento** (4.0), sempre dentro do `Pipeline` (ajustado só ao treino de cada fold): remoção de 2 linhas com pressão impossível (só no treino), StandardScaler, `physical_activity_level` ordinal, one-hot nas restantes categóricas, `city` removida → 25 colunas.
4. **Seleção e redução** (6.0, 7.0): ranking por Kruskal-Wallis e ROC-AUC; PCA e LDA (a LD1 explica 98,7% da separação: o problema é quase 1D, dominado pela glicemia).
5. **Classificadores** (8.0–8.2): os 10 do enunciado com parâmetros por omissão, depois afinados com grelhas, depois combinados com seleção/redução (KW top-k, PCA(4), PCA(12), LDA(2)). O MDC (euclidiano e Mahalanobis) foi implementado em NumPy (`classifiers.py`).
6. **Diagnóstico do teto** (8.3): curvas de aprendizagem, concordância dos erros entre modelos, features clínicas de nível mais alto.
7. **Avaliação final** (9.0): o modelo escolhido, treinado em todo o treino, avaliado uma vez no teste, com IC 95% por bootstrap e inspeção manual dos erros.

Todas as decisões e observações, com a justificação, estão em [`reports/DECISIONS.md`](reports/DECISIONS.md).

## Como reproduzir

Requer Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # versões fixas
pip install -e .                  # instala o pacote src/diabetes_risk
# descarregar o CSV do Kaggle para data/raw/diabetes_risk.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Os notebooks correm pela ordem do nome. O split já está guardado: o 2.0 não o volta a criar (`make_split` recusa sobrescrever). Os resultados são determinísticos (seed 42 em todo o lado). Os notebooks mais lentos são o 8.1 e o 8.2 (~8–10 min cada); o total ronda 30 min.

## Resultados

**Conjunto de teste** (3000 pacientes, avaliado uma única vez; valor [IC 95% bootstrap]):

| Modelo | F1-macro | BACC | SS_High | ROC-AUC |
|---|---|---|---|---|
| Classe maioritária (baseline ingénuo) | 0,250 [0,245; 0,254] | 0,333 | 0,000 | 0,500 |
| MDC euclidiano (baseline simples) | 0,692 [0,675; 0,711] | 0,704 | 0,733 [0,691; 0,779] | — |
| **SVM linear, C = 0,1 (final)** | **0,745 [0,727; 0,765]** | **0,731** | 0,711 [0,669; 0,755] | **0,916** |

A estimativa da validação cruzada para o modelo final era F1-macro 0,745 ± 0,009: o teste confirma-a (diferença ≤ 0,3 dp em todas as métricas).

**Validação cruzada 5×3 no treino** (melhor configuração de cada modelo, F1-macro média ± dp):

| Modelo | Configuração | F1-macro | SS_High |
|---|---|---|---|
| Random Forest | LDA(2), 300 árvores, depth 5 | 0,746 ± 0,009 | 0,682 |
| Bayes gaussiano (QDA) | LDA(2), reg_param 0,01 | 0,745 ± 0,008 | 0,652 |
| Árvore de decisão | LDA(2), depth 2 | 0,745 ± 0,009 | 0,674 |
| **SVM linear** | todas as features, C = 0,1 | **0,745 ± 0,009** | **0,704** |
| SVM RBF | C = 10, γ = 0,001 | 0,743 ± 0,009 | 0,692 |
| kNN | LDA(2), k = 81 | 0,742 ± 0,009 | 0,686 |
| MDC Mahalanobis | todas as features | 0,732 ± 0,008 | 0,736 |
| AdaBoost | 500 estimadores | 0,727 ± 0,010 | 0,730 |
| Fisher LDA | KW top-10 | 0,727 ± 0,007 | 0,623 |
| MDC euclidiano | LDA(2) | 0,727 ± 0,007 | 0,721 |

**Escolha do modelo:** seis modelos empatam em F1-macro (dentro de 1 dp). Pela hierarquia de métricas definida à partida, o desempate foi feito pela SS_High (o erro clinicamente mais grave), que favorece o SVM linear. É também linear, coerente com a estrutura do problema, e interpretável pelos pesos: FBS e HbA1c dominam, seguidas de idade, histórico familiar e IMC; o estilo de vida pesa ≈ 0.

## O que não funcionou

- **Afinar hiperparâmetros, seleção e redução de features:** ganhos dentro do ruído para os modelos do topo. Só ajudaram os modelos mal configurados por omissão (árvore +0,07, kNN +0,05 com LDA(2)).
- **Features clínicas de nível mais alto** (categorias da ADA, contagem de fatores de risco, interações): sem ganho no F1-macro.
- **Porquê:** o teto de F1-macro ≈ 0,745 parece estar nos dados. Seis classificadores muito diferentes convergem para o mesmo valor e nenhum o ultrapassa; as curvas de aprendizagem estabilizam com treino ≈ validação (bias, não variância: mais dados não ajudariam); 13% dos pacientes são mal classificados por **todos** os modelos, quase sempre para a classe vizinha; e a classe Moderate (F1 ≈ 0,59) sobrepõe-se às duas vizinhas.

## Limitações e trabalho futuro

- **Dados sintéticos**, com um rótulo que não segue os critérios clínicos: o modelo não deve ser usado em pacientes reais. Há sinais de ruído no rótulo (ex.: pacientes High com perfil de baixo risco em todas as features).
- **Sem validação externa** nem análise por subgrupo (género, idade).
- **A regra de decisão maximiza a accuracy, não o F1-macro:** ajustar os limiares de decisão ou os pesos das classes poderia dar ~+0,01; não foi testado. Para dar prioridade à deteção dos High, o MDC de Mahalanobis daria SS_High 0,736 com −0,013 de F1-macro.
- **Código orientado à análise, não à produção:** o pipeline final está em notebooks (sem scripts de treino/inferência nem testes automáticos).

## Estrutura do repositório

```
├── data/splits/test_ids.csv     IDs do conjunto de teste (o CSV em bruto não é versionado)
├── notebooks/                   1.0 problema · 2.0 protocolo · 3.0 EDA · 4.0 pré-processamento
│                                6.0 Kruskal-Wallis/ROC · 7.0 PCA/LDA · 8.0–8.3 classificadores
│                                9.0 avaliação final no teste
├── reports/
│   ├── DECISIONS.md             todas as decisões e observações, com justificação
│   ├── figures/                 figuras para o relatório
│   └── relatorio/               relatório final (PDF e LaTeX, formato LNCS)
├── src/diabetes_risk/
│   ├── config.py                caminhos, seed, listas de colunas
│   ├── data.py                  leitura do raw e split
│   ├── preprocess.py            limpeza e ColumnTransformer
│   ├── classifiers.py           MDC euclidiano e de Mahalanobis (NumPy)
│   ├── features.py              seletor Kruskal-Wallis e features clínicas
│   ├── models.py                registos de modelos, grelhas e variantes de features
│   └── evaluation.py            CV 5×3 e métricas
├── AI_USAGE.md                  declaração do uso de IA generativa
├── requirements.txt             dependências com versões fixas
└── pyproject.toml
```

## Uso de IA

Foi usada IA generativa (Claude, via Claude Code) como apoio. O que foi feito com ajuda, e em que ficheiros, está declarado em [`AI_USAGE.md`](AI_USAGE.md).
