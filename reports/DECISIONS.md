# Decisões do projeto

Registo das decisões tomadas em cada parte, com a justificação e o slide em que se apoiam.
Serve de base às secções de metodologia e de discussão do relatório.

---

## Parte 1 — Definição do problema (T1)

- **Objetivo:** prever o risco de diabetes (Low, Moderate, High) para apoiar o rastreio, identificando os pacientes de risco alto.
- **Instância:** um paciente (15 000 no total).
- **Ω = {Low, Moderate, High}, c = 3.** Classificação supervisionada multiclasse.
- **D = 17 features:** 9 numéricas, 5 nominais, 3 ordinais (ver README). `patient_id` e `diabetes_risk` não são features.
- **Pior erro:** um paciente High ser previsto como Low.

---

## Parte 2 — Protocolo de avaliação (T2)

**Distribuição das classes:** Low 9000 (60%), Moderate 3750 (25%), High 2250 (15%). Classes desequilibradas.

| Decisão | Escolha | Justificação |
|---|---|---|
| Métrica principal | **F1-macro** | A accuracy engana: um modelo que diz sempre "Low" tem 60% de accuracy mas F1-macro de só 0,25 (F1_Low = 0,75; as outras dão 0). Sendo macro, cada classe conta o mesmo, incluindo a High que é a mais pequena. |
| Métricas secundárias | **BACC** e **SS da classe High** | A SS_High mede quantos High o modelo apanha, ou seja, controla o pior erro (High → Low). |
| Teste | **20% (3000), estratificado, seed 42**, IDs guardados em `data/splits/test_ids.csv` | Usado uma única vez, no fim. Se fosse usado para escolher hiperparâmetros deixava de ser independente e os resultados ficavam otimistas (three-set validation, T2). |
| Validação | **5-fold estratificado** nos 80% de treino (12 000) | Cada amostra é validação uma vez; dá média ± desvio padrão (T2 pede variabilidade). |
| Estratificação | **Sim**, no corte treino/teste e nos folds | Mantém as proporções 60/25/15 em cada subconjunto. Sem ela podia calhar um fold com poucos High e o F1 dessa classe ficava instável. Não equilibra as classes. |
| Repetições | 1 execução dos 5 folds | Por causa do prazo. Fica como limitação (o ideal seriam 3 seeds). |

---

## Parte 3 — Análise exploratória, só no treino (T1, T3)

A EDA é feita só nos 12 000 do treino para o teste não influenciar nenhuma decisão.

### Qualidade dos dados
- **Valores em falta** só em 3 categóricas: `alcohol_consumption` 25,1%, `smoking_status` 3,3%, `income_bracket` 3,0%. A percentagem é **igual nas três classes**, por isso faltar um valor não diz nada sobre o risco.
- Remover as linhas com falta não é opção: perdia-se 25% do treino.
- **2 linhas impossíveis:** sistólica ≤ diastólica (100/100 e 90/100). Cada valor sozinho é plausível, mas a sistólica é sempre maior que a diastólica, logo é erro nos dados.
- **Dados sintéticos:** a FBS média (168,7 mg/dL) e a HbA1c média (6,9%) estão acima dos limiares de diabetes (126 mg/dL e 6,5%), até a mediana dos Low (150 mg/dL). Numa população real isto não acontece → limitação a referir.

### Features numéricas (boxplots por classe)
| Poder discriminante | Features |
|---|---|
| Forte (caixas quase não se sobrepõem) | `fasting_blood_sugar`, `hba1c_level` |
| Fraco (mediana sobe com o risco, mas muita sobreposição) | `bmi`, `waist_circumference_cm`, `age`, `blood_pressure_diastolic` |
| Nenhum (igual nas três classes) | `blood_pressure_systolic`, `stress_level`, `hours_sleep_per_night` |

### Outliers (regra do IQR, T3: fora de [Q1 − 1,5·IQR, Q3 + 1,5·IQR]; extremos com 3·IQR)
- Os outliers da FBS são **338 High e 2 Moderate** (o mesmo na HbA1c). Não são erros: são os doentes mais graves. Removê-los piorava o pior erro (High → Low).
- Nas outras features (sono, IMC, cintura) os outliers são valores plausíveis e estão espalhados pelas classes.

### Features categóricas (% dentro de cada classe)
| Poder discriminante | Features | Evidência (Low → High) |
|---|---|---|
| Discriminam | `family_history_diabetes` | "Yes": 28% → 46% |
| | `physical_activity_level` | "Sedentary": 28% → 46%; "Active": 40% → 23% (a ordem acompanha o risco → ordinal) |
| Pouco | `income_bracket` | "High": 26% → 29% |
| Não discriminam | `gender`, `city`, `diet_type`, `smoking_status`, `alcohol_consumption` | diferenças de 1–2 pp |

### Correlação (redundância, T3)
| Par | r |
|---|---|
| `bmi` – `waist_circumference_cm` | 0,94 |
| `fasting_blood_sugar` – `hba1c_level` | 0,91 |
| `age` – `blood_pressure_systolic` | 0,48 |
| `hours_sleep_per_night` – `stress_level` | −0,38 |
| restantes | ≤ 0,34 |

- Os dois primeiros pares são **redundantes** e fazem sentido clínico (ambos medem gordura corporal; ambos medem glicemia).
- FBS e HbA1c são as melhores features **e** redundantes entre si: não é contradição, discriminam bem precisamente porque medem a mesma coisa.
- Pearson só mede relações lineares.

### Dimensionalidade (T3)
- Com one-hot de tudo ficariam ~45 colunas; N/D ≈ 270, confortável. Mesmo assim, features inúteis acrescentam ruído e custo (sobretudo kNN e métodos com covariâncias).

> Todas estas conclusões são **inspeção visual**. A confirmação com números (Kruskal-Wallis) é feita na Parte 6.

---

## Parte 4 — Decisões de pré-processamento (a implementar dentro do `Pipeline`, ajustado só ao treino)

| # | Decisão | Escolha | Justificação |
|---|---|---|---|
| D1 | Falta em `alcohol_consumption` (25%) | **Categoria "Unknown"** | Não inventa valores para 25% dos pacientes. Como a falta é igual nas classes, não cria leakage. A remoção da feature decide-se na Parte 6. |
| D2 | Falta em `smoking_status` e `income_bracket` (~3%) | **Categoria "Unknown"** | Mesma regra para todas as categóricas. |
| D3 | 2 linhas com sistólica ≤ diastólica | **Remover do treino** (passo de limpeza em `src/`) | Erro nos dados, 0,02% do treino. O teste não se toca. |
| D4 | Outliers | **Manter todos** | São doentes High reais (FBS, HbA1c) ou valores plausíveis. |
| D5 | Escala | **`StandardScaler`** | Standardização dos slides (T4, T5, T7, T8). kNN e SVM dependem de distâncias: sem escala a FBS (72–400) dominava a HbA1c (5–13). |
| D6 | `smoking_status` | **One-hot** | A ordem Never/Former/Current não é clara e a EDA não mostra relação de ordem com o risco. |
| D7 | `city` | **Remover já** | Não discrimina; daria 18 colunas binárias (quase metade de D); colunas binárias raras tornam C singular (sem C⁻¹), o que parte MDC Mahalanobis, Fisher LDA e Bayes gaussiano (T5, T6). |
| D8 | Codificação das categóricas | **Ordinal:** `physical_activity_level` (Active = 0 < Moderate = 1 < Sedentary = 2). **One-hot:** `gender`, `diet_type`, `smoking_status`, `family_history_diabetes`, `alcohol_consumption`, `income_bracket` | A ordem da atividade física existe e acompanha o risco. `alcohol_consumption` e `income_bracket` seriam ordinais, mas o "Unknown" não tem lugar na ordem; como quase não discriminam, perder a ordem custa pouco. |
| D9 | Pares redundantes (bmi/cintura, FBS/HbA1c) | **Decidir na Parte 6** (fica a de maior H de cada par) | A redundância trata-se na seleção, com números (T3). Alternativa: LDA/PCA (Parte 7). |
| D10 | Features que não discriminam | **Esperar pelo Kruskal-Wallis (Parte 6)**, exceto a `city` | A EDA dá impressões; a seleção decide com números. |
| D11 | Colunas do one-hot | **`OneHotEncoder(drop="first", handle_unknown="ignore")`** | No one-hot completo as colunas de cada feature somam 1 → colinearidade perfeita → C singular. Tirar uma coluna por feature não perde informação. |
