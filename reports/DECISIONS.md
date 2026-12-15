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
| Métricas secundárias | **BACC**, **SS da classe High**, e ainda **SP**, **PR** e **ROC-AUC** (one-vs-rest) | A SS_High mede quantos High o modelo apanha, ou seja, controla o pior erro (High → Low). SP, PR e ROC-AUC são pedidas no enunciado (3.5). A escolha do modelo continua a ser pelo F1-macro. |
| Teste | **20% (3000), estratificado, seed 42**, IDs guardados em `data/splits/test_ids.csv` | Usado uma única vez, no fim. Se fosse usado para escolher hiperparâmetros deixava de ser independente e os resultados ficavam otimistas (three-set validation, T2). |
| Validação | **5-fold estratificado** nos 80% de treino (12 000) | Cada amostra é validação uma vez; dá média ± desvio padrão (T2 pede variabilidade). |
| Estratificação | **Sim**, no corte treino/teste e nos folds | Mantém as proporções 60/25/15 em cada subconjunto. Sem ela podia calhar um fold com poucos High e o F1 dessa classe ficava instável. Não equilibra as classes. |
| Repetições | **5-fold repetido 3 vezes** (`RepeatedStratifiedKFold`, seeds diferentes) → 15 resultados por modelo, reportados em média ± desvio padrão | O enunciado (3.5) pede para correr as experiências várias vezes e apresentar média/mediana e desvio padrão/IQR. O teste **não** se repete: é sempre o mesmo e usa-se uma vez. |

---

## Parte 3 — Análise exploratória, só no treino (T1, T3)

A EDA é feita só nos 12 000 do treino para o teste não influenciar nenhuma decisão.

### Qualidade dos dados
- **Valores em falta** só em 3 categóricas: `alcohol_consumption` 25,1%, `smoking_status` 3,3%, `income_bracket` 3,0%. As numéricas não têm valores em falta. A percentagem é **igual nas três classes**, por isso faltar um valor não diz nada sobre o risco. (Se a falta fosse muito maior numa classe, o próprio facto de faltar seria informação e valia a pena mantê-lo como categoria.)
- Remover as linhas com falta não é opção: perdia-se 25% do treino.
- **Intervalos plausíveis:** idade 18–75 (o Kaggle diz até 95, mas não há ninguém acima de 75), IMC 15–40,8, sono 3–12 h, HbA1c 4,8–13,4%, FBS 72–400 mg/dL.
- **2 linhas impossíveis:** sistólica ≤ diastólica (100/100 e 90/100). Cada valor sozinho é plausível, mas a sistólica é sempre maior que a diastólica, logo é erro nos dados.
- **Termos:** FBS (glicemia em jejum) é o açúcar no sangue após 8 h sem comer (normal < 100 mg/dL; diabetes ≥ 126). HbA1c é a % de hemoglobina com açúcar ligado e reflete a glicemia média dos últimos 2–3 meses (normal < 5,7%; diabetes ≥ 6,5%).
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
Cada valor é a percentagem de pacientes de uma classe que têm aquela categoria (cada coluna soma 100%), ou seja, uma estimativa de P(categoria | ω_i). Usam-se percentagens e não contagens porque há 4× mais Low do que High: em contagens os Low dominavam todas as linhas.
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
- r = 0,94 quer dizer que, sabendo o IMC, quase se prevê a cintura: uma das duas acrescenta pouca informação nova.
- Sono–stress (−0,38): o sinal negativo quer dizer que mais stress vem com menos sono; é uma correlação fraca a moderada, não redundante.
- Pearson só mede relações **lineares**: uma relação em U pode dar r ≈ 0.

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

### Observações da implementação (`src/diabetes_risk/preprocess.py`, notebook 4.0)
- **Treino após a D3:** 11 998 pacientes (2 linhas removidas). O teste continua com os 3 000 originais.
- **D passa de 17 para 25 colunas:** 9 numéricas + 1 ordinal + 15 de one-hot (gender 2, diet_type 3, smoking_status 3, family_history_diabetes 1, alcohol_consumption 3, income_bracket 3; o "Unknown" conta como categoria). N/D ≈ 11 998 / 25 ≈ 480.
- **Categoria de referência do `drop="first"`:** a primeira por ordem alfabética (Female, Non-Vegetarian, Current, No, Never, High). Uma linha toda a zeros nessas colunas quer dizer "é a categoria de referência".
- **As colunas de one-hot ficam 0/1, sem standardização.** A média de cada uma é a proporção da categoria (ex.: `alcohol_consumption_Unknown` = 0,25, igual aos 25% em falta da EDA). No kNN as distâncias misturam features standardizadas (σ = 1) com binárias (σ ≤ 0,5) → ponto a discutir.
- **`gender_Other` tem só ~1% de 1s** (~120 pacientes, poucos por classe). No Bayes gaussiano (QDA) cada C_i pode ficar mal condicionada; se houver problemas, usar `reg_param`.
- **Prevenção de leakage:** `build_preprocessor()` só define as transformações. O `fit` (μ, σ, categorias) é feito só no treino, e em cada fold da validação cruzada, dentro do `Pipeline`. O teste é transformado com os parâmetros do treino e usa-se **uma única vez**, no modelo final.

---

## Parte 5 — Extração de features (T1)

**Não se aplica.** Os dados já vêm como features: cada coluna é um atributo medido do paciente (T1). O encoding das categóricas é pré-processamento, não extração.

---

## Parte 6 — Seleção de features (T3)

### Kruskal-Wallis (`scipy.stats.kruskal`, treino com 11 998 pacientes, notebook 6.0)

Implementado com o `scipy` (o enunciado permite usar funções existentes, 3.5). Aplicado só às features com ordem: as 9 numéricas, a ordinal `physical_activity_level` (0/1/2) e a binária `family_history_diabetes` (0/1). As nominais com 3 ou mais categorias não entram, porque a ordem do código seria inventada.

| # | Feature | H | Na EDA |
|---|---|---|---|
| 1 | fasting_blood_sugar | 6473 | forte ✅ |
| 2 | hba1c_level | 6232 | forte ✅ |
| 3 | age | 1083 | fraca (acima do esperado) |
| 4 | bmi | 917 | fraca ✅ |
| 5 | waist_circumference_cm | 776 | fraca ✅ |
| 6 | blood_pressure_systolic | 570 | nenhuma ❌ surpresa |
| 7 | blood_pressure_diastolic | 351 | fraca ✅ |
| 8 | family_history_diabetes | 335 | discrimina (abaixo do esperado) |
| 9 | physical_activity_level | 321 | discrimina (abaixo do esperado) |
| 10 | stress_level | 116 | nenhuma (não é zero) |
| 11 | hours_sleep_per_night | 19 | nenhuma ✅ |

### Observações
- **O KW confirma a EDA no essencial:** FBS e HbA1c dominam, o sono é a última.
- **Surpresa — pressão sistólica:** na EDA parecia igual nas classes porque as medianas são 140/140/143, mas as médias são 137,3 / 142,1 / 144,1. O boxplot mostra sobretudo a mediana e escondeu o deslocamento; o KW usa os ranks de todos os pacientes e apanhou-o. A inspeção visual levanta hipóteses, o teste confirma ou corrige.
- **Significância ≠ utilidade:** com N = 12 000 todos os p-values são quase nulos (até o sono tem p = 7·10⁻⁵ e o stress p ≈ 10⁻²⁶, com medianas iguais 6/6/6 e médias 5,8 vs 6,2). Por isso compara-se o **H** (ranking), não o p.
- **Salto no ranking:** FBS e HbA1c têm H ≈ 6000+, a seguinte (age) ≈ 1000, seis vezes menos. Como FBS e HbA1c são redundantes (r = 0,91), é **um único sinal forte (glicemia)**. Hipótese a testar na Parte 8: um classificador simples com só a FBS já deve ter bom desempenho.
- **Cuidado ao comparar H:** features binárias ou com poucos níveis (family_history, physical_activity) têm muitos empates nos ranks, o que limita o H. Não é diretamente comparável com o H de uma contínua. Na EDA estas duas tinham diferenças claras (28% → 46%). A confirmar com a ROC-AUC.

### Implicações para as decisões (indicativas)
| Decisão | O que o KW sugere |
|---|---|
| D9 (redundância) | Manter **FBS** (6473 > 6232) e **bmi** (917 > 776); retirar HbA1c e cintura. |
| D10 (features inúteis) | Só **hours_sleep_per_night** tem H claramente desprezável. O stress é fraco mas não é zero. A sistólica **fica**, ao contrário do que a EDA sugeria. |
| Nominais | Não avaliadas pelo KW → ROC-AUC (one-vs-rest). |

> **Leakage [R-AVAL-1]:** este ranking foi calculado no treino todo e serve para **analisar e reportar**. A seleção usada nos modelos é feita **dentro do Pipeline**, ajustada em cada fold, com o número de features k como hiperparâmetro escolhido na validação (Parte 8).
