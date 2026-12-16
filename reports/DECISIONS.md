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

### ROC-AUC one-vs-rest (`sklearn.metrics.roc_auc_score`, treino, notebook 6.0)

A ROC é binária (T3), por isso cada classe é comparada com as outras duas (one-vs-rest). Cada feature é usada sozinha como "pontuação". Se AUC < 0,5 a feature funciona ao contrário (valores baixos indicam a classe) e usa-se max(AUC, 1 − AUC), como no slide. As nominais são avaliadas por categoria (uma coluna 0/1 por categoria, "Unknown" incluído), o que o KW não permitia.

| Feature | AUC High vs resto | AUC macro (média das 3) | Posição no KW |
|---|---|---|---|
| fasting_blood_sugar | 0,949 | 0,860 | 1 |
| hba1c_level | 0,942 | 0,853 | 2 |
| bmi | 0,658 | 0,637 | 4 |
| age | 0,658 | 0,649 | 3 |
| waist_circumference_cm | 0,646 | 0,626 | 5 |
| blood_pressure_systolic | 0,619 | 0,608 | 6 |
| physical_activity_level | 0,593 | 0,576 | 9 |
| blood_pressure_diastolic | 0,592 | 0,584 | 7 |
| family_history_diabetes | 0,564 | 0,568 | 8 |
| stress_level | 0,547 | 0,548 | 10 |
| hours_sleep_per_night | 0,519 | 0,520 | 11 |
| todas as categorias de gender, diet_type, smoking_status, alcohol_consumption, income_bracket | 0,500 – 0,518 | 0,500 – 0,510 | — |

### Observações
- **A ROC-AUC confirma o KW:** a glicemia domina (FBS 0,949, HbA1c 0,942), a sistólica não é inútil (6.ª nos dois), o sono é a pior das numéricas (0,519).
- **D9 confirmada pelos dois critérios:** FBS > HbA1c (0,949 > 0,942; a curva ROC da FBS está sempre um pouco acima da da HbA1c) e bmi > cintura (0,658 > 0,646).
- **Nominais:** todas as categorias ficam entre 0,500 e 0,518, praticamente o acaso. Confirma a EDA (diferenças de 1–2 pp) → fortes candidatas a sair (D10).
- **A classe Moderate é a mais difícil de separar** (AUC por classe, sem correção):

| Feature | Low vs resto | Moderate vs resto | High vs resto |
|---|---|---|---|
| fasting_blood_sugar | 0,089 (→ 0,911 invertida) | 0,721 | 0,949 |
| hba1c_level | 0,098 (→ 0,902) | 0,714 | 0,942 |
| bmi | 0,342 (→ 0,658) | 0,595 | 0,658 |
| age | 0,325 (→ 0,675) | 0,616 | 0,658 |

  O 0,089 da Low quer dizer "FBS baixa indica Low" (regra invertida → 1 − 0,089 = 0,911). A Moderate fica muito abaixo porque é a classe do meio: um só limiar separa "baixos" de "altos" mas não isola o meio (seriam precisos dois limiares). É também por isso que a AUC macro (0,860) é menor que a AUC High (0,949). No gráfico das curvas ROC da FBS por classe vê-se isto diretamente: a curva da Moderate começa **abaixo da diagonal** (forma em S), porque os limiares mais altos de FBS apanham primeiro os High, que para esta curva são "negativos". **Hipótese para a Parte 8:** a maioria dos erros dos classificadores deve ser Low ↔ Moderate e Moderate ↔ High, e quase nenhum Low ↔ High (a confirmar na matriz de confusão).
- **Teto da AUC nas features binárias:** com uma feature 0/1 só há um limiar, e a AUC fica 0,5 + (P(Yes | High) − P(Yes | resto)) / 2 = 0,5 + (0,457 − 0,330) / 2 = 0,564, exatamente o valor obtido. Uma AUC "baixa" numa binária não quer dizer que seja inútil: pode ajudar em conjunto com outras. É o mesmo efeito dos empates no KW. A `physical_activity_level`, com 3 níveis, já sobe para 7.º (0,593), acima da diastólica.
- **Limiar de Youden da FBS (High vs resto), lido no gráfico:** no "joelho" da curva, perto de FPR ≈ 0,12–0,15 e SS ≈ 0,87–0,90. Na prática, um único limiar de FBS apanha ~88% dos High à custa de ~13% de falsos positivos.

### Resumo KW + ROC-AUC (indicativo; a seleção final é feita no Pipeline)
| Grupo | Features | Veredicto |
|---|---|---|
| Fortes | FBS (redundante com HbA1c) | manter a FBS |
| Médias | age, bmi (redundante com cintura), sistólica, diastólica, physical_activity, family_history | manter |
| Fracas | stress | dúvida: decide o k no Pipeline |
| Inúteis | sono, gender, diet_type, smoking_status, alcohol_consumption, income_bracket | candidatas a sair |

### Métodos de seleção não usados
| Método (T3) | Decisão | Justificação |
|---|---|---|
| Fisher score | **Não usado** | Não está na lista do enunciado (3.3: KW, ROC-AUC e correlação). É binário, (m₁ − m₂)² / (σ₁² + σ₂²), e para 3 classes teria de ser one-vs-rest ou a versão multiclasse (variância entre / dentro das classes, o F da ANOVA). Mede o mesmo que o KW, mas de forma **paramétrica** (médias e variâncias em vez de ranks), por isso é mais sensível aos outliers, que aqui estão concentrados nos High. Com a FBS e a HbA1c tão destacadas, o ranking seria praticamente o mesmo. O critério de Fisher é aplicado de forma multivariada no **Fisher LDA** (Parte 7), J(w) = wᵀS_B w / wᵀS_W w. |
| mRMR | **Não usado** | Não está na lista do enunciado (3.3). Procura features relevantes e pouco redundantes, o que aqui já é feito em dois passos: relevância com KW e ROC-AUC, redundância com a correlação. Com só dois pares redundantes e muito claros (bmi/cintura r = 0,94; FBS/HbA1c r = 0,91), a resposta seria a mesma (manter FBS e bmi). |
| Wrappers (RFE-SVM, seleção sequencial) | **Não usados** | Não estão no enunciado. São caros: cada subconjunto obriga a treinar e validar o classificador (25 colunas × 15 folds × 9 classificadores). Escolhem features para um classificador específico, o que tornaria a comparação entre os 9 menos direta. Testar muitos subconjuntos pode sobreajustar a validação (comparações múltiplas, T2). Alternativa usada: o ranking do KW entra no Pipeline e o **k** é escolhido pelo desempenho do classificador na validação, o que dá parte da vantagem de um wrapper pelo custo de um filtro. |
| Embedded (LASSO, Ridge) | **Não usados como seleção à parte** | As árvores, o Random Forest e o AdaBoost já fazem seleção implícita de features (T9). LASSO/Ridge pertencem a modelos lineares regularizados que não estão na lista de classificadores do enunciado (3.4). |

> **Leakage [R-AVAL-1]:** estes rankings (KW e ROC-AUC) foram calculados no treino todo e servem para **analisar e reportar**. A seleção usada nos modelos é feita **dentro do Pipeline**, ajustada em cada fold, com o número de features k como hiperparâmetro escolhido na validação (Parte 8).

---

## Parte 7 — Redução de dimensionalidade: PCA e LDA (T4)

Feito no treino todo (11 998 pacientes, 25 colunas do pré-processamento), notebook 7.0, **só para analisar**. Nos modelos o PCA/LDA entram dentro do Pipeline, ajustados em cada fold (Parte 8).

| # | Decisão | Escolha | Justificação |
|---|---|---|---|
| D12 | Dados do PCA | **As 25 colunas do pré-processamento** | São os mesmos dados que o Pipeline usa na Parte 8, por isso a análise fica coerente. Ressalva: as 15 colunas de one-hot (0/1) não estão standardizadas, logo o critério de Kaiser (λ > 1) serve só de referência; o nº de componentes decide-se pela % de variância acumulada e pelo scree plot. |

### Verificação com o exemplo do slide (NumPy)
C = [[1; 0,75]; [0,75; 1]] → λ = 0,25 e 1,75, vetores próprios ±(1, −1)/√2 e (1, 1)/√2. ✅ Igual ao slide (o sinal de um vetor próprio é arbitrário).

### PCA — quantas componentes
| Critério | Resultado |
|---|---|
| 90% da variância | **12 componentes** (PC11 = 89,8%, PC12 = 91,8%) |
| Kaiser (λ > 1) | 4 componentes (só referência, ver D12) |
| Scree plot | cotovelo em PC4 → PC5 (λ cai de 1,13 para 0,76); patamar PC5–PC7; nova queda em PC8 |

- **Σλ ≈ 12, não 25.** Num conjunto todo standardizado Σλ = D (T4). Aqui as 10 colunas standardizadas dão 10 e as 15 de one-hot só ~2 (variância de uma 0/1 é p(1 − p) ≤ 0,25). O PCA "vê" sobretudo as numéricas; as categóricas pesam pouco.
- Reduzir de 25 para 12 para guardar 90% é uma redução modesta: a variância está espalhada por muitas direções.

### PCA — o que representam as componentes (loadings)
| | Pesos principais | Interpretação |
|---|---|---|
| PC1 (27,2%) | bmi 0,43, cintura 0,42, FBS 0,34, sistólica 0,33, HbA1c 0,33 (todos positivos) | "perfil metabólico geral": gordura, glicemia e pressão sobem juntas |
| PC2 (13,4%) | HbA1c +0,51, FBS +0,50, cintura −0,38, bmi −0,37 | contraste glicemia vs gordura |

Os pares redundantes aparecem sempre juntos e com pesos quase iguais (FBS ≈ HbA1c, bmi ≈ cintura): com r > 0,9 o PCA trata cada par como uma só direção.

### Projeções PCA vs LDA
- **PCA (PC1 × PC2):** há um gradiente Low → High ao longo da PC1, mas as três classes sobrepõem-se muito. A PC1 tem a maior variância mas mistura a glicemia (discrimina muito) com a gordura (discrimina pouco). O PCA não usa as classes: a direção de maior variância não é necessariamente a que separa. É o aviso do T4 ("o PCA pode deitar fora a direção que separa").
- **LDA (LD1 × LD2):** a LD1 separa claramente Low (à direita) de High (à esquerda); a Moderate fica no meio, sobreposta às duas, a mesma conclusão da ROC-AUC (Parte 6).
- **LD1 explica 98,7% da separação, LD2 só 1,3%.** Na prática o problema é **unidimensional**: as classes estão ordenadas ao longo de um eixo (Low → Moderate → High) dominado pela glicemia. Faz sentido, porque o risco é ordinal.
- **O LDA dá no máximo c − 1 = 2 componentes:** S_B é construída com as c médias das classes, ligadas pela média global, por isso tem no máximo 2 valores próprios não nulos.

### Opções de redução a comparar na Parte 8 (impacto no desempenho, enunciado 3.3)
| Opção | Porquê |
|---|---|
| Sem redução (25 colunas) | referência |
| PCA, 4 componentes | Kaiser / cotovelo do scree |
| PCA, 12 componentes | 90% da variância |
| LDA, 2 componentes (e talvez só 1) | supervisionado; LD1 = 98,7% |

**Hipóteses a testar:** (1) o LDA empata ou ganha ao PCA; (2) o PCA com 4 componentes pode piorar os classificadores simples, porque mistura glicemia com gordura; (3) um classificador só com a LD1 deve ter quase o mesmo desempenho que com as 25 colunas.

---

## Parte 8 — Classificadores (T2, T5–T10)

### A1 — Avaliador comum (`src/diabetes_risk/evaluation.py`)
- O mesmo para todos os modelos: `RepeatedStratifiedKFold` 5 folds × 3 repetições (seed 42) no treino → **15 resultados**, reportados em média ± desvio padrão. Tudo dentro do `Pipeline` (pré-processamento ajustado em cada fold).
- Métricas: **F1-macro** (principal), **BACC**, **SS_High**, **SP_macro**, **PR_macro**, **ROC-AUC** (one-vs-rest, macro).
- **BACC = SS_macro** (média das SS das classes, T2), por isso não se reporta a SS_macro à parte.
- **SP_macro** não existe no scikit-learn: implementada à mão (SP de cada classe = TN / (TN + FP), média das 3).
- **ROC-AUC só quando o modelo tem `predict_proba`** (o MDC só devolve classes) → fica em branco nesses casos.
- **Validação do avaliador:** com o modelo que diz sempre "Low" os valores obtidos são exatamente os calculados à mão: F1 = (0,75 + 0 + 0)/3 = 0,250; BACC = (1 + 0 + 0)/3 = 0,333; SS_High = 0; SP_macro = (0 + 1 + 1)/3 = 0,667; PR_macro = (0,6 + 0 + 0)/3 = 0,200; ROC-AUC = 0,5; 15 resultados; desvio padrão 0 (com estratificação todos os folds têm as mesmas proporções e o modelo responde sempre igual).

### A2 — Baselines e MDC (`src/diabetes_risk/classifiers.py`, notebook 8.0)
- **MDC implementado em NumPy** numa só classe `MinimumDistanceClassifier(metric="euclidean" | "mahalanobis")`, compatível com o `Pipeline`. g_k(x) = m_kᵀ A x − 0,5 · m_kᵀ A m_k, com A = I (euclidiano) ou A = C⁻¹ (Mahalanobis, C pooled = média simples das covariâncias das classes, como no T5). Motivo: o scikit-learn só tem o MDC euclidiano (`NearestCentroid`); o de Mahalanobis tem de ser escrito à mão.
- **Verificação:** as previsões do MDC euclidiano são **iguais** às do `NearestCentroid` (`np.array_equal` = True).

| Modelo | F1-macro | BACC | SS_High | SP_macro | PR_macro | ROC-AUC |
|---|---|---|---|---|---|---|
| Classe maioritária (baseline ingénuo) | 0,250 ± 0,000 | 0,333 ± 0,000 | 0,000 ± 0,000 | 0,667 ± 0,000 | 0,200 ± 0,000 | 0,500 ± 0,000 |
| MDC euclidiano (baseline simples) | 0,696 ± 0,007 | 0,711 ± 0,008 | 0,749 ± 0,026 | 0,853 ± 0,003 | 0,699 ± 0,007 | — |
| MDC Mahalanobis | **0,732 ± 0,008** | **0,747 ± 0,008** | 0,736 ± 0,020 | **0,878 ± 0,004** | **0,739 ± 0,009** | — |

### Observações
- **Os dois MDC ficam muito acima do baseline ingénuo** (F1 0,70–0,73 vs 0,25). Um classificador "fraco" já resolve boa parte do problema porque, como se viu na Parte 7, as classes estão ordenadas ao longo de um eixo quase único (LD1 = 98,7%): fronteiras lineares entre médias chegam para muito.
- **Mahalanobis > euclidiano em F1-macro (+3,6 pp)**, uma diferença de ~4–5 desvios padrão → é uma melhoria real, não ruído. Esperado: o euclidiano trata todas as direções por igual e ignora as correlações (FBS/HbA1c r = 0,91, bmi/cintura r = 0,94) e as variâncias diferentes; o Mahalanobis corrige com C⁻¹.
- **Na SS_High o euclidiano fica ligeiramente à frente (0,749 vs 0,736)**, mas a diferença (1,3 pp) está dentro do desvio padrão (0,02–0,026) → não é significativa.
- **O MDC ignora os priors** (60/25/15): trata as três classes como igualmente prováveis, o que empurra decisões para as classes minoritárias. Ajuda a explicar a SS_High alta (~0,74) e a BACC acima do F1.
- **C⁻¹ calculada sem problemas** nas 25 colunas: o `drop="first"` (D11) evitou a colinearidade do one-hot.
- O MDC euclidiano passa a ser o **baseline a bater**: qualquer modelo mais complexo tem de ficar acima de F1 ≈ 0,70.

### A3 — Fase 1: todos os classificadores com os parâmetros por omissão (`src/diabetes_risk/models.py`, notebook 8.0)

**Estratégia de afinação (decidida):** (1) todos com os parâmetros por omissão; (2) afinar **todos** com grelhas pequenas (1–2 hiperparâmetros principais de cada um), para nenhum ser descartado sem uma oportunidade justa — alguns parâmetros por omissão do scikit-learn são maus (árvore sem limite de profundidade, kNN com k = 5, SVM com C = 1); (3) aprofundar só os 2–3 melhores, incluindo seleção e redução (KW top-k, PCA, LDA). Os modelos e as grelhas ficam num registo único (`MODELS` em `models.py`, R-EXP-4). `random_state = 42` na árvore, no RF e no AdaBoost. O SVM fica sem `probability=True` (tornava o treino ~5× mais lento), por isso a ROC-AUC do SVM fica em branco nesta fase.

> **Cuidado [R-AVAL-5]:** escolher o melhor hiperparâmetro pela mesma validação cruzada onde se reporta dá um valor ligeiramente otimista. Sem nested CV (≈ 5× mais cara), a estimativa honesta é a do **teste**, que nunca entra na afinação; a validação serve para comparar e escolher.

| Modelo | F1-macro | BACC | SS_High | SP_macro | PR_macro | ROC-AUC |
|---|---|---|---|---|---|---|
| **SVM linear** | **0,744 ± 0,009** | 0,731 ± 0,011 | 0,706 ± 0,024 | 0,876 ± 0,005 | **0,762 ± 0,008** | — |
| Random Forest | 0,737 ± 0,009 | 0,724 ± 0,011 | 0,709 ± 0,023 | 0,872 ± 0,005 | 0,754 ± 0,008 | 0,911 ± 0,005 |
| SVM RBF | 0,736 ± 0,010 | 0,719 ± 0,012 | 0,686 ± 0,029 | 0,871 ± 0,005 | 0,758 ± 0,009 | — |
| MDC Mahalanobis | 0,732 ± 0,008 | **0,747 ± 0,008** | 0,736 ± 0,020 | **0,878 ± 0,004** | 0,739 ± 0,009 | — |
| Fisher LDA | 0,725 ± 0,007 | 0,703 ± 0,009 | 0,624 ± 0,024 | 0,869 ± 0,005 | 0,758 ± 0,006 | **0,913 ± 0,004** |
| AdaBoost | 0,715 ± 0,013 | 0,709 ± 0,014 | 0,734 ± 0,036 | 0,863 ± 0,008 | 0,724 ± 0,014 | 0,885 ± 0,006 |
| MDC euclidiano | 0,696 ± 0,007 | 0,711 ± 0,008 | **0,749 ± 0,026** | 0,853 ± 0,003 | 0,699 ± 0,007 | — |
| Bayes gaussiano (QDA) | 0,696 ± 0,011 | 0,693 ± 0,012 | 0,620 ± 0,029 | 0,863 ± 0,005 | 0,703 ± 0,012 | 0,885 ± 0,008 |
| kNN (k = 5) | 0,655 ± 0,010 | 0,644 ± 0,011 | 0,643 ± 0,023 | 0,832 ± 0,005 | 0,672 ± 0,010 | 0,847 ± 0,005 |
| Árvore (sem limite) | 0,651 ± 0,008 | 0,652 ± 0,009 | 0,665 ± 0,024 | 0,833 ± 0,004 | 0,652 ± 0,007 | 0,743 ± 0,007 |
| Classe maioritária | 0,250 ± 0,000 | 0,333 ± 0,000 | 0,000 ± 0,000 | 0,667 ± 0,000 | 0,200 ± 0,000 | 0,500 ± 0,000 |

### Observações da fase 1
- **Os 5 primeiros estão empatados:** do SVM linear (0,744) ao Fisher LDA (0,725) são 1,9 pp, com desvios padrão ~0,009; entre vizinhos a diferença é ≤ 1 dp → ainda não há vencedor (R-AVAL-8). Os modelos complexos não ganham claramente ao MDC de Mahalanobis.
- **Árvore (0,651) e kNN (0,655) ficam abaixo do baseline euclidiano (0,696)**, como previsto: a árvore sem limite decora o treino (T9) e o kNN com k = 5 é demasiado local (T7). Devem subir com a afinação → confirma a estratégia de afinar todos.
- **QDA (0,696) não ganha ao LDA:** covariâncias diferentes por classe não ajudam e as fronteiras quadráticas sobreajustam um pouco. O `reg_param` deve aproximá-lo do LDA.
- **Teto aparente em ~0,74:** nenhum modelo passa daí. Hipótese: sobreposição intrínseca das classes, sobretudo a Moderate no meio (Parte 6) → erro de Bayes alto. A afinação dirá se se mantém.
- **Tempo de treino:** SVM linear (~10–20 s por fold) e SVM RBF (~8–11 s) são os mais lentos; o resto leva menos de 3 s.

### Porque é que o MDC de Mahalanobis fica entre os melhores
1. **Os dados têm a forma que ele assume.** A LD1 explica 98,7% da separação (Parte 7): as classes estão em fila ao longo de um eixo dominado pela glicemia. Fronteiras lineares entre as médias chegam; não há curvas para os modelos complexos apanharem.
2. **O C⁻¹ corrige o defeito do euclidiano:** tem em conta as correlações (FBS/HbA1c r = 0,91) e as variâncias diferentes (elipses em vez de bolas, T5) → +3,6 pp de F1. Pelo T6, com classes gaussianas de covariância igual e priors iguais, o MDC de Mahalanobis **é** o classificador de Bayes.
3. **Ignora os priors, e a métrica recompensa isso:** o F1-macro e a BACC dão o mesmo peso às três classes, tal como o MDC. O Fisher LDA do scikit-learn usa os priors (60/25/15), que puxam as decisões para "Low".

**Experiência (notebook 8.0): Fisher LDA com priors iguais**

| Modelo | F1-macro | BACC | SS_High | PR_macro |
|---|---|---|---|---|
| Fisher LDA (priors 60/25/15) | 0,725 ± 0,007 | 0,703 ± 0,009 | 0,624 ± 0,024 | 0,758 ± 0,006 |
| Fisher LDA (priors iguais) | 0,727 ± 0,007 | 0,742 ± 0,008 | 0,721 ± 0,024 | 0,734 ± 0,008 |
| MDC Mahalanobis | 0,732 ± 0,008 | 0,747 ± 0,008 | 0,736 ± 0,020 | 0,739 ± 0,009 |

- Com priors iguais, a SS_High do LDA sobe de 0,624 para 0,721 e o LDA passa a comportar-se como o MDC de Mahalanobis: **concordam em 95,5% das previsões**. Não chega a 100% porque o scikit-learn calcula a covariância pooled **ponderada pelo tamanho das classes**, e o nosso MDC usa a **média simples** das três (como no slide).
- É a confirmação numérica do T6: **Bayes com covariâncias iguais e priors iguais = MDC de Mahalanobis**, e "prevalências diferentes deslocam o limiar" para a classe mais frequente. Os priors sacrificam a SS_High, que controla o pior erro → argumento para testar `class_weight="balanced"` (B1).
- **Conclusão para o relatório:** um classificador simples empatar com os complexos é uma conclusão, não um defeito. Navalha de Occam (T10): com o mesmo desempenho prefere-se o mais simples. No Free Lunch: neste problema a estrutura é linear e um modelo linear chega.

### A4 — Fase 2: afinação de todos os classificadores (`src/diabetes_risk/models.py`, notebook 8.1)

**Método:** `GridSearchCV(refit=False)` com a mesma CV 5×3 (15 resultados por combinação), o pré-processamento dentro do `Pipeline` e as 6 métricas de sempre. O teste não é usado. Critério de escolha: maior F1-macro médio. A evolução do F1-macro (média ± dp) com cada hiperparâmetro está em `reports/figures/8.1-afinacao.png` (enunciado, 3.5).

**Grelhas** (as do QDA, do SVM RBF e do AdaBoost foram **alargadas** depois de uma primeira corrida em que o ótimo ficou na borda: reg_param 0,1, γ 0,01 e 200 estimadores):

| Modelo | Grelha |
|---|---|
| QDA | reg_param ∈ {0; 0,01; 0,1; 0,2; 0,5; 0,8; 1,0} |
| kNN | k ∈ {1, 5, 11, 21, 41, 81} |
| SVM linear | C ∈ {0,01; 0,1; 1; 10} |
| SVM RBF | C ∈ {0,1; 1; 10} × γ ∈ {0,001; 0,01; 0,1; 1} |
| Árvore de decisão | max_depth ∈ {2, 3, 5, 8, 12, sem limite} |
| Random Forest | n_estimators ∈ {100, 300} × max_depth ∈ {5, 10, sem limite} |
| AdaBoost | n_estimators ∈ {50, 200, 500} × learning_rate ∈ {0,1; 1,0} |

**Melhor combinação de cada modelo:**

| Modelo | Melhores parâmetros | F1-macro | BACC | SS_High | SP_macro | PR_macro | ROC-AUC | Treino por fold |
|---|---|---|---|---|---|---|---|---|
| **SVM linear** | C = 0,1 | **0,745 ± 0,009** | 0,731 ± 0,011 | 0,704 ± 0,023 | 0,876 ± 0,005 | 0,763 ± 0,008 | — | ~7 s |
| SVM RBF | C = 10, γ = 0,001 | 0,743 ± 0,009 | 0,727 ± 0,011 | 0,692 ± 0,025 | 0,875 ± 0,005 | 0,764 ± 0,008 | — | ~7–12 s |
| Random Forest | 100 árvores, max_depth = 10 | 0,740 ± 0,009 | 0,724 ± 0,010 | 0,696 ± 0,028 | 0,873 ± 0,004 | 0,760 ± 0,009 | **0,914 ± 0,005** | ~2,5 s |
| Bayes gaussiano (QDA) | reg_param = 0,2 | 0,738 ± 0,008 | 0,717 ± 0,009 | 0,629 ± 0,022 | 0,874 ± 0,004 | **0,774 ± 0,007** | **0,914 ± 0,004** | 0,1 s |
| MDC Mahalanobis | — | 0,732 ± 0,008 | **0,747 ± 0,008** | **0,736 ± 0,020** | **0,878 ± 0,004** | 0,739 ± 0,009 | — | 0,07 s |
| AdaBoost | 500, learning_rate = 1,0 | 0,727 ± 0,010 | 0,719 ± 0,011 | 0,730 ± 0,028 | 0,869 ± 0,005 | 0,736 ± 0,010 | 0,740 ± 0,009 | ~15 s |
| Fisher LDA | — | 0,725 ± 0,007 | 0,703 ± 0,009 | 0,624 ± 0,024 | 0,869 ± 0,005 | 0,758 ± 0,006 | 0,913 ± 0,004 | 0,1 s |
| Árvore de decisão | max_depth = 5 | 0,723 ± 0,010 | 0,713 ± 0,015 | 0,658 ± 0,044 | 0,870 ± 0,007 | 0,742 ± 0,011 | 0,900 ± 0,006 | 0,15 s |
| MDC euclidiano | — | 0,696 ± 0,007 | 0,711 ± 0,008 | 0,749 ± 0,026 | 0,853 ± 0,003 | 0,699 ± 0,007 | — | 0,06 s |
| kNN | k = 41 | 0,690 ± 0,008 | 0,659 ± 0,008 | 0,585 ± 0,018 | 0,844 ± 0,005 | 0,748 ± 0,006 | 0,901 ± 0,004 | 0,08 s |

### Observações da fase 2
- **O teto de ~0,74 mantém-se e o topo está empatado:** SVM linear (0,745), SVM RBF (0,743), RF (0,740) e QDA (0,738) ficam dentro de 1 dp (≈ 0,009); o MDC de Mahalanobis (0,732) a ~1,5 dp. Alargar as grelhas não mudou a ordem. Reforça a hipótese de que o limite está nos dados (sobreposição das classes, sobretudo a Moderate) e não nos modelos.
- **Quem mais ganhou com a afinação foram os modelos mal configurados por omissão:** árvore +0,072 (0,651 → 0,723), QDA +0,042 (0,696 → 0,738), kNN +0,035 (0,655 → 0,690). Os do topo quase não mudaram (SVM linear +0,001, RF +0,003). Nenhum modelo fraco ultrapassou os do topo, mas confirma-se que não se pode confiar nos parâmetros por omissão (T1).
- **Árvore — curva clássica de bias-variância (T9):** sub-ajusta com profundidade 2–3 (0,700), máximo em 5 (0,723), sobreajusta a partir daí (12 → 0,678; sem limite → 0,651).
- **kNN — o mesmo efeito com k (T7):** k = 1 sobreajusta (0,621); o F1 sobe e estabiliza em k = 41–81 (0,690). Continua o pior classificador. Hipótese: maldição da dimensionalidade (T3) — a distância usa as 25 colunas, incluindo as que o KW mostrou serem inúteis (sono, nominais), que diluem a distância. É o candidato que mais pode ganhar com seleção/redução (fase 3).
- **QDA — o reg_param liga o Bayes quadrático ao MDC euclidiano:** o scikit-learn usa (1 − r)·C_i + r·I. Com r = 0 é o QDA puro (uma C_i por classe, 0,696, sobreajusta); com r = 1, C_i = I e g_i(x) = −½‖x − m_i‖² + ln P(ω_i), ou seja, o **MDC euclidiano com priors** (0,699, perto dos 0,696 do MDC euclidiano). O máximo está no meio (r = 0,2 → 0,738): curva em sino, bias-variância.
- **SVM RBF — os dois extremos de γ (T8):** com γ = 1 cada vetor de suporte só influencia uma zona minúscula → sobreajusta e colapsa para F1 ≈ 0,25–0,31 (nível da classe maioritária). Com C = 0,1 e γ = 0,001 o kernel é demasiado suave e a regularização demasiado forte → sub-ajusta (0,458). Há uma diagonal de modelos equivalentes (C = 10, γ = 0,001 ≈ C = 1, γ = 0,01 → 0,743).
- **A fronteira é linear:** o C do SVM linear quase não muda o F1 (0,743–0,745 entre C = 0,01 e 10), e o melhor RBF tem γ pequeno (kernel largo, quase linear) e dá o mesmo que o SVM linear. Coerente com a LD1 explicar 98,7% da separação (Parte 7).
- **Random Forest:** 300 árvores dão o mesmo que 100 (com 3× o tempo); max_depth = 10 chega.
- **AdaBoost — F1 e ROC-AUC em sentidos opostos:** com mais estimadores o F1 sobe devagar (0,715 → 0,727) mas a ROC-AUC desce (0,808 com 200 → 0,740 com 500), muito abaixo dos outros (~0,91). As "probabilidades" do AdaBoost servem mal para ordenar os pacientes: a ROC-AUC avalia o score, o F1 avalia a decisão. Não se alargou mais: o ganho é pequeno, fica abaixo do topo e o custo cresce.
- **O MDC de Mahalanobis continua com a melhor BACC (0,747) e a melhor SS_High (0,736).** Os modelos escolhidos pelo F1-macro ficam com SS_High ≤ 0,704 (QDA e LDA ~0,63, por causa dos priors). Num problema clínico falhar um High é o pior erro → pesa na escolha do modelo final.
- **Custo:** para um F1 estatisticamente igual, o QDA treina em 0,1 s por fold e o SVM linear em ~7 s (70×). Navalha de Occam (T10).
- **Nota para a figura do relatório:** no gráfico do SVM linear as barras de erro parecem enormes só porque o eixo y vai de 0,735 a 0,753; convém dizê-lo na legenda ou usar a mesma escala nos gráficos.

### A5 — Âmbito da fase 3: seleção e redução (decidido)
- **Classificadores incluídos:** todos os rápidos — MDC euclidiano, MDC Mahalanobis, Fisher LDA, QDA, kNN, árvore e Random Forest — e, dos SVM, só o linear. O SVM RBF e o AdaBoost ficam de fora por serem lentos (o RBF é na prática um SVM linear mais lento; o AdaBoost fica abaixo do topo).
- **Variantes de features para cada classificador:** todas as features, KW top-k, PCA(4), PCA(12) e LDA(2), sempre dentro do `Pipeline` e na mesma CV 5×3 (a seleção e a redução são ajustadas em cada fold, R-AVAL-1).
- **Cada combinação volta a passar pela sua grelha pequena:** os hiperparâmetros da fase 2 deixam de servir quando as features mudam (por exemplo, o melhor k do kNN com 2 dimensões não deve ser 41).
- **Pergunta a responder:** um modelo fraco na fase 2 (kNN, MDC euclidiano) empata com os melhores depois da seleção/redução? Hipótese: o kNN sobe por causa da maldição da dimensionalidade, até ~0,73–0,74, mas sem passar o teto, que parece ser o erro de Bayes.
- **Comparações múltiplas (R-AVAL-9):** com ~40 combinações, diferenças inferiores a 1 dp contam como empates.

### A6 — Fase 3: seleção e redução de features (`src/diabetes_risk/features.py`, `models.py`, notebook 8.2)

**Método:** Pipeline = pré-processamento → seleção/redução → classificador. A seleção KW usa o `SelectKBest` com o H do Kruskal-Wallis (`kw_scores`, scipy), recalculado em cada fold só com o treino desse fold (R-AVAL-1). As 5 variantes estão no registo `REDUCERS` (`models.py`): todas, KW top-k (k ∈ {2, 5, 10}, escolhido pela CV — decidido), PCA(4), PCA(12) e LDA(2). Cada par classificador × variante volta a passar pela grelha do classificador da fase 2 e pela da variante, na mesma CV 5×3. Figuras: `reports/figures/8.2-heatmap-variantes.png` e `8.2-kw-topk.png`.

**Melhor F1-macro (média, 15 folds) de cada classificador × variante** (dp entre 0,004 e 0,011):

| Modelo | Todas | KW top-k | PCA(4) | PCA(12) | LDA(2) |
|---|---|---|---|---|---|
| MDC euclidiano | 0,696 | 0,721 | 0,695 | 0,696 | **0,727** |
| MDC Mahalanobis | **0,732** | **0,732** | 0,730 | **0,732** | 0,731 |
| Fisher LDA | 0,725 | **0,727** | 0,723 | 0,725 | 0,725 |
| Bayes gaussiano (QDA) | 0,738 | 0,743 | 0,742 | 0,744 | **0,745** |
| kNN | 0,690 | 0,735 | 0,724 | 0,697 | **0,742** |
| Árvore de decisão | 0,723 | 0,724 | 0,697 | 0,690 | **0,745** |
| Random Forest | 0,740 | 0,741 | 0,727 | 0,719 | **0,746** |
| SVM linear | **0,745** | 0,744 | 0,739 | 0,743 | 0,744 |

**Melhor variante de cada classificador:**

| Modelo | Variante | Parâmetros | F1-macro | Ganho vs todas | BACC | SS_High | SP_macro | PR_macro | ROC-AUC | Treino por fold |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | LDA(2) | 300 árvores, max_depth = 5 | **0,746 ± 0,009** | +0,007 | 0,732 ± 0,010 | 0,682 ± 0,023 | 0,878 ± 0,005 | 0,767 ± 0,009 | 0,914 ± 0,004 | 4,9 s |
| Bayes gaussiano (QDA) | LDA(2) | reg_param = 0,01 | 0,745 ± 0,008 | +0,008 | 0,730 ± 0,009 | 0,652 ± 0,024 | **0,880 ± 0,005** | **0,772 ± 0,008** | **0,916 ± 0,004** | 0,16 s |
| Árvore de decisão | LDA(2) | max_depth = 2 | 0,745 ± 0,009 | +0,022 | 0,731 ± 0,012 | 0,674 ± 0,025 | 0,878 ± 0,005 | 0,768 ± 0,010 | 0,888 ± 0,006 | 0,15 s |
| SVM linear | Todas | C = 0,1 | 0,745 ± 0,009 | 0,000 | 0,731 ± 0,011 | 0,704 ± 0,023 | 0,876 ± 0,005 | 0,763 ± 0,008 | — | 7,6 s |
| kNN | LDA(2) | k = 81 | 0,742 ± 0,009 | **+0,052** | 0,727 ± 0,009 | 0,686 ± 0,021 | 0,875 ± 0,005 | 0,763 ± 0,008 | 0,915 ± 0,004 | 0,16 s |
| MDC Mahalanobis | KW top-k | k = 10 | 0,732 ± 0,008 | 0,000 | **0,748 ± 0,009** | **0,732 ± 0,024** | 0,879 ± 0,004 | 0,740 ± 0,009 | — | 0,16 s |
| Fisher LDA | KW top-k | k = 10 | 0,727 ± 0,007 | +0,002 | 0,705 ± 0,009 | 0,623 ± 0,024 | 0,870 ± 0,004 | 0,761 ± 0,005 | 0,914 ± 0,003 | 0,19 s |
| MDC euclidiano | LDA(2) | — | 0,727 ± 0,007 | +0,032 | 0,742 ± 0,008 | 0,721 ± 0,023 | 0,878 ± 0,004 | 0,734 ± 0,007 | — | 0,11 s |

### Observações da fase 3
- **Hipótese confirmada: o kNN passa de pior a empatado com os melhores.** Com LDA(2) sobe de 0,690 para 0,742 (+0,052, ~6 dp). No KW top-k o máximo está em k = 5 (0,735) e o F1 cai com mais features (k = 10 → 0,709; todas → 0,690): é a **maldição da dimensionalidade** (T3) — cada feature inútil acrescenta ruído à distância e afasta os vizinhos verdadeiros.
- **O teto mantém-se:** o máximo das ~40 combinações é 0,746. Seis modelos (RF, QDA, árvore, SVM linear, kNN, todos entre 0,742 e 0,746) estão dentro de 1 dp → empate. Com ~40 comparações, o primeiro lugar é em parte sorte (R-AVAL-9). Classificadores muito diferentes chegam todos ao mesmo valor → o limite parece ser o **erro de Bayes** (sobreposição das classes), não os modelos.
- **O LDA(2) é a variante que mais ajuda, e põe os modelos "fracos" a funcionar:**
  - **MDC euclidiano +0,032:** no espaço LDA a dispersão dentro das classes fica aproximadamente igual em todas as direções, por isso a distância euclidiana aproxima-se da de Mahalanobis (0,727 vs 0,732 do MDC de Mahalanobis). Liga o T4 ao T5.
  - **Árvore +0,022 com profundidade 2:** a árvore só faz cortes paralelos aos eixos (T9); nas features originais a fronteira é oblíqua e tem de ser imitada com uma "escada" de cortes. No eixo LD1 a fronteira fica quase perpendicular ao eixo e 2 níveis chegam → árvore muito simples e interpretável.
- **Os modelos lineares não mudam com nenhuma variante** (Fisher LDA, MDC de Mahalanobis, SVM linear: diferenças ≤ 0,002). Já encontram a direção discriminante e dão peso ≈ 0 às features inúteis. LDA(2) + Fisher LDA = 0,725 = Fisher LDA sozinho: o LDA(2) projeta nas direções que o próprio Fisher LDA usa para decidir.
- **O PCA prejudica os modelos não lineares:** árvore 0,690 e RF 0,719 com PCA(12). O PCA não usa as classes (T4): roda o espaço pela variância, não pela separação, e mistura a glicemia com features inúteis. No kNN, PCA(4) (0,724) > PCA(12) (0,697): menos dimensões ajudam.
- **Só a glicemia (KW, k = 2: FBS e HbA1c) já dá 0,70–0,72 em todos os modelos;** k = 5 acrescenta ~0,03 e a partir daí quase nada. A glicemia faz a maior parte do trabalho.
- **O MDC de Mahalanobis continua com a melhor SS_High (0,732) e a melhor BACC (0,748).** Os modelos com LDA(2) ficam com SS_High 0,65–0,69 (o LDA(2) e o QDA usam os priors).
- **Ótimos na borda da grelha** (árvore com LDA(2): depth 2, o mínimo; kNN com LDA(2): k = 81, o máximo; RF com LDA(2): depth 5, o mínimo). **Não se alargaram as grelhas:** estes modelos já estão no teto e qualquer ganho ficaria dentro do ruído (R-AVAL-9).

### A7 — Os dados limitam o desempenho? Diagnósticos do teto e features clínicas (notebook 8.3)

**Motivação:** depois das fases 1–3, afinar, mudar de classificador e reduzir a dimensionalidade dão ganhos dentro do ruído. Antes de escolher o modelo final, testou-se se o teto de F1-macro ≈ 0,745 está nos dados. Tudo no treino (CV); o teste não é usado. Os 6 modelos analisados são os melhores da fase 3: RF + LDA(2), QDA + LDA(2), árvore + LDA(2), SVM linear, kNN + LDA(2) e MDC de Mahalanobis.

**1. Curvas de aprendizagem** (`learning_curve`, CV 5×3, 10–100% do treino; `reports/figures/8.3-curvas-aprendizagem.png`):

| Modelo | Validação (10% ≈ 960 pacientes) | Validação (100%) | Treino (100%) | Gap treino − validação |
|---|---|---|---|---|
| RF + LDA(2) | 0,720 | 0,746 | 0,756 | 0,009 |
| QDA + LDA(2) | 0,728 | 0,745 | 0,748 | 0,003 |
| Árvore + LDA(2) | 0,734 | 0,745 | 0,751 | 0,006 |
| SVM linear | 0,729 | 0,745 | 0,748 | 0,003 |
| kNN + LDA(2) | 0,712 | 0,742 | 0,749 | 0,007 |
| MDC Mahalanobis | 0,706 | 0,732 | 0,735 | 0,004 |

**2. Erros por classe e concordância dos erros** (previsões out-of-fold, 5-fold estratificado; `reports/figures/8.3-matriz-confusao.png`):

| Modelo | F1 Low | F1 Moderate | F1 High |
|---|---|---|---|
| RF + LDA(2) | 0,881 | 0,606 | 0,756 |
| QDA + LDA(2) | 0,881 | 0,612 | 0,743 |
| Árvore + LDA(2) | 0,880 | 0,604 | 0,753 |
| SVM linear | 0,883 | 0,591 | 0,761 |
| kNN + LDA(2) | 0,881 | 0,594 | 0,757 |
| MDC Mahalanobis | 0,832 | 0,605 | 0,758 |

- Erro médio de um modelo: 21,5%. **13,3% dos pacientes são errados pelos 6 modelos**; 67,4% são acertados por todos.
- Concordância das previsões: 95–98% entre os 5 modelos com LDA(2) ou o SVM; ~84% entre estes e o MDC de Mahalanobis.
- Dos 1600 pacientes que todos erram, só 27 (1,7%) são erros High ↔ Low; os restantes são entre classes vizinhas (Low ↔ Moderate, Moderate ↔ High).
- Mediana da FBS: Low que todos erram 184 mg/dL (≈ mediana da Moderate, 183) vs Low que nenhum erra 143; High que todos erram 191 vs High que nenhum erra 237.

**3. Features clínicas de nível mais alto** (`add_clinical_features` em `features.py`; registo `FEATURE_SETS` em `models.py`): categorias da FBS e da HbA1c pelos limiares da ADA (FBS 100/126 mg/dL, HbA1c 5,7/6,5 %), contagem de fatores de risco (FBS ≥ 126, HbA1c ≥ 6,5, IMC ≥ 30, hipertensão ≥ 140/90, histórico familiar, sedentarismo), idade × IMC e FBS × HbA1c. São transformações sem estado (não aprendem com os dados → sem leakage). Combinações lineares como a pressão de pulso ficaram de fora: não trazem informação nova a modelos lineares e tornavam C singular (C⁻¹ no MDC). Uma só mudança (R-TREINO-2): base vs base + clínicas, com a mesma variante e a mesma grelha.

| Modelo | Variante | F1 base | F1 + clínicas | Diferença | SS_High base | SS_High + clínicas |
|---|---|---|---|---|---|---|
| MDC Mahalanobis | Todas | 0,732 ± 0,007 | 0,728 ± 0,005 | −0,004 | 0,736 | **0,779** |
| MDC Mahalanobis | LDA(2) | 0,731 ± 0,006 | 0,739 ± 0,007 | +0,008 | 0,731 | 0,764 |
| QDA | Todas | 0,738 ± 0,008 | 0,734 ± 0,010 | −0,003 | 0,629 | 0,662 |
| QDA | LDA(2) | 0,745 ± 0,008 | 0,743 ± 0,009 | −0,002 | 0,652 | 0,670 |
| Random Forest | Todas | 0,740 ± 0,009 | 0,742 ± 0,008 | +0,002 | 0,696 | 0,695 |
| Random Forest | LDA(2) | 0,746 ± 0,009 | 0,744 ± 0,010 | −0,002 | 0,682 | 0,691 |

Percentagem de pacientes com FBS ≥ 126 mg/dL (critério de diabetes da ADA): **Low 78,6%**, Moderate 100%, High 100%. HbA1c ≥ 6,5 %: Low 50,2%, Moderate 95,2%, High 99,9%.

### Observações (A7)
- **Bias, não variância → mais dados não ajudariam.** Com só 10% do treino os modelos já chegam a ~0,71–0,73; os outros 90% acrescentam ~0,02 e as curvas de validação estão quase planas no fim. O F1 de treino também não passa de ~0,75 e o gap treino − validação é de 0,003–0,009. Não é falta de flexibilidade (o RF e o kNN são flexíveis e ficam no mesmo valor): as classes **sobrepõem-se no espaço das features**.
- **Os modelos erram nos mesmos pacientes:** 13,3% dos pacientes são errados por todos, ou seja, ~62% dos erros de cada modelo são pacientes que nenhum acerta. Esses pacientes têm features típicas da classe vizinha (ex.: os Low que todos erram têm a FBS da Moderate) → zona de sobreposição ou ruído no rótulo. Nenhum classificador os pode acertar com estas features: é o **erro de Bayes** visto paciente a paciente.
- **Os erros são quase só entre classes vizinhas** (High ↔ Low = 1,7% dos erros comuns): as classes estão ordenadas ao longo do eixo da glicemia (coerente com a LD1 = 98,7%, Parte 7).
- **O gargalo é a Moderate** (F1 ≈ 0,60 vs Low ≈ 0,88 e High ≈ 0,75): fica no meio e sobrepõe-se às duas vizinhas. No QDA + LDA(2), 28% dos Moderate vão para Low e 33,5% dos High vão para Moderate. O MDC de Mahalanobis troca acertos na Low (75% vs 88%) por acertos na Moderate e na High — efeito dos priors (A3).
- **Features clínicas: sem ganho no F1** (todas as diferenças dentro de 1 dp). O RF não ganha nada porque já encontrava limiares e interações sozinho.
- **Os limiares da ADA não servem neste dataset:** 78,6% dos pacientes Low têm FBS ≥ 126 mg/dL (critério clínico de diabetes). O "risco" deste dataset sintético não segue a definição clínica → limitação dos dados a referir no relatório (R-DADOS-6).
- **Pista (não conclusão): SS_High.** Nos modelos sem limiares próprios (MDC, QDA) as features clínicas sobem a SS_High 3–4 pp sem perder F1 (MDC de Mahalanobis 0,736 → 0,779, a melhor SS_High do projeto). Explicação provável: FBS × HbA1c e a contagem de fatores de risco esticam a cauda dos High. É uma comparação entre 6 (~2 dp) → fica como pista (R-AVAL-9).
- **Conclusão:** o teto de F1-macro ≈ 0,745 **está nos dados** (10 classificadores no mesmo valor, curvas planas com treino ≈ validação, 13% de pacientes errados por todos, erros entre classes vizinhas, Moderate sobreposta). Afinar, mudar de classificador ou criar features não o altera. O que ainda se pode mudar é **o tipo de erro** (SS_High: features clínicas, `class_weight="balanced"` (B1) ou custos de Bayes (B2)). Para o modelo final, o F1 já não desempata: contam a simplicidade e o tipo de erro.

### A8 — Escolha do modelo final (decidido)

**Opções não testadas (decidido):** decomposição ordinal (dois classificadores binários, "≥ Moderate?" e "High?"), ajuste dos limiares de decisão ao F1-macro e custos de Bayes (B2). Motivo: o A7 mostrou que o limite é o **erro de Bayes** (sobreposição das classes), que nenhum classificador ou decomposição pode ultrapassar. A única folga está em ajustar a decisão à métrica: a regra de Bayes (maior P(ω_i|x)) maximiza a accuracy, não o F1-macro, por isso mudar os limiares ou os pesos das classes poderia dar ~+0,005 a +0,01 — cerca de 1 dp, o que com tantas comparações conta como empate (R-AVAL-9). A parte útil do `class_weight="balanced"` (B1) já está nos resultados: o LDA com priors iguais (A3) e o MDC de Mahalanobis, que ignora os priors por construção. Fica como trabalho futuro no relatório.

**Modelo final: SVM linear, C = 0,1, todas as features** (Pipeline = pré-processamento D1–D11 → SVC(kernel="linear", C=0,1)).

Justificação:
1. **Empate no F1-macro** (métrica principal, Parte 1): seis modelos entre 0,742 e 0,746, dentro de 1 dp, limite imposto pelos dados (A7).
2. **Desempate pela SS_High** (métrica secundária, o erro clinicamente mais grave: falhar um paciente High), seguindo a hierarquia de métricas definida à partida. Entre os empatados, o SVM linear tem a maior SS_High: 0,704 ± 0,023, contra 0,686 (kNN + LDA(2)), 0,682 (RF + LDA(2)), 0,674 (árvore + LDA(2)) e 0,652 ± 0,024 (QDA + LDA(2)) — +5 pp face ao QDA, ~2 dp.
3. **Coerente com a estrutura do problema:** a fronteira é linear (A4) e o resultado é estável (o C quase não muda o F1 entre 0,01 e 10).
4. **Interpretável:** usa as features originais, sem projeção; os pesos w (T8: w = Σ α_i y_i x_i) dizem quanto cada variável empurra para cada classe. O `SVC` usa OAO (T2) → 3 vetores de pesos, um por par de classes.
5. O tempo de treino (~7 s por fold, contra 0,16 s do QDA) não pesa: o modelo treina-se uma vez e prevê de forma instantânea.

**Alternativa a referir no relatório:** se a prioridade fosse a sensibilidade da classe High, o **MDC de Mahalanobis** daria SS_High 0,736 (+3 pp) e a melhor BACC (0,747), à custa de −0,013 no F1-macro (~1,5 dp). Não foi escolhido porque isso seria mudar a métrica principal depois de ver os resultados (R-PROB-2).

**Protocolo do teste (decidido antes de o correr):**
- O Pipeline final é treinado nos 11 998 pacientes do treino, com `probability=True` (só para o ROC-AUC; não muda as previsões, que continuam a usar a função de decisão) e `random_state = 42` (o Platt scaling usa uma CV interna).
- O teste (3000 pacientes) é usado **uma única vez**, tal como está (a remoção D3 só se aplica ao treino).
- São avaliados no teste o modelo final e os baselines (classe maioritária e MDC euclidiano, R-AVAL-7). As alternativas não entram, para não haver a tentação de trocar de modelo depois de ver os resultados.
- Reporta-se: as 6 métricas com IC 95% por bootstrap (1000 reamostragens do teste, R-AVAL-8), a comparação com a estimativa da CV (R-AVAL-5), a matriz de confusão e o F1 por classe, a inspeção manual de erros (enunciado, 3.5) e os pesos w do SVM.

### A9 — Resultados no conjunto de teste (notebook 9.0, teste usado uma única vez)

Antes da execução única, o código foi ensaiado com uma parte do **treino** a fazer de teste (os números desse ensaio não são resultados e não foram registados). Depois desta secção, o modelo e os resultados ficam fixos.

**Teste (3000 pacientes: 1800 Low, 750 Moderate, 450 High); valor [IC 95% bootstrap, 1000 reamostragens]:**

| Modelo | F1-macro | BACC | SS_High | SP_macro | PR_macro | ROC-AUC |
|---|---|---|---|---|---|---|
| Classe maioritária (baseline) | 0,250 [0,245; 0,254] | 0,333 [0,333; 0,333] | 0,000 [0,000; 0,000] | 0,667 [0,667; 0,667] | 0,200 [0,194; 0,206] | 0,500 |
| MDC euclidiano (baseline) | 0,692 [0,675; 0,711] | 0,704 [0,685; 0,724] | **0,733 [0,691; 0,779]** | 0,851 [0,842; 0,860] | 0,697 [0,679; 0,715] | — |
| **SVM linear (final)** | **0,745 [0,727; 0,765]** | **0,731 [0,713; 0,751]** | 0,711 [0,669; 0,755] | **0,877 [0,868; 0,886]** | **0,763 [0,744; 0,783]** | **0,916 [0,909; 0,924]** |

**Teste vs validação cruzada (SVM linear):**

| Métrica | CV 5×3 (média ± dp) | Teste | Teste − CV (em dp) |
|---|---|---|---|
| F1-macro | 0,745 ± 0,009 | 0,745 | +0,0 |
| BACC | 0,731 ± 0,011 | 0,731 | −0,0 |
| SS_High | 0,704 ± 0,023 | 0,711 | +0,3 |
| SP_macro | 0,876 ± 0,005 | 0,877 | +0,1 |
| PR_macro | 0,763 ± 0,008 | 0,763 | −0,0 |

**F1 por classe no teste:** Low 0,885 · Moderate 0,585 · High 0,765. Matriz de confusão em `reports/figures/9.0-matriz-confusao-teste.png`.

**High não detetados:** 130 de 450 (28,9%) — 126 previstos como Moderate, 4 como Low (0,9%).

| Mediana | High detetados | High não detetados | Moderate (todos) |
|---|---|---|---|
| Idade | 51,0 | 48,0 | 48,0 |
| IMC | 25,2 | 24,2 | 23,9 |
| FBS (mg/dL) | 231,0 | 195,0 | 181,0 |
| HbA1c (%) | 8,3 | 7,4 | 7,2 |
| Sistólica (mmHg) | 145,5 | 140,0 | 140,0 |

**Pesos w do SVM linear** (features standardizadas; 3 vetores OAO; peso positivo → primeira classe do par), as 5 maiores em |w| médio:

| Feature | High vs Low | High vs Moderate | Low vs Moderate | \|w\| médio |
|---|---|---|---|---|
| FBS | 1,805 | 1,304 | −1,275 | 1,462 |
| HbA1c | 1,501 | 1,025 | −1,111 | 1,213 |
| Idade | 0,621 | 0,454 | −0,506 | 0,527 |
| Histórico familiar (Yes) | 0,396 | 0,267 | −0,445 | 0,369 |
| IMC | 0,410 | 0,199 | −0,310 | 0,306 |

### Observações (A9)
- **O teste confirma a CV ponto por ponto:** todas as métricas a ≤ 0,3 dp da estimativa da validação cruzada (F1-macro 0,745 nos dois). O otimismo da afinação (R-AVAL-5) é desprezável — coerente com o SVM linear quase não depender do C (A4). **A estimativa da CV era fiável.**
- **O modelo bate claramente o baseline simples:** +0,053 de F1-macro sobre o MDC euclidiano, com intervalos sem sobreposição (0,711 < 0,727) → melhoria real. Face à classe maioritária, o F1 é 3×.
- **Ressalva: na SS_High o MDC euclidiano fica à frente (0,733 vs 0,711)**, mas os intervalos sobrepõem-se muito → diferença não significativa. O baseline sem priors deteta tantos High como o modelo final, ou mais: o mesmo efeito dos priors do A3.
- **Os erros são os previstos pelo A7:** a Moderate é o gargalo (F1 0,585); 97% dos High não detetados vão para Moderate (classe vizinha), só 4 para Low. Os High não detetados parecem Moderate (FBS mediana 195 vs 181 da Moderate e 231 dos High detetados; HbA1c 7,4 vs 7,2 e 8,3) → zona de sobreposição.
- **Inspeção manual dos 4 High previstos como Low:** FBS 162–188 mg/dL e HbA1c 6,5–7,5 %, valores típicos de Low/Moderate; dois têm perfil de baixo risco em tudo (ex.: paciente 4798 — 31 anos, IMC 16,7, ativo, sem histórico familiar). Pelas features, nenhum critério os poria em High → indica **ruído no rótulo** do gerador sintético, não um defeito do modelo.
- **Os pesos w batem certo com o Kruskal-Wallis (Parte 6):** FBS e HbA1c dominam, seguidas de idade, histórico familiar e IMC; o estilo de vida (sono, stress, atividade, tabaco, álcool, dieta) tem pesos ≈ 0. Os sinais têm sentido clínico (FBS empurra para High vs Low, High vs Moderate e Moderate vs Low).
- 🟡 **`gender_Other` tem |w| médio 0,25**, inesperado para uma feature nominal: é um grupo muito pequeno (116 pacientes no treino) → peso instável, artefacto que não deve ser interpretado.
