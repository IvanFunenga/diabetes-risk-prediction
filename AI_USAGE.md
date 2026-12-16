# Declaração de uso de IA generativa

O enunciado obriga a declarar o uso de IA generativa no relatório e no código.
Cada entrada indica a data, a ferramenta, para que foi usada e que ficheiros afetou.

| Data | Ferramenta | Para quê | Ficheiros |
|---|---|---|---|
| 2026-12-12 | Claude (Claude Code) | Resumir os slides T0–T11 para uso como contexto da IA | `CLAUDE.md` (local, não versionado) |
| 2026-12-14 | Claude (Claude Code) | Propor o plano do projeto por partes, ligado aos slides | — |
| 2026-12-14 | Claude (Claude Code) | Rever o meu resumo do T1 e as minhas respostas da Parte 1 (definição do problema) | — |
| 2026-12-14 | Claude (Claude Code) | Pesquisa da página do dataset no Kaggle e estrutura do README da Parte 1 | `README.md` |
| 2026-12-14 | Claude (Claude Code) | Acertar `requirements.txt` às versões instaladas, `.gitignore` e este ficheiro | `requirements.txt`, `.gitignore`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Verificar os tipos das colunas e preencher a definição do problema no README | `README.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Protocolo de avaliação (métricas, partição, estratificação), estrutura `src/` (`config.py`, `data.py`), `pyproject.toml`, diagnóstico do kernel, correção do `.gitignore` e conclusões da Parte 2 escritas a partir das minhas respostas | `src/diabetes_risk/`, `pyproject.toml`, `.gitignore`, `notebooks/2.0-if-protocolo.ipynb`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Revisão da EDA (outputs, boxplots, correlação), perguntas de estudo, sugestões das decisões de pré-processamento D1–D11 e registo das decisões aceites | `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Código do pré-processamento (`preprocess.py`, listas de colunas em `config.py`), verificação do output e observações da Parte 4 | `src/diabetes_risk/`, `notebooks/4.0-if-preprocessamento.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Código do Kruskal-Wallis (scipy), diagnóstico do kernel e análise do ranking H registada na Parte 6 | `notebooks/6.0-if-kruskall-wallis.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Código da ROC-AUC one-vs-rest (por feature e por classe), análise dos resultados e registo na Parte 6 | `notebooks/6.0-if-kruskall-wallis.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Código do PCA/LDA (exemplo do slide em NumPy, scree plot, loadings, projeções), análise dos resultados e registo na Parte 7 (D12) | `notebooks/7.0-if-pca-lda.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Avaliador comum (`evaluation.py`), MDC euclidiano e de Mahalanobis em NumPy (`classifiers.py`), verificação contra o scikit-learn e registo dos baselines na Parte 8 | `src/diabetes_risk/`, `notebooks/8.0-if-classificadores.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-15 | Claude (Claude Code) | Registo dos modelos (`models.py`), execução do notebook 8.0 (fase 1, parâmetros por omissão), experiência do LDA com priors iguais e análise registada na Parte 8 | `src/diabetes_risk/models.py`, `notebooks/8.0-if-classificadores.ipynb`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-16 | Claude (Claude Code) | Notebook 8.1 (fase 2: afinação de todos os classificadores com `GridSearchCV` na CV 5×3, gráficos da evolução do F1-macro, tabela final), correção de um bug na comparação dos valores da grelha nos gráficos, alargamento das grelhas do QDA, SVM RBF e AdaBoost, análise registada na Parte 8 (A4, A5) | `src/diabetes_risk/models.py`, `notebooks/8.1-if-afinacao.ipynb`, `reports/figures/8.1-afinacao.png`, `reports/DECISIONS.md`, `AI_USAGE.md` |
| 2026-12-16 | Claude (Claude Code) | Seletor Kruskal-Wallis para o `SelectKBest` (`features.py`), registo das variantes de features (`REDUCERS` em `models.py`), notebook 8.2 (fase 3: 8 classificadores × 5 variantes na CV 5×3, heatmap e gráfico do KW top-k), análise registada na Parte 8 (A6) | `src/diabetes_risk/features.py`, `src/diabetes_risk/models.py`, `notebooks/8.2-if-selecao-reducao.ipynb`, `reports/figures/8.2-*.png`, `reports/DECISIONS.md`, `AI_USAGE.md` |
