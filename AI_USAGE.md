# Declaração de uso de IA generativa

O enunciado obriga a declarar o uso de IA generativa no relatório e no código.
Cada entrada indica a data, a ferramenta, para que foi usada e que ficheiros afetou.
Os ficheiros onde houve ajuda têm um comentário no topo.

| Data | Ferramenta | Para quê | Ficheiros |
|---|---|---|---|
| 2026-12-12 | Claude (Claude Code) | Rever o estado inicial do repositório face ao plano do projeto | — |
| 2026-12-12 | Claude (Claude Code) | Resumir os slides T0–T11 para uso como contexto da IA (ficheiro não versionado) | `CLAUDE.md` (local) |
| 2026-12-12 | Claude (Claude Code) | Verificação inicial do dataset (duplicados, valores em falta, distribuição das classes) | — (script temporário) |
| 2026-12-12 | Claude (Claude Code) | Criar o ambiente (`.venv`, dependências fixas) e a estrutura de pastas | `requirements*.txt`, `pyproject.toml`, `src/ac_project/config.py`, `.gitignore`, este ficheiro, `reports/EXPERIMENTS.md`, `results/results.csv`, `README.md` |
