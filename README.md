# MoE-LorA-Embeddings

Sistema de busca híbrida leve: vetores esparsos mais um modelo denso pequeno
(`BAAI/bge-small-en-v1.5`, 33M parâmetros) congelado, avaliado em nDCG@10 no BEIR
(SciFact, NFCorpus, FiQA). Só a torre de consulta recebe adaptadores LoRA, organizados como uma
mistura de experts que nasce de um conjunto de perguntas sem rótulo e cresce quando aparecem
tipos novos de pergunta. Os embeddings dos documentos são calculados uma vez com o modelo base,
então criar ou trocar um expert não exige reindexar o corpus.

## Limites de hardware

Tudo roda dentro de 2 GB de VRAM e 8 GB de RAM, verificados por código em `moe_lora/evaluate.py`:

- `cap_vram()` limita o alocador do PyTorch a 1,75 GB e reserva 0,25 GB para o contexto CUDA, que
  fica fora do alocador (medido em ~0,1 GB na GTX 1650). Passar do limite gera erro de falta de
  memória. Todo ponto de entrada chama `cap_vram()` antes de usar a GPU.
- `peak_memory()` registra o pico de VRAM e de RAM do run e falha se a RAM passou de 8 GB. A
  checagem de RAM acontece no fim do run, não interrompe no meio.
- Os dois valem só para o processo principal: nada de processos filhos usando GPU
  (`num_workers=0`).

## Instalação e testes

```
uv sync
uv run pytest
```

## Baselines

```
uv run python run.py baselines
```

Avalia no teste de NFCorpus, SciFact e FiQA: BM25 (bm25s), denso (`bge-small-en-v1.5`), esparso
aprendido (`opensearch-neural-sparse-encoding-doc-v3-distill`) e os híbridos denso+BM25 e
denso+esparso (RRF e combinação convexa, peso escolhido no dev). Grava `runs/baselines.json` e
imprime a comparação com os números publicados.
