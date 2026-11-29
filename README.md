# MoE-LorA-Embeddings

Busca híbrida pequena (um dense retriever de 33M + BM25) avaliada em três datasets do BEIR:
NFCorpus, SciFact e FiQA-2018. A pergunta inicial era se dava para melhorar esse sistema sem
labels humanos, adaptando só a query tower com experts LoRA destilados de um cross-encoder. Não
deu. O que funcionou foi usar o cross-encoder na hora da busca e somar a nota dele à do híbrido:
+4,10 de nDCG@10 no test set, rodado uma vez só, com pré-registro.

O nome do repo vem da ideia original (MoE de LoRAs). Ela está documentada como resultado negativo.

## Conceitos

- **Dense retrieval.** Pergunta e documento viram vetores, e a busca pega os documentos mais
  próximos. Aqui o encoder é o `BAAI/bge-small-en-v1.5` (33M parâmetros).
- **BM25.** Busca léxica clássica, por contagem de termos.
- **Hybrid.** Mistura convexa das duas notas: `alpha * dense + (1 - alpha) * bm25`, com `alpha`
  escolhido no dev. É o sistema de referência.
- **First stage e top-50.** O híbrido devolve os 50 melhores documentos. Tudo que vem depois só
  reordena essa lista.
- **Cross-encoder / re-ranker.** Modelo que lê pergunta e documento juntos e dá uma nota. É mais
  preciso e muito mais lento que o dense. Usei `gte-reranker-modernbert-base` e
  `granite-embedding-reranker-english-r2`, os dois com 150M.
- **Teacher e student.** O cross-encoder é o teacher. O student é o encoder pequeno que tenta
  aprender a ordenação do teacher sem precisar dele na hora da busca.
- **Ensemble.** Média dos z-scores dos dois teachers, por pergunta.
- **Score fusion.** `(1 - beta) * z(hybrid) + beta * z(teacher)` no top-50. Rerank puro é
  `beta = 1`.
- **Cascade.** Chama o teacher só nas perguntas em que o first stage parece inseguro (margem
  pequena entre o 1º e o 10º documento).
- **LoRA e query tower.** LoRA é um adaptador de baixo rank nos pesos do modelo. Mexendo só na
  query tower, os vetores dos documentos ficam iguais e o índice não precisa ser refeito.
- **MoE.** Mixture of experts: um LoRA por grupo de perguntas e um router que escolhe qual usar.
- **Query memory.** Um log de perguntas passadas, cada uma com a correção que o teacher daria.
  Uma pergunta nova pega a correção dos vizinhos mais próximos no log. Não tem treino.
- **Label-free.** O método nunca lê labels (qrels). Os labels de treino aparecem só como referência
  e ficam marcados com `breaks_premise` no JSON.
- **nDCG@10.** Métrica de ranking dos 10 primeiros resultados, de 0 a 100. "Macro" é a média
  simples dos três datasets.
- **Dev `select` / `report`.** O dev é dividido ao meio: escolhe-se na `select` e mede-se na
  `report`, para não medir no mesmo lugar onde se escolheu.
- **LOO.** Leave-one-out nas 8.789 perguntas de treino: cada pergunta vira consulta, com ela mesma
  removida do log. Dá uma amostra bem maior que o dev.
- **Sign-flip test.** Teste pareado por pergunta (10.000 permutações). É de onde saem os p-values.
- **Pré-registro.** Sistemas, hiperparâmetros, hipótese e teste estatístico ficam fixados e
  commitados antes de o test set ser lido. Está em `docs/preregistration.md`.

## Resultados

### Test set (uma rodada, pré-registrada)

Hipótese: `fuse_gte` > `hybrid` em macro nDCG@10. As outras seis comparações são secundárias, com
correção de Holm. Fonte: `runs/final_test.json`.

| Sistema | NFCorpus | SciFact | FiQA | Macro | Δ vs hybrid [IC 95%] | p (Holm) |
|---|---|---|---|---|---|---|
| `hybrid` (referência) | 36,51 | 72,92 | 41,50 | 50,31 | | |
| `fuse_gte` (primária) | 37,77 | 77,85 | 47,61 | 54,41 | +4,10 [3,30; 4,90] | 0,0001 |
| `fuse_ensemble` | 37,70 | 78,36 | 47,39 | 54,48 | +4,17 [3,27; 5,08] | 0,0006 |
| `fuse_gte_memory` | 38,17 | 76,09 | 47,79 | 54,01 | +3,71 [2,96; 4,45] | 0,0006 |
| `rerank_ensemble` | 37,08 | 78,18 | 46,37 | 53,88 | +3,57 [2,53; 4,60] | 0,0006 |
| `rerank_gte` | 36,00 | 76,78 | 47,05 | 53,28 | +2,97 [1,80; 4,14] | 0,0006 |
| cascade (fusion em 50% das perguntas) | 36,78 | 77,32 | 45,52 | 53,21 | +2,90 [2,19; 3,61] | 0,0006 |
| `hybrid_memory` | 36,80 | 73,26 | 41,61 | 50,56 | +0,25 [-0,28; 0,78] | 0,36 |

- A hipótese passou, e o ganho aparece nos três datasets: NFCorpus +1,26, SciFact +4,93,
  FiQA +6,11. No dev, a estimativa era +5,18 na `report` e +3,32 no LOO.
- Fusion bate rerank puro com o mesmo teacher (+4,10 contra +2,97). No NFCorpus, o gte sozinho
  fica abaixo do híbrido.
- O segundo teacher acrescenta 0,07 e dobra o custo. Um cross-encoder basta.
- A cascade mantém 71% do ganho chamando o teacher em metade das perguntas.
- O `hybrid` reproduz os números de test da fase 1 (36,46 / 72,92 / 41,50). A diferença de 0,05
  no NFCorpus vem da borda do top-50.

### De onde vem o `hybrid` de referência

Nenhum paper publica esse `hybrid`. Ele foi montado aqui (`run.py baselines`): dense
`bge-small-en-v1.5` + BM25 do `bm25s`, fusão convexa com `alpha` escolhido no dev (0,5 / 0,7 /
0,8). As duas peças têm número publicado, e o harness reproduz os dois no test com desvio máximo
de 0,07 (`runs/baselines.json`):

| Sistema (test) | NFCorpus | SciFact | FiQA | Fonte |
|---|---|---|---|---|
| BM25, publicado | 32,1 | 68,7 | 25,1 | paper do bm25s, arXiv 2407.03618, Tabela 3 |
| `bge-small`, publicado | 34,3 | 71,3 | 40,3 | model card do `bge-small-en-v1.5` |
| `bge-small`, este repo | 34,30 | 71,27 | 40,35 | `runs/baselines.json` |
| `hybrid`, este repo | 36,46 | 72,92 | 41,50 | `runs/baselines.json` |

O `hybrid` fica 1,65 ponto acima do dense sozinho na média. Ele é a referência por ser o sistema
que se usaria em produção e uma baseline mais forte que qualquer modelo publicado sozinho. Os
números publicados servem para validar o harness; a comparação do +4,10 é contra esse `hybrid`.

Custo na hora da busca: 50 pares de cross-encoder por pergunta, 1,2 a 2,0 s numa T4 e 2,3 a 3,8 s
numa GTX 1650 (`runs/final_frozen.json`, `runs/rerank_dev.json`).

### O que não funcionou

Tudo no dev, metade `report` (ou LOO quando indicado), diferença em macro nDCG@10 contra o
baseline sem treino.

| Ideia | Resultado | Fonte |
|---|---|---|
| Query LoRA destilado do teacher (K=1) | +0,06 (gte) / −0,04 (ensemble) | `runs/lora_3b_*.json` |
| MoE de LoRAs (a ideia original) | −0,10, p 0,91 | `runs/memory_moe_ensemble.json` |
| Experts de memória por cluster contra uma memória única | +0,04, p 0,705: uma memória basta | `runs/memory_moe_ensemble.json` |
| Query memory no dense | +0,94 no LOO [0,65; 1,23] | `runs/memory_lab_ensemble.json` |
| Query memory no hybrid | +0,08 no LOO [-0,12; 0,27]; no test +0,25, p 0,36. O BM25 já cobre o que ela corrige | `runs/memory_lab_ensemble.json`, `runs/final_test.json` |
| Query memory no `e5-small-v2` (2º encoder, regra fixada antes) | dense +1,40 [1,07; 1,74], hybrid +0,21 [0,01; 0,40] no LOO: o padrão se repete; o ganho no hybrid encolhe ~85%, não zera | `runs/memory_encoder_e5.json` |
| 54 variantes da memória | melhor no hybrid +0,01 | `runs/memory_variants.json` |
| Rocchio, CSLS | +0,19 / −0,22, sem significância | `runs/query_baselines.json` |
| Query LoRA supervisionado (labels de treino) | −0,28, p 0,73 | `runs/lora_supervised.json` |
| O mesmo LoRA no `bge-base` (110M) | −0,94, p 0,14 | `runs/lora_k1_base.json` |
| Fine-tune das duas towers, supervisionado, com re-index | −1,71, p 0,12 (1 seed) | `runs/both_towers.json` |
| Adapter no espaço de saída (estilo Q-REACT) | 0,00 | `runs/output_adapter.json` |
| Duas towers com 100% dos labels de treino | dense −0,76, hybrid +1,14 (p 0,15), hybrid + fusion −0,25 | `runs/label_curve.json` |
| GPL: 37.951 queries sintéticas rotuladas pelos teachers | dense −0,98, hybrid −0,81, hybrid + fusion −0,86 (p 0,052) | `runs/gpl_train.json` |

Nenhum treino ajudou o encoder de 33M, com ou sem labels. O espaço comporta o ganho: um vetor de
query otimizado por pergunta contra o teacher chega a +5,52 (`runs/free_ceiling_ensemble.json`),
mas isso usa o teacher na própria pergunta avaliada. O que falta é generalizar a correção do teacher
para perguntas novas, e nenhum student fez isso aqui.

Cada ideia testada, com comparação, IC, veredito e custo: `docs/results.pt.md`
(inglês: `docs/results.md`).

### Custo do projeto

- 0 chamadas pagas. Só modelos abertos.
- 18,95 h de GPU T4 no Kaggle (cota gratuita).
- Cerca de 9 h de CPU local (i7-11800H) e uma GTX 1650.

## Rodar

```
uv sync
uv run pytest
uvx ruff check . && uvx ruff format --check .
```

Sem GPU (`CUDA_VISIBLE_DEVICES=-1`), `test_cuda_available` e `test_vram_cap` falham. Isso é
esperado.

Cada comando grava um `runs/<nome>.json` com números, configuração, commit e pico de memória.

```
uv run python run.py baselines              # BM25, dense, sparse e hybrids no test (checagem do harness)
uv run python run.py teacher-dev            # escolhe o teacher: rerank do top-50 no dev
uv run python run.py label-train            # notas dos teachers nas perguntas de treino (cache sqlite)
uv run python run.py lora-k1 [--teachers gte]           # um query LoRA destilado (fase 3)
uv run python run.py drift [--teachers gte]             # documentos indexados depois do treino
uv run python run.py fusion-dev             # teto do top-50 por tipo de first stage
uv run python run.py lora-3b [--teachers gte]           # variações do student, dev select/report
uv run python run.py memory-moe [--teachers gte]        # experts de memória e MoE de LoRAs (fase 4)
uv run python run.py free-ceiling [--teachers gte]      # teto do vetor de query livre por pergunta
uv run python run.py fit-diag [--teachers gte]          # quanto o LoRA corta da loss
uv run python run.py query-baselines        # Rocchio e CSLS
uv run python run.py twostage-scaled [--teachers gte]   # adapter twostage com o delta encolhido
uv run python run.py cpu-timing             # tempos de CPU
uv run python run.py memory-lab [--teachers gte]        # memória no hybrid, LOO, estratos, alpha
uv run python run.py lora-supervised        # query LoRA com labels de treino
uv run python run.py lora-k1-base [--smoke] # query LoRA no bge-base
uv run python run.py both-towers [--smoke]  # duas towers supervisionadas, re-index
uv run python run.py k1-dropout             # dropout do backbone ligado e desligado
uv run python run.py output-adapter [--balanced]        # adapter no espaço de saída
uv run python run.py memory-variants        # 54 variantes da memória
uv run python run.py memory-diagnostics     # diagnósticos da memória
uv run python run.py rerank-dev             # teacher na query: rerank, fusion, cascade, latência
uv run python run.py label-quality          # notas dos teachers contra os labels de treino
uv run python run.py label-curve [--smoke]  # duas towers com 1%, 10%, 100% dos labels
uv run python run.py gpl-data [--smoke]     # queries sintéticas (doc2query) rotuladas pelos teachers
uv run python run.py gpl-train [--smoke]    # duas towers com MarginMSE nessas queries
uv run python run.py freeze-test [--smoke]  # congela os sistemas e as listas do test sem ler labels
uv run python run.py final-test [--smoke]   # lê os labels do test uma vez; exige o sha no pré-registro
```

O `final-test` já rodou e se recusa a rodar de novo. Com `--smoke`, ele e os outros comandos marcados
gravam em `cache/` e servem só para testar o pipeline.

## Hardware

O método roda em 2 GB de VRAM e 8 GB de RAM, e o código garante isso (`moe_lora/evaluate.py`).
`cap_vram()` limita o allocator do PyTorch, e `peak_memory()` grava o pico de VRAM e RAM e falha se
a RAM passar de 8 GB. As exceções são `label-curve` e `gpl-*`, que treinam as duas towers e usam
até 12 e 13 GB de VRAM numa T4. A decisão D22 do log liberou isso. O sistema que ganhou o test cabe
no limite: o `freeze-test` teve pico de 1,39 GB.

## Kaggle

As rodadas longas de GPU usam a T4 gratuita do Kaggle. `kaggle_run.py` é o script do kernel: clona
o repo no `COMMIT` indicado, restaura o cache a partir de um dataset privado, roda um comando com
limite de tempo e sempre deixa `runs/` e o cache alterado na saída, mesmo se falhar. As notas dos
teachers vão para o sqlite a cada 2.048 pares, então uma rodada interrompida continua de onde parou.
Depois de cada rodada: baixar a saída, conferir, juntar no `cache/` local e commitar os
`runs/*.json`.

## Onde está cada coisa

- `run.py`: todos os comandos. `moe_lora/`: dados, índice, teachers, experts, avaliação.
- `runs/*.json`: todos os resultados. Cada número dos docs aponta para um desses arquivos e para um
  commit.
- `docs/results.pt.md` / `docs/results.md`: cada ganho e cada perda, com fonte e custo.
- `docs/research-log.pt.md` / `docs/research-log.md`: decisões, evidência, ameaças à validade,
  trabalhos relacionados. O inglês é a versão de referência.
- `docs/preregistration.md`: o desenho do test, commitado antes de o test ser lido.
- `docs/estado-e-decisao.md`: estado atual e decisões em aberto.
- `cache/` (fora do git): embeddings, notas dos teachers, adapters.
