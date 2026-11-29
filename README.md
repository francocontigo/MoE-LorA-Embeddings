# MoE-LorA-Embeddings

Sistema de busca híbrida leve: vetores esparsos mais um modelo denso pequeno
(`BAAI/bge-small-en-v1.5`, 33M parâmetros) congelado, avaliado em nDCG@10 no BEIR
(SciFact, NFCorpus, FiQA). Só a torre de consulta recebe adaptadores LoRA, organizados como uma
mistura de experts que nasce de um conjunto de perguntas sem rótulo e cresce quando aparecem
tipos novos de pergunta. Os embeddings dos documentos são calculados uma vez com o modelo base,
então criar ou trocar um expert não exige reindexar o corpus.

Estado em 29/11/2026: esse desenho não se sustentou no dev. Nenhum aprendiz no lado da consulta bate
o modelo base na metade `report` do dev, e a memória de perguntas passadas ganha no denso e some no
híbrido (seção "Depois da fase 4"). O dono soltou as premissas (decisão D22) e o projeto segue com
o professor na consulta e rotulagem sem rótulo humano. No teste pré-registrado (rodado uma vez),
fundir as notas do reordenador gte com o híbrido ganhou +4,10 de nDCG@10 na média dos três datasets
(p 0,0001; seção "Teste final"). Resumo e decisões em aberto:
`docs/estado-e-decisao.md`; cada ganho e cada perda, com fonte e custo: `docs/results.pt.md`
(inglês: `docs/results.md`); registro completo: `docs/research-log.pt.md` (inglês, versão de
referência: `docs/research-log.md`).

## Limites de hardware

Tudo roda dentro de 2 GB de VRAM e 8 GB de RAM, verificados por código em `moe_lora/evaluate.py`:

- `cap_vram()` limita o alocador do PyTorch a 1,75 GB e reserva 0,25 GB para o contexto CUDA, que
  fica fora do alocador (medido em ~0,1 GB na GTX 1650). Passar do limite gera erro de falta de
  memória. Todo ponto de entrada chama `cap_vram()` antes de usar a GPU. Para medir o contexto em
  outra placa, os JSONs gravam também `device_used_gb` (memória ocupada na placa) e
  `reserved_now_gb` (alocador) no momento da chamada; a diferença é o contexto (numa placa
  compartilhada, como a de vídeo local, `device_used_gb` inclui os outros processos).
- `peak_memory()` registra o pico de VRAM e de RAM do processo (`peak_wset` no Windows,
  `ru_maxrss` no Linux) e falha se a RAM passou de 8 GB. A checagem lê o pico em pontos fixos:
  depois de montar os candidatos, antes das horas de GPU, e no fim, depois de gravar os resultados.
  Ela não interrompe o run no instante em que a RAM passa do limite.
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

## Escolha do professor (fase 2a)

```
uv run python run.py teacher-dev
```

Reordena o top-50 da fusão convexa denso+BM25 de cada pergunta do dev com cada cross-encoder
candidato (`moe_lora/teacher.py`) e compara com a fusão sem reordenar, com o melhor híbrido base
e com o teto de oráculo da própria lista de candidatos. Também mede a média de dois professores e
a mistura professor+fusão (peso escolhido no próprio dev, portanto otimista). As notas do
professor ficam em cache em `cache/`, por par (pergunta, documento). Grava `runs/teacher_dev.json`.
Só usa o dev; nenhuma pergunta ou rótulo de teste entra.

Resultado (`runs/teacher_dev.json`, nDCG@10 no dev, top-50, 512 tokens):

| Sistema | NFCorpus | SciFact | FiQA | Portão |
|---|---|---|---|---|
| Melhor híbrido base | 34,31 | 74,33 | 42,78 | referência |
| Teto de oráculo do top-50 | 58,60 | 99,00 | 69,85 | referência |
| ms-marco-MiniLM-L12-v2 (33M) | 31,47 | 68,87 | 39,47 | reprovado |
| gte-reranker-modernbert-base (150M) | 34,25 | 75,93 | 49,10 | aprovado |
| granite-embedding-reranker-english-r2 (150M) | 34,62 | 77,56 | 45,40 | aprovado |
| bge-reranker-v2-m3 (568M, fp16) | 33,12 | 75,55 | não medido | fora |
| Conjunto gte + granite | 35,69 | 77,32 | 49,19 | aprovado |
| Conjunto + fusão (peso ajustado no próprio dev) | 36,32 | 79,03 | 49,21 | otimista |

Portão: 1 ponto ou mais acima do melhor híbrido base em pelo menos 2 dos 3 datasets.

- Professor escolhido: o conjunto gte + granite (média das notas z-normalizadas por pergunta), o
  único que fica 1 ponto ou mais acima do melhor híbrido base nos três datasets (o granite também
  passa do híbrido nos três, mas no NFCorpus por só 0,3 ponto).
- O MiniLM fica abaixo do próprio aluno e não serve como professor.
- O bge-reranker-v2-m3 só cabe em fp16 e roda a 1,2 par/s na GTX 1650 (cerca de 100 horas para
  rotular o treino). Ficou só como referência em dois datasets, onde não supera os de 150M.
- Rotular o treino (439 mil pares) leva cerca de 7 horas por professor de 150M nesta placa.
- fp16 nesta placa: sem NaN e Spearman acima de 0,9999 contra fp32 nos três modelos menores
  (512 pares do FiQA).
- O pico de VRAM gravado neste arquivo não vale como medida: a rodada final leu as notas do
  cache. O limite de 2 GB foi imposto pelo alocador durante a pontuação.
- O card do granite não lista todos os dados de treino da IBM; os três datasets não aparecem
  entre as fontes nomeadas, mas isso não está confirmado.

## Rótulos do treino (fase 2b)

```
uv run python run.py label-train
```

Pontua o top-50 da fusão denso+BM25 de cada pergunta de treino dos três datasets com os dois
professores escolhidos (`ENSEMBLE` em `moe_lora/teacher.py`): primeiro o gte inteiro, depois o
granite. Só usa os ids das perguntas de treino; os rótulos de relevância do treino não são lidos e
nenhuma pergunta de teste entra. As notas ficam no cache por par em `cache/teacher__*.sqlite`, de
onde as fases seguintes as leem. Leva cerca de 14 horas. Se for interrompido, rodar o mesmo comando
de novo retoma de onde parou: só os pares que faltam vão para a GPU. Grava `runs/label_train.json`
(pares, vazão, pico de VRAM por professor, pico de RAM), regravado depois de cada professor e
dataset. O pico de VRAM é o do último processo: depois de uma retomada ele cobre só os pares que
faltavam. A vazão é registrada com o nome da GPU e calculada só com as linhas gravadas com esse
nome; as linhas anteriores a essa mudança (sem nome de GPU) ficam fora da conta.

Como os rótulos atuais foram feitos: o gte rotulou o NFCorpus e o SciFact na GTX 1650 e o FiQA na
T4 do Kaggle; o granite rotulou os três na T4. As duas rodadas do Kaggle usaram o commit `67ef80d`
com um professor por vez (`ENSEMBLE` reduzido a um modelo na linha de comando) e gravaram
`runs/label_train_gte.json` e `runs/label_train_granite.json`; o primeiro só conta os pares do
FiQA, porque os outros já estavam no cache. Vazão na T4: gte 44 pares/s no FiQA; granite 24, 25 e
38 pares/s no NFCorpus, no SciFact e no FiQA, com pico de 1,23 GB de VRAM. As notas do mesmo par
nas duas placas diferem em até 1,4e-5.

## Um LoRA generalista, K=1 (fase 3)

```
uv run python run.py lora-k1                  # professor: conjunto gte + granite
uv run python run.py lora-k1 --teachers gte   # ablação: só o gte
```

Treina um único adaptador LoRA na torre de consulta do `bge-small-en-v1.5` com as perguntas de
treino dos três datasets (`moe_lora/experts.py`) e compara com o modelo base no dev. O teste não
entra: nenhuma pergunta de teste é buscada nem avaliada.

- Rótulos: as notas dos professores (lidas do cache da fase 2b) sobre o top-50 da fusão de cada
  pergunta de treino, z-normalizadas por pergunta; no conjunto, a média dos professores é
  z-normalizada de novo, para o alvo ter a mesma nitidez com um ou dois professores.
- Cache estrito: só `label-train` e `teacher-dev` pontuam pares. `lora-k1` e `drift` só leem o
  cache e nunca carregam um cross-encoder. Se faltar mais de 0,1% dos pares, o run para com erro
  (os rótulos não foram produzidos); abaixo disso, o par que falta sai da lista de candidatos e o
  run grava quantos saíram (`missing_pairs`). Motivo: listas refeitas em outro dispositivo podem
  diferir por um ou dois pares na borda do top-50 (2 de 275 mil pares de treino do FiQA na CPU).
- Aluno: LoRA rank 8, alpha 16, em `query` e `value`, sem dropout no LoRA, fp32. O embedding da
  consulta segue o mesmo caminho do denso base (prompt, CLS, normalizado), então um adaptador sem
  treino reproduz o modelo base exatamente. Os embeddings dos documentos são os do cache, fixos.
- Perda: KL entre a distribuição do professor (softmax das notas z, T = 1) e a do aluno (softmax
  do produto escalar com os 50 candidatos, temperatura tau). Opcionalmente, `n_neg` documentos
  aleatórios do mesmo corpus por lote entram como negativos com probabilidade 0 no professor.
- Otimização: AdamW, lote 32 (cada lote de um só dataset, ordem dos lotes embaralhada a cada
  época), aquecimento linear em 10% da primeira época e taxa constante depois.
- Avaliação no dev: só denso (top-1000 sobre o cache) a cada época da grade; no modelo base e no
  estágio B também o híbrido com BM25 (peso convexo escolhido no dev, como nos baselines). O modelo
  base é medido no mesmo run, pelo mesmo código.
- Estágio A, semente 0: grade lr {1e-4, 3e-4, 1e-3} x tau {0,02; 0,05} x n_neg {0, 256}, 8 épocas.
  Escolhe (lr, tau, n_neg, épocas) pela melhor média dos três datasets no dev, só denso.
- Estágio B: a escolha com as sementes 1, 2 e 3, diferentes da semente da grade, para que nenhuma
  rodada do portão seja a que a seleção escolheu. Reporta cada semente, média e desvio por dataset,
  e o p-valor de um teste pareado de sinais aleatórios (10.000 permutações) por pergunta contra o
  denso base.
- Portão, fixado antes de rodar: a média das sementes no dev, só denso, acima do denso base em pelo
  menos 2 dos 3 datasets e a média dos três acima da do base. Os p-valores são informativos.
- Juiz sem rótulo (só observação): o professor poderia ter feito a escolha do estágio A sem rótulos?
  Nas perguntas de dev, cada um dos 50 candidatos da fusão recebe como nota o z-score positivo do
  professor arredondado (max(0, round(z))); fora dos candidatos, nota 0. Três juízes: gte, granite
  e o conjunto dos dois. Toda avaliação no dev mede também o nDCG@10 do denso contra essas notas, e
  após o estágio A o run reporta, por juiz, o tau de Kendall e o rho de Spearman entre esse nDCG e
  o real sobre os 96 pontos (config, época), o tau por dataset, o ponto que o juiz escolheria e o
  arrependimento (média real da escolha com rótulos menos a da escolha do juiz). Não muda a
  seleção, o estágio B nem o portão. Um juiz que também treinou o aluno é circular (o aluno
  aprende a imitá-lo); por isso o run `--teachers gte` registra o granite como juiz independente.
  Dois limites: um documento que o aluno traz para o top-10 de fora dos 50 candidatos conta como
  nota 0, o que favorece quem fica perto do modelo base (`judged10` registra a parcela do top-10
  que foi julgada); e o juiz não é totalmente livre de rótulo, porque o peso da fusão que define
  os candidatos foi escolhido com os rótulos do dev.
- Os três adaptadores do estágio B ficam em `cache/adapters/k1_<professores>_seed<i>/` (formato
  PEFT), como controle da fase seguinte, com o sha256 de cada um no JSON. Grava
  `runs/lora_k1_<professores>.json` depois do estágio A e de novo no fim, no mesmo arquivo.
- O treino na CUDA não é reproduzível bit a bit a partir da semente (não há modo determinístico):
  os pontos do estágio A podem mudar cerca de 0,1 entre duas rodadas.

Resultado com o gte como único professor (`runs/lora_k1_gte.json`, nDCG@10 no dev, T4 do Kaggle,
31 minutos, pico de 1,41 GB de VRAM; os 2,4 GB de RAM gravados são a RAM no fim do run, não o
pico, porque a medida no Linux estava errada nessa versão do código):

| Sistema | NFCorpus | SciFact | FiQA | Média |
|---|---|---|---|---|
| Denso base | 32,56 | 73,78 | 40,94 | 49,09 |
| K=1, só denso (média de 3 sementes) | 33,51 | 73,80 | 41,34 | 49,55 |
| Desvio entre sementes | 0,04 | 0,28 | 0,12 | |
| Diferença para o base | +0,96 | +0,03 | +0,40 | +0,46 |
| p-valor pareado | 0,043 | 0,986 | 0,545 | |
| Híbrido base (denso + BM25) | 33,96 | 74,33 | 42,22 | 50,17 |
| K=1 híbrido (média de 3 sementes) | 34,39 | 74,98 | 42,39 | 50,59 |

- Escolha do estágio A: lr 3e-4, tau 0,05, sem negativos aleatórios, 4 épocas.
- Portão: aprovado pela regra (acima do base nos três datasets e na média). O ganho é pequeno e só
  é significativo no NFCorpus. O gte sozinho reordenando o top-50 fica a -0,1, +1,6 e +6,3 pontos
  do melhor híbrido base (fase 2a); o aluno fica com uma fração disso, então o gargalo aqui é o
  aluno, não o professor.
- No FiQA, 82 dos 96 pontos da grade ficam abaixo do base: a perda de treino cai e o nDCG real não
  acompanha. Com tau 0,02 o aluno piora nos três datasets; tau 0,05 é o melhor e está na borda da
  grade, então o ótimo pode estar fora dela.
- Juiz sem rótulo, sobre os 96 pontos: tau de Kendall 0,62 (gte, o mesmo que treinou), 0,57
  (granite, independente) e 0,67 (conjunto). Escolher pelo juiz em vez dos rótulos custa 0,22, 0,60
  e 0,22 ponto de nDCG médio, de um ganho de 0,83 do melhor ponto da grade sobre o base.

Resultado com o professor registrado, o conjunto gte + granite (`runs/lora_k1_ensemble.json`,
nDCG@10 no dev, T4 do Kaggle, 31 minutos, pico de 1,28 GB de VRAM e 3,55 GB de RAM, já medido como
pico; nenhum par faltando no cache):

| Sistema | NFCorpus | SciFact | FiQA | Média |
|---|---|---|---|---|
| Denso base | 32,56 | 73,78 | 40,94 | 49,09 |
| K=1, só denso (média de 3 sementes) | 32,99 | 75,27 | 40,49 | 49,58 |
| Desvio entre sementes | 0,15 | 0,99 | 0,33 | |
| Diferença para o base | +0,43 | +1,50 | -0,45 | +0,49 |
| p-valor pareado | 0,243 | 0,261 | 0,497 | |
| Híbrido base (denso + BM25) | 33,96 | 74,33 | 42,22 | 50,17 |
| K=1 híbrido (média de 3 sementes) | 33,98 | 76,19 | 41,74 | 50,64 |

- Escolha do estágio A: lr 1e-3, tau 0,02, 256 negativos aleatórios, 5 épocas. O ponto escolhido
  valia 50,42 de média no estágio A e caiu para 49,58 nas sementes novas: 0,84 ponto era sorte da
  escolha.
- Portão: aprovado pela regra (acima do base no NFCorpus e no SciFact e na média), sem nenhuma
  diferença significativa. No FiQA o aluno fica abaixo do base, e 66 dos 96 pontos da grade
  também.
- Dois professores melhores não deram um aluno melhor: +0,49 de média contra +0,46 com o gte
  sozinho, embora o conjunto reordene o top-50 melhor que o gte (35,69 / 77,32 / 49,19 contra
  34,25 / 75,93 / 49,10 na fase 2a). Mais um
  sinal de que o gargalo é o aluno (fase 3b).
- Juiz sem rótulo: tau de Kendall 0,60 (gte), 0,53 (granite) e 0,60 (conjunto); escolher pelo
  juiz custa 0,40 a 0,41 ponto de um ganho de 1,33 do melhor ponto da grade. Aqui nenhum juiz é
  independente, porque os dois professores treinaram o aluno.

## Mudança do corpus

```
uv run python run.py drift                  # depois de run.py lora-k1
uv run python run.py drift --teachers gte   # depois de run.py lora-k1 --teachers gte
```

Um adaptador treinado vendo só parte do corpus ainda ajuda nos documentos indexados depois, sem
treinar de novo e sem recalcular embeddings? Desenho fixado antes de rodar, só no dev e sem portão:
o experimento só mede.

- Retrato: por dataset, 70% dos documentos sorteados (`SNAPSHOT` em `run.py`, sorteio com a
  semente da repetição). Os outros 30% são os documentos "novos".
- Treino só no retrato: a lista de 50 candidatos de cada pergunta de treino perde os documentos
  novos; as notas dos professores (do cache) são z-normalizadas de novo sobre o que sobra, com a
  mesma regra de dois passos da fase 3. As listas ficam de tamanhos diferentes: completadas até
  o tamanho da maior com uma máscara, e as posições vazias ficam fora das duas distribuições e do
  gradiente. Uma pergunta com menos de 2 candidatos sai do treino (o run conta quantas). Os
  negativos aleatórios vêm só do retrato. Nenhum documento novo entra no treino (candidatos, alvos,
  negativos).
- Aproximação: um retrato de verdade calcularia o top-50 da fusão sobre o corpus do retrato. Aqui
  a lista é a do corpus inteiro, filtrada: sai mais curta, e as estatísticas do BM25 e o peso da
  fusão ainda viram o corpus inteiro.
- Configuração: sem grade nova. (lr, tau, n_neg, épocas) vêm de `pick` em
  `runs/lora_k1_<professores>.json`; sem esse arquivo, o comando para com uma mensagem.
- Repetições: para cada semente 1, 2 e 3, um retrato sorteado com ela e um adaptador treinado com
  ela.
- Avaliação no dev, só denso, buscando no corpus INTEIRO, contra dois qrels restritos: `new` (só os
  julgamentos de documentos novos) e `old` (só os do retrato), cada um com as perguntas que ficam
  com pelo menos um documento relevante. Três sistemas por repetição: o modelo base, o adaptador do
  retrato e o adaptador da fase 3 com a mesma semente (`cache/adapters/k1_<professores>_seed<i>/`,
  referência de teto; sem ele, ou com sha256 diferente do gravado na fase 3, o comando para; um
  JSON da fase 3 sem sha256 só gera um aviso, e o hash visto fica no JSON do drift).
- O JSON é regravado depois de cada semente, no mesmo arquivo.
- Grava `runs/drift_<professores>.json`: por dataset e grupo, número de perguntas, nDCG@10 dos três
  sistemas por repetição, média e desvio; por repetição, o p-valor do teste pareado de sinais
  aleatórios entre o adaptador do retrato e o base nas perguntas `new`; perguntas descartadas e
  tamanho médio das listas filtradas.
- Limites de leitura: `new` e `old` não se comparam em valor absoluto, porque as perguntas e a
  quantidade de julgamentos mudam de um grupo para o outro, e um documento relevante do outro grupo
  no top-10 conta como nota 0; a comparação que vale é entre sistemas dentro do mesmo grupo. No
  SciFact o grupo `new` tem só de 34 a 40 perguntas por repetição, então o p-valor ali tem pouco
  poder. Cada repetição sorteia outro retrato: o desvio mistura a variação do treino com a do sorteio.

Resultado (`runs/drift_gte.json` e `runs/drift_ensemble.json`, GTX 1650, 11 e 12 minutos; diferença
de nDCG@10 para o base, média de 3 repetições, NFCorpus / SciFact / FiQA):

| Professores | Grupo | Adaptador do retrato | Adaptador da fase 3 (corpus inteiro) |
|---|---|---|---|
| gte | `new` | +0,57 / +1,69 / -0,36 | +0,63 / +2,16 / +0,04 |
| gte | `old` | +0,47 / -0,30 / -0,20 | +0,81 / -0,23 / +0,16 |
| gte + granite | `new` | +0,47 / +1,24 / -0,71 | +0,29 / +1,35 / -0,61 |
| gte + granite | `old` | +0,15 / +1,37 / -0,53 | +0,36 / +1,19 / -0,60 |

- Nos documentos novos, o adaptador que não os viu fica a no máximo 0,5 ponto do que viu o corpus
  inteiro, para os dois professores. Não há sinal de que o adaptador perca efeito em documento
  indexado depois do treino.
- Mas o efeito dos dois adaptadores é pequeno e quase nunca significativo: dos 18 p-valores
  (`new`, adaptador do retrato contra o base), só dois ficam abaixo de 0,05, um a favor
  (SciFact) e um contra (FiQA). Inconclusivo; o teste fica informativo quando houver um aluno com
  ganho real (repetir com o aluno escolhido na fase 3b).
- `runs/drift_ensemble.json` registra `git_dirty` verdadeiro: no início do run o único arquivo
  alterado era este README (o resultado da fase 3 ainda não commitado); o código era o do commit
  `2abdb00`.

## Um aluno melhor (fase 3b)

```
uv run python run.py fusion-dev
uv run python run.py lora-3b                  # depois de run.py lora-k1
uv run python run.py lora-3b --teachers gte   # depois de run.py lora-k1 --teachers gte
```

Por quê: a fase 3 passou no portão com um ganho pequeno, e três diagnósticos no dev (scripts fora
do repo, seleção no próprio dev, não são resultados do método) apontam para o aluno e não para o
índice:

- O índice fixo de documentos não é o teto: um vetor de consulta livre por pergunta de dev,
  ajustado ao professor sobre os 50 candidatos, chega a +3,05 / +2,12 / +8,48 pontos de nDCG@10
  (NFCorpus / SciFact / FiQA, depois de 500 passos).
- O aluno fica aquém do que o próprio treino pede: a perda de destilação cai só 15% a 29% nas
  perguntas de treino (12% a 20% no dev), enquanto os vetores livres a derrubam em mais de 90%.
- Uma memória sem treino das perguntas de treino (o resíduo do vetor livre de cada uma, somado com
  pesos sobre as vizinhas de cada pergunta de dev no espaço do modelo base) deu cerca de +0,75 /
  +0,47 / +0,49 com k = 50 e lambda = 0,25, juntando as perguntas dos três datasets.

Metades do dev: daqui em diante o dev de cada dataset é dividido em duas metades fixas
(`dev_halves` em `moe_lora/data.py`: ids ordenados pelo sha1 de `"<dataset>:<id>"`, corte no
meio). Toda escolha da fase 3b (grade, épocas, lambda, k) usa só a metade `select`; todo número
reportado e todo p-valor usa só a metade `report`. A fase 3 (`lora-k1`) continua no dev inteiro.

Braços do `lora-3b` (dados de treino, alvos, candidatos e cache estrito exatamente como na fase 3;
só denso; sementes 1, 2 e 3 onde há treino):

- `base`: o aluno sem treino, referência.
- `k1`: os adaptadores da fase 3, lidos do disco (sha256 conferido como no `drift`).
- `wise`: o delta do LoRA da fase 3 multiplicado por lambda em {0,5; 1,0; 1,5; 2,0} (interpolação de
  pesos, do WiSE-FT). lambda = 1 é o `k1` e lambda = 0 é o base; o run grava a diferença máxima
  dos embeddings nesses dois pontos como conferência.
- `capacity`: LoRA novo com rank 16, alpha 32, em todas as camadas lineares do encoder BERT
  (query, key, value, saída da atenção, intermediária e saída; o pooler fica de fora), sem dropout
  no LoRA e com o backbone sem dropout durante o treino. Grade na semente 0: lr {1e-4, 3e-4, 1e-3}
  x tau {0,05; 0,1} x n_neg {0, 256}, 8 épocas. Adaptadores em
  `cache/adapters/3b_capacity_<professores>_seed<i>/`, com o sha256 no JSON.
- `twostage`: regressão a alvos por pergunta, na linha do EmbedDistill. Primeiro um vetor livre
  por pergunta de treino, ajustado ao professor sobre os candidatos (Adam 3e-3, 60 passos, tau
  0,05, 256 negativos aleatórios, semente fixa); depois o LoRA da fase 3 (rank 8 em query e value)
  treinado com perda média de 1 - cosseno entre o embedding do aluno e esse vetor, com o dropout
  do backbone ligado como na fase 3. Grade lr
  {1e-4, 3e-4, 1e-3}, 8 épocas. Adaptadores em `cache/adapters/3b_twostage_<professores>_seed<i>/`.
- `memory`: memória não paramétrica das perguntas de treino dos três datasets (do kNN-LM e do
  kNN-MT). Cada entrada guarda o embedding base da pergunta e o resíduo (vetor livre menos o
  embedding dela no sistema ao qual a memória é somada). Uma pergunta de dev busca as k vizinhas
  por cosseno no espaço base, pesa com softmax(sim / 0,05) e move seu embedding por lambda vezes a
  soma ponderada dos resíduos, renormalizado. Duas variantes: sobre o `base` e sobre o melhor braço
  treinado pela metade `select` (entre `k1`, `capacity` e `twostage`). Grade k {20, 50} x lambda
  {0,25; 0,5}.

Reporta, só na metade `report`: por braço, na escolha feita na `select`, nDCG@10 denso por
dataset e a média dos três, média e desvio entre sementes; p-valor pareado (sinais aleatórios,
por pergunta, média das sementes) contra o `base` e contra o `k1`. Grava também as grades e os
números da `select` que guiaram cada escolha, as perdas, os segundos por braço, os módulos que
o LoRA de capacidade pegou e quantos parâmetros treina, os picos de memória e `missing_pairs`.
Sem portão: a fase só mede e escolhe o aluno da fase 4. Os p-valores são descritivos (36 deles,
sem correção). O `k1` e tudo que parte dele (`wise`, `memory` sobre o `k1`) foi escolhido na
fase 3 com o dev inteiro, que inclui a metade `report`: nessa metade ele sai favorecido, então a
comparação mais limpa é contra o `base`. Mesmo essa favorece um pouco a memória e a grade de
capacidade: a grade da memória, os ajustes dos vetores livres e o tau {0,05; 0,1} foram fixados
depois de diagnósticos no dev inteiro. A metade `report` do SciFact tem só 50 perguntas. Grava `runs/lora_3b_<professores>.json`
depois de cada braço treinado (o `base` e a memória entram na gravação final), no mesmo arquivo.

Resultado com o gte (`runs/lora_3b_gte.json`, commit `de17234`, T4 do Kaggle, 44 minutos, pico de
1,61 GB de VRAM e 3,55 GB de RAM, nenhum par faltando). nDCG@10 denso na metade `report` do dev
(162 / 50 / 250 perguntas), média e desvio de 3 sementes onde há treino; p-valor pareado contra o
base em NFCorpus / SciFact / FiQA:

| Braço | NFCorpus | SciFact | FiQA | Média | Diferença na média | p contra o base |
|---|---|---|---|---|---|---|
| base | 33,48 | 78,12 | 41,27 | 50,96 |  |  |
| k1 (fase 3) | 35,01 ± 0,17 | 76,44 ± 0,60 | 41,61 ± 0,23 | 51,02 | +0,06 | 0,018 / 0,439 / 0,670 |
| wise | 34,96 ± 0,17 | 78,45 ± 0,38 | 42,00 ± 0,12 | 51,80 | +0,85 | 0,001 / 0,818 / 0,244 |
| capacity | 35,13 ± 0,09 | 77,46 ± 0,12 | 42,12 ± 0,24 | 51,57 | +0,61 | 0,002 / 0,702 / 0,272 |
| twostage | 32,33 ± 0,09 | 78,32 ± 0,56 | 39,62 ± 0,18 | 50,09 | -0,87 | 0,063 / 0,935 / 0,044 |
| memória sobre o base | 34,30 | 78,77 | 41,87 | 51,65 | +0,69 | 0,013 / 0,603 / 0,033 |
| memória sobre o capacity | 35,75 ± 0,32 | 78,63 ± 0,91 | 41,98 ± 0,68 | 52,12 | +1,16 | <0,001 / 0,755 / 0,351 |

Escolhas feitas na metade `select`: `wise` com lambda 0,5; `capacity` com lr 3e-4, tau 0,05, sem
negativos aleatórios e **1 época**; `twostage` com lr 1e-4 e 4 épocas; memória sobre o base com
k = 50 e lambda 0,25; memória sobre o `capacity` (o melhor braço treinado na `select`) com k = 20 e
lambda 0,25. Conferências gravadas no run: lambda = 1 reproduz o `k1` e lambda = 0 reproduz o base
com diferença 0,0; o LoRA de capacidade pegou 72 módulos, sem o pooler; os sha256 dos adaptadores
da fase 3 batem com os locais.

- Menos ajuste rende mais. O `wise` escolheu metade do adaptador da fase 3 (+0,85 contra +0,06 do
  adaptador inteiro), e o LoRA maior rende mais com 1 época só. Os dois sinais dizem o mesmo: o
  aluno da fase 3 passa do ponto, e o que ele aprende sobre os 50 candidatos só vale para a busca
  no corpus inteiro em dose pequena.
- A regressão aos vetores livres piora (-0,87). Os vetores livres são soluções de cada pergunta e
  não se generalizam como alvo de uma função do texto. Fica registrada como resultado negativo.
- A memória de perguntas passadas ajuda sem treinar o encoder (+0,69 sobre o base) e soma por
  cima do melhor aluno treinado: a memória sobre o `capacity` é o melhor sistema até aqui, +1,16
  na média.
- Os ganhos só são significativos no NFCorpus (e a memória sobre o base no FiQA). No SciFact a
  metade `report` tem 50 perguntas e nada se distingue do base.
- Pela regra da fase (melhor média na `select`), o aluno da fase 4 seria a memória sobre o
  `capacity` (48,59 na `select`, contra 48,56 do `wise`, praticamente empatados). A decisão final
  espera a rodada com o conjunto gte + granite, que é o professor registrado.

Resultado com o conjunto gte + granite, o professor registrado (`runs/lora_3b_ensemble.json`,
commit `de17234`, T4 do Kaggle, 43 minutos, pico de 1,61 GB de VRAM e 3,55 GB de RAM, nenhum par
faltando; mesma metade `report`):

| Braço | NFCorpus | SciFact | FiQA | Média | Diferença na média | p contra o base |
|---|---|---|---|---|---|---|
| base | 33,48 | 78,12 | 41,27 | 50,96 |  |  |
| k1 (fase 3) | 33,43 ± 0,37 | 78,52 ± 0,54 | 40,79 ± 0,21 | 50,91 | -0,04 | 0,923 / 0,828 / 0,581 |
| wise | 33,97 ± 0,04 | 77,84 ± 1,28 | 42,08 ± 0,31 | 51,29 | +0,34 | 0,195 / 0,835 / 0,209 |
| capacity | 34,81 ± 0,52 | 76,01 ± 0,30 | 39,99 ± 0,81 | 50,27 | -0,69 | 0,040 / 0,330 / 0,139 |
| twostage | 32,43 ± 0,06 | 79,04 ± 0,02 | 39,99 ± 0,08 | 50,49 | -0,47 | 0,089 / 0,707 / 0,106 |
| memória sobre o base | 34,40 | 78,75 | 41,53 | 51,56 | +0,60 | 0,005 / 0,624 / 0,448 |
| memória sobre o k1 | 34,25 ± 0,18 | 79,50 ± 1,63 | 41,29 ± 0,40 | 51,68 | +0,72 | 0,137 / 0,484 / 0,974 |

Escolhas na `select`: `wise` com lambda 0,5; `capacity` com lr 1e-3, tau 0,05, sem negativos e 1
época; `twostage` com lr 3e-4 e 2 épocas; memória sobre o base com k = 20 e lambda 0,25; memória
sobre o `k1` (o melhor braço treinado na `select`) com k = 50 e lambda 0,25.

O que as duas rodadas dizem juntas:

- O `k1` da fase 3 não ganha do base na metade `report` (+0,06 com o gte, -0,04 com o conjunto).
  O ganho de +0,46 / +0,49 que a fase 3 mediu no dev inteiro vinha da escolha feita nesse mesmo
  dev.
- Os braços treinados são instáveis entre professores: o `capacity` vai de +0,61 (gte) a -0,69
  (conjunto), e o `wise` de +0,85 a +0,34.
- A memória de perguntas passadas é o único ganho que se repete: +0,69 e +0,60 sobre o base, e o
  melhor sistema nas duas rodadas é a memória somada a um adaptador (+1,16 e +0,72). Só o ganho no
  NFCorpus é significativo.
- Pela regra da fase, o aluno da fase 4 com o professor registrado é a memória sobre o `k1`
  (48,43 na `select`). O que cabe à fase 4, dado que o LoRA sozinho não se sustenta, está em
  discussão.

Fusão dos candidatos: `run.py fusion-dev` documenta no dev, com evidência, a lista que os
professores reordenam. Para o denso, o BM25, a fusão convexa denso+BM25 e a fusão convexa
denso+esparso aprendido (peso escolhido no dev como nos baselines), grava em
`runs/fusion_dev.json` o nDCG@10, a fração dos julgamentos relevantes (nota > 0) que entram no
top-50 e o nDCG@10 de oráculo do top-50, que é o teto de um reordenador perfeito sobre aquela
lista. Usa o dev inteiro: só documenta uma escolha já feita e não escolhe nada novo.

| Lista (dev) | Recall@50 NFCorpus / SciFact / FiQA | Teto de oráculo do top-50 | Média do teto |
|---|---|---|---|
| denso | 16,65 / 95,73 / 62,52 | 58,05 / 95,00 / 68,66 | 73,90 |
| BM25 | 13,80 / 93,16 / 43,30 | 48,46 / 92,83 / 51,72 | 64,34 |
| denso + BM25 (a usada) | 17,10 / 99,15 / 63,41 | 58,60 / 99,00 / 69,85 | 75,82 |
| denso + esparso aprendido | 17,26 / 95,73 / 64,62 | 58,43 / 95,00 / 70,31 | 74,58 |

A fusão com BM25 tem o maior teto na média dos três datasets. A diferença vem do SciFact, onde o
peso escolhido no dev para a fusão com o esparso aprendido é 1,0 (só denso) e 3,4% dos julgamentos
relevantes ficam fora do top-50; no NFCorpus e no FiQA a fusão com o esparso fica a menos de 0,5
ponto. A escolha da fusão com BM25 foi feita antes desta medida; a medida mostra que ela se
sustenta no dev.

## Fase 4: experts de memória

```
uv run python run.py memory-moe                  # depois de run.py lora-k1; professor: conjunto gte + granite
uv run python run.py memory-moe --teachers gte   # depois de run.py lora-k1 --teachers gte
```

Por quê: na metade `report` da fase 3b o adaptador LoRA treinado não se sustenta (o `k1` da fase 3
fica a +0,06 e -0,04 do base com os dois professores) e as variantes treinadas trocam de sinal de
um professor para o outro, enquanto a memória não paramétrica das perguntas de treino é o único
ganho que se repete (+0,69 e +0,60 sobre o base), e memória mais adaptador é o melhor sistema nas
duas rodadas. A fase 4 põe a memória no centro: os "experts" passam a ser memórias por grupo de
perguntas, e a mistura original de LoRAs vira controle.

Mesmas perguntas de treino, candidatos, alvos dos professores e cache estrito da fase 3 e 3b; mesmas
metades do dev (`dev_halves`): toda escolha na `select`, todo número reportado e todo teste na
`report`. O registro da memória são as perguntas de treino dos três datasets juntas, com os vetores
livres de `fit_free` nos mesmos ajustes da 3b. Encoder base, salvo onde o braço diz outro; só denso;
nenhuma pergunta de teste.

Braços:

- `base` e `memory_pooled`: a memória da 3b sobre o base, k {20, 50} x lambda {0,25; 0,5} escolhidos
  na `select`. É a referência do portão.
- `memory_clusters`: k-means (`KMeans` do scikit-learn, semente 0, `n_init` 10) sobre os embeddings
  base normalizados das perguntas de treino, K {1, 4, 8, 16} (K = 1 é a memória única com o limiar de volta
  ao base). Os membros de cada grupo são as perguntas mais próximas do centróide por cosseno, a mesma
  regra que roteia as perguntas novas. Cada pergunta de dev vai para o centróide
  mais próximo por cosseno e busca as vizinhas só entre as perguntas desse grupo (mesma grade de k e
  lambda). Abaixo de um limiar de cosseno ao centróide, fica no base, sem deslocamento; limiar {sem
  limiar, percentil 5, percentil 10 do cosseno das perguntas de treino ao próprio centróide}.
  Escolhe (K, k, lambda, limiar) na `select` pela média dos três datasets.
- Controles, na escolha do `memory_clusters`:
  - `memory_random_clusters`: o mesmo K com as perguntas sorteadas nos grupos (semente fixa),
    centróide = média dos membros, roteamento igual (o percentil do limiar é recalculado nesses
    grupos).
  - `memory_oracle_dataset`: cada pergunta de dev usa a memória do próprio dataset (o domínio
    verdadeiro; referência de teto para o roteamento).
  - `memory_clusters_lambda_per_cluster`: lambda por grupo escolhido na `select` entre {0; 0,25;
    0,5} (0 = o grupo fica no base); grava quantos grupos ficam com cada valor.
  - `moe_lora`: o desenho original, um LoRA da fase 3 por grupo do k-means (os mesmos grupos),
    treinado só com as perguntas do grupo, com a escolha da fase 3 (lr, tau, n_neg, épocas de
    `runs/lora_k1_<professores>.json`), sementes 1 a 3; roteamento duro ao expert do centróide mais
    próximo, base abaixo do mesmo limiar. `moe_lora_wise`: os mesmos experts com o delta do LoRA
    vezes lambda {0,5; 1,0}, escolhido na `select`. `moe_lora_memory`: a memória escolhida somada ao
    melhor dos dois na `select` (resíduos relativos aos embeddings de treino desse sistema, por
    semente, como na 3b). Adaptadores em `cache/adapters/moe_<professores>_K<K>_c<i>_seed<s>/`, com o
    sha256 no JSON.
  - `memory_on_k1`: a memória escolhida sobre os adaptadores da fase 3, sementes 1 a 3 (a regra da
    3b escolheu memória sobre o `k1` com o conjunto).
- `log_size_curve`: o `memory_pooled` na sua escolha com o registro reduzido a 10%, 25%, 50% e 100%
  das perguntas de treino, sorteio estratificado por dataset, 3 sorteios por fração com sementes
  fixas; média e desvio na `report`. Pergunta de empresa: quantas perguntas registradas a memória
  precisa?

Portão, fixado antes de rodar (também gravado em `gate_rule` no JSON): o `memory_clusters` (escolhido
na `select`) ganha do `memory_pooled` (escolhido na `select`) na média dos três datasets na metade
`report` E o teste pareado de sinais aleatórios (`paired_randomization`, 10.000 permutações, bilateral)
sobre o nDCG@10 por pergunta da `report` dos três datasets juntos, cada pergunta com peso 1 / (3 x o
tamanho da `report` do seu dataset), de modo que a estatística testada é a diferença na média dos três,
dá p < 0,05. Se falhar, o achado
reportado é que uma memória única basta. O portão só conta se o K escolhido for maior que 1: com K = 1
e limiar, o sistema é a memória única com volta ao base, reportada como `memory_pooled_fallback`, e
passar ali diria que a volta ao base ajuda, não os grupos. Texto gravado no JSON:

> memory_clusters (picked on select) beats memory_pooled (picked on select) on the report-half macro
> AND the paired sign-flip test (paired_randomization, 10,000 permutations, two-sided) over the
> per-query report-half nDCG@10 of the three datasets concatenated, each query weighted by
> 1 / (3 x its dataset's report size) so that the test statistic is the macro difference, gives
> p < 0.05. If it fails, the reported finding is that a single pooled memory suffices. The gate
> counts only if the picked K > 1: K = 1 with a threshold is the pooled memory plus a base
> fallback, reported as memory_pooled_fallback (a pass there would mean the fallback helps, not the
> groups).

Reporta também, sem portão: cada braço contra o `base` e contra o `memory_pooled`, por dataset e com
os três juntos; os números da `select` de cada braço; as escolhas; tamanho de cada grupo e quantas
perguntas de cada dataset ele tem (pureza); a parcela das perguntas da `report` que cai no base pelo
limiar; as sementes do k-means e do sorteio e o sha256 dos centróides. Grava
`runs/memory_moe_<professores>.json` no início (com o portão) e depois de cada bloco, no mesmo
arquivo.

Resultado com o conjunto gte + granite (`runs/memory_moe_ensemble.json`, commit `dd22b01`, T4 do
Kaggle, 8 minutos, pico de 1,28 GB de VRAM e 3,57 GB de RAM, nenhum par faltando). nDCG@10 denso na
metade `report`; p-valores do teste pareado ponderado como a média dos três datasets:

| Braço | NFCorpus | SciFact | FiQA | Média | Contra o base | p (média) contra o base / contra a memória única |
|---|---|---|---|---|---|---|
| `base` | 33,48 | 78,12 | 41,27 | 50,96 |  |  |
| `memory_pooled` | 34,40 | 78,75 | 41,53 | 51,56 | +0,60 | 0,212 / – |
| `memory_clusters` | 34,25 | 78,84 | 41,70 | 51,60 | +0,64 | 0,183 / 0,705 |
| `memory_pooled_fallback` | 34,11 | 78,75 | 41,52 | 51,46 | +0,50 | 0,302 / 0,023 |
| `memory_random_clusters` | 33,86 | 77,95 | 41,83 | 51,21 | +0,25 | 0,539 / 0,249 |
| `memory_oracle_dataset` | 34,39 | 78,75 | 41,51 | 51,55 | +0,60 | 0,232 / 0,664 |
| `memory_clusters_lambda_per_cluster` | 34,25 | 78,84 | 41,42 | 51,50 | +0,55 | 0,268 / 0,658 |
| `memory_on_k1` | 34,29 ± 0,08 | 79,51 ± 1,31 | 40,83 ± 0,40 | 51,55 | +0,59 | 0,410 / 0,973 |
| `moe_lora` | 33,68 ± 0,32 | 77,99 ± 1,44 | 40,91 ± 0,30 | 50,86 | -0,10 | 0,905 / 0,400 |
| `moe_lora_wise` | 33,68 ± 0,32 | 77,99 ± 1,44 | 40,91 ± 0,30 | 50,86 | -0,10 | 0,905 / 0,400 |
| `moe_lora_memory` | 34,22 ± 0,30 | 79,79 ± 0,44 | 40,91 ± 0,18 | 51,64 | +0,68 | 0,307 / 0,884 |

Escolhas na `select`: memória única com k = 20 e lambda 0,25; memória com grupos com K = 4, k = 20,
lambda 0,25 e limiar no 10º percentil (8,9% das perguntas da `report` voltam ao base); o `wise` dos
LoRAs por grupo ficou em lambda 1,0.

- **Portão: reprovado.** A memória com 4 grupos (51,60) empata com a memória única (51,56),
  p = 0,71. O achado é que uma memória única basta.
- Os grupos saem quase puros por dataset (pureza de 0,56 a 1,0 com K = 4), mas isso não ajuda: a
  busca pelos vizinhos na memória única já encontra perguntas do mesmo domínio. O roteador oráculo,
  que manda cada pergunta para a memória do próprio dataset, também empata (51,55).
- Grupos aleatórios pioram (+0,25 contra +0,60), então a memória precisa de vizinhos parecidos de
  verdade, como esperado.
- A MoE de LoRAs por grupo, que era o desenho original, não ganha do base (-0,10). Com a memória
  por cima chega a +0,68, o mesmo que a memória sozinha.
- Curva do tamanho do log (média na `report`, 3 sorteios por fração): 10% das perguntas 50,66
  (abaixo do base, 50,96); 25% 51,19; 50% 51,26; 100% 51,56. O ganho cresce com o log e ainda não
  parou de crescer em 100% (8.789 perguntas).
- Mesmo o melhor sistema não é significativo na média dos três datasets (memória única contra o
  base: p = 0,21). Por dataset, só o NFCorpus é (p = 0,005); o SciFact tem 50 perguntas na
  `report`.

## Depois da fase 4: diagnósticos, controles e mudança de premissas

Depois da fase 4, uma árvore de decisão (D21 no `docs/research-log.md`) com regras fixadas antes de
cada run decidiu o enquadramento. Todos os comandos abaixo escolhem na metade `select` e reportam na
`report` (função `two_way`: as duas direções, com p-valor pareado ponderado como a média dos três
datasets). Os que leem rótulos de treino ou reindexam o corpus gravam `breaks_premise` no JSON e
servem só de referência. Nenhum toca o teste.

Resultados, diferença para o base na média dos três datasets, metade `report`:

| O que | Resultado | Fonte |
|---|---|---|
| Vetor de consulta livre por pergunta (teto transdutivo) | +5,52 (p = 0,0001) | `runs/free_ceiling_ensemble.json` |
| Rocchio e CSLS | +0,19 e -0,22, sem significância | `runs/query_baselines.json` |
| Twostage com o delta do LoRA encolhido | -0,04 | `runs/twostage_scaled_ensemble.json` |
| Memória no denso / no híbrido (alpha do híbrido implantado) | +0,70 / -0,01; no LOO das 8.789 perguntas de treino +0,94 [0,65; 1,23] / +0,08 [-0,12; 0,27] | `runs/memory_lab_ensemble.json` |
| Memória no híbrido com alpha escolhido na `select` | +0,04 [-0,37; 0,45]; LOO -0,09 [-0,26; 0,08] | `runs/memory_lab_ensemble.json` `hybrid_alpha` |
| LoRA de consulta supervisionado (rótulos de treino) | -0,28 (p = 0,73) | `runs/lora_supervised.json` |
| LoRA sem rótulo no bge-base (110M), contra o bge-base | -0,94 (p = 0,14) | `runs/lora_k1_base.json` |
| Duas torres, ajuste completo supervisionado, reindexado (1 semente) | -1,71 (p = 0,12) | `runs/both_towers.json` |
| Mapa no espaço de saída (baixo posto ou MLP) | 0,00 (p = 1,00); -0,70 contra a memória | `runs/output_adapter.json` |
| Mapa de saída com lotes balanceados, contra o proporcional | -0,06 (p = 0,80) | `runs/output_adapter_balanced.json` |
| LoRA da fase 3 com dropout do backbone desligado, contra ligado | -0,30 (p = 0,47) | `runs/k1_dropout.json` |
| Melhor de 54 variantes da memória, no híbrido | +0,01; LOO -0,10 [-0,26; 0,06]; a regra mantém o caminho E | `runs/memory_variants.json` |
| Diagnósticos da memória (melhor braço: vizinhos por fusão denso + TF-IDF) | híbrido +0,15; LOO +0,10 [-0,07; 0,26]; a regra mantém o caminho E. Memória só com os outros datasets: LOO denso +0,01 | `runs/memory_diagnostics.json` |
| Professor na consulta: fundir notas do gte com o híbrido (escolhido pela regra) | +5,18 (p = 0,0001); LOO +3,32 [2,90; 3,75]; candidato ao teste | `runs/rerank_dev.json` |
| Reordenar o top-50 com o conjunto gte + granite | +5,31 (p = 0,0001); LOO +2,61 [2,08; 3,14] | `runs/rerank_dev.json` |
| L1: notas dos professores contra os rótulos de treino (nDCG@10, média) | primeiro estágio 52,0; gte 53,4; granite 52,6; conjunto 54,5; teto do top-50 75,6 | `runs/label_quality.json` |
| L3: duas torres supervisionadas com 100% dos rótulos de treino (referência), contra o base sem treino | denso -0,76 (p = 0,52); híbrido +1,14 (p = 0,15); híbrido + fusão com o gte -0,25 (p = 0,75). Com 1% dos rótulos, denso -3,80 | `runs/label_curve.json` |
| L2: GPL (37.951 perguntas sintéticas, duas torres com MarginMSE), contra o base | denso -0,98; híbrido -0,81; híbrido + fusão com o gte -0,86 (p = 0,052); reprovado pela regra | `runs/gpl_train.json` |

- A memória não é cache de quase duplicatas (65,4% do ganho LOO vem de vizinhos com cosseno
  ≥ 0,90, abaixo dos 70% da regra). O ganho no denso some no híbrido: o BM25 já cobre o que ela
  corrige. Pela regra D21 o artigo nas premissas antigas é o estudo empírico (caminho E).
- Nenhum aprendiz bate o base: nem com rótulos, nem num encoder maior, nem nas duas torres, nem no
  espaço de saída. O limite é generalizar a correção do professor para perguntas novas.
- Depois disso o dono soltou as premissas (D22, 29/11/2026): o professor pode entrar na consulta,
  rótulos de treino podem ser usados como referência, os documentos podem ser reindexados e os
  limites de 2 GB / 8 GB podem ser passados. Ficam: teste rodado uma vez, regras fixadas antes,
  zero chamadas pagas. Plano em `docs/estado-e-decisao.md`.

Comandos novos desde a fase 4 (nomes conferidos nas opções do `argparse` do `run.py`):

```
uv run python run.py free-ceiling [--teachers gte]     # teto do vetor livre por pergunta -> runs/free_ceiling_<professores>.json
uv run python run.py fit-diag [--teachers gte]         # quanto o LoRA da fase 3 corta da perda, treino e dev -> runs/fit_diag_<professores>.json
uv run python run.py query-baselines                   # Rocchio vetorial e CSLS, grade fixa -> runs/query_baselines.json
uv run python run.py twostage-scaled [--teachers gte]  # twostage da 3b com o delta encolhido -> runs/twostage_scaled_<professores>.json
uv run python run.py cpu-timing                        # tempos de CPU (prepare, vetores livres, época, codificação) -> runs/cpu_timing.json
uv run python run.py memory-lab [--teachers gte]       # memória no híbrido, LOO, estratos, suavidade, alpha -> runs/memory_lab_<professores>.json
uv run python run.py lora-supervised                   # LoRA de consulta com rótulos de treino (quebra premissa) -> runs/lora_supervised.json
uv run python run.py lora-k1-base [--smoke]            # LoRA sem rótulo no bge-base (110M) -> runs/lora_k1_base.json (--smoke grava em cache/)
uv run python run.py both-towers [--smoke]             # duas torres supervisionadas e reindexação (quebra premissa) -> runs/both_towers.json
uv run python run.py k1-dropout                        # LoRA da fase 3 com dropout do backbone ligado e desligado -> runs/k1_dropout.json
uv run python run.py output-adapter [--balanced]       # mapa no espaço de saída, baixo posto ou MLP -> runs/output_adapter[_balanced].json
uv run python run.py memory-variants                   # 54 variantes da memória e regra do caminho M -> runs/memory_variants.json
uv run python run.py memory-diagnostics                # dataset de fora, espaço dos vizinhos, acordo dos professores -> runs/memory_diagnostics.json
uv run python run.py rerank-dev                        # professor na consulta: reordenar, fundir notas, cascatas, latência -> runs/rerank_dev.json
uv run python run.py label-quality                     # L1: notas dos professores contra os rótulos de treino (só avaliação) -> runs/label_quality.json
uv run python run.py label-curve [--smoke]             # L3: duas torres supervisionadas com 1%, 10%, 100% dos rótulos (referência, Kaggle) -> runs/label_curve.json
uv run python run.py gpl-data [--smoke]                # L2: perguntas sintéticas (doc2query) notadas pelos dois professores (Kaggle) -> runs/gpl_data.json
uv run python run.py gpl-train [--smoke]               # L2: duas torres com MarginMSE nas perguntas sintéticas, + fusão com o gte (Kaggle) -> runs/gpl_train.json
uv run python run.py freeze-test [--smoke]             # congela os braços do teste final (alpha e beta no dev inteiro, listas e notas do teste, Kaggle) -> runs/final_frozen.json
uv run python run.py final-test [--smoke]              # lê os rótulos de teste uma vez só, depois do pré-registro com o sha256 do congelado (CPU) -> runs/final_test.json
```

O `rerank-dev` usa o professor na consulta (permitido pelo D22). Regra fixada antes do resultado
(`RR_RULE` no `run.py`): o melhor braço na `select` só vira candidato ao teste final se ganhar do
híbrido por +0,5 ou mais na média da `report`, com p < 0,05, e com o IC do LOO acima de 0. A fusão
com o gte passou nas três condições. Cascata sem rótulo (professor só na metade das perguntas com
menor margem no primeiro estágio): 82% do ganho na `report`, 69% no LOO. Detalhes e ressalvas no
`docs/research-log.md`, seções 5.15 e 5.16. O `memory-moe` da fase 4 está na seção anterior.

## Teste final

Pré-registro em `docs/preregistration.md` (comparação primária, seis secundárias com correção de
Holm, poder, sha256 do arquivo congelado). O `freeze-test` (Kaggle, commit `65d4fff`) escolheu alpha
e beta no dev inteiro e notou com os dois professores todos os pares candidatos do teste, sem ler os
rótulos do teste (`runs/final_frozen.json`). O `final-test` leu os rótulos do teste uma vez, em CPU
(`runs/final_test.json`). nDCG@10 no teste do BEIR:

| Braço | NFCorpus | SciFact | FiQA | Média | Diferença para o híbrido [IC 95%] | p (Holm) |
|---|---|---|---|---|---|---|
| híbrido (referência) | 36,51 | 72,92 | 41,50 | 50,31 | | |
| **fusão com o gte (primária)** | **37,77** | **77,85** | **47,61** | **54,41** | **+4,10 [3,30; 4,90]** | **0,0001** |
| fusão com o conjunto gte + granite | 37,70 | 78,36 | 47,39 | 54,48 | +4,17 [3,27; 5,08] | 0,0006 |
| memória + fusão com o gte | 38,17 | 76,09 | 47,79 | 54,01 | +3,71 [2,96; 4,45] | 0,0006 |
| reordenar com o conjunto | 37,08 | 78,18 | 46,37 | 53,88 | +3,57 [2,53; 4,60] | 0,0006 |
| reordenar com o gte | 36,00 | 76,78 | 47,05 | 53,28 | +2,97 [1,80; 4,14] | 0,0006 |
| cascata: fusão só na metade menos segura | 36,78 | 77,32 | 45,52 | 53,21 | +2,90 [2,19; 3,61] | 0,0006 |
| memória de perguntas no híbrido | 36,80 | 73,26 | 41,61 | 50,56 | +0,25 [-0,28; 0,78] | 0,36 |

- A hipótese primária se confirma e o ganho aparece nos três datasets (NFCorpus +1,26, SciFact
  +4,93, FiQA +6,11). Fica entre a estimativa do LOO (+3,32) e a da `report` (+5,18).
- Fundir é melhor que só reordenar com o mesmo professor; o segundo professor quase não acrescenta.
- A cascata guarda 71% do ganho chamando o professor em metade das perguntas.
- A memória continua sem efeito significativo no híbrido.
- O híbrido reproduz os números da fase 1 (diferença de 0,05 no NFCorpus, borda do top-50).

## Rodando no Kaggle

As rodadas longas de GPU também rodam na GPU gratuita do Kaggle (T4), com o mesmo código e o mesmo
limite de 2 GB: `cap_vram()` calcula o limite como fração da placa, então vale em qualquer GPU. A
vazão medida lá é a da T4, não a da GTX 1650.

- `kaggle_run.py` é o script de um notebook do tipo script, com GPU e internet ligadas e o dataset
  privado do cache anexado. Ele clona este repo no commit indicado em `COMMIT`, copia o cache do
  dataset para `cache/`, instala pelo `uv.lock`, roda um comando do `run.py` com limite de tempo e
  deixa na saída o que o comando escreveu ou mudou em `cache/` e a pasta `runs/`.
- A saída é gravada também quando o comando falha. Como as notas dos professores vão para o sqlite
  a cada 2.048 pares, uma rodada de rotulagem interrompida é retomada pela seguinte. No fim do
  tempo o comando recebe SIGINT e, se não sair em 120 s, SIGKILL. O script imprime o
  `PRAGMA integrity_check` de cada sqlite copiado, copia junto os arquivos `-journal`/`-wal` e
  mostra a memória da GPU (`nvidia-smi`) antes e depois do comando.
- Depois de cada rodada: baixar a saída, conferir (integridade do sqlite e contagem de pares
  contra o cache local), juntar no `cache/` local e subir uma nova versão do dataset antes de
  lançar a próxima. Os `runs/*.json` entram no git.
- Entre a T4 e a GTX 1650 as notas do mesmo par diferem em até 1,4e-5 (medido em 296 mil pares do
  gte). As listas de candidatos refeitas na T4 saíram idênticas no NFCorpus e no SciFact; no FiQA,
  1 par em 88 mil conferidos ficou diferente. O cache guarda os dois.

Os testes rodam sem GPU com `CUDA_VISIBLE_DEVICES=-1`; nesse caso `test_cuda_available` e
`test_vram_cap` falham por não haver GPU, o que é esperado. Os professores continuam presos à CUDA:
sem GPU, em `label-train` e `teacher-dev`, uma nota que falte no cache dá erro em vez de ser
calculada na CPU.
