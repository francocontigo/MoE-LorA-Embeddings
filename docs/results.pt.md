# Resultados: o que cada ideia ganhou, contra o quê e a que custo

Este documento junta num lugar só cada ganho, cada resultado nulo e cada perda que o projeto mediu.
O raciocínio por trás de cada decisão está no `docs/research-log.md` (inglês) e no
`docs/estado-e-decisao.md`; aqui ficam só os resultados. Todo número vem de um arquivo em `runs/`
(lido no `HEAD`), citado ao lado, com o commit que o log de pesquisa dá para ele.

Convenções: nDCG@10 x100. "Média" é a média simples de NFCorpus, SciFact e FiQA-2018. Valores por
dataset aparecem como N / S / F. "Dev" é o split de dev com rótulos. Da fase 3b em diante o dev é
dividido na metade `select` (usada para escolher) e na metade `report` (usada para medir): 161 / 50 /
250 e 162 / 50 / 250 perguntas. "LOO" é deixar-uma-de-fora nas 8.789 perguntas de treino (os
rótulos de treino são lidos só para avaliar). "Teste" é o split de teste do BEIR. p é o teste pareado
de troca de sinal, bilateral, sobre as perguntas (10.000 permutações); os IC são intervalos normais de
95%. Linhas marcadas **quebra premissa** usam algo que o cenário original sem rótulo excluía (rótulos
de treino, reindexação ou o professor na consulta).

## 1. Resumo

O cenário é um buscador híbrido congelado: o denso `bge-small-en-v1.5` (33M parâmetros) mais BM25,
com fusão convexa das notas, avaliado por nDCG@10 em três datasets do BEIR (NFCorpus, SciFact,
FiQA-2018). O plano original era adaptar só a torre da pergunta com experts LoRA destilados de um
cross-encoder local sobre um log de perguntas sem rótulo. Não funcionou. Nenhum aprendiz do lado da
pergunta bateu o base sem treino na metade `report`: nem o LoRA (+0,06 / −0,04 na média para os dois
professores), nem uma mistura de experts LoRA (−0,10), nem os controles com rótulos de treino, com um
encoder de 110M, com as duas torres reindexadas ou com um mapa no espaço de saída. Uma memória de
perguntas passadas, sem treino, ganhou na busca densa (+0,94 no LOO) mas nada depois da fusão com o
BM25 (+0,08 no LOO, IC cruza o 0). Treinar as duas torres com 100% dos rótulos de treino ou com
37.951 perguntas sintéticas no estilo GPL também não ajudou. O que funcionou foi usar o professor na
consulta: fundir a nota do cross-encoder gte com a nota do híbrido no top-50 passou numa regra fixada
antes, no dev (+5,18 na `report`, +3,32 no LOO), e depois ganhou o teste único pré-registrado: +4,10 na
média [3,30; 4,90], p 0,0001, positivo nos três datasets. Esse sistema não precisa de rótulo nem de
treino, mas quebra a premissa original de não usar o professor na consulta, e custa de 1,1 a 3,8 s de
GPU por pergunta para 50 pares do cross-encoder.

## 2. O teste final pré-registrado

Fonte: `runs/final_test.json` (rodado na CPU em `1cafdd0`, commitado em `cf1947d`); sistemas
congelados em `runs/final_frozen.json` (rodado no Kaggle em `65d4fff`, commitado em `3136d06`). Log de
pesquisa 5.19.

Como ele foi protegido:

- Cada braço foi fixado só com treino e dev pelo `run.py freeze-test`, que gravou a lista ordenada do
  top-50 de cada braço para cada pergunta de teste e não leu os rótulos do teste.
- `docs/preregistration.md` guarda os sistemas, a hipótese primária (H1: `fuse_gte` > `hybrid`, nDCG@10
  na média, p < 0,05), a correção de Holm sobre as seis secundárias e o sha256 do arquivo congelado
  (`43d6596442fd96b6cea9f5c2190be91889d82e47c40a7b32776c3f151bcc2b0d`). Ele passou a valer no commit
  `1cafdd0`. O `runs/final_test.json` registra o mesmo sha256 e esse commit.
- `run.py final-test` se recusa a rodar sem essa linha, com a árvore suja ou pela segunda vez. Rodou
  uma vez; os rótulos do teste foram lidos uma vez (`settings.test_qrels`: "read here only, once").

Escolhas congeladas (dev inteiro, o primeiro valor ganha empates): alpha do híbrido 0,5 / 0,7 / 0,8
(igual à fase 1); beta do `fuse_gte` 0,6 / 0,6 / 0,8; do `fuse_ensemble` 0,8 / 0,8 / 0,8; do
`fuse_gte_memory` 0,7 / 0,3 / 0,8; alpha do `hybrid_memory` 0,7 / 0,9 / 0,8. Candidatos do teste:
18.399 / 17.122 / 34.895 pares, todos notados pelos dois professores, 0 faltando
(`runs/final_frozen.json` `pairs`).

nDCG@10 no split de teste (323 / 300 / 648 perguntas):

| Braço | Papel | NFCorpus | SciFact | FiQA | Média | Δ média contra `hybrid` [IC 95%] | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| `hybrid` | referência | 36,51 | 72,92 | 41,50 | 50,31 | | | |
| **`fuse_gte`** | **primário** | **37,77** | **77,85** | **47,61** | **54,41** | **+4,10 [3,30; 4,90]** | **0,0001** | (primário, sem correção) |
| `fuse_ensemble` | secundário | 37,70 | 78,36 | 47,39 | 54,48 | +4,17 [3,27; 5,08] | 0,0001 | 0,0006 |
| `fuse_gte_memory` | secundário | 38,17 | 76,09 | 47,79 | 54,01 | +3,71 [2,96; 4,45] | 0,0001 | 0,0006 |
| `rerank_ensemble` | secundário | 37,08 | 78,18 | 46,37 | 53,88 | +3,57 [2,53; 4,60] | 0,0001 | 0,0006 |
| `rerank_gte` | secundário | 36,00 | 76,78 | 47,05 | 53,28 | +2,97 [1,80; 4,14] | 0,0001 | 0,0006 |
| `cascade_margin_fuse_gte_0.5` | secundário | 36,78 | 77,32 | 45,52 | 53,21 | +2,90 [2,19; 3,61] | 0,0001 | 0,0006 |
| `hybrid_memory` | secundário | 36,80 | 73,26 | 41,61 | 50,56 | +0,25 [−0,28; 0,78] | 0,36 | 0,36 |

Diferença por dataset contra `hybrid` [IC 95%] (p):

| Braço | NFCorpus | SciFact | FiQA |
|---|---|---|---|
| `fuse_gte` | +1,26 [0,49; 2,03] (0,0009) | +4,93 [3,17; 6,69] (0,0001) | +6,11 [4,67; 7,55] (0,0001) |
| `fuse_ensemble` | +1,20 [0,18; 2,22] (0,020) | +5,44 [3,35; 7,52] (0,0001) | +5,89 [4,49; 7,28] (0,0001) |
| `fuse_gte_memory` | +1,66 [0,73; 2,60] (0,0004) | +3,17 [1,75; 4,58] (0,0001) | +6,29 [4,84; 7,73] (0,0001) |
| `rerank_ensemble` | +0,57 [−0,74; 1,88] (0,40) | +5,26 [2,91; 7,61] (0,0001) | +4,87 [3,31; 6,42] (0,0001) |
| `rerank_gte` | −0,51 [−1,84; 0,83] (0,46) | +3,86 [1,09; 6,63] (0,0054) | +5,55 [3,87; 7,23] (0,0001) |
| `cascade_margin_fuse_gte_0.5` | +0,27 [−0,36; 0,91] (0,40) | +4,40 [2,76; 6,03] (0,0001) | +4,03 [2,81; 5,24] (0,0001) |
| `hybrid_memory` | +0,29 [−0,45; 1,02] (0,45) | +0,34 [−1,01; 1,69] (0,62) | +0,11 [−0,30; 0,52] (0,59) |

Leitura:

- A H1 se sustenta. O ganho no teste (+4,10) fica entre a estimativa LOO no treino (+3,32) e a
  estimativa dentro da amostra na `report` (+5,18).
- Fundir as notas ganha de só reordenar com o mesmo professor (+4,10 contra +2,97). A diferença é
  maior no NFCorpus, onde o gte sozinho fica abaixo do híbrido (−0,51).
- O segundo professor quase não acrescenta nada à fusão (+4,17 contra +4,10) e dobra o custo do
  professor.
- A cascata que funde só os 50% de perguntas menos certas guarda 71% do ganho (+2,90 de +4,10) com
  metade das chamadas ao professor.
- A memória de perguntas continua sem significância (+0,25, p 0,36), como no dev.
- A referência reproduz a fase 1 exatamente no SciFact e no FiQA e a 0,05 no NFCorpus
  (`checks.hybrid_vs_baselines`: 36,51 contra 36,46).
- As seis secundárias são descritivas; cinco são significativas depois de Holm.

## 3. Livro-razão dos ganhos

Uma linha por sistema ou ideia, em ordem cronológica. "Δ" é a diferença para a referência da linha;
primeiro a média, depois N / S / F quando o run dá. "Regra" diz se o resultado passou na regra de
decisão fixada antes do run, quando havia uma. Os commits aparecem como "rodado em / commitado em",
como o log de pesquisa dá.

### Fase 1: baselines (teste, só para validar o harness)

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| BM25 e o denso bge-small reproduzem os números publicados | BM25 publicado 32,1 / 68,7 / 25,1, bge-small 34,3 / 71,3 / 40,3 | teste | maior desvio 0,07 | portão: até 0,5 | harness aceito (portão aprovado) | `runs/baselines.json` (`b21eca6` / `f60b4d1`) |
| Híbrido denso + BM25 convexo (36,46 / 72,92 / 41,50) | só o denso (34,30 / 71,27 / 40,35) | teste | +1,65 (+2,15 / +1,65 / +1,15), calculado do arquivo | sem teste estatístico | ganho; vira o sistema de referência | `runs/baselines.json` |
| Denso + BM25 por RRF em vez de convexo | denso + BM25 convexo | teste | −1,95 (−0,09 / −0,56 / −5,20), calculado | sem teste estatístico | perda; fica o convexo (D5) | `runs/baselines.json` |
| Denso + esparso aprendido (doc-v3-distill) convexo | denso + BM25 convexo | teste | −0,41 (−0,29 / −1,65 / +0,71), calculado | sem teste estatístico | sem ganho; não usado | `runs/baselines.json` |

### Fase 2a: professores (dev inteiro, reordenando o top-50 do híbrido)

| Ideia | Contra | Split | Δ (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| ms-marco-MiniLM-L12-v2 (33M) | melhor híbrido base no dev (34,31 / 74,33 / 42,78) | dev | −2,84 / −5,46 / −3,31 | nenhum | perda; portão reprovado | `runs/teacher_dev.json` (`30dd330` / `b804e9e`) |
| gte-reranker-modernbert-base (150M) | o mesmo | dev | −0,06 / +1,59 / +6,32 | nenhum | ganho em 2 de 3; portão aprovado | o mesmo |
| granite-embedding-reranker-english-r2 (150M) | o mesmo | dev | +0,32 / +3,23 / +2,62 | nenhum | ganho; portão aprovado | o mesmo |
| bge-reranker-v2-m3 (568M, fp16) | o mesmo | dev | −1,18 / +1,22 / não rodado | nenhum | rejeitado (1,17 pares/s, ~104 h para rotular o treino) | o mesmo |
| Conjunto gte + granite (média dos z-scores) | o mesmo | dev | +1,38 / +2,99 / +6,41 | nenhum | ganho nos 3; portão aprovado; adotado como professor | o mesmo |
| Lista de candidatos = top-50 de denso + BM25 | top-50 de denso + esparso aprendido | dev | teto (oráculo) de nDCG@10 do top-50 75,82 contra 74,58 na média | nenhum | sustenta a escolha feita antes da medida (D6) | `runs/fusion_dev.json` (`a5449a9` / `735c6fe`) |

### Fase 3: um LoRA generalista de consulta, K=1 (dev inteiro; sementes 1 a 3)

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| LoRA de consulta destilado do gte | denso base (49,09) | dev (escolhido no mesmo dev) | +0,46 (+0,96 / +0,03 / +0,40) | p 0,043 / 0,986 / 0,545 | portão aprovado pela regra; significativo só no NFCorpus; não se sustenta na `report` (3b) | `runs/lora_k1_gte.json` (`bfcbefd` / `9989883`) |
| LoRA de consulta destilado do conjunto | denso base (49,09) | dev (escolhido no mesmo dev) | +0,49 (+0,43 / +1,50 / −0,45) | p 0,243 / 0,261 / 0,497 | portão aprovado pela regra; sem diferença significativa | `runs/lora_k1_ensemble.json` (`7c6db02` / `be19465`) |
| Os mesmos LoRAs dentro do híbrido | híbrido base (50,17) | dev | +0,42 (gte), +0,47 (conjunto) | nenhum | sem teste | os mesmos arquivos |
| Ext. 1: juiz sem rótulo (o professor escolhe a configuração) | rótulos reais do dev | dev, 96 pontos da grade | tau de Kendall 0,56 a 0,67 (run do gte); escolher pelo juiz perde 0,22 a 0,60 de um ganho de 0,83 | nenhum | parcial | `runs/lora_k1_gte.json` `label_free` |
| Ext. 2: adaptador treinado num retrato de 70% do corpus, avaliado em documentos indexados depois (`new`) | denso base | dev, grupo `new` | gte +0,57 / +1,69 / −0,36; conjunto +0,47 / +1,24 / −0,71 | 18 p-valores por semente, 2 abaixo de 0,05 (um para cada lado) | inconclusivo | `runs/drift_gte.json` (`4d226f6` / `7d8cb07`), `runs/drift_ensemble.json` (rodado em `2abdb00`, sujo: só o README) |

### Fase 3b: variações do aluno (metade `report`, denso, contra o denso base 50,96)

Média para os dois professores (gte / conjunto), por dataset para o conjunto (o professor
registrado). p por dataset contra o base; estes runs não têm p da média.

| Ideia | Δ média gte / conjunto | Δ N / S / F (conjunto) | p N / S / F (conjunto) | Veredito | Fonte |
|---|---|---|---|---|---|
| `k1`: adaptador da fase 3 | +0,06 / −0,04 | −0,05 / +0,40 / −0,48 | 0,92 / 0,83 / 0,58 | sem mudança; o ganho da fase 3 veio de escolher no dev | `runs/lora_3b_gte.json` (`de17234` / `9ec7d0e`), `runs/lora_3b_ensemble.json` (`de17234` / `60f45fe`) |
| `wise`: metade do delta do LoRA (lambda 0,5) | +0,85 / +0,34 | +0,48 / −0,28 / +0,81 | 0,19 / 0,83 / 0,21 | ganho pequeno, instável entre professores | os mesmos |
| `capacity`: r 16 em todas as camadas lineares, 1 época | +0,61 / −0,69 | +1,33 / −2,12 / −1,27 | 0,040 / 0,33 / 0,14 | instável (o sinal troca entre professores) | os mesmos |
| `twostage`: regressão a vetores livres por pergunta | −0,87 / −0,47 | −1,05 / +0,91 / −1,28 | 0,089 / 0,71 / 0,11 | perda nos dois | os mesmos |
| `memory_base`: memória de perguntas passadas, sem treino | +0,69 / +0,60 | +0,92 / +0,63 / +0,26 | 0,005 / 0,62 / 0,45 | ganho com os dois professores; com o conjunto, significativo só no NFCorpus (com o gte, também no FiQA, p 0,033) | os mesmos |
| `memory_trained`: memória sobre o melhor braço treinado | +1,16 / +0,72 | +0,77 / +1,38 / +0,03 | 0,14 / 0,48 / 0,97 | melhor sistema nos dois runs; apoiado em escolhas no dev inteiro | os mesmos |

### Fase 4: experts de memória (metade `report`, denso, professor conjunto, contra o denso base 50,96)

Portão fixado antes do run (`MOE_GATE`): a memória por grupos ganha da memória única na média da
`report` com p < 0,05 e K escolhido > 1.

| Ideia | Contra | Δ média (N / S / F) | p da média | Veredito | Fonte |
|---|---|---|---|---|---|
| Memória única (um log para os três datasets) | base | +0,60 (+0,92 / +0,63 / +0,26) | 0,21 (NF 0,005) | ganho, sem significância na média | `runs/memory_moe_ensemble.json` (`dd22b01` / `ed66c6f`) |
| Memória por grupos, K = 4 | memória única | +0,64 contra o base; +0,04 contra a única | 0,705 contra a única | **portão reprovado**: uma memória única basta | o mesmo |
| Memória única com volta ao base | memória única | +0,50 contra o base | 0,023 contra a única (pior) | perda contra a única | o mesmo |
| Grupos aleatórios | base | +0,25 | 0,54 | ganho menor: a memória precisa de vizinhos de verdade | o mesmo |
| Roteador oráculo por dataset | base | +0,60 | 0,23 | empata com a única: rotear não acrescenta nada | o mesmo |
| Lambda por grupo | base | +0,55 | 0,27 | sem ganho sobre a única | o mesmo |
| Memória sobre o LoRA da fase 3 | base | +0,59 | 0,41 | empata com a única | o mesmo |
| MoE de experts LoRA (desenho original) | base | −0,10 (+0,20 / −0,14 / −0,36) | 0,91 | sem ganho | o mesmo |
| MoE de LoRAs + memória | base | +0,68 | 0,31 | igual à memória sozinha | o mesmo |
| Tamanho do log 10% / 25% / 50% / 100% | base | −0,30 / +0,23 / +0,30 / +0,60 (média 50,66 / 51,19 / 51,26 / 51,56) | nenhum | o ganho cresce com o log; o ponto de 100% é um sorteio só e o (k, λ) foi escolhido nele | o mesmo, `log_size_curve` |

### Bloco A0: teto do vetor livre, Rocchio, CSLS, twostage escalado (metade `report`, denso)

| Ideia | Contra | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|
| Vetor de consulta livre por pergunta ajustado ao professor conjunto (passo 20) | denso base | +5,52 (+5,18 / +5,69 / +5,70); direção inversa +6,29 | p 0,0001 | teto, não método (transdutivo: usa o professor nas próprias perguntas avaliadas) | `runs/free_ceiling_ensemble.json` (`a5449a9` / `735c6fe`) |
| O mesmo com o gte (passo 100) | denso base | +5,06 (+4,30 / +4,70 / +6,18); inversa +4,11 | p 0,0001 | teto | `runs/free_ceiling_gte.json` (o mesmo) |
| Rocchio vetorial (PRF; k 5, a 0,9) | denso base | +0,19 (+0,29 / +0,10 / +0,19); inversa −0,32 | p 0,12 | sem mudança significativa; fica como baseline | `runs/query_baselines.json` (o mesmo) |
| Correção de hubness CSLS (g 0,25) | denso base | −0,22 (+0,61 / −0,97 / −0,32); inversa +0,75 (p 0,093) | p 0,69 | sem mudança significativa | o mesmo |
| Adaptador `twostage` encolhido (lambda 0,25), conjunto | denso base | −0,04 (+0,52 / −1,34 / +0,70) | p 0,90 | sem ganho; twostage encerrado | `runs/twostage_scaled_ensemble.json` (o mesmo) |
| O mesmo, gte | denso base | −0,10 (+0,55 / −1,30 / +0,46) | p 0,78 | sem ganho | `runs/twostage_scaled_gte.json` (o mesmo) |

### Bloco A1: memória no híbrido, LOO (professor conjunto, memória k 50, λ 0,25)

Regra D21, fixada antes do run: o enquadramento centrado na memória só fica se o ganho no híbrido for
≥ +0,2 na média e o IC do LOO no híbrido ficar acima de 0.

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| Memória, denso | denso base | `report` | +0,70 (+0,98 / +0,72 / +0,40) | p 0,137 | ganho, sem significância | `runs/memory_lab_ensemble.json` (`693f52e`, resultados `2d50bbc`) |
| Memória, denso | denso base | LOO | **+0,94** (+0,78 / +2,10 / −0,07) | [0,65; 1,23], p 0,0001 | ganho (só no denso) | o mesmo |
| Memória, híbrido no alpha implantado | híbrido base | `report` | −0,01 (−0,18 / −0,11 / +0,24) | p 0,98 | sem mudança | o mesmo |
| Memória, híbrido no alpha implantado | híbrido base | LOO | +0,08 (+0,16 / +0,41 / −0,34) | [−0,12; 0,27], p 0,45 | sem mudança; **regra D21 disparou** (caminho E) | o mesmo |
| "É um cache?" (`CACHE_RULE` pré-registrada: ≥ 70% do ganho LOO vindo de vizinhos com cosseno ≥ 0,90) | — | LOO | 65,4% de cosseno ≥ 0,90, 44,0% do quintil de cima | limiar da regra 70% | não é cache | o mesmo, `cache_like` |

### Sensibilidade da memória ao alpha do híbrido

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| (a) alpha escolhido na `select` por braço e dataset | híbrido base no próprio alpha da `select` | `report` | +0,04 (+0,47 / −0,25 / −0,09) | [−0,37; 0,45], p 0,84 | sem mudança | `runs/memory_lab_ensemble.json` `hybrid_alpha` (`693f52e` / `4d962d4`) |
| (b) os alphas de (a) | o mesmo | LOO | −0,09 (+0,29 / +0,25 / −0,82) | [−0,26; 0,08], p 0,29 | sem mudança | o mesmo |
| Alpha oráculo por braço (teto) | o mesmo | `report` / LOO | +0,47 / +0,15 | [−0,63; 1,57] / [−0,05; 0,36] | sem mudança significativa nem com o oráculo | o mesmo |
| Um alpha único = 0,9 (melhor de 11, escolhido olhando a `report`) | o mesmo | `report` / LOO | +1,44 / +0,77 | [0,34; 2,53] p 0,006 / [0,50; 1,04] | não é resultado: mede o base fora do próprio melhor alpha | o mesmo |

### Memória num segundo encoder: e5-small-v2 (regra `E5_RULE`, fixada antes da rodada; log de pesquisa 5.20)

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| Memória, denso | denso e5 base | `report` | +2,49 (+0,58 / +4,56 / +2,32) | [0,68; 4,29], p 0,0012 | ganho | `runs/memory_encoder_e5.json` (`36542b3`, resultados `7034523`) |
| Memória, denso | denso e5 base | LOO | **+1,40** (+0,94 / +2,44 / +0,83) | [1,07; 1,74], p 0,0001 | ganho | o mesmo |
| Memória, híbrido | híbrido e5 base | `report` | +0,09 (+0,18 / −0,17 / +0,25) | [−0,38; 0,55], p 0,71 | sem mudança | o mesmo |
| Memória, híbrido | híbrido e5 base | LOO | +0,21 (+0,64 / +0,10 / −0,12) | [0,01; 0,40], p 0,04 | pequeno; encolhe ~85% em relação ao denso; **`E5_RULE` aprovada** (se repete) | o mesmo |

### Variantes da memória (54 configurações; mesma regra do D21)

| Ideia | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| Escolha da regra: k 50, λ 0,25, T 0,05, portão duro em cosseno 0,7, híbrido | híbrido base | `report` | +0,01 (+0,43 / −0,30 / −0,09) | [−0,39; 0,42], p 0,96 | sem mudança; **regra reprovada** | `runs/memory_variants.json` (rodado em `3516983`, commitado em `d5f111b`) |
| A mesma escolha, híbrido | híbrido base | LOO | −0,10 | [−0,26; 0,06] | sem mudança | o mesmo |
| A mesma escolha, denso | denso base | `report` / LOO | +0,50 / +0,94 | p 0,27 / [0,65; 1,23] | o ganho no denso de antes | o mesmo |

### Diagnósticos da memória (mesma regra)

| Ideia | Contra | Split | Δ média | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| Log só do próprio dataset da pergunta | denso base | LOO | +0,94 | [0,64; 1,24] | o ganho é dentro do domínio | `runs/memory_diagnostics.json` (rodado em `3516983`, commitado em `d5f111b`) |
| Log só dos outros dois datasets | denso base | LOO | +0,01 | [−0,14; 0,16] | não transfere entre domínios | o mesmo |
| Vizinhos por TF-IDF | denso base | LOO | +1,15 | [0,82; 1,47] | um pouco melhor que vizinhos densos (+0,94), só no denso | o mesmo |
| Vizinhos por RRF do denso e do TF-IDF (`fused`, escolha da regra) | híbrido base | `report` / LOO | +0,15 / +0,10 | p 0,47 / [−0,07; 0,26] | sem mudança; **regra reprovada** | o mesmo |
| Filtrar ou pesar o log pelo acordo dos professores | híbrido base | `report` / LOO | −0,01 a +0,06 / −0,15 a −0,09 | IC cruzam o 0 | sem ganho | o mesmo |
| Média de resíduos reajustados em subconjuntos de 40 dos 50 candidatos | híbrido base | `report` / LOO | −0,02 / −0,16 | [−0,32; 0,01] (LOO) | sem ganho | o mesmo |

### Controles do negativo da fase 3 (metade `report`, denso, média das sementes, contra o base sem treino do mesmo encoder)

| Ideia | Quebra premissa | Sementes | Δ média (N / S / F) | p | Veredito | Fonte |
|---|---|---|---|---|---|---|
| A7: LoRA de consulta supervisionado (rótulos de treino como alvo), bge-small | **sim** (rótulos de treino) | 3 | −0,28 (−0,42 / −0,51 / +0,08) | 0,73 | sem ganho: o rótulo não é o que limita o LoRA | `runs/lora_supervised.json` (`693f52e` / `4d962d4`) |
| B1: LoRA sem rótulo no bge-base (110M), contra o bge-base | não | 3 | −0,94 (+0,09 / −2,93 / +0,02) | 0,14 | perda; a escala não resolve (o bge-base sozinho fica +0,97 acima do bge-small, 51,92 contra 50,96) | `runs/lora_k1_base.json` (`6ca27cb`) |
| B3: as duas torres, ajuste completo, supervisionado, corpus reindexado | **sim** (rótulos de treino, reindexação) | **1** | −1,71 (+1,76 / −3,98 / −2,93) | 0,12 | perda (uma semente) | `runs/both_towers.json` (`693f52e` / `4d962d4`) |
| Ext. 3: mapa no espaço de saída q' = norm(q + f(q)) (estilo Q-REACT), escolha MLP | não | 3 | 0,00 (+0,23 / −0,04 / −0,19) | 1,00 | sem mudança; −0,70 [−1,50; 0,10] contra a memória (p 0,09); −0,24 no híbrido | `runs/output_adapter.json` (rodado em `3516983`, commitado em `d5f111b`) |
| Mapa de saída com lotes balanceados por dataset, contra o proporcional | não | 3 | −0,06 (−0,28 / +0,35 / −0,25) | 0,80 | sem mudança | `runs/output_adapter_balanced.json` (o mesmo) |
| LoRA da fase 3 com o dropout do backbone desligado, contra ligado | não | 3 | −0,30 (−1,16 / −0,12 / +0,39) | 0,47 (NF 0,001) | sem ganho | `runs/k1_dropout.json` (o mesmo) |

### Professor na consulta no dev (log de pesquisa 5.16; todas as linhas menos híbrido + memória **quebram premissa**: professor na consulta)

Regra `RR_RULE`, fixada antes do run: o braço escolhido na `select` só vira candidato ao teste se
ganhar do híbrido por ≥ +0,5 na média da `report`, com p < 0,05, e com o IC do LOO acima de 0. O beta
é escolhido por dataset na `select`.

| Ideia | Contra | `report` Δ média (N / S / F), p | LOO Δ média [IC] (N / S / F) | Veredito | Fonte |
|---|---|---|---|---|---|
| Híbrido + memória (sem professor, não quebra premissa) | híbrido | +0,04 (+0,47 / −0,25 / −0,09), 0,84 | −0,09 [−0,26; 0,08] (+0,29 / +0,25 / −0,82) | sem mudança | `runs/rerank_dev.json` (rodado em `3516983`, commitado em `d5f111b`) |
| Reordenar o top-50 com o gte | híbrido | +4,50 (+1,07 / +7,22 / +5,21), 0,0008 | +1,55 [0,94; 2,16] (−0,86 / −0,38 / +5,89) | ganho, mas perde no NF e no SF no LOO | o mesmo |
| Reordenar com o granite | híbrido | +2,99 (+1,40 / +5,76 / +1,83), 0,002 | +0,80 [0,29; 1,30] (−0,32 / +1,00 / +1,71) | ganho | o mesmo |
| Reordenar com o conjunto | híbrido | +5,31 (+2,14 / +8,39 / +5,39), 0,0001 | +2,61 [2,08; 3,14] (+0,26 / +1,67 / +5,90) | ganho | o mesmo |
| **Fundir a nota do gte com a do híbrido (escolha da regra, beta 0,7 / 0,6 / 0,8)** | híbrido | **+5,18 (+2,70 / +6,21 / +6,64), 0,0001** | **+3,32 [2,90; 3,75] (+1,00 / +1,94 / +7,03)** | **ganho; regra aprovada; candidato ao teste** | o mesmo |
| Fundir o granite | híbrido | +3,11 (+2,16 / +3,96 / +3,21), 0,0001 | +2,13 [1,74; 2,52] | ganho | o mesmo |
| Fundir o conjunto | híbrido | +4,26 (+2,49 / +4,91 / +5,39), 0,0001 | +3,14 [2,77; 3,52] | ganho | o mesmo |
| Fundir o gte sobre o primeiro estágio com memória | híbrido | +4,12 (+2,83 / +3,72 / +5,81), 0,0001 | +3,04 [2,70; 3,39] | ganho; a memória não acrescenta nada à fusão com o gte | o mesmo |
| Fundir o granite sobre o primeiro estágio com memória | híbrido | +3,12, 0,0001 | +1,88 [1,48; 2,27] | ganho | o mesmo |
| Fundir o conjunto sobre o primeiro estágio com memória | híbrido | +5,42 (+2,48 / +8,15 / +5,64), 0,0001 | +3,16 [2,71; 3,61] | ganho | o mesmo |
| Cascata: fundir o gte só na fração f de perguntas com menor margem entre o 1º e o 2º documento do primeiro estágio | fundir o gte em todas | parte do ganho total: 43 / 64 / 82% em f 0,2 / 0,3 / 0,5 | 36 / 44 / 69 / 85% em f 0,2 / 0,3 / 0,5 / 0,7 | guarda a maior parte do ganho com uma fração das chamadas ao professor | o mesmo, `cascade` |

### Bloco L: rótulos e perguntas sintéticas

| Ideia | Quebra premissa | Contra | Split | Δ média (N / S / F) | IC ou p | Veredito | Fonte |
|---|---|---|---|---|---|---|---|
| L1: qualidade das ordenações dos professores como pseudo-rótulos | lê rótulos de treino só para avaliar | primeiro estágio (média no treino 52,0) | treino | gte 53,4, granite 52,6, conjunto 54,5 (+2,6); oráculo do top-50 75,6 | nenhum (descritivo) | professores pouco melhores que o primeiro estágio, menos no FiQA; o gte fica abaixo dele no NFCorpus (35,1 contra 36,0) | `runs/label_quality.json` (`0819f4f` / `2b1c279`) |
| L3: duas torres supervisionadas com 1% dos rótulos de treino (1 semente) | **sim** | bge-small sem treino, mesmo pipeline | `report` | denso −3,80, híbrido −1,01, híbrido + fusão com o gte −0,90 | p 0,0001 / 0,19 / 0,18 | perda | `runs/label_curve.json` (`2b1c279` / `5602e9d`) |
| L3: 10% (1 semente) | **sim** | o mesmo | `report` | denso −0,86, híbrido +0,51, híbrido + fusão com o gte −1,77 | p 0,36 / 0,48 / 0,042 | sem ganho; perda com o professor | o mesmo |
| L3: 100% (2 sementes) | **sim** | o mesmo | `report` | denso −0,76, híbrido +1,14, híbrido + fusão com o gte −0,25 | p 0,52 / 0,15 / 0,75 | sem mudança significativa | o mesmo |
| L2: GPL, duas torres treinadas com MarginMSE em 37.951 perguntas sintéticas notadas pelos dois professores, denso | reindexação (sem rótulo) | denso base, mesmo run | `report` | −0,98 (+1,67 / −1,68 / −2,93) | p 0,18 | perda | `runs/gpl_train.json` (`2b1c279` / `ca21c9a`), dados `runs/gpl_data.json` (`2b1c279` / `5602e9d`) |
| L2: híbrido GPL (regra secundária) | o mesmo | híbrido base | `report` | −0,81 (+0,55 / +0,81 / −3,80) | p 0,15 (FiQA 0,0002) | perda; regra reprovada | o mesmo |
| L2: híbrido GPL + fusão com o gte (regra primária: ≥ +0,5, p < 0,05) | o mesmo + professor na consulta | híbrido base + fusão com o gte | `report` | −0,86 (+0,15 / −0,87 / −1,86) | p 0,052 | perda; **regra reprovada**; o candidato continua base + fusão com o gte | o mesmo |

### Teste final (seção 2)

| Ideia | Contra | Split | Δ média (N / S / F) | IC, p (Holm) | Veredito | Fonte |
|---|---|---|---|---|---|---|
| **`fuse_gte`** (primário, **quebra premissa**) | `hybrid` | teste | **+4,10 (+1,26 / +4,93 / +6,11)** | **[3,30; 4,90], p 0,0001** | **ganho; H1 aprovada** | `runs/final_test.json` (`1cafdd0` / `cf1947d`) |
| `fuse_ensemble` (quebra premissa) | `hybrid` | teste | +4,17 (+1,20 / +5,44 / +5,89) | [3,27; 5,08], 0,0006 | ganho | o mesmo |
| `fuse_gte_memory` (quebra premissa) | `hybrid` | teste | +3,71 (+1,66 / +3,17 / +6,29) | [2,96; 4,45], 0,0006 | ganho, abaixo do `fuse_gte` | o mesmo |
| `rerank_ensemble` (quebra premissa) | `hybrid` | teste | +3,57 (+0,57 / +5,26 / +4,87) | [2,53; 4,60], 0,0006 | ganho | o mesmo |
| `rerank_gte` (quebra premissa) | `hybrid` | teste | +2,97 (−0,51 / +3,86 / +5,55) | [1,80; 4,14], 0,0006 | ganho, perde no NFCorpus | o mesmo |
| `cascade_margin_fuse_gte_0.5` (quebra premissa) | `hybrid` | teste | +2,90 (+0,27 / +4,40 / +4,03) | [2,19; 3,61], 0,0006 | ganho; 71% do `fuse_gte` com metade das chamadas ao professor | o mesmo |
| `hybrid_memory` (sem rótulo, sem professor na consulta) | `hybrid` | teste | +0,25 (+0,29 / +0,34 / +0,11) | [−0,28; 0,78], 0,36 | sem mudança significativa | o mesmo |

## 4. Por bloco: o que foi tentado e por que deu no que deu

**Fase 1, baselines.** O harness precisava reproduzir os números publicados antes de qualquer
comparação valer; reproduziu, com desvio de até 0,07. O híbrido convexo denso + BM25 virou a
referência porque ganhou do RRF e do híbrido com esparso aprendido no teste (visto só aqui, escolhido
no dev). O log observa que esse híbrido já fica no nível ou acima dos modelos únicos publicados do
mesmo tamanho, então todo ganho depois é medido contra ele, não contra o denso sozinho.

**Fase 2a, professores.** Um professor precisava reordenar o top-50 do híbrido claramente melhor que
o próprio híbrido; senão não há o que destilar. O MiniLM de 33M ficou abaixo do aluno; o
bge-reranker de 568M era lento demais na placa local. Os dois professores de 150M passaram, e o
conjunto deles foi o único pelo menos um ponto acima do híbrido nos três datasets. A distância que o
professor abre (+1,38 / +2,99 / +6,41) é o ganho que todos os blocos seguintes tentaram capturar.

**Fase 3, LoRA K=1.** A ideia era levar a ordenação do professor para a torre da pergunta, para que
a busca continuasse uma consulta densa só. Passou no portão (+0,46 / +0,49 na média do dev) mas sem
diferença significativa, menos no NFCorpus com o gte. O diagnóstico do log: o aluno fica aquém do
próprio objetivo de treino (corta a perda em 15% a 30%, contra mais de 80% dos vetores livres) e o
portão foi medido no mesmo dev em que se escolheu (sementes novas perderam 0,37 e 0,84 ponto contra o
ponto escolhido da grade). A extensão de mudança do corpus ficou inconclusiva porque o próprio aluno
quase não tinha efeito.

**Fase 3b, variações do aluno.** Escolher na `select` e medir na `report` tirou o viés de seleção. O
adaptador da fase 3 caiu para +0,06 / −0,04. Com o gte, os braços que mudam menos (`wise` com metade
do delta, `capacity` depois de uma época) se saíram melhor (com o conjunto, o `capacity` perdeu
0,69), o que o log lê como o aluno passando do ponto no que se
transfere dos 50 candidatos para o corpus inteiro. Os braços treinados trocaram de sinal entre
professores. Só a memória sem treino ganhou com os dois professores.

**Fase 4, experts de memória.** A afirmação central do plano era que experts por grupo de perguntas
ganham de um generalista. Com a memória como expert, quatro grupos empataram com uma memória única
(p 0,705), e um roteador oráculo por dataset também empatou. O motivo segundo o log: o kNN num log
único já acha vizinhos do mesmo domínio. A MoE de experts LoRA não ganhou do base. O ganho da memória
cresceu com o tamanho do log até as 8.789 perguntas inteiras.

**Bloco A0.** Vetores livres ajustados ao professor em cada pergunta chegam a +5,52 na `report`;
então o índice de documentos congelado não é o teto. É transdutivo e só um teto. Rocchio e CSLS, as
baselines clássicas sem treino do lado da pergunta, não se separaram do ruído. Encolher o adaptador
`twostage` não o transformou em ganho.

**Bloco A1 e alpha.** O ganho da memória no denso é real no LOO (+0,94) mas some quando o BM25 entra
na fusão (+0,08 no LOO). A leitura do log: a memória ajuda nas perguntas em que o BM25 já ganha do
denso, então os dois corrigem as mesmas perguntas; a fusão guarda cerca de 20% das melhoras da
memória. Nenhum alpha escolhido sem olhar as perguntas medidas recupera um ganho no híbrido. O ganho
não é um cache de quase duplicatas (65,4% < 70%).

**Variantes e diagnósticos da memória.** 54 variantes (temperatura, PCA, portões) e quatro famílias
de diagnóstico não mudaram o resultado no híbrido; cada uma reaplicou a regra do D21 e foi reprovada.
Os diagnósticos mostram que a memória é do próprio domínio (o log dos outros datasets dá +0,01) e que
o FiQA, o maior log, não ganha nada da própria memória no LOO. A explicação do log para o FiQA é que
ele quase não tem vizinhos próximos (1,1% das perguntas de treino têm um vizinho no log com cosseno
≥ 0,90, contra 10% no NFCorpus e 36% no SciFact; `runs/memory_lab_ensemble.json` `strata`).

**Controles do negativo da fase 3.** Cada controle tira uma causa suspeita: a fonte do rótulo (A7,
rótulos de treino), o tamanho do encoder (B1, 110M), a torre de documentos congelada (B3, duas
torres reindexadas), o adaptador nos pesos (mapa de saída), o desequilíbrio entre datasets (lotes
balanceados), o dropout do backbone. Nenhum bateu o próprio base na `report`. A conclusão do log: o
limite é generalizar para perguntas novas a correção que o professor faz em cada pergunta, não
nenhum desses fatores. O B3 tem uma semente; A7 e B3 usam uma receita cada.

**Professor na consulta.** Depois que as premissas caíram (D22), a pergunta passou a ser como obter o
ganho do próprio professor a um custo menor. Fundir a nota do professor com a do primeiro estágio
ganhou de só reordenar no LOO para todo professor (gte +3,32 contra +1,55): no LOO, reordenar com o
gte perde no NFCorpus e no SciFact, e reordenar com o granite perde no NFCorpus; fundir nunca perde
em nenhum dataset. A memória não acrescenta nada com o professor no
circuito. A fusão com o gte passou na `RR_RULE` e virou o único candidato ao teste.

**Bloco L.** O L1 mediu a qualidade dos rótulos dos professores: só um pouco melhores que o primeiro
estágio que eles reordenam, quase toda a vantagem no FiQA, e o gte fica abaixo do primeiro estágio
no NFCorpus. Isso limita o que qualquer aluno destilado pode aprender. O L3 (supervisionado com
rótulos reais) e o L2 (perguntas sintéticas GPL) treinaram as duas torres com reindexação; nenhum
bateu o base sem treino na `report`, com ou sem o professor na consulta. A leitura do log é que o
encoder de 33M não ganha nada confiável de nenhum sinal de treino tentado aqui; o GPL perdeu mais no
FiQA, onde só 4.000 dos 57.638 documentos geraram perguntas (um corte para caber nas 3 h do Kaggle).

**Teste final.** Uma rodada, protegida como na seção 2. O primário ganhou em todos os datasets.

## 5. Custo de cada ganho

Chamadas pagas: 0 no projeto inteiro (log de pesquisa 10.0, livro de custos). Tudo roda com modelos
abertos, a GTX 1650 / i7-11800H locais e a T4 gratuita do Kaggle.

### Horas de T4 no Kaggle (livro de custos, `kaggle quota`; não ficam nos arquivos de run)

Do `docs/estado-e-decisao.md`, "Orçamento de computação", e do log de pesquisa 10.0. Os arquivos de
run guardam o tempo do comando (`seconds.total`), menor que a sessão do Kaggle; os dois aparecem
quando o arquivo tem.

| Run | Sessão no Kaggle (h) | Tempo do comando no arquivo | Arquivo |
|---|---|---|---|
| notas do granite no treino | 3,93 | sem total registrado | `runs/label_train_granite.json` |
| notas do gte no treino (FiQA) | 1,65 | sem total registrado | `runs/label_train_gte.json` |
| Fase 3, gte | 0,54 | 1.841 s (0,51 h) | `runs/lora_k1_gte.json` |
| Fase 3, conjunto | 0,57 | 1.871 s (0,52 h) | `runs/lora_k1_ensemble.json` |
| Fase 3b, gte | 0,76 | 2.644 s (0,73 h) | `runs/lora_3b_gte.json` |
| Fase 3b, conjunto | 0,73 | 2.550 s (0,71 h) | `runs/lora_3b_ensemble.json` |
| Fase 4 | 0,16 | 476 s (0,13 h) | `runs/memory_moe_ensemble.json` |
| Teste de ambiente | 0,03 | — | nenhum |
| B3, duas torres | 1,68 | 6.052 s (1,68 h) | `runs/both_towers.json` |
| B1, LoRA no bge-base | 0,69 | 2.469 s (0,69 h) | `runs/lora_k1_base.json` |
| Bloco L: dados GPL, curva de rótulos, treino GPL (três sessões) | 2,01 + 2,12 + 2,21 = 6,34 | 7.075 s (1,97 h), 7.441 s (2,07 h), 7.869 s (2,19 h) | `runs/gpl_data.json`, `runs/label_curve.json`, `runs/gpl_train.json` |
| B5, congelamento do teste (notas dos professores nos candidatos do teste) | 1,42 (sessão de 5.115 s) | 5.013 s (1,39 h) | `runs/final_frozen.json` |
| **Total** | **18,95 de 30** (11,05 restantes) | | |

O livro de custos não liga cada uma das três sessões do bloco L a um run específico. Antes do D22
foram usadas 11,19 h; os runs listados somam 10,74 h, então cerca de 0,45 h foram tentativas
interrompidas sem arquivo em `runs/` (conta feita a partir do livro de custos, não registrada em
lugar nenhum).

CPU local: cerca de 9 h no total (livro de custos). Por run de CPU, pelo `seconds.total` dos arquivos
(`lora_supervised`, `output_adapter`, `output_adapter_balanced`, `k1_dropout`, `memory_variants`,
`memory_diagnostics`, `memory_lab_ensemble`, `rerank_dev`, `label_quality`; juntos 15.783 s,
4,38 h): A7 1,09 h, mapa de saída 0,15 h,
balanceado 0,08 h, dropout 1,79 h, variantes da memória 0,47 h, diagnósticos da memória 0,33 h,
memory-lab 0,22 h, rerank-dev 0,21 h, qualidade dos rótulos 2,1 min. O `runs/final_test.json` não tem
campo de tempo (o log diz menos de 2 min).

### Custo na consulta

Os sistemas que ganharam somam um cross-encoder sobre 50 pares (pergunta, documento) por pergunta.

| Sistema | Chamadas ao professor por pergunta | Tempo por pergunta | Fonte |
|---|---|---|---|
| Híbrido (referência), híbrido + memória | 0 | não medido por pergunta | — |
| `fuse_gte`, `rerank_gte`, `fuse_gte_memory` | 50 pares (gte, 150M) | GTX 1650: 2,3 a 3,8 s; T4: 1,1 s (FiQA); CPU local: 16 a 24 s | `runs/rerank_dev.json` `latency` (GPU pela vazão da rotulagem; CPU medida com outro processo rodando junto; uma rodada anterior sem ele mediu 12,8 a 19,4 s) |
| `fuse_gte` nos candidatos do teste, T4 | 50 pares | 1,2 a 2,0 s (25,3 / 26,6 / 40,5 pares/s) | `runs/final_frozen.json` `teacher_runs.gte.test` (tempo por pergunta calculado como 50 / vazão) |
| `fuse_ensemble`, `rerank_ensemble` | 100 pares (dois professores) | cerca do dobro (GTX 1650 4,6 a 7,6 s; T4 FiQA 2,5 s; CPU 30 a 47 s) | `runs/rerank_dev.json` `latency` |
| `cascade_margin_fuse_gte_0.5` | 50 pares em metade das perguntas | metade do `fuse_gte` em média | `runs/final_frozen.json` `cascade_changed` (162 / 150 / 324 perguntas de teste fundidas) |

Por ganho: no teste, o `fuse_gte` compra +4,10 com uma chamada de cross-encoder de 150M por pergunta;
o `fuse_ensemble` compra mais +0,07 com uma segunda; a cascata guarda +2,90 com metade das chamadas.

Custo da memória sem rótulo (sem professor na consulta): cada pergunta nova no log custa as notas de
dois professores em 50 pares (de 2,5 s no FiQA a 4,0 s no NFCorpus na T4, calculado como 50 /
vazão a partir das vazões de notas do teste em `runs/final_frozen.json` `teacher_runs`; 4,6 a 7,6 s
na GTX 1650, `runs/rerank_dev.json` `latency`) e um vetor livre de 60 passos (12,6 s para as 8.789 perguntas de treino na CPU,
`runs/cpu_timing.json`, `fit_free_60` por dataset). Na consulta, soma um kNN sobre o log.

## 6. Ressalvas que mudam a leitura dos ganhos

- **Metades do dev pequenas.** A `report` tem 162 / 50 / 250 perguntas. As 50 do SciFact deixam a
  maior parte das diferenças no SciFact do dev indistinguível do ruído (desvio entre sementes no
  SciFact de até 1,6 ponto na 3b).
- **Maldição do vencedor da `select` para a `report`.** Todo ganho no dev foi escolhido na `select` e
  medido na `report`; o encolhimento aparece (memória +0,79 na `select` contra +0,60 na `report`; a
  fase 3 perdeu 0,37 e 0,84 ponto do ponto escolhido da grade para sementes novas). A própria fase 3
  escolheu no dev inteiro. Várias grades (k e λ da memória, ajustes do vetor livre, tau do
  `capacity`) foram fixadas depois de diagnósticos no dev inteiro, o que favorece esses braços na
  `report`.
- **A `report` não é totalmente nova para os braços com professor.** Os professores foram escolhidos
  no dev inteiro na fase 2a; só o beta foi escolhido na `select`. O LOO (+3,32) é a estimativa mais
  limpa do dev.
- **Alpha e beta escolhidos de novo no dev inteiro para o teste.** Os sistemas congelados escolheram
  alpha e beta no dev inteiro (o dobro de perguntas, mesmas grades), então podem diferir das escolhas
  do 5.16 (`checks` no `runs/final_frozen.json`). A nota do dev nessas escolhas, dentro da amostra
  (`fuse_gte` 54,81 contra `hybrid` 50,19), é otimista; o teste é a única estimativa limpa.
- **Os números do híbrido no teste já eram conhecidos.** A fase 1 avaliou o híbrido denso + BM25 no
  teste (36,46 / 72,92 / 41,50) para validar o harness. O híbrido congelado usa os mesmos alphas e
  reproduz esses números; nada foi escolhido a partir deles, e nenhum outro braço tinha tocado o
  teste.
- **Pares do professor em cache no dev.** Onde um primeiro estágio diferia do rotulado antes, os pares
  sem nota do professor saíram da lista; isso favorece a referência híbrida em no máximo 0,08 (dev) e
  0,37 (LOO) e prejudica os braços com memória. No teste, todos os pares foram notados (0 faltando).
- **Contaminação do granite.** O card do granite não lista todos os dados de treino; os três datasets
  não estão entre as fontes citadas, mas isso não está confirmado. Se o granite viu esses rótulos,
  todo resultado do conjunto fica mais fraco como afirmação sem rótulo. Os dados de treino do gte
  também não foram conferidos. O braço primário usa só o gte.
- **Não determinismo do CUDA.** O treino em CUDA não é reproduzível bit a bit; pontos da grade mudam
  cerca de 0,1 entre rodadas, então o desvio entre sementes é um limite inferior. CPU e T4 diferem na
  terceira casa decimal da perda, o bastante para mudar escolhas em grades achatadas (k da memória de
  20 para 50 num empate de 0,04).
- **Uma semente onde indicado.** O B3 (duas torres) tem uma semente; o L3 com 1% e 10% tem uma; o L3
  com 100% e o GPL têm duas. Quando `same_pick_both_ways` é falso (B3, mapa de saída, GPL), a direção
  inversa não é estimativa válida e não é usada.
- **Multiplicidade no dev.** A 3b reporta 36 p-valores descritivos sem correção. Só as secundárias do
  teste têm correção de Holm.
- **Premissas.** Os únicos ganhos significativos no teste usam o professor na consulta, que o cenário
  original excluía (D22). Nas premissas originais, o resultado do projeto é negativo (caminho E).
- **Escopo.** Três datasets pequenos em inglês, um modelo base de 33M, dois professores de 150M. O
  índice conjunto dos três corpus previsto no plano não foi implementado. Um 4º dataset para validação
  externa não rodou; o teste destes três datasets já foi gasto.
