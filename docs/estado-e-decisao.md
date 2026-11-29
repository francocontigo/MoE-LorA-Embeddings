# Estado do projeto e ponto de decisão (29/11/2026)

Documento de parada: onde o projeto está, o que os resultados sustentam, os caminhos possíveis
para o artigo, o orçamento de computação e o que falta decidir. Os detalhes de cada fase estão no
`README.md` (português) e o material para o artigo em `docs/research-log.md` (inglês). Todo número
abaixo vem de um arquivo em `runs/`, citado ao lado.

## Em uma frase

Nas premissas originais (encoder de 33M, índice de documentos congelado, treino sem rótulo humano),
nenhum aprendiz bate o modelo base na metade `report` do dev, nem com rótulos, nem num encoder de
110M, nem treinando as duas torres, nem no espaço de saída; a memória de perguntas passadas ganha no
denso e some no híbrido. Por isso o dono soltou as premissas (D22, 29/11): o artigo passa a ser
"primeiro estágio + professor + rotulagem sem rótulo humano". No teste pré-registrado, rodado uma
vez em 29/11, fundir as notas do gte com o híbrido ganhou +4,10 de nDCG@10 na média dos três
datasets (IC 95% [3,30; 4,90], p 0,0001), com ganho em todos (`runs/final_test.json`).

## O que foi feito

| Fase | O que | Resultado | Fonte |
|---|---|---|---|
| 0 | Projeto, limites de 2 GB de VRAM e 8 GB de RAM impostos em código | ok | `tests/test_smoke.py` |
| 1 | Baselines no teste, só para validar o harness | reproduz os números publicados | `runs/baselines.json` |
| 2a | Escolha do professor no dev | conjunto gte + granite aprovado | `runs/teacher_dev.json` |
| 2b | Notas dos professores nas perguntas de treino (439 mil pares por professor) | feito, gte e granite | `runs/label_train_*.json` |
| 3 | Um LoRA de consulta destilado (K=1) | portão aprovado no dev inteiro, ganho sem significância | `runs/lora_k1_*.json` |
| ext. 1 | Juiz sem rótulo (o professor escolhendo a configuração) | tau de 0,53 a 0,67 com os rótulos | `runs/lora_k1_*.json` |
| ext. 2 | Mudança do corpus (documentos indexados depois do treino) | inconclusivo | `runs/drift_gte.json`, `runs/drift_ensemble.json` |
| — | Justificativa da lista de candidatos | denso + BM25 tem o maior teto no dev | `runs/fusion_dev.json` |
| 3b | Variações do aluno, dev dividido em metades `select` e `report` | só a memória se repete | `runs/lora_3b_*.json` |
| 4 | Experts de memória por grupo de perguntas | portão reprovado: uma memória única basta | `runs/memory_moe_ensemble.json` |
| A0 | Diagnósticos viram comandos (vetor livre, perda, Rocchio, CSLS, twostage escalado, tempos de CPU) | vetor livre +5,52 na `report`; o resto sem ganho | `runs/free_ceiling_*.json` e outros (log 5.10) |
| A1 + A4 | Memória no híbrido, LOO nas 8.789 perguntas de treino, estratificação, suavidade | regra D21 disparou: some no híbrido, caminho E | `runs/memory_lab_ensemble.json` |
| — | Sensibilidade ao peso da fusão (alpha) | nenhuma escolha justa de alpha dá ganho no híbrido | `runs/memory_lab_ensemble.json` `hybrid_alpha` |
| A7, B1, B3, ext. 3 | Controles do negativo: LoRA supervisionado, bge-base, duas torres, mapa no espaço de saída, amostragem balanceada, dropout | nenhum bate o base | log 5.13 |
| — | 54 variantes da memória (temperatura, PCA, portões) | regra mantém o caminho E | `runs/memory_variants.json` |
| — | Diagnósticos da memória (deixar um dataset de fora, espaço dos vizinhos, acordo dos professores, estabilidade) | regra mantém o caminho E; a memória só funciona com perguntas do próprio dataset | `runs/memory_diagnostics.json`, log 5.15 |
| L1 | Qualidade das notas dos professores contra os rótulos de treino | conjunto 54,5 contra 52,0 do primeiro estágio (nDCG@10 no treino); teto da lista 75,6; no NFCorpus o gte fica abaixo do primeiro estágio | `runs/label_quality.json`, log 5.17 |
| L3 | Curva de rótulos: duas torres supervisionadas com 1%, 10% e 100% dos rótulos de treino (referência; quebra a premissa sem rótulo) | nenhuma fração bate o base sem treino na `report`. Com 100%: denso −0,76, híbrido +1,14 (p 0,15), híbrido + fusão com o gte −0,25. Com 1%, o denso perde 3,80 | `runs/label_curve.json`, log 5.18 |
| L2 | GPL: perguntas sintéticas notadas pelos dois professores, duas torres com MarginMSE | reprovado pela regra fixada antes do resultado (GPL + fusão contra base + fusão, ≥ +0,5 e p < 0,05 na `report`): GPL + fusão −0,86 (p 0,052), híbrido −0,81, denso −0,98. Perde mais no FiQA. O candidato ao teste continua sendo o híbrido base + fusão com o gte | `runs/gpl_data.json`, `runs/gpl_train.json`, log 5.18 |
| D22 | Professor na consulta: reordenar, fundir notas, cascata | **regra aprovada**: fusão com o gte +5,18 na `report` (p = 0,0001), +3,32 no LOO; candidato ao teste | `runs/rerank_dev.json`, log 5.16 |
| 5, 6 | Reatribuição, crescimento | saíram | plano |
| B5 | Congelamento dos sistemas do teste: alpha e beta no dev inteiro, notas dos dois professores nos candidatos do teste (rótulos do teste não lidos) | 0 pares faltando; alpha do híbrido igual ao da fase 1 | `runs/final_frozen.json`, log 5.19 |
| 7 | Teste único pré-registrado (`docs/preregistration.md`, com o sha256 do congelado) | **H1 aprovada**: fusão com o gte contra o híbrido +4,10 [3,30; 4,90], p 0,0001; NFCorpus +1,26, SciFact +4,93, FiQA +6,11. 5 de 6 secundárias significativas depois de Holm; a memória não (+0,25, p 0,36) | `runs/final_test.json`, log 5.19 |

## Resultados principais

nDCG@10 denso na metade `report` do dev (162 / 50 / 250 perguntas), conjunto gte + granite como
professor, diferença para o modelo base (média dos três datasets 50,96):

| Sistema | Diferença na média | Fonte |
|---|---|---|
| LoRA de consulta da fase 3 | -0,04 | `runs/lora_3b_ensemble.json` |
| Metade do ajuste da fase 3 (`wise`) | +0,34 | `runs/lora_3b_ensemble.json` |
| LoRA maior, 1 época (`capacity`) | -0,69 | `runs/lora_3b_ensemble.json` |
| Regressão a vetores livres (`twostage`) | -0,47 | `runs/lora_3b_ensemble.json` |
| MoE de LoRAs por grupo (desenho original) | -0,10 | `runs/memory_moe_ensemble.json` |
| Memória única de perguntas passadas | +0,60 (p = 0,21 na média; NFCorpus p = 0,005) | `runs/memory_moe_ensemble.json` |
| Memória com 4 grupos | +0,64 (empata com a única, p = 0,71) | `runs/memory_moe_ensemble.json` |

Controles do negativo (escolha na `select`, média das sementes na `report`, contra o base do mesmo
encoder; "quebra premissa" = lê rótulos de treino ou reindexa, serve só de referência):

| Controle | Quebra premissa | Sementes | Diferença na média (p) | Fonte |
|---|---|---|---|---|
| LoRA de consulta supervisionado (rótulos de treino), bge-small | sim | 3 | -0,28 (0,73) | `runs/lora_supervised.json` |
| O mesmo LoRA sem rótulo no bge-base (110M), contra o bge-base | não | 3 | -0,94 (0,14) | `runs/lora_k1_base.json` |
| As duas torres, ajuste completo supervisionado, corpus reindexado | sim | **1** | -1,71 (0,12) | `runs/both_towers.json` |
| Mapa no espaço de saída, q' = norm(q + f(q)), estilo Q-REACT | não | 3 | 0,00 (1,00); -0,70 contra a memória (p = 0,09) | `runs/output_adapter.json` |
| O mesmo mapa com lotes balanceados por dataset, contra o proporcional | não | 3 | -0,06 (0,80) | `runs/output_adapter_balanced.json` |
| LoRA da fase 3 com o dropout do backbone desligado, contra ligado | não | 3 | -0,30 (0,47) | `runs/k1_dropout.json` |

- Com rótulos de treino, o LoRA de consulta continua abaixo do base: os 12 pontos da grade ficam
  abaixo dele na `select`. O sinal sem rótulo não é o que limita.
- O bge-base sozinho é melhor que o bge-small (51,92 contra 50,96 na `report`), mas o LoRA perde
  0,94 contra ele.
- As duas torres sobem no NFCorpus (+1,76) e caem no SciFact e no FiQA. Uma semente só, cortada
  para caber nas 3 h do Kaggle.
- O mapa de saída ajusta a perda de treino tanto quanto o LoRA (corta 42% a 60% no treino e 28% a
  46% no dev, contra 41% a 53% e 26% a 41% do LoRA, `runs/fit_diag_ensemble.json`) e transfere do
  mesmo jeito. Os vetores livres cortam 81% a 92% (`runs/free_ceiling_ensemble.json`).
- Leitura: o limite é generalizar a correção que o professor faz em cada pergunta para perguntas
  novas, não a fonte do rótulo, a escala, a torre congelada ou a forma da perda.

A memória no híbrido (denso + BM25), diferença para o base híbrido na média:

| Como o peso da fusão (alpha) é escolhido | `report` | LOO (8.789 perguntas de treino) | Fonte |
|---|---|---|---|
| alpha do híbrido implantado (`runs/teacher_dev.json`) | -0,01 (p = 0,98) | +0,08 [-0,12; 0,27] | `runs/memory_lab_ensemble.json` |
| alpha escolhido na `select`, por braço e dataset | +0,04 [-0,37; 0,45] | -0,09 [-0,26; 0,08] | `hybrid_alpha` |
| melhor das 54 variantes na `select` (k 50, λ 0,25, portão em 0,7) | +0,01 [-0,39; 0,42] | -0,10 [-0,26; 0,06] | `runs/memory_variants.json` |
| denso, para comparar (sem BM25) | +0,70 (p = 0,14) | +0,94 [0,65; 1,23] | `runs/memory_lab_ensemble.json` |

Um alpha único para os dois braços chega a +1,44 na `report` em 0,9, mas é o melhor de 11 valores
escolhido olhando a `report`, e mede sobretudo o base fora do próprio melhor alpha (1,17 abaixo
dele, contra 0,21 da memória). Não é resultado.

Diagnósticos da memória (`runs/memory_diagnostics.json`, log 5.15): no LOO denso, a memória feita só
com perguntas dos outros dois datasets dá +0,01, contra +0,94 com as do próprio dataset; 61% a 99%
dos vizinhos vêm do próprio dataset. O FiQA, o maior log, não ganha nada da própria memória no LOO
(−0,06). Os dois professores discordam bastante dentro do top-50 (tau de Kendall mediano 0,43 a
0,48), mas filtrar ou pesar o log pelo acordo não ajuda. Os resíduos são estáveis a trocar 10 dos 50
candidatos (cosseno 0,87 a 0,89). Vizinhos por TF-IDF ou por fusão das duas listas ajudam um pouco
no denso e nada no híbrido.

Professor na consulta (D22), diferença para o híbrido, `runs/rerank_dev.json`, log 5.16:

| Sistema | `report` (p) | LOO [IC 95%] |
|---|---|---|
| híbrido + memória | +0,04 (0,84) | −0,09 [−0,26; 0,08] |
| reordenar o top-50 com o gte | +4,50 (0,0008) | +1,55 [0,94; 2,16] |
| reordenar com o conjunto gte + granite | +5,31 (0,0001) | +2,61 [2,08; 3,14] |
| **fundir notas do gte com o híbrido (escolhido pela regra)** | **+5,18 (0,0001)** | **+3,32 [2,90; 3,75]** |
| fundir notas do conjunto | +4,26 (0,0001) | +3,14 [2,77; 3,52] |
| fundir gte + memória | +4,12 (0,0001) | +3,04 [2,70; 3,39] |

- Fundir é melhor que só reordenar: reordenar perde no NFCorpus e no SciFact no LOO, fundir nunca.
- Com o professor na consulta, a memória não acrescenta nada.
- Cascata sem rótulo (professor só nas perguntas em que o primeiro estágio tem menor margem entre o
  1º e o 2º documento): com metade das perguntas, 82% do ganho na `report` e 69% no LOO; com 70%
  das perguntas, 85% no LOO.
- Latência do gte no top-50 por pergunta: 2,3 a 3,8 s na GTX 1650, 1,1 s no T4, 16 a 24 s na CPU
  local (medida com outro processo rodando junto; antes, sem ele, 12,8 a 19,4 s).
- Ressalvas: as notas do professor só existem para os pares rotulados antes; pares fora do cache
  saem da lista, o que favorece o híbrido em no máximo 0,08 (dev) e 0,37 (LOO). Os professores
  foram escolhidos no dev inteiro na fase 2a, então a `report` não é totalmente nova; o LOO é a
  estimativa mais limpa.

Referências de escala:

- O professor reordenando o top-50 fica 1,38 / 2,99 / 6,41 pontos acima do melhor híbrido base no
  dev inteiro (`runs/teacher_dev.json`): existe ganho a capturar, e nenhum aluno captura.
- Um vetor de consulta livre por pergunta, ajustado ao professor, chega a +5,52 na média da
  `report` (`runs/free_ceiling_ensemble.json`): o índice congelado não é o teto. É transdutivo
  (usa o professor nas próprias perguntas avaliadas), um teto e não um método.
- No teste da fase 1, o híbrido denso + BM25 do próprio base já faz 36,46 / 72,92 / 41,50, acima do
  arctic-embed-m-v2.0 (305M; 35,9 / 71,8 / 44,0 publicado) no NFCorpus e no SciFact
  (`runs/baselines.json`). Esse resultado é do base, não do método.

## O que os resultados sustentam

| Afirmação | Estado | Fonte |
|---|---|---|
| LoRA de consulta destilado sem rótulo (esta receita) melhora o bge-small | **Não sustentada** | `runs/lora_3b_*.json` |
| O negativo vem do sinal sem rótulo, da escala, da torre congelada ou da forma do adaptador | **Não sustentada**: supervisionado, 110M, duas torres e mapa de saída também não batem o base | log 5.13 |
| Experts por grupo batem uma memória única | **Não sustentada** | `runs/memory_moe_ensemble.json` |
| A memória melhora o denso | **Sustentada no LOO** (+0,94, IC 0,65 a 1,23); fraca na `report` (+0,60, p = 0,21) | `runs/memory_lab_ensemble.json`, `runs/memory_moe_ensemble.json` |
| A memória melhora o híbrido | **Não sustentada**, nem com alpha escolhido na `select` nem com 54 variantes | `runs/memory_lab_ensemble.json`, `runs/memory_variants.json` |
| A memória é um cache de quase duplicatas | **Não**: 65,4% do ganho LOO vem de vizinhos com cosseno ≥ 0,90, abaixo dos 70% da regra | `runs/memory_lab_ensemble.json` |
| O ganho da memória cresce com o log | **Fraca**: o ponto de 100% é um só e o (k, λ) foi escolhido nele | `log_size_curve` |
| O ganho se repete entre professores | **Fraca**: leituras correlacionadas (o gte está no conjunto) | `runs/lora_3b_*.json` |
| O índice congelado não é o teto | **Sustentada** como teto transdutivo | `runs/free_ceiling_*.json` |
| O professor escolhe a configuração sem rótulo | **Parcial** (tau 0,53 a 0,67; custa 0,22 a 0,60 ponto) | `runs/lora_k1_*.json` |
| O adaptador não perde efeito em documentos indexados depois | **Inconclusiva** | `runs/drift_*.json` |
| A memória vale em outros encoders | **Sustentada no e5-small-v2** (regra fixada antes): LOO denso +1,40 [1,07; 1,74], híbrido +0,21 [0,01; 0,40]; no híbrido o ganho encolhe ~85%, mas não zera. API fechada não testada | `runs/memory_encoder_e5.json` |
| A memória transfere entre domínios | **Não**: memória dos outros datasets dá +0,01 no LOO denso | `runs/memory_diagnostics.json` |
| Fundir as notas do professor com o híbrido melhora a busca (premissas do D22) | **Sustentada no teste**: +4,10 [3,30; 4,90], p 0,0001 (dev: +5,18 na `report`, +3,32 no LOO) | `runs/final_test.json`, `runs/rerank_dev.json` |

## Ressalvas que valem para tudo

- Tudo é no dev, menos a linha 7 da tabela "O que foi feito". O teste já foi gasto (uma rodada, 29/11); os
  números do híbrido no teste já eram conhecidos desde a fase 1, e nada foi escolhido a partir deles.
- A metade `report` do SciFact tem 50 perguntas; quase nada se distingue nela.
- Parte das escolhas veio de diagnósticos no dev inteiro (grade da memória, ajustes dos vetores
  livres, escolhas da fase 3), o que favorece um pouco esses sistemas na metade `report`.
- As duas torres (B3) têm uma semente só. Quando as duas direções da seleção escolhem configurações
  diferentes (duas torres, mapa de saída), o número na direção inversa não vale e não é citado.
- CPU e T4 diferem na terceira casa decimal da perda; em grades achatadas isso muda a escolha.
- O granite pode ter visto esses datasets no treino; o card não lista todos os dados da IBM.
- Treino em CUDA não é reproduzível bit a bit; pontos da grade mudam cerca de 0,1 entre rodadas.
- Algumas citações do plano original não se confirmaram pelo resumo dos artigos e precisam de fonte
  no texto completo antes de entrar no artigo (lista no `docs/research-log.md`, seção 7.12).

## Caminhos para o artigo

O caminho E (estudo empírico) é o estado atual nas premissas antigas: as regras fixadas antes dos
runs (D21) descartaram os caminhos centrados na memória.

| Caminho | O que é | Estado |
|---|---|---|
| E. Estudo empírico (premissas antigas) | Nenhum aprendiz no lado da consulta bate o base na `report`; os controles (supervisionado, 110M, duas torres, mapa de saída) mostram que o negativo não é da fonte do rótulo nem da escala; a memória ganha no denso e o BM25 já cobre esse ganho. O negativo vale para estas receitas; os controles dizem até onde ele vai além delas | resultados prontos no dev; falta o teste |
| Depois do D22: primeiro estágio + professor + rotulagem sem rótulo humano | O professor entra na consulta (reordenar, cascata), os documentos podem ser reindexados, e o método continua sem rótulo humano: o professor rotula perguntas do log e perguntas sintéticas. Rótulos de treino entram só como referência e na curva de eficiência | teste feito: fusão com o gte +4,10; nenhum treino (L2, L3) ajudou |

A memória não treina o encoder, mas cada pergunta nova do log custa as notas de dois juízes em 50
pares (cerca de 2,8 s de T4 ou 4,6 a 7,5 s de GTX 1650, pelas vazões de `runs/label_train_*.json`
e `runs/teacher_dev.json`) e um vetor livre de 60 passos. Apagar uma pergunta é apagar uma linha.
Ela serve a uma busca só densa (por exemplo, embedding de API fechada sem índice léxico), caso que a
regra do híbrido não cobre.

### Próxima etapa (plano, sem resultados)

1. `rerank-dev` (feito, log 5.16: a fusão com o gte passou na regra): reordenar com o professor, fundir as notas do professor com o primeiro
   estágio e cascatas (professor só em parte das perguntas) sobre o híbrido, com e sem memória, no
   dev e no LOO, medindo a latência. Regra fixada antes do resultado (`RR_RULE` no `run.py`): o
   melhor braço na `select` só vira candidato ao teste se ganhar do híbrido por +0,5 ou mais na
   média da `report`, com p < 0,05, e com o IC do LOO acima de 0.
2. Bloco L, rotulagem (o método continua sem rótulo humano):
   - L1 (CPU): qualidade das pseudo-notas dos professores contra os rótulos de treino; notas suaves
     contra notas duras.
   - L2 (Kaggle, ~7 h): perguntas sintéticas a partir dos documentos (doc2query, estilo GPL)
     rotuladas pelos dois professores; as duas torres treinadas nelas, com o corpus reindexado; as
     mesmas perguntas aumentam o log da memória.
   - L3: curva de eficiência de rótulos: supervisionado com 1%, 10% e 100% dos rótulos de treino
     contra o método sem rótulo.
3. No Kaggle também: notas do professor nos candidatos do teste e no top-100 do dev e do teste
   (~3,5 h); as duas torres com uma receita melhor e 3 sementes (~2 a 3 h).
4. Feito (log 5.19): pré-registro (`docs/preregistration.md`) e a rodada única do teste. Falta
   decidir a validação externa num 4º dataset do BEIR.

## Orçamento de computação

| Recurso | Usado | Restante | Observação |
|---|---|---|---|
| GPU do Kaggle (T4) | 18,95 h | 11,05 h de 30 h | renova em 05/12/2026 00:00 UTC (04/12, 21h em Brasília); conferido com `kaggle quota` em 29/11 depois do teste; dos ~14 h liberados para o D22, o bloco L usou 6,34 h e o B5 1,42 h |
| CPU local (i7-11800H) | cerca de 9 h | — | os `seconds.total` gravados nos runs de CPU (log 5.10 a 5.17) somam 4,85 h; o resto são rodadas refeitas e seções anteriores que o arquivo não guarda mais |
| GPU local (GTX 1650) | — | até 1 GB de VRAM liberado pelo dono (D21) | |
| Chamadas pagas (APIs, modelos) | 0 | — | tudo roda com modelos abertos |
| Agentes | cerca de 20 | — | |

Uso do Kaggle por rodada: rotulagem do granite 3,93 h; rotulagem do gte (FiQA) 1,65 h; fase 3b com o
gte 0,76 h e com o conjunto 0,73 h; fase 3 com o conjunto 0,57 h e com o gte 0,54 h; fase 4 0,16 h;
teste de ambiente 0,03 h; duas torres 1,68 h (`runs/both_towers.json`); LoRA no bge-base 0,69 h
(`runs/lora_k1_base.json`, terceira tentativa: as anteriores pararam no limite de VRAM e foram
corrigidas com codificação em lote 8, commit `5cb0c77`, e gradient checkpointing). O que falta para
fechar os 11,19 h são tentativas interrompidas, sem arquivo em `runs/`. Depois do D22: bloco L
6,34 h (três rodadas de 2,01, 2,12 e 2,21 h; `runs/label_curve.json`, `runs/gpl_*.json`) e o
congelamento do teste 1,42 h (`runs/final_frozen.json`), total 18,95 h.

## Decisões em aberto

1. ~~Métrica primária do teste (N1)~~: decidida, híbrido (D23); teste feito.
2. **Posicionamento (N7):** TTT-Embed e Q-REACT (2026) já destilam o reordenador num resíduo de
   consulta sem rótulo sobre índice congelado. O artigo é comparativo, não de mecanismo novo; os dois
   PDFs precisam ser relidos antes de escrever.
3. **Prazo** disponível para o artigo: define se o bloco L entra inteiro.
4. **4º dataset:** se entra uma validação externa num dataset do BEIR que não foi usado em nenhuma
   escolha.

## Onde está cada coisa

- Código e resultados: este repositório; cada número rastreável a um `runs/*.json` e a um commit.
- `README.md`: protocolo e resultados de cada fase, em português.
- `docs/research-log.md`: decisões, evidências, ameaças à validade e trabalhos relacionados, em
  inglês, para o artigo.
- Cache (embeddings dos documentos, notas dos professores, adaptadores): `cache/` local, fora do git,
  e o dataset privado `moe-lora-cache` no Kaggle.
- Rodadas no Kaggle: notebooks privados `moe-lora-*` na conta do projeto, executados por
  `kaggle_run.py` (repositório em commit fixo, cache restaurado, saída sempre gravada).

Para retomar no Kaggle: subir o cache atual como nova versão do dataset, copiar `kaggle_run.py` com o
commit e o comando do `run.py` desejados, enviar com `kaggle kernels push --accelerator NvidiaTeslaT4`,
baixar a saída com `kaggle kernels output`, conferir e commitar os `runs/*.json`.
