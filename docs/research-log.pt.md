# Diário de pesquisa: experts LoRA no lado da pergunta para busca híbrida sem rótulos

Versão em português de `docs/research-log.md`. Em caso de divergência, a versão em inglês é a de referência.

Este diário é a matéria-prima de um artigo. Ele registra cada decisão de desenho, a evidência por
trás dela, as alternativas consideradas, os resultados até agora (positivos e negativos) e as
ameaças à validade. Foi escrito pela primeira vez a partir do estado do repositório no commit
`2abdb00` (2026-11-28 13:48 -0300) e atualizado pela última vez em 2026-11-29 em `5cb0c77`, com
arquivos de resultado que o próximo commit adiciona (`runs/output_adapter*.json`,
`runs/memory_variants.json`, `runs/k1_dropout.json`, `runs/lora_k1_base.json`).

Convenções:

- Todos os valores de nDCG@10 estão multiplicados por 100. "Dev" é a divisão dev com rótulos; "teste" é a divisão de teste do BEIR.
- Todo número cita a fonte: um arquivo em `runs/`, um commit (hash curto) ou a lista de
  diagnósticos da seção 6 (marcada **[diag]**). Números que existem só no README ou em notas de
  trabalho são marcados **[README]** ou **[notes]** e listados de novo na seção 9.4.
- "Macro" é a média sem peso sobre NFCorpus, SciFact e FiQA.
- O plano aprovado do projeto fica fora do repositório; é citado como "o plano".

---

## 0. Estado resumido

| Fase | O que | Portão | Estado | Fonte |
|---|---|---|---|---|
| 0 | Projeto, guarda de memória (2 GB de VRAM / 8 GB de RAM) | CUDA disponível, guarda de VRAM dispara num teste | aprovado | `02e3d7b`, `tests/test_smoke.py` |
| 1 | Dados, harness de avaliação, baselines | reproduzir BM25 e bge-small publicados com diferença de até 0,5 no teste | **aprovado** | `runs/baselines.json` (`f60b4d1`) |
| 2a | Escolha do professor no dev | >= 1 ponto acima do melhor híbrido base em >= 2 de 3 datasets | **aprovado** (gte, granite, conjunto) | `runs/teacher_dev.json` (`b804e9e`) |
| 2b | Rótulos do professor nas perguntas de treino | nenhum | feito (gte e granite) | `runs/label_train_*.json` (`2abdb00`) |
| 3 | Um LoRA de consulta generalista (K=1) | média das sementes > denso base em >= 2 de 3, macro > base | **aprovado** pela regra com os dois professores, sem diferença significativa: gte +0,46 macro, conjunto +0,49 | `runs/lora_k1_gte.json` (`9989883`), `runs/lora_k1_ensemble.json` (`be19465`) |
| ext. 1 | Juiz sem rótulo | nenhum (observacional) | medido com a rodada do gte | `runs/lora_k1_gte.json` |
| ext. 2 | Mudança do corpus (drift) | nenhum | medido com gte; inconclusivo | `runs/drift_gte.json` (`7d8cb07`) |
| 3b | Um aluno melhor (braços nas metades do dev) | nenhum | medido com os dois professores: braços treinados instáveis; a memória se repete (+0,69 / +0,60 sobre o base) | `runs/lora_3b_gte.json` (`9ec7d0e`), `runs/lora_3b_ensemble.json` (`60f45fe`) |
| 4 | Experts de memória (redesenhados depois da 3b) | memória por grupo > memória única, macro p < 0,05, K > 1 | **reprovado**: uma memória única basta; o ganho cresce com o tamanho do log | `runs/memory_moe_ensemble.json` (`ed66c6f`) |
| A0 | Diagnósticos viram comandos | nenhum | feito | seção 5.10 |
| A1 + A4 | Memória no híbrido, LOO, estratos, suavidade | regra D21: híbrido ≥ +0,2 e IC do LOO acima de 0 | **reprovado**: caminho E (estudo empírico) | `runs/memory_lab_ensemble.json` (`2d50bbc`), seção 5.11 |
| — | Sensibilidade ao alpha do híbrido | nenhum | feito: nenhuma escolha justa de alpha dá ganho no híbrido | `runs/memory_lab_ensemble.json` `hybrid_alpha` (`4d962d4`), seção 5.12 |
| A7, B1, B3, ext. 3 | Controles do negativo da fase 3 (supervisionado, 110M, duas torres, mapa no espaço de saída, balanceamento, dropout) | nenhum | feito: nenhum bate o base na `report` | seção 5.13 |
| — | Variantes da memória (temperatura, PCA, portões) | regra no estilo D21 em `settings.rule` | **reprovado**: caminho E mantido | `runs/memory_variants.json`, seção 5.14 |
| — | Diagnósticos da memória (LODO, espaço dos vizinhos, acordo dos professores, estabilidade) | mesma regra | **reprovado**: caminho E mantido; a memória é do próprio domínio | `runs/memory_diagnostics.json` (`d5f111b`), seção 5.15 |
| — | Premissas soltas (D22) | regras fixadas por rodada | ver abaixo | seção 10.0 |
| — | Professor na consulta: reordenar, fusão, cascata | `RR_RULE`: report ≥ +0,5, p < 0,05, IC do LOO > 0 | **aprovado**: `fuse_gte` +5,18 na report, +3,32 no LOO, candidato ao teste | `runs/rerank_dev.json` (`d5f111b`), seção 5.16 |
| L1 | Qualidade dos pseudo-rótulos dos professores contra os rótulos de treino | nenhum (descritivo) | feito: conjunto 54,5 contra 52,0 do primeiro estágio em nDCG@10 no treino, oráculo 75,6 | `runs/label_quality.json` (`2b1c279`), seção 5.17 |
| L3 | Curva de eficiência de rótulos: duas torres supervisionadas com 1%, 10%, 100% dos rótulos de treino (referência, quebra a premissa sem rótulo) | nenhum (curva de referência) | feito: nenhuma fração bate o base sem treino na `report`; 100% dá denso −0,76, híbrido +1,14 (p 0,15), híbrido + fuse_gte −0,25 | `runs/label_curve.json` (`5602e9d`), seção 5.18 |
| L2 | GPL: perguntas sintéticas rotuladas pelos dois professores, duas torres com MarginMSE | fixado antes dos resultados (5.18): GPL + fuse_gte contra base + fuse_gte, report ≥ +0,5, p < 0,05 | **reprovado**: GPL + fuse_gte −0,86 (p 0,052), GPL híbrido −0,81, denso −0,98; o candidato continua base + fuse_gte | `runs/gpl_data.json` (`5602e9d`), `runs/gpl_train.json` (`ca21c9a`), seção 5.18 |
| 5, 6 | Reatribuição, crescimento | ver plano | saíram | o plano |
| B5 | Sistemas finais congelados: alpha/beta no dev inteiro, candidatos do teste com notas dos dois professores (rótulos do teste não lidos) | 0 pares do professor faltando, árvore limpa | feito | `runs/final_frozen.json` (`3136d06`, rodado em `65d4fff`), seção 5.19 |
| 7 | Rodada única pré-registrada no teste | H1: `fuse_gte` > `hybrid`, nDCG@10 macro, p < 0,05 (`docs/preregistration.md`, vinculante em `1cafdd0`) | **aprovado**: +4,10 [3,30; 4,90], p 0,0001; 5 de 6 secundárias significativas depois de Holm (a memória não) | `runs/final_test.json` (`cf1947d`), seção 5.19 |
| A3 (e5) | O resultado denso-contra-híbrido da memória num segundo encoder (`intfloat/e5-small-v2`) | `E5_RULE`: IC do LOO denso acima de 0 e ganho LOO no híbrido abaixo da metade do denso | **aprovado** (se repete): denso +1,40 [1,07; 1,74], híbrido +0,21 [0,01; 0,40] | `runs/memory_encoder_e5.json` (`7034523`, rodado em `36542b3`), seção 5.20 |
| ext. 3 | Adaptador do vetor de saída para embeddings de API fechada | nenhum | feito (mapa de posto baixo / MLP no estilo Q-REACT): 0,00 contra o base | `runs/output_adapter.json`, seção 5.13 |

---

## 1. Problema, cenário e afirmações

### 1.1 Problema

Busca corporativa sobre um corpus privado, com estas condições práticas:

- o único sinal de adaptação é um **log de perguntas de usuários sem rótulos de relevância**;
- o índice de documentos é caro de reconstruir, então **os embeddings dos documentos têm de ficar fixos**;
- o orçamento de hardware é pequeno (2 GB de VRAM, 8 GB de RAM);
- novos tipos de pergunta continuam aparecendo.

Sistema proposto (o plano, "Ideia central"): um recuperador híbrido congelado (BM25 ou esparso
aprendido + `BAAI/bge-small-en-v1.5`, 33M parâmetros, 384 dimensões), mais adaptadores LoRA
**só na torre de consulta**, treinados destilando as notas de um cross-encoder local sobre os 50
primeiros candidatos híbridos de cada pergunta do log. Os adaptadores são organizados como uma
mistura de experts descoberta agrupando as perguntas do log, roteada pelo centroide mais próximo
com volta ao modelo base, e que cresce aos poucos quando perguntas sem grupo se acumulam.

Idioma: inglês primeiro. Avaliação: nDCG@10 do BEIR em NFCorpus, SciFact e FiQA-2018.

### 1.2 Afirmações que esperamos fazer, e o apoio atual

| # | Afirmação | Apoio atual |
|---|---|---|
| C1a | Um LoRA só de consulta destilado de um cross-encoder sobre um log de perguntas sem rótulo (esta receita) melhora um recuperador denso de 33M sem reindexar. | **Sem apoio.** No dev inteiro parecia +0,46 (gte) / +0,49 (conjunto) (`runs/lora_k1_*.json`), mas na metade `report` é +0,06 / −0,04 (`runs/lora_3b_*.json`, seção 5.7). |
| C1b | O negativo é específico da fonte do rótulo, do tamanho do encoder, da torre de documentos congelada ou da forma da perda. | **Sem apoio** (seção 5.13). LoRA de consulta supervisionado (rótulos de treino) −0,28 macro na `report` (`runs/lora_supervised.json`); o mesmo LoRA sem rótulo no bge-base (110M) −0,94 contra o próprio bge-base (`runs/lora_k1_base.json`); duas torres com ajuste fino com rótulos de treino e reindexação −1,71, uma semente (`runs/both_towers.json`); um mapa no espaço de saída 0,00 (`runs/output_adapter.json`); perguntas sintéticas do GPL, duas torres −0,98 no denso (`runs/gpl_train.json`); duas torres com 100% dos rótulos de treino, duas sementes, −0,76 denso / +1,14 híbrido (p 0,15) (`runs/label_curve.json`). Nenhum aprendiz bate o próprio base na `report` (seção 5.18). |
| C2 | Uma mistura de experts no lado da pergunta descoberta a partir das perguntas bate um único adaptador generalista. | **Sem apoio** (fase 4, seção 5.8): nem experts de memória nem experts LoRA batem uma memória única. |
| C3 | Novos experts podem ser adicionados para novos tipos de pergunta sem prejudicar os antigos. | **Não testado** (fase 6). |
| C4 | Nível 1: bater todo modelo publicado do mesmo tamanho e o melhor híbrido do modelo base. Nível 2: bater modelos 4-10x maiores. Nível 3 (NV-Embed-v2, supervisionado): registrado, não prometido. | **Não testado** (divisão de teste reservada para a fase 7). Nota: na checagem do harness da fase 1, o híbrido base sozinho já está no nível dos números de modelo único do nível 1 ou acima (seção 5.1), então o nível 1 deve ser lido como "bater o híbrido base". |
| C5 | Um adaptador de consulta treinado sobre um retrato do corpus continua ajudando em documentos indexados depois, sem retreino. | **Inconclusivo** (`runs/drift_gte.json`, seção 5.6). |
| C6 | O professor pode substituir os rótulos do dev na escolha de modelo (juiz sem rótulo). | **Parcial.** Kendall tau 0,56-0,67 com o nDCG real do dev sobre 96 pontos da grade; escolher pelo juiz custa 0,22-0,60 de um ganho macro de 0,83 (`runs/lora_k1_gte.json`). |
| C7 | O índice de documentos congelado não é o que limita a adaptação no lado da pergunta; o aluno é. | **Primeira metade apoiada** por um comando: vetores de consulta livres chegam a +5,52 macro na `report` (`runs/free_ceiling_ensemble.json`, seção 5.10). Segunda metade refinada pela 5.13: nenhum aluno testado (LoRA, LoRA supervisionado, encoder maior, mapa de saída) transforma as correções por pergunta numa função de perguntas novas. |
| C8 | A memória no lado da pergunta melhora o híbrido implantado (denso + BM25). | **Sem apoio.** LOO denso +0,94 [0,65; 1,23], mas LOO híbrido +0,08 [−0,12; 0,27] no alpha implantado (seção 5.11), +0,04 [−0,37; 0,45] na `report` com alpha escolhido na `select` e −0,09 [−0,26; 0,08] no LOO com esses alphas (seção 5.12); 54 variantes não mudam isso (seção 5.14). No e5-small-v2 o padrão se repete por uma regra fixada antes da rodada: LOO denso +1,40 [1,07; 1,74], híbrido +0,21 [0,01; 0,40] (seção 5.20). |
| C9 | A memória transfere para outros encoders (embeddings de API fechada). | **Testado em parte** (5.20): o ganho denso se repete no e5-small-v2, um encoder aberto de outra família (LOO +1,40 [1,07; 1,74]); nenhuma API fechada foi testada. |
| C10 | Um mapa no espaço de saída sem rótulo (correção de posto baixo ou MLP do vetor da pergunta, no estilo Q-REACT) melhora o recuperador denso. | **Sem apoio**: 0,00 macro contra o base, −0,70 contra a memória (p = 0,09) (`runs/output_adapter.json`, seção 5.13). |

---

## 2. Restrições e por quê

### 2.1 Limites de hardware (impostos em código)

- **VRAM de 2 GB.** `cap_vram()` em `moe_lora/evaluate.py` define a fração do alocador do PyTorch
  para que o alocador + uma folga fixa de 0,25 GB para o contexto CUDA fiquem dentro de 2 GB;
  passar disso gera out-of-memory. Todo ponto de entrada em `run.py` chama essa função primeiro. O
  limite é uma fração da placa, então vale em qualquer GPU (GTX 1650 4 GB local, T4 16 GB do
  Kaggle). A folga de 0,25 GB do contexto foi medida em ~0,1 GB na GTX 1650 **[README]**; não foi
  medida na T4 em nenhuma rodada commitada (as rodadas depois de `4412c02` gravam `device_used_gb`
  e `reserved_now_gb` para permitir essa checagem).
- **RAM de 8 GB.** `peak_memory()` lê o pico do processo (`peak_wset` no Windows, `ru_maxrss` no
  Linux desde `4412c02`) em pontos fixos e gera erro se passar de 8 GB. Não para a rodada no
  instante em que a RAM cruza o limite.
- Um único processo na GPU (`num_workers=0`), um trabalho de GPU por vez.
- Por quê: o orçamento de implantação que o dono quer. A placa local é uma GTX 1650 4 GB; 2 GB é
  um limite deliberado, mais estrito, para que os resultados transfiram para máquinas pequenas de
  inferência.

Consequências que moldaram decisões: o professor de 568M `bge-reranker-v2-m3` só cabe em fp16
(só os pesos em fp32 têm 2,3 GB, `moe_lora/teacher.py`); o encoder esparso aprendido roda com
lote 4 porque o lote 8 bate no limite em lotes do SciFact de 512 tokens (`moe_lora/index.py`).

### 2.2 Cenário sem rótulo

O sinal de treino são só as **perguntas** de treino de cada dataset (os rótulos de relevância
delas nunca são lidos). Os rótulos são usados na divisão dev para escolha de modelo, o que o plano
justifica como realista ("a small labelled set is realistic in a company"). Os rótulos do teste
são usados uma vez no fim (e uma vez na fase 1 para checar o harness).

### 2.3 Índice de documentos congelado

Os embeddings dos documentos são calculados uma vez com o modelo base e guardados em cache; só a
torre de consulta é adaptada. Motivação corporativa: criar, trocar ou remover um expert nunca
exige reindexar o corpus; todos os experts vivem no mesmo espaço vetorial, então os experts podem
ser misturados e o sistema pode voltar ao modelo base. Custo: o aluno só consegue mover as
perguntas, nunca os documentos. A seção 6 checa quanto espaço isso deixa.

---

## 3. Protocolo

### 3.1 Datasets e divisões

Só três datasets pequenos do BEIR têm perguntas de treino separadas do teste (o plano). As revisões
do Hub estão fixadas em `moe_lora/data.py`.

| Dataset | Corpus | Treino | Dev | Teste | Notas |
|---|---|---|---|---|---|
| NFCorpus | 3.633 | 2.582 | 323 | 323 | 8 perguntas de treino e 1 do dev removidas por serem cópias de texto de divisões posteriores |
| SciFact | 5.183 | 707 | 100 | 300 | sem dev oficial: 100 perguntas de treino movidas para o dev (`random.Random(0)`); 2 perguntas de treino removidas como cópias |
| FiQA-2018 | 57.638 | 5.500 | 500 | 648 | nenhuma removida |

Fonte: `runs/baselines.json` (`queries`, `corpus`, `dropped_duplicate_queries`).

Tratamento de cópias (`data.load`): as divisões publicadas repetem alguns textos de pergunta entre
divisões. O teste fica como publicado (comparabilidade com a literatura); a cópia é removida da
divisão anterior de cada par (treino contra teste, dev contra teste, depois treino contra dev).

A avaliação é por dataset sobre o corpus daquele dataset (comparável aos números publicados). O
índice conjunto dos três corpora do plano (~66 mil documentos) como simulação corporativa **ainda
não foi implementado**.

### 3.2 Métrica e estatística

- nDCG@10 com `pytrec_eval` (ganhos do trec_eval, como BEIR e MTEB usam); uma pergunta que falta
  numa rodada conta como 0 (`moe_lora/evaluate.py`).
- Recuperação densa: top-1000 exato por produto escalar sobre embeddings normalizados.
- Teste pareado: teste de aleatorização bilateral por troca de sinal nas diferenças por pergunta,
  10.000 permutações, semente 0 (`paired_randomization`). A fase 7 do plano menciona um bootstrap
  por pergunta; o código usa troca de sinal em tudo. Decidir antes da fase 7 e manter um só.
- Sementes: o desvio padrão é o desvio amostral sobre as sementes (n-1).

### 3.3 Para que cada divisão é usada

| Divisão | Usada para | Não usada para |
|---|---|---|
| perguntas de treino (sem rótulos) | candidatos e rótulos do professor, treino, banco da memória (3b) | rótulos de relevância nunca são lidos |
| dev (rótulos) | peso da fusão alpha, escolha do professor, escolha na grade, portões das fases, diagnósticos; a partir da fase 3b, dividido nas metades select e report | - |
| teste (rótulos) | só a checagem do harness da fase 1; avaliação final uma vez na fase 7 | qualquer escolha |

### 3.4 Proteções contra vazamento no código

- `data.check_leakage` gera erro se duas divisões entre treino/dev/teste compartilham um id de
  pergunta ou um texto de pergunta normalizado; todo comando chama essa função depois de carregar.
- `teacher.candidates` gera erro se algum id de pergunta de teste for passado ("test queries cannot
  be candidates"), então nenhuma pergunta de teste é rotulada por um professor nem usada no treino.
- `lora-k1`, `drift` e `lora-3b` nunca recuperam nem avaliam uma pergunta de teste.
- `label-train` e `prepare` checam que o peso da fusão usado para montar os candidatos é igual ao
  gravado em `runs/teacher_dev.json` (`ValueError` caso contrário).
- Cache estrito do professor (desde `b43225c`): só `label-train` e `teacher-dev` podem dar nota a
  pares; os comandos de treino leem o cache e falham se mais de 0,1% dos pares faltarem
  (`teacher.MISSING_MAX`), senão descartam o par faltante e gravam `missing_pairs`.
- Os adaptadores ficam ligados à rodada que os produziu por sha256 (desde `b43225c`); `drift` e
  `lora-3b` recusam um adaptador que não confere.
- Testes: `tests/test_smoke.py` cobre vazamento, resposta conhecida do nDCG, fusão, perda de
  destilação e padding, máscara de negativos, cache estrito, juiz, metades do dev, deslocamento da
  memória, escala do LoRA.

### 3.5 Portões pré-registrados

| Fase | Portão (fixado antes de rodar) | Onde |
|---|---|---|
| 1 | BM25 e denso com diferença de até 0,5 do nDCG@10 publicado no teste nos 3 datasets | `run.py` `TOLERANCE`, `GATED` |
| 2a | professor reordenando os 50 primeiros da fusão bate o melhor híbrido base no dev por >= 1 ponto em >= 2 de 3 datasets | `run.py` `GATE_POINTS`, `GATE_DATASETS` |
| 3 | nDCG@10 denso no dev, média das sementes, acima do denso base em >= 2 de 3 datasets E macro acima do macro base; p-valores só informativos | `run.py` `K1_GATE` |
| 3b | sem portão: mede e escolhe o aluno da fase 4 | README |
| 4 | MoE bate K=1 no dev com teste pareado, senão relatar que um LoRA basta | o plano |
| 6 | um novo expert nasce sozinho; o FiQA não cai; novos domínios sobem | o plano |
| 7 | tabelas geradas de `runs/*.json`; ganhos declarados só com p < 0,05 contra o baseline do nível | o plano |

Note a tensão entre o portão da fase 3 (não exige significância) e a regra da fase 7 do plano
(p < 0,05). A fase 3 passou pela própria regra; pela regra da fase 7 só o NFCorpus contaria.

### 3.6 Metades do dev a partir da fase 3b

`data.dev_halves`: ids das perguntas do dev ordenados pelo sha1 de `"<dataset>:<id>"`, cortados no
meio; a `select` fica com a metade menor. Tamanhos: NFCorpus 161 / 162, SciFact 50 / 50, FiQA
250 / 250 (derivados dos tamanhos do dev acima). Toda escolha da fase 3b usa a `select`; todo
número e p-valor relatado usa a `report`. A fase 3 (`lora-k1`) continua usando o dev inteiro, como
registrado.

### 3.7 Uso do teste

A divisão de teste foi avaliada exatamente uma vez, na fase 1 (`runs/baselines.json`), para checar
que o harness reproduz os números publicados. Essa rodada também gravou números de teste dos
híbridos, então esses valores já foram vistos; nada foi ajustado com eles (os alphas são escolhidos
no dev). A próxima avaliação no teste é a fase 7.

---

## 4. Registro de decisões

Cada entrada: data (do commit ou da aprovação), decisão, alternativas, evidência, consequência.

### D1. Cenário: log de perguntas sem rótulo, inglês, limites rígidos de hardware (2026-11-27)
- **Decisão:** o cenário principal é "só perguntas, sem rótulos de relevância", inglês primeiro;
  2 GB de VRAM e 8 GB de RAM impostos em código.
- **Alternativas:** ajuste fino com rótulos (não é a situação da empresa); multilíngue primeiro.
- **Evidência:** escolha do dono; plano, "Contexto".
- **Consequência:** pseudo-rótulos de um cross-encoder local; professores limitados ao que cabe em
  2 GB. Commits `7462bac`, `02e3d7b`, `b92b1c6`.

### D2. Modelo base e índice de documentos congelado (2026-11-27)
- **Decisão:** `bge-small-en-v1.5` (33M) congelado; LoRA só na torre de consulta; embeddings dos
  documentos calculados uma vez.
- **Alternativas:** ajuste fino das duas torres (exige reindexar; Jain et al. 2601.04646 relatam
  uma perda pequena para só a consulta, número não verificado a partir do resumo); um base maior
  (não deixa espaço para professor e treino dentro de 2 GB).
- **Evidência:** tabela do plano (RouterRetriever 2409.02685; Jain et al. 2601.04646).
- **Consequência:** um adaptador sem treino (B = 0) reproduz exatamente o modelo base; isso é usado
  como o braço "base" em toda rodada (mesmo caminho de código).

### D3. Datasets, dev do SciFact, remoção de cópias (2026-11-27)
- **Decisão:** NFCorpus, SciFact, FiQA; dev do SciFact = 100 perguntas de treino (semente 0);
  textos repetidos removidos da divisão anterior.
- **Alternativas:** outros conjuntos do BEIR (sem perguntas de treino separadas); manter as cópias
  (vazamento).
- **Evidência:** tamanhos das divisões em `runs/baselines.json`; commit `cf10ab6`.
- **Consequência:** o dev do SciFact vem da distribuição de treino e é pequeno (100; 50 por metade).

### D4. Checagem do harness no teste (portão da fase 1) (2026-11-27)
- **Decisão:** aceitar o harness: BM25 e denso com diferença de até 0,5 do publicado nos 3
  datasets.
- **Evidência:** `runs/baselines.json` (rodado em `b21eca6`, commitado em `f60b4d1`); tabela 5.1.
- **Consequência:** os números publicados dos níveis são comparáveis aos nossos; o teste agora fica
  fechado até a fase 7.

### D5. Fusão convexa em vez de RRF, alpha no dev (2026-11-27)
- **Decisão:** combinação convexa com normalização min-max, alpha em {0, 0,1, ..., 1} escolhido no
  dev.
- **Alternativas:** RRF (k = 60).
- **Evidência:** literatura antes de rodar (Bruch et al. 2210.11934: CC supera RRF dentro e fora
  do domínio, verificado a partir do resumo). Depois de rodar, no teste (visto só na fase 1): a
  convexa bate o RRF em 5 de 6 células (par, dataset); o RRF ganha em denso+esparso no SciFact
  (72,03 contra 71,27). O RRF de denso+BM25 no FiQA (36,30) fica abaixo do denso sozinho (40,35)
  (`runs/baselines.json`).
- **Consequência:** alpha = 0,5 / 0,7 / 0,8 para denso+BM25 e 0,4 / 1,0 / 0,7 para denso+esparso
  (`runs/baselines.json`).

### D6. Lista de candidatos do professor: 50 primeiros da fusão convexa denso+BM25 (2026-11-28)
- **Decisão:** os professores reordenam os 50 primeiros da fusão denso+BM25.
- **Alternativas:** fusão denso+esparso aprendido; só denso; 100 primeiros (otimização 2b do
  professor, não testada).
- **Evidência (depois do fato, `runs/fusion_dev.json`, `7c6db02`):** denso+BM25 tem o maior teto
  oráculo macro nos 50 primeiros (75,82 contra 74,58 do denso+esparso, 73,90 denso, 64,34 BM25). A
  diferença vem do SciFact, onde o alpha escolhido no dev para denso+esparso é 1,0 (só denso) e o
  recall@50 dele é 95,73 contra 99,15. No NFCorpus e no FiQA o denso+esparso fica a menos de 0,5
  do teto.
- **Consequência:** a escolha é anterior à medida; a medida a apoia. Ela foi promovida de um script
  de rascunho (`diag_fusion.py`) a um comando do repositório (`run.py fusion-dev`).

### D7. Escolha do professor (fase 2a) (2026-11-28)
- **Decisão:** professor = conjunto de `gte-reranker-modernbert-base` e
  `granite-embedding-reranker-english-r2` (média dos z-scores por pergunta).
- **Alternativas e resultados:**
  - `ms-marco-MiniLM-L12-v2` (33M): **reprovado** - abaixo do próprio aluno nos 3 datasets
    (31,47 / 68,87 / 39,47 contra denso base no dev 32,56 / 73,78 / 40,94). Resultado negativo;
    confere com o risco declarado no plano.
  - `bge-reranker-v2-m3` (568M, só fp16): **rejeitado** - 1,17 pares/s na GTX 1650, ~104 h
    estimadas para rotular o treino, e não melhor que os professores de 150M nos dois conjuntos dev
    medidos (33,12 / 75,55; FiQA não medido).
  - gte sozinho: passa no portão (+1,59 SciFact, +6,32 FiQA; -0,06 NFCorpus contra o melhor híbrido
    base).
  - granite sozinho: passa (+0,32 NFCorpus, +3,23 SciFact, +2,62 FiQA).
  - conjunto: a única linha sem mistura >= 1 ponto acima do melhor híbrido base nos três
    (+1,38 / +2,99 / +6,41).
- **Evidência:** `runs/teacher_dev.json` (rodado em `30dd330`, commitado em `b804e9e`); tabela 5.2.
- **Consequência:** a otimização 1 do professor proposta pelo dono (conjunto) foi adotada de saída.
  A otimização 2 foi explorada em parte (professor mais forte: bge-reranker-v2-m3, negativo; 100
  primeiros: não testado). A otimização 3 (professor + nota da fusão) foi medida só como uma linha
  de mistura ajustada no dev, otimista (conjunto + fusão 36,32 / 79,03 / 49,21), e não é usada
  como alvo de treino. A estimativa de tempo de GPU do plano para o bge-reranker-v2-m3 (~4 h para
  ~445 mil pares) errou por ~25x; o MiniLM foi estimado em 20 min e medido em ~1,6 h
  (`train_labelling_hours_est`).
- **Ressalva em aberto:** o model card do granite não detalha todos os dados de treino; os três
  datasets não estão entre as fontes citadas, mas isso não está confirmado **[README]**.

### D8. Precisão do professor (2026-11-28)
- **Decisão:** fp32 para os professores de 150M; fp16 só para o bge-reranker-v2-m3.
- **Evidência:** fp16 contra fp32 em 512 pares do FiQA: 0 NaN, Spearman 1,0 (arredondado; >0,9999
  **[README]**), diferença absoluta máxima 0,0095 / 0,0074 / 0,0014 (MiniLM / gte / granite)
  (`runs/teacher_dev.json` `fp16_check`).
- **Consequência:** a preocupação do plano com NaN em fp16 nas GTX 16xx não se confirmou; fp32
  mantido mesmo assim para os rótulos.

### D9. Rótulos de treino (fase 2b) (2026-11-28)
- **Decisão:** dar nota aos 50 primeiros da fusão de toda pergunta de treino com os dois
  professores; cache por par (texto da pergunta, texto do documento) em sqlite; z-normalizar por
  pergunta; para o conjunto, tirar a média e z-normalizar de novo para que o alvo tenha a mesma
  nitidez de um professor só.
- **Evidência:** 439.450 pares candidatos (129.100 / 35.350 / 275.000); chaves únicas com nota
  126.771 / 35.250 / 274.979 (textos repetidos se juntam) (`runs/label_train_*.json`).
- **Consequência:** os rótulos podem ser reusados por qualquer fase posterior e conjunto; nenhum
  rótulo de treino é lido. Commits `3d65547`, `b1aca25`.

### D10. Levar as rodadas pesadas de GPU para a T4 do Kaggle (2026-11-28)
- **Decisão:** rodar rotulagem e treino na T4 gratuita do Kaggle com o mesmo código e o mesmo limite
  de 2 GB (fração do alocador); executor `kaggle_run.py`; dataset privado para `cache/`.
- **Alternativas:** manter tudo na GTX 1650 (~7 h por professor de 150M; ~100 h para o de 568M);
  uma GPU paga (excluída: zero chamadas pagas no plano).
- **Evidência:** taxas no dev na GTX 1650 de 13,2-21,7 pares/s para os professores de 150M
  (`runs/teacher_dev.json`); taxas na T4 gte FiQA 43,7, granite 23,7 / 24,6 / 38,2 pares/s
  (`runs/label_train_*.json`).
- **Consequência:** os rótulos vêm de duas GPUs (gte NFCorpus e SciFact na GTX 1650, gte FiQA e
  todo o granite na T4). As notas do mesmo par diferem no máximo 1,4e-5 entre as duas placas
  (296 mil pares do gte) **[README]**. Commit `e60b681`, endurecido em `17a8967`.

### D11. Desenho da fase 3: um LoRA generalista, destilação por lista (2026-11-28)
- **Decisão:** LoRA r = 8, alpha 16 em `query` e `value`, sem dropout no LoRA, fp32; perda KL
  entre softmax(z do professor, T = 1) e softmax(produtos escalares do aluno / tau) sobre os 50
  candidatos, com n_neg negativos aleatórios uniformes opcionais com probabilidade 0 no professor;
  AdamW, lote 32 (um dataset por lote), aquecimento linear em 10% da primeira época, LR constante.
  Grade do estágio A na semente 0: lr {1e-4, 3e-4, 1e-3} x tau {0,02, 0,05} x n_neg {0, 256}, 8
  épocas, dev depois de cada época (96 pontos), escolha pelo macro denso no dev. Estágio B: a
  escolha com as sementes 1, 2, 3 (nenhuma delas é a semente da escolha).
- **Alternativas:** o desenho do plano é KL por lista sobre o ranking dos 50 primeiros do
  professor; nenhuma outra perda rodou na fase 3 (uma perda de regressão para vetores por pergunta
  é o braço `twostage` da 3b). DoRA / rsLoRA / PiSSA (plano: a 1-2% do LoRA comum quando o LR é
  ajustado, Lee et al. 2602.04998, verificado a partir do resumo, mas medido em tarefas de LLM, não
  de recuperação) mantidos como opção para a fase 5.
- **Evidência:** tabela do plano; commits `67e3d36`, `e1e618e`.
- **Consequência:** as sementes do estágio B dão uma estimativa sem viés da configuração escolhida
  no dev (exceto que o dev também foi usado para a escolha; ver 7.1).

### D12. Extensão 1: juiz sem rótulo (aprovada em 2026-11-28)
- **Decisão:** em toda avaliação no dev, também dar nota à rodada densa contra pseudo-rótulos do
  professor (grau = max(0, round(z)) sobre os 50 candidatos, os outros 0), para os juízes gte,
  granite e conjunto; relatar Kendall tau, Spearman rho e arrependimento (regret) sobre os pontos
  do estágio A. Só observacional; nunca usado para escolha nem portões.
- **Evidência:** commit `67ef80d`; resultados na 5.4.
- **Limites conhecidos:** circular quando o juiz treinou o aluno (por isso o granite como juiz
  independente na rodada do gte); documentos trazidos de fora dos 50 candidatos ficam sem
  julgamento (grau 0), o que favorece sistemas próximos do base (`judged10` cai de 98-100% no base
  para 89-96% nos adaptadores); a lista de candidatos depende do alpha, que foi escolhido com os
  rótulos do dev.

### D13. Rodada da fase 3 primeiro com o gte como único professor (2026-11-28)
- **Decisão:** rodar `lora-k1 --teachers gte` (a ablação registrada) antes da rodada principal com
  o conjunto.
- **Motivo (inferido da ordem dos commits):** os rótulos de treino do granite foram produzidos
  depois (`runs/label_train_granite.json` commitado às 13:48, depois do resultado da fase 3 com gte
  às 12:11).
- **Evidência:** `runs/lora_k1_gte.json` (rodado em `bfcbefd`, commitado em `9989883`); tabela 5.3.
- **Consequência:** portão aprovado pela regra (acima do base nos três, macro +0,46), mas o ganho é
  pequeno e só significativo no NFCorpus (p = 0,043). O professor gte sozinho reordenando os 50
  primeiros fica em -0,06 / +1,59 / +6,32 contra o melhor híbrido base; o aluno guarda uma fração
  disso. Isso motivou os diagnósticos (seção 6) e a fase 3b.

### D14. Extensão 2: mudança do corpus (drift) (aprovada em 2026-11-28)
- **Decisão:** por semente 1-3, um retrato aleatório de 70% de cada corpus; treinar com a escolha
  da fase 3 em listas de candidatos filtradas para o retrato (z-normalizadas de novo, padding com
  máscara, negativos só do retrato); avaliar o denso sobre o corpus inteiro contra rótulos do dev
  restritos aos documentos antigos ou novos; comparar o base, o adaptador do retrato e o adaptador
  da fase 3 no corpus inteiro da mesma semente. Sem portão.
- **Aproximação:** as listas do retrato são os 50 primeiros da fusão no corpus inteiro menos os
  documentos novos (tamanho médio 34,6-35,2 em vez de 50), e as estatísticas do BM25 e o alpha
  viram o corpus inteiro.
- **Evidência:** commits `209a90a`, `bfcbefd`; resultado `runs/drift_gte.json` (rodado em
  `4d226f6`, commitado em `7d8cb07`); tabela 5.6.
- **Consequência:** inconclusivo (ver 5.6). O README ainda não tem seção de resultado para isso.

### D15. Diagnóstico: o gargalo é o aluno, não o índice congelado (2026-11-28)
- **Decisão:** tratar o ganho pequeno da fase 3 como subajuste do aluno, não como teto do índice.
- **Alternativas consideradas:** (a) o índice congelado limita os ganhos no lado da pergunta; (b) o
  professor é o teto (a regra do dono então dispararia as otimizações 2-3 do professor).
- **Evidência [diag]:** vetores de consulta livres ajustados ao professor chegam a
  +3,05 / +2,12 / +8,48 (lidos depois de 500 passos de Adam) sobre o denso base (descarta (a)
  nesta escala); o adaptador da fase 3 corta a perda de destilação em só 15-29% no treino contra
  >90% dos vetores livres, com cortes relativos parecidos no dev (subajuste, e o que é aprendido
  transfere). (b) é descartada pela fase 2a: o professor fica muito acima do aluno.
- **Consequência:** fase 3b (mais capacidade, interpolação, regressão em dois estágios, memória).

### D16. Ideias de outras áreas: manter a memória, Rocchio como baseline, largar o CSLS (2026-11-28)
- **Decisão:** manter uma memória não paramétrica de perguntas passadas (no estilo kNN-LM /
  kNN-MT) como braço da 3b; manter o PRF vetorial de Rocchio só como baseline; descartar a correção
  de hubness CSLS.
- **Evidência [diag]:** memória (k = 50, lambda = 0,25, log único) +0,75 / +0,47 / +0,49 (macro
  +0,57) contra o LoRA da fase 3 +0,96 / +0,03 / +0,40 (macro +0,46), sem treinar o encoder.
  Rocchio: melhor +0,22 / -0,04 / +0,51 conforme a configuração, muitas vezes negativo. CSLS: +0,70
  no NFCorpus na configuração mais leve, caindo até -6,6 (SciFact) e -8,8 (FiQA).
- **Consequência:** `experts.memory` e o braço `memory` em `lora-3b`. A grade da memória na 3b
  (k {20, 50} x lambda {0,25, 0,5}) foi fixada depois de ver esses diagnósticos no dev inteiro.

### D17. Auditoria e correções do código (2026-11-28, commits `4412c02`..`016ae71`)
Encontrado e corrigido:
- O pico de RAM no Linux era o RSS atual (o psutil não tem pico lá), não o pico. Os números de RAM
  das rodadas feitas no Kaggle antes de `4412c02` são valores do fim da rodada
  (`label_train_*.json`, `lora_k1_gte.json`). Correção: `ru_maxrss` no Linux (`4412c02`).
- Os comandos de treino podiam dar nota em silêncio a pares do professor faltantes na GPU.
  Correção: cache estrito com tolerância de 0,1% e `missing_pairs` gravado (`b43225c`).
  `lora_k1_gte.json` (rodado em `bfcbefd`) é anterior a isso: não está gravado se ele deu nota a
  algum par.
- Os resultados só eram escritos no fim. Correção: escritas parciais depois de cada estágio, troca
  atômica do arquivo (`b43225c`).
- Os adaptadores não estavam ligados aos arquivos das rodadas. Correção: sha256 gravado e checado
  (`b43225c`). `lora_k1_gte.json` e `drift_gte.json` não têm hashes de adaptador; `_k1_adapters`
  só avisa nesse caso.
- Executor do Kaggle: SIGINT antes de SIGKILL, checagem de integridade do sqlite, nvidia-smi antes
  e depois (`17a8967`); numpy e scipy declarados como dependências diretas (`5cff23d`).
- O treino em CUDA não é reproduzível bit a bit a partir da semente (sem modo determinístico); os
  pontos do estágio A mudam ~0,1 entre repetições **[README, notes]** (`016ae71`).

### D18. Fase 3b: um aluno melhor antes dos experts (aprovada em 2026-11-28)
- **Decisão:** metades do dev (select / report); braços, todos só densos, sementes 1-3 onde há
  treino:
  - `base` (referência); `k1` (adaptadores da fase 3 lidos do disco, sha256 checado);
  - `wise`: delta do LoRA escalado por lambda em {0,5, 1,0, 1,5, 2,0} (interpolação de pesos no
    estilo WiSE-FT; lambda = 1 é o k1, lambda = 0 é o base, os dois checados numericamente);
  - `capacity`: r = 16, alpha 32, em toda camada linear do encoder (query, key, value, saída da
    atenção, intermediate, output; pooler excluído), dropout do backbone desligado; grade lr
    {1e-4, 3e-4, 1e-3} x tau {0,05, 0,1} x n_neg {0, 256}, 8 épocas;
  - `twostage` (parecido com EmbedDistill): estágio 1, um vetor livre por pergunta de treino
    ajustado ao professor (Adam 3e-3, 60 passos, tau 0,05, 256 negativos, semente 0); estágio 2, o
    LoRA da fase 3 treinado com mean(1 - cos) para esses vetores; grade lr {1e-4, 3e-4, 1e-3};
  - `memory`: banco único das perguntas de treino, chaves = embeddings do base, resíduo = vetor
    livre menos o embedding de treino sob o sistema; softmax(sim / 0,05) sobre os k primeiros;
    grade k {20, 50} x lambda {0,25, 0,5}; sobre o `base` e sobre o melhor braço treinado pela
    `select`.
- **Alternativas:** ir direto para a fase 4 com o aluno fraco da fase 3 (rejeitado: um MoE de
  experts fracos mediria sobretudo o subajuste do aluno); treino em etapas no estilo LP-FT
  (2202.10054) (não escolhido; o braço de dois estágios é o análogo mais próximo); tau maior que
  0,1 (tau 0,05 estava na borda da grade na fase 3).
- **Relato:** só a metade report; p-valores contra o base e contra o k1 (36, descritivos, sem
  correção). O k1 e tudo o que é construído sobre ele foram escolhidos no dev inteiro, que inclui a
  metade report, então são favorecidos ali; a comparação mais limpa é contra o base.
- **Evidência:** commits `5cdb02f`, `fdfd0ce`, `8280011`, `fb3b978`.
- **Consequência:** rodada pendente (seção 5.7).

### D19. Acréscimos ao desenho da fase 4 vindos de outras áreas (2026-11-28, plano)
- Um **expert compartilhado mais experts residuais por grupo** (PLE / MMoE de sistemas de
  recomendação, experts compartilhados em LLMs MoE; STEM 2308.13537 discute embeddings
  compartilhados contra específicos por tarefa).
- **Partida a frio para um grupo novo** como uma ponderação sobre os experts existentes antes que
  ele ganhe o seu (cluster adaptive training, da área de fala; SAML 2406.19706 e HyperTTS
  2404.04645 são trabalhos relacionados de adaptação em fala).
- Estado: só desenho.

### D20. Extensão 3: adaptador do vetor de saída (aprovada em 2026-11-28, por último)
- **Decisão:** uma correção de posto baixo aplicada ao embedding de saída da pergunta (para
  embeddings fechados, servidos por API, onde os pesos não estão disponíveis), comparada com o LoRA
  nos pesos no mesmo bge-small. CPU. O produto interno que a motiva e os dados dele ficam fora do
  artigo, do repositório e do Kaggle.
- Estado: não iniciado.

### D21. Árvore de decisão depois da fase 4 (aprovada em 2026-11-28)
- **Decisão:** antes de escolher o enquadramento do artigo, rodar o bloco A de lemas baratos em CPU
  com regras de decisão fixadas antes; o bloco B (Kaggle) só para os nós que as regras ativarem;
  depois um pré-registro commitado e a rodada única no teste. Arquivo do plano fora do repositório
  ("o plano", próxima etapa).
- **Bloco A:** A0 diagnósticos viram comandos (feito, 5.10); A1 memória no híbrido, deixar um de
  fora (leave-one-out) nas 8.789 perguntas de treino (rótulos de treino lidos só para avaliação,
  aprovado pelo dono) e estratificação pela similaridade do vizinho mais próximo; A2 memória no
  espaço dos documentos (no estilo LADER, com o professor no lugar dos cliques), prior estático de
  documento, resíduos de escopo fixo (no estilo TTT-Embed) e um portão por pergunta; A3 memória e
  um adaptador de saída de posto baixo (no estilo Q-REACT) em 2-3 outros encoders no papel de uma
  API fechada; A4 suavidade das correções do professor; A5 twostage escalado (feito, fechado); A6
  curva de custo e qualidade da reordenação pelo professor e de uma cascata; A7 LoRA de consulta
  supervisionado no bge-small como diagnóstico marcado, que quebra a premissa sem rótulo.
- **Regras fixadas antes (resumo):** o enquadramento da memória é largado (no lugar, um estudo
  empírico honesto) se o ganho dela no híbrido for < +0,2 macro ou se o IC do LOO no híbrido cruzar
  0, se um prior estático ou um resíduo de escopo fixo empatar com ela; ela é reenquadrada como
  cache semântico se ≥ 70% do ganho no LOO vier de perguntas com cosseno do vizinho mais próximo
  ≥ 0,90 ou do quintil de cima.
- **Recursos:** CPU local; GPU local permitida até 1 GB de VRAM pelo dono (2026-11-28) para
  codificar documentos e treinar; orçamento de RAM local de 10 GB entre processos paralelos. Os
  limites do próprio método (2 GB de VRAM, 8 GB de RAM por processo) não mudam.
- **Resultado:** A1 disparou a regra (5.11); caminho E. A2, A3 e A6 não rodaram. A5 fechado
  (5.10). A7, B1 e B3 rodaram como controles (5.13). As variantes da memória (5.14) e os
  diagnósticos (5.15) testaram de novo a regra com os mesmos limiares.

### D22. Premissas soltas (2026-11-29, dono)
- **Decisão:** depois da 5.11-5.14, as premissas do cenário são relaxadas para os próximos blocos.
  Permitido daqui em diante: o professor na hora da consulta (reordenação, cascatas); rótulos de
  relevância de treino; mudar e reindexar os embeddings dos documentos; passar dos limites de 2 GB
  de VRAM / 8 GB de RAM. Mantido: a divisão de teste roda uma vez; toda regra de decisão é fixada
  antes da sua rodada; zero chamadas pagas.
- **Por quê:** todo aprendiz no lado da pergunta e toda variante da memória falharam na `report`
  sob as premissas antigas (5.12-5.14), enquanto o professor reordenando os 50 primeiros fica
  +1,38 / +2,99 / +6,41 acima do melhor híbrido base (5.2). A pergunta útil passa a ser como obter o
  ganho do professor a um custo menor, e como os rótulos mudam o quadro, não como adaptar só a
  torre de consulta.
- **Consequência:** os resultados sob as premissas antigas ficam como estão (caminho E). O artigo
  passa a ser "primeiro estágio + professor + rotulagem sem rótulo humano": o método em si continua
  sem rótulo; os rótulos são usados só para referências e curvas. Plano na 10.0. Orçamento do Kaggle
  para os novos blocos: até ~14 h das 18,81 h restantes (`kaggle quota` em 2026-11-28: 11,19 h
  usadas de 30, renova em 2026-12-05 00:00 UTC).

### D23. Desenho do teste final (2026-11-29, aprovado pelo dono)
- **Decisão:** a métrica primária é o híbrido (N1). Rodadas da B5: notas do professor nos
  candidatos do teste, usadas só para avaliação, por meio de `run.py freeze-test` (função separada;
  os valores dos rótulos do teste descartados logo depois de `check_leakage`). Comparação primária
  `fuse_gte` contra `hybrid`; seis secundárias com Holm. alpha e beta são escolhidos de novo no dev
  inteiro (mesmas grades, o primeiro ganha nos empates). `docs/preregistration.md` guarda os
  sistemas, a hipótese, o poder e o sha256 de `runs/final_frozen.json`; `run.py final-test` se
  recusa a rodar sem essa linha, com a árvore suja ou duas vezes.
- **Por quê:** `fuse_gte` foi o único braço a passar numa regra fixada antes da sua rodada (5.16);
  o bloco L (5.18) o deixou como candidato. O híbrido é o sistema implantado e a linha do passo 1.
- **Ordem mantida:** freeze-test commitado (`3136d06`), pré-registro tornado vinculante
  (`1cafdd0`), depois a leitura única dos rótulos do teste (`cf1947d`).

### D24. Estilo do código e documentação (2026-11-29, pedido do dono)
- **Decisão:** todo o código Python segue a PEP 8, conferida pelo ruff (`[tool.ruff]` no
  `pyproject.toml`: linha de 79, regras E, W, N, D com a convenção pep257 de docstrings). Todo
  módulo, classe, função, método e função interna tem docstring, e o código não tem comentários:
  os 504 comentários que guardavam motivos, ressalvas e atalhos deliberados foram para as
  docstrings. A única exceção à PEP 8 mantida são imports dentro de funções (carga tardia do torch
  e dos modelos). Commit `f409349`.
- **Comportamento igual:** as únicas edições fora de docstrings são 91 lambdas atribuídas que
  viraram `def`, variáveis locais e parâmetros posicionais em maiúsculas renomeados para
  minúsculas, e `torch.nn.functional` importado como `functional`. Conferido de três formas:
  comparação da AST com o commit anterior (sem docstrings; igual depois de desfazer os nomes e as
  lambdas, sem colisão de nomes); `pytest` (43 passam, os 2 testes de GPU falham em CPU de
  propósito, como antes); e rodadas de novo em CPU de `label-quality`, `query-baselines`,
  `rerank-dev`, `freeze-test --smoke` e `final-test --smoke`, cujas saídas numéricas são iguais às
  commitadas (diferença máxima 0,0, ignorando campos de tempo e de procedência). Todo
  `runs/*.json` e seu commit continuam válidos.
- **Documentação:** `docs/results.md` (cada ganho e cada perda, com fonte e custo) e as versões em
  português `docs/results.pt.md` e `docs/research-log.pt.md` (o log em inglês continua sendo a
  referência). Um revisor rastreou cerca de 415 números do documento de resultados até os arquivos
  das rodadas e corrigiu quatro pontos deste log (`cebf092`): tempos de CPU em 5.13 e 5.14,
  velocidade de codificação em 5.10, o delta do granite no NFCorpus em 5.2, e a frase sobre
  reordenar no LOO em 5.16 e 5.17.
- **Custo:** 6 agentes (implementador e revisor do código; tradutor; redator e revisor do
  documento de resultados), cerca de 1 h de CPU local para as rodadas de conferência, 0 h de
  Kaggle, 0 chamadas pagas.

### D25. Duas rodadas antes de publicar (2026-11-29, aprovado pelo dono)
- **Decisão:** antes dos textos, usar parte das horas de Kaggle que sobram no ciclo para (1) uma
  validação externa de `fuse_gte` contra `hybrid` em quatro test sets do BEIR nunca usados no
  projeto (SciDocs, ArguAna, TREC-COVID, Touché-2020), pré-registrada em
  `docs/preregistration-external.md` (`73aaa30`) com alpha 0,7 e beta 0,6 fixos como as medianas
  das escolhas congeladas, congelada no Kaggle e lida uma vez localmente; e (2) o resultado
  denso-contra-híbrido da memória numa segunda família de encoder, `intfloat/e5-small-v2`, com a
  regra `E5_RULE` fixada no código (`36542b3`) antes da rodada (seção 5.20).
- **Por quê:** os três datasets do teste principal entraram em todas as escolhas, e a afirmação
  denso-contra-híbrido se apoiava num encoder só.
- **Ficou de fora:** GPL no corpus inteiro do FiQA e sementes extras para B3 e L3; entram como
  limitação nos textos ou ficam para a próxima cota.
- **Custo:** 0 chamadas pagas; estimativa de 2 a 3 h de Kaggle das 11,05 h que sobram; a rodada do
  e5 levou 865 s localmente.

---

## 5. Resultados até agora

### 5.1 Baselines da fase 1 (teste, só checagem do harness)

Fonte: `runs/baselines.json` (rodado em `b21eca6`, commitado em `f60b4d1`). Os números publicados
vêm de `run.py` `PUBLISHED` (artigo do bm25s, arXiv 2407.03618, Tabela 3; model cards).

| Sistema | NFCorpus | SciFact | FiQA | Publicado | Portão |
|---|---|---|---|---|---|
| BM25 (bm25s, Lucene k1 1,5 b 0,75) | 32,10 | 68,63 | 25,14 | 32,1 / 68,7 / 25,1 | aprovado |
| Denso bge-small-en-v1.5 | 34,30 | 71,27 | 40,35 | 34,3 / 71,3 / 40,3 | aprovado |
| Esparso aprendido doc-v3-distill | 34,46 | 70,80 | 35,71 | 34,5 / 70,8 / 35,6 | info |
| denso+BM25 RRF | 36,37 | 72,36 | 36,30 | - | - |
| denso+BM25 convexa | 36,46 | 72,92 | 41,50 | - | - |
| denso+esparso RRF | 35,30 | 72,03 | 41,00 | - | - |
| denso+esparso convexa | 36,16 | 71,27 | 42,20 | - | - |

Maior desvio do publicado nas linhas com portão: 0,07 (BM25 SciFact). Pico de VRAM 1,07 GB, pico
de RAM 3,07 GB.

Contexto dos níveis (números publicados tirados do plano, não verificados de novo aqui): nível 1
gte-small 34,8 / 72,7 / 39,4, opensearch doc-v3-distill 34,5 / 70,8 / 35,6; nível 2
arctic-embed-m-v2.0 35,9 / 71,8 / 44,0, opensearch doc-v3-gte 36,0 / 72,5 / 40,7; nível 3
NV-Embed-v2 45,2 / 80,1 / 65,7 (treinado com os rótulos destes datasets). O híbrido convexo
denso+BM25 base já fica acima de todo modelo único do nível 1 nos três conjuntos de teste e acima
do nível 2 no NFCorpus e no SciFact, mas não no FiQA (41,50 contra 44,0). Híbrido contra modelo
único não é comparação equivalente; um artigo tem de comparar o híbrido adaptado contra o híbrido
base e, se possível, contra os híbridos dos próprios modelos maiores.

Ressalva: esses valores de teste já foram vistos; nada foi ajustado com eles.

### 5.2 Fase 2a: professores no dev

Fonte: `runs/teacher_dev.json` (rodado em `30dd330`, commitado em `b804e9e`). Reordenando os 50
primeiros da fusão convexa denso+BM25, 512 tokens. Melhor híbrido base = máximo dos dois híbridos
convexos no dev.

| Sistema | NFCorpus | SciFact | FiQA | Portão |
|---|---|---|---|---|
| Melhor híbrido base (dev) | 34,31 | 74,33 | 42,78 | referência |
| 50 primeiros da fusão (denso+BM25 convexa) | 33,96 | 74,33 | 42,22 | reprovado |
| Teto oráculo dos 50 primeiros | 58,60 | 99,00 | 69,85 | referência |
| ms-marco-MiniLM-L12-v2 (33M) | 31,47 | 68,87 | 39,47 | reprovado |
| gte-reranker-modernbert-base (150M) | 34,25 | 75,93 | 49,10 | aprovado |
| granite-embedding-reranker-english-r2 (150M) | 34,62 | 77,56 | 45,40 | aprovado |
| bge-reranker-v2-m3 (568M, fp16) | 33,12 | 75,55 | não rodado | reprovado (só 2 datasets) |
| Conjunto gte + granite | 35,69 | 77,32 | 49,19 | aprovado |
| Mistura: conjunto + fusão (peso ajustado no mesmo dev) | 36,32 | 79,03 | 49,21 | otimista |
| Mistura: gte + fusão (idem) | 35,85 | 77,69 | 50,58 | otimista |
| Mistura: granite + fusão (idem) | 35,51 | 78,28 | 46,43 | otimista |
| Mistura: MiniLM + fusão (idem) | 34,20 | 74,95 | 43,59 | otimista |

Vazão na GTX 1650 (pares/s, NFCorpus / SciFact / FiQA): MiniLM 55,0 / 56,2 / 94,7; gte
13,3 / 13,9 / 21,7; granite 13,2 / 13,8 / 21,5; bge-reranker-v2-m3 1,17 / 1,17. Horas estimadas
para rotular o treino nessas taxas: 1,63 / 6,92 / 6,98 / 104,2. O pico de VRAM gravado (0,25 GB)
não é uma medida: a rodada final leu as notas do cache.

### 5.3 Fase 3: um LoRA generalista, só o professor gte (dev)

Fonte: `runs/lora_k1_gte.json` (rodado em `bfcbefd`, commitado em `9989883`). T4 do Kaggle
**[README]**; 1.841 s no total; pico de VRAM 1,41 GB; a RAM gravada de 2,41 GB é do fim da rodada,
não o pico (antes de `4412c02`).

| Sistema | NFCorpus | SciFact | FiQA | Macro |
|---|---|---|---|---|
| Denso base | 32,56 | 73,78 | 40,94 | 49,09 |
| Denso K=1, média das sementes 1-3 | 33,51 | 73,80 | 41,34 | 49,55 |
| Desvio padrão entre sementes | 0,04 | 0,28 | 0,12 | |
| Diferença contra o base | +0,96 | +0,03 | +0,40 | +0,46 |
| p pareado (troca de sinal, média das sementes por pergunta) | 0,043 | 0,986 | 0,545 | |
| Híbrido base (denso+BM25, alpha escolhido de novo no dev) | 33,96 | 74,33 | 42,22 | 50,17 |
| Híbrido K=1, média das sementes | 34,39 | 74,98 | 42,39 | 50,59 |
| Diferença do híbrido contra o híbrido base | +0,43 | +0,65 | +0,18 | +0,42 |

Escolha do estágio A: lr 3e-4, tau 0,05, n_neg 0, 4 épocas; macro na semente 0 de 49,92
(33,62 / 74,45 / 41,68). A média das sementes do estágio B (49,55) fica 0,37 abaixo da escolha do
estágio A: uma medida direta do otimismo da escolha nesta grade.

Portão: aprovado (acima do base nos três; macro 49,55 > 49,09).

Observações da grade (96 pontos, semente 0):
- Pontos abaixo do denso base: NFCorpus 32, SciFact 39, **FiQA 82**, macro 51. No FiQA a perda de
  treino continua caindo enquanto o nDCG do dev não acompanha.
- tau 0,02 é pior que tau 0,05 em todo dataset (média sobre os pontos 32,10 / 73,57 / 39,81 contra
  33,15 / 74,11 / 40,65) e fica abaixo do base nos três; tau 0,05 está na borda da grade, então o
  ótimo pode estar fora da grade (a fase 3b estende até 0,1).
- Negativos aleatórios (n_neg 256) aumentam a escala da perda de treino e não ganharam a escolha.

Perda de treino do estágio B (semente 1): 0,453 -> 0,416 em 4 épocas.

### 5.4 Juiz sem rótulo (observacional; mesma rodada)

Fonte: `runs/lora_k1_gte.json` `label_free`. 96 pontos (configuração, época); o melhor ponto da
grade ganha 0,83 de macro sobre o base (49,92 - 49,09).

| Juiz | Treinou o aluno? | Kendall tau | Spearman rho | tau NFCorpus / SciFact / FiQA | Arrependimento (pontos de macro) |
|---|---|---|---|---|---|
| gte | sim (circular) | 0,62 | 0,80 | 0,56 / 0,30 / 0,51 | 0,22 |
| granite | não (independente) | 0,56 | 0,75 | 0,47 / 0,38 / 0,58 | 0,60 |
| conjunto | em parte | 0,67 | 0,85 | 0,53 / 0,37 / 0,56 | 0,22 |

A escolha do juiz independente guarda 0,23 dos 0,83 de ganho disponível no dev. Fração julgada dos
10 primeiros: base 98,0 / 100 / 100; adaptadores treinados 88,6-90,5 / 94,2-95,4 / 95,7-96,1.

### 5.5 Evidência da lista de candidatos (dev)

Fonte: `runs/fusion_dev.json` (rodado em `fb3b978`, commitado em `7c6db02`).

| Lista | nDCG@10 (N / S / F) | Recall@50 (N / S / F) | nDCG@10 oráculo dos 50 primeiros (N / S / F) | Oráculo macro |
|---|---|---|---|---|
| denso | 32,56 / 73,78 / 40,94 | 16,65 / 95,73 / 62,52 | 58,05 / 95,00 / 68,66 | 73,90 |
| BM25 | 28,57 / 70,01 / 25,92 | 13,80 / 93,16 / 43,30 | 48,46 / 92,83 / 51,72 | 64,34 |
| denso+BM25 convexa (usada) | 33,96 / 74,33 / 42,22 | 17,10 / 99,15 / 63,41 | 58,60 / 99,00 / 69,85 | 75,82 |
| denso+esparso convexa | 34,31 / 73,78 / 42,78 | 17,26 / 95,73 / 64,62 | 58,43 / 95,00 / 70,31 | 74,58 |

O recall é micro (julgamentos relevantes, grau > 0, nos 50 primeiros sobre todos os julgamentos
relevantes). O recall@50 do NFCorpus é baixo em toda lista (13,8-17,3%): os julgamentos dele são
profundos, então o alvo do professor com 50 candidatos vê ali uma fração pequena dos documentos
relevantes.

### 5.6 Mudança do corpus (drift), professor gte (dev)

Fonte: `runs/drift_gte.json` (rodado em `4d226f6`, commitado em `7d8cb07`). Denso sobre o corpus
inteiro; média das sementes 1-3 (cada semente tem o próprio retrato e o próprio adaptador); desvio
padrão entre parênteses. "retrato" = adaptador treinado no retrato de 70%; "inteiro" = adaptador da
fase 3 da mesma semente.

| Dataset | Grupo | Perguntas (s1/s2/s3) | Base | Retrato | Inteiro | Retrato - base |
|---|---|---|---|---|---|---|
| NFCorpus | antigos | 316 / 315 / 319 | 24,97 (1,09) | 25,44 (1,38) | 25,78 (1,38) | +0,47 |
| NFCorpus | novos | 295 / 297 / 284 | 14,75 (1,08) | 15,32 (1,05) | 15,38 (1,47) | +0,57 |
| SciFact | antigos | 65 / 73 / 71 | 71,43 (2,58) | 71,13 (3,69) | 71,20 (3,58) | -0,30 |
| SciFact | novos | 40 / 34 / 35 | 73,42 (3,96) | 75,11 (6,31) | 75,58 (7,05) | +1,69 |
| FiQA | antigos | 407 / 423 / 423 | 37,57 (1,43) | 37,37 (1,02) | 37,72 (0,95) | -0,20 |
| FiQA | novos | 267 / 258 / 255 | 33,88 (1,85) | 33,51 (1,18) | 33,91 (1,17) | -0,36 |

p pareado, retrato contra base em `new`, por semente: NFCorpus 0,122 / 0,352 / 0,358; SciFact
0,666 / 0,387 / 0,280; FiQA 0,852 / 0,946 / 0,208. Nenhuma pergunta foi removida; tamanho da lista
filtrada 34,6-35,2.

Leitura: nos documentos novos, o adaptador do retrato acompanha de perto o adaptador do corpus
inteiro (a menos de 0,06 no NFCorpus, 0,47 no SciFact, 0,40 no FiQA), então não ver os documentos
novos custa pouco; mas nenhum dos dois adaptadores é melhor que o base de forma confiável (nenhum
p < 0,1; desvio padrão do SciFact de 4-7 pontos em 34-40 perguntas). Inconclusivo, e limitado pelo
aluno fraco da fase 3. Os grupos de antigos e novos não são comparáveis em valor absoluto
(perguntas e julgamentos diferentes). Pico de VRAM 1,27 GB; dispositivo não gravado no JSON.

### 5.7 Resultados pendentes

#### Fase 3 com o professor principal registrado (conjunto gte + granite)

Fonte: `runs/lora_k1_ensemble.json` (rodado em `7c6db02` numa T4 do Kaggle, commitado em
`be19465`; 31 min; pico de VRAM 1,28 GB como reservado pelo alocador + folga de 0,25 GB,
dispositivo usado no fim da rodada 1,16 GB; pico de RAM 3,55 GB medido como pico real depois da
correção no Linux; `missing_pairs` 0 em tudo).

| Sistema (nDCG@10 no dev) | NFCorpus | SciFact | FiQA | Macro |
|---|---|---|---|---|
| Denso base | 32,56 | 73,78 | 40,94 | 49,09 |
| Denso K=1, média das sementes 1-3 | 32,99 | 75,27 | 40,49 | 49,58 |
| Desvio padrão amostral entre sementes | 0,15 | 0,99 | 0,33 | |
| Diferença para o base | +0,43 | +1,50 | -0,45 | +0,49 |
| p pareado por troca de sinal (denso) | 0,243 | 0,261 | 0,497 | |
| Híbrido base (denso + BM25) | 33,96 | 74,33 | 42,22 | 50,17 |
| Híbrido K=1, média das sementes | 33,98 | 76,19 | 41,74 | 50,64 |

- Escolha do estágio A: lr 1e-3, tau 0,02, n_neg 256, 5 épocas. O macro dela no estágio A era
  50,42; com sementes novas é 49,58, então 0,84 ponto do ponto escolhido foi sorte da escolha
  (maldição do vencedor).
- Portão: aprovado pela regra (acima do base no NFCorpus e no SciFact e no macro), sem diferença
  significativa em nenhum dataset. No FiQA o aluno fica abaixo do base, e 66 dos 96 pontos do
  estágio A também.
- Um professor melhor não deu um aluno melhor: macro +0,49 com o conjunto contra +0,46 só com o
  gte, embora o conjunto reordene os 50 primeiros melhor que o gte nos três datasets
  (35,69 / 77,32 / 49,19 contra 34,25 / 75,93 / 49,10, `runs/teacher_dev.json`). Isso apoia a C7
  (o gargalo é o aluno, não o professor).
- Juiz sem rótulo sobre os 96 pontos: Kendall tau 0,60 (gte), 0,53 (granite), 0,60 (conjunto);
  arrependimento 0,40 / 0,41 / 0,41 do ganho de 1,33 do melhor ponto da grade sobre o base. Nenhum
  juiz é independente aqui, já que os dois professores treinaram o aluno.

#### Fase 3b com o professor gte

Fonte: `runs/lora_3b_gte.json` (rodado em `de17234` numa T4 do Kaggle, commitado em `9ec7d0e`;
44 min; pico de VRAM 1,61 GB como reservado pelo alocador + folga de 0,25 GB; pico de RAM 3,55 GB;
`missing_pairs` 0). nDCG@10 denso na metade `report` do dev (162 / 50 / 250 perguntas); média das
sementes ± desvio padrão amostral entre as sementes 1-3 onde o braço treina; o macro da metade
select é o que guiou cada escolha.

| Braço | NFCorpus | SciFact | FiQA | Macro | Macro - base | Macro na select | p contra base (NF / SF / FQ) |
|---|---|---|---|---|---|---|---|
| base | 33,48 | 78,12 | 41,27 | 50,96 |  | 47,22 |  |
| k1 | 35,01 ± 0,17 | 76,44 ± 0,60 | 41,61 ± 0,23 | 51,02 | +0,06 | 48,08 | 0,018 / 0,439 / 0,670 |
| wise | 34,96 ± 0,17 | 78,45 ± 0,38 | 42,00 ± 0,12 | 51,80 | +0,85 | 48,56 | 0,001 / 0,818 / 0,244 |
| capacity | 35,13 ± 0,09 | 77,46 ± 0,12 | 42,12 ± 0,24 | 51,57 | +0,61 | 48,25 | 0,002 / 0,702 / 0,272 |
| twostage | 32,33 ± 0,09 | 78,32 ± 0,56 | 39,62 ± 0,18 | 50,09 | -0,87 | 46,61 | 0,063 / 0,935 / 0,044 |
| memory_base | 34,30 | 78,77 | 41,87 | 51,65 | +0,69 | 47,70 | 0,013 / 0,603 / 0,033 |
| memory_trained | 35,75 ± 0,32 | 78,63 ± 0,91 | 41,98 ± 0,68 | 52,12 | +1,16 | 48,59 | <0,001 / 0,755 / 0,351 |

Escolhas (na `select`): wise lambda 0,5; capacity lr 3e-4, tau 0,05, n_neg 0, **1 época**;
twostage lr 1e-4, 4 épocas; memory_base k 50, lambda 0,25; memory_trained sobre `capacity` (melhor
braço treinado na `select`), k 20, lambda 0,25. Checagens gravadas na rodada: wise lambda 1 = k1 e
lambda 0 = base (diferença absoluta máxima 0,0 em todas as sementes); LoRA do capacity em 72
módulos (sem pooler); os sha256 dos adaptadores do k1 conferem com os arquivos locais.

Achados:
- Menos adaptação funciona melhor: o wise escolhe metade do delta da fase 3 (+0,85 macro contra
  +0,06 do adaptador k1 inteiro), e o LoRA maior é melhor depois de uma única época. Os dois dizem
  que o aluno da fase 3 passa do ponto: o que ele aprende nos 50 candidatos só transfere para a
  recuperação no corpus inteiro em dose pequena. Isso refina a C7: o aluno é limitado, mas ajustar
  mais o alvo atual não é a solução.
- O twostage (regressão para vetores livres por pergunta) é pior que o base (-0,87 macro): os
  vetores livres são soluções por pergunta e não funcionam como alvos de uma função do texto.
  Resultado negativo.
- A memória não paramétrica ajuda sem treinar o encoder (+0,69 sobre o base) e soma por cima do
  melhor braço treinado: memória sobre o capacity é o melhor sistema até agora (+1,16 macro).
- Os ganhos são significativos só no NFCorpus (e o memory_base no FiQA); a metade report do
  SciFact tem 50 perguntas. Os p-valores são descritivos (sem correção para multiplicidade).
- Ainda há viés na `report` (seção 7.1): k1 e wise derivam de uma escolha no dev inteiro; a grade
  da memória, as configurações dos vetores livres e a grade de tau do capacity foram fixadas depois
  de diagnósticos no dev inteiro.
- Pela regra da fase (melhor macro na `select`), o aluno da fase 4 seria a memória sobre o capacity
  (48,59 contra 48,56 do wise, empate na prática); a decisão espera a rodada com o conjunto.

#### Fase 3b com o professor registrado (conjunto gte + granite)

Fonte: `runs/lora_3b_ensemble.json` (rodado em `de17234` numa T4 do Kaggle, commitado em
`60f45fe`; 43 min; pico de VRAM 1,61 GB; pico de RAM 3,55 GB; `missing_pairs` 0). Mesma metade
`report`.

| Braço | NFCorpus | SciFact | FiQA | Macro | Macro - base | Macro na select | p contra base (NF / SF / FQ) |
|---|---|---|---|---|---|---|---|
| base | 33,48 | 78,12 | 41,27 | 50,96 |  | 47,22 |  |
| k1 | 33,43 ± 0,37 | 78,52 ± 0,54 | 40,79 ± 0,21 | 50,91 | -0,04 | 48,25 | 0,923 / 0,828 / 0,581 |
| wise | 33,97 ± 0,04 | 77,84 ± 1,28 | 42,08 ± 0,31 | 51,29 | +0,34 | 48,32 | 0,195 / 0,835 / 0,209 |
| capacity | 34,81 ± 0,52 | 76,01 ± 0,30 | 39,99 ± 0,81 | 50,27 | -0,69 | 47,36 | 0,040 / 0,330 / 0,139 |
| twostage | 32,43 ± 0,06 | 79,04 ± 0,02 | 39,99 ± 0,08 | 50,49 | -0,47 | 46,64 | 0,089 / 0,707 / 0,106 |
| memory_base | 34,40 | 78,75 | 41,53 | 51,56 | +0,60 | 48,02 | 0,005 / 0,624 / 0,448 |
| memory_trained | 34,25 ± 0,18 | 79,50 ± 1,63 | 41,29 ± 0,40 | 51,68 | +0,72 | 48,43 | 0,137 / 0,484 / 0,974 |

Escolhas (na `select`): wise lambda 0,5; capacity lr 1e-3, tau 0,05, n_neg 0, 1 época; twostage lr
3e-4, 2 épocas; memory_base k 20, lambda 0,25; memory_trained sobre `k1` (melhor braço treinado na
`select`), k 50, lambda 0,25. Checagens do wise com lambda 0/1: diferença absoluta máxima 0,0 em
todas as sementes.

#### Lendo as duas rodadas da fase 3b juntas

- O adaptador da fase 3 não bate o base na metade `report` (+0,06 com gte, -0,04 com o conjunto).
  Os +0,46 / +0,49 medidos na fase 3 no dev inteiro vieram de escolher nesse mesmo dev (seção 7.1).
  A C1 não tem apoio como está.
- Os braços treinados são instáveis entre professores: capacity +0,61 (gte) contra -0,69
  (conjunto); wise +0,85 contra +0,34; twostage negativo nos dois (-0,87, -0,47).
- A memória não paramétrica é o único ganho que se repete: +0,69 e +0,60 sobre o base, e o melhor
  sistema nas duas rodadas é a memória somada a um adaptador (+1,16 sobre o capacity com gte, +0,72
  sobre o k1 com o conjunto). Só os ganhos no NFCorpus são significativos.
- Pela regra da fase, o aluno da fase 4 com o professor registrado é a memória sobre o k1 (macro na
  select 48,43). Como o LoRA sozinho não se sustenta na `report`, o escopo da fase 4 está em
  discussão (seção 10).

---

### 5.8 Fase 4: experts de memória (professor registrado)

Fonte: `runs/memory_moe_ensemble.json` (rodado em `dd22b01` numa T4 do Kaggle, commitado em
`ed66c6f`; 8 min; pico de VRAM 1,28 GB; pico de RAM 3,57 GB; `missing_pairs` 0). Desenho decidido
pelo dono depois da fase 3b (memória no centro, MoE de LoRAs como controle); portão fixado antes da
rodada (`MOE_GATE`): a memória por grupo bate a memória única no macro da report com p bilateral de
troca de sinal ponderado pelo macro < 0,05, contando só se o K escolhido for > 1. nDCG@10 denso na
`report`.

| Braço | NFCorpus | SciFact | FiQA | Macro | Macro - base | p do macro contra base / contra memory_pooled |
|---|---|---|---|---|---|---|
| base | 33,48 | 78,12 | 41,27 | 50,96 |  |  |
| memory_pooled | 34,40 | 78,75 | 41,53 | 51,56 | +0,60 | 0,212 / - |
| memory_clusters | 34,25 | 78,84 | 41,70 | 51,60 | +0,64 | 0,183 / 0,705 |
| memory_pooled_fallback | 34,11 | 78,75 | 41,52 | 51,46 | +0,50 | 0,302 / 0,023 |
| memory_random_clusters | 33,86 | 77,95 | 41,83 | 51,21 | +0,25 | 0,539 / 0,249 |
| memory_oracle_dataset | 34,39 | 78,75 | 41,51 | 51,55 | +0,60 | 0,232 / 0,664 |
| memory_clusters_lambda_per_cluster | 34,25 | 78,84 | 41,42 | 51,50 | +0,55 | 0,268 / 0,658 |
| memory_on_k1 | 34,29 ± 0,08 | 79,51 ± 1,31 | 40,83 ± 0,40 | 51,55 | +0,59 | 0,410 / 0,973 |
| moe_lora | 33,68 ± 0,32 | 77,99 ± 1,44 | 40,91 ± 0,30 | 50,86 | -0,10 | 0,905 / 0,400 |
| moe_lora_wise | 33,68 ± 0,32 | 77,99 ± 1,44 | 40,91 ± 0,30 | 50,86 | -0,10 | 0,905 / 0,400 |
| moe_lora_memory | 34,22 ± 0,30 | 79,79 ± 0,44 | 40,91 ± 0,18 | 51,64 | +0,68 | 0,307 / 0,884 |

Escolhas na `select`: memória única k 20, lambda 0,25; memória por grupo K 4, k 20, lambda 0,25,
limiar no percentil 10 (8,9% das perguntas da report voltam ao base); moe_lora wise lambda 1,0.

- **Portão reprovado**: K = 4 grupos 51,60 contra única 51,56, p = 0,705. Uma única memória basta
  (a C2 não tem apoio, nem para experts de memória nem para experts LoRA).
- Os grupos são quase puros por dataset (pureza 0,56-1,0 com K = 4), mas o roteamento não ajuda: o
  kNN sobre o log único já acha vizinhos do mesmo domínio; o roteador oráculo por dataset também
  empata (51,55).
- Grupos aleatórios são piores (+0,25 contra +0,60): a memória precisa de vizinhos de fato
  parecidos.
- O MoE de experts LoRA (o desenho original) não bate o base (-0,10); com a memória por cima chega a
  +0,68, o mesmo que a memória sozinha.
- Curva do tamanho do log (macro na report, 3 subconjuntos por fração): 10% 50,66 ± 0,23 (abaixo do
  base 50,96), 25% 51,19 ± 0,23, 50% 51,26 ± 0,12, 100% 51,56. O ganho cresce com o log e não
  estabilizou em 8.789 perguntas.
- Nem o melhor sistema é significativo no macro: memória única contra base p = 0,212; por dataset
  só o NFCorpus (p = 0,005). A metade report do SciFact tem 50 perguntas.

### 5.9 Visão por pergunta da fase 4

Calculado a partir de `per_query_dense_seed_mean` de `runs/memory_moe_ensemble.json` sobre o dev
inteiro (que inclui a metade `select`), contra o base. Fração das perguntas do dev cujo nDCG@10
sobe / desce, e o desvio padrão da diferença por pergunta (x100):

| Braço | NFCorpus sobe / desce | SciFact | FiQA | Desvio padrão da diferença (N / S / F) |
|---|---|---|---|---|
| memory_pooled | 28,2 / 19,8% | 11,0 / 8,0% | 15,2 / 11,2% | 4,42 / 8,30 / 6,36 |
| memory_on_k1 | 34,7 / 31,0% | 22,0 / 13,0% | 25,6 / 26,2% | 6,67 / 12,82 / 14,69 |
| moe_lora | 31,0 / 28,5% | 18,0 / 13,0% | 24,8 / 23,8% | 6,55 / 13,43 / 13,31 |

Os braços treinados reordenam cerca de metade das perguntas sem ganho líquido; a memória muda
19-48% e prejudica 8-20%. O ganho da memória na metade select é +0,63 / +1,28 / +0,47 (macro +0,79)
contra +0,92 / +0,63 / +0,26 (macro +0,60) na report: o encolhimento da escolha já aparece.

### 5.10 Bloco A0: diagnósticos viram comandos (CPU, 2026-11-28)

Código `a5449a9`, resultados `735c6fe`; todo JSON tem `git_commit` a5449a9 e `git_dirty` false.
Todas as rodadas na CPU local (i7-11800H). Novo auxiliar `two_way`: escolhe na `select` e relata
na `report`, e o inverso; p de troca de sinal ponderado pelo macro como no `MOE_GATE`.

- **Teto do vetor de consulta livre** (`runs/free_ceiling_{ensemble,gte}.json`; substitui o
  diagnóstico 6.1). Professor conjunto: o passo escolhido na `select` (20) dá +5,18 / +5,69 / +5,70
  na `report`, macro +5,52 (p = 0,0001); direção inversa macro +6,29. Professor gte: macro na
  report +5,06 (passo 100), inverso +4,11 (passo 60); diferenças no dev inteiro no passo 500
  +3,08 / +2,05 / +8,62, que reproduzem a 6.1. O top-10 dentro dos 50 candidatos cai de 98-100%
  (base) para 89-94% no passo 20. Transdutivo (notas do professor nas próprias perguntas
  avaliadas): um limite superior, não um método. A primeira metade da C7 ("o índice congelado não é
  o teto") agora tem um comando no repositório.
- **Diagnóstico de ajuste** (`runs/fit_diag_{gte,ensemble}.json`; substitui a 6.2). Adaptadores do
  gte no tau de treino 0,05: redução da perda no treino 17,7 / 29,7 / 15,4%, no dev
  14,1 / 20,8 / 12,3% (reproduz a 6.2, agora sobre 3 sementes). Adaptadores do conjunto no tau de
  treino 0,02: treino 46,9 / 52,7 / 40,8%, dev 38,3 / 41,4 / 25,8%; com tau 0,05 os mesmos
  adaptadores quase não mexem na perda, então a perda tem de ser lida na temperatura de treino. Os
  vetores livres cortam a perda em 80-91% (perda de ajuste em `free_ceiling_*.json`).
- **Profundidade dos candidatos** (`runs/fusion_dev.json`, `fusion-dev` estendido): valores dos 50
  primeiros idênticos bit a bit ao arquivo anterior; nDCG@10 oráculo de denso+BM25
  65,11 / 99,00 / 76,18 com 100 e 70,83 / 99,00 / 82,10 com 200 (como na 7.14, agora a partir do
  comando); recall 22,69 / 99,15 / 71,57 com 100.
- **Rocchio e CSLS** (`runs/query_baselines.json`; substitui as grades de rascunho da 6.3).
  Rocchio: macro na report +0,19 (p = 0,12), inverso −0,32. CSLS: macro na report −0,22 (p = 0,69),
  inverso +0,75 (p = 0,093). Nenhum se separa do ruído; mantidos como baselines.
- **Twostage escalado** (`runs/twostage_scaled_{ensemble,gte}.json`, nó A5). λ = 0,25 escolhido nas
  duas direções para os dois professores; macro na report −0,04 (conjunto, p = 0,90) e −0,10 (gte).
  λ = 1 reproduz exatamente o macro na report do twostage da 3b. Encolher o adaptador twostage não o
  transforma em ganho: o negativo do twostage está fechado; sem retreino com alvo encolhido.
- **Tempos de CPU** (`runs/cpu_timing.json`): prepare 26 / 13 / 76 s; fit_free nas 8.789 perguntas
  de treino 12,6 s; uma época de treino da fase 3 168 s; codificação de documentos 25,0 docs/s
  (bge-small), 8,15 docs/s (bge-base), ou seja, 0,74 h e 2,26 h para os 66.454 documentos.

### 5.11 Bloco A1 + A4: a memória no híbrido, deixar um de fora, estratos, suavidade (CPU)

Código `e493799`, resultado `runs/memory_lab_ensemble.json` (`2d50bbc`, `git_dirty` false).
Professor conjunto; log único das 8.789 perguntas de treino exatamente como na fase 4. LOO: toda
pergunta de treino é uma consulta com a própria linha do log mascarada; os rótulos de treino são
lidos **só para dar nota ao LOO** (aprovação do dono, 2026-11-28); (k, λ) vêm da metade `select`
do dev. Híbrido: fusão convexa com BM25 no alpha de `runs/teacher_dev.json` (o peso implantado),
mesmo alpha para o base e a memória.

| | Denso | Híbrido |
|---|---|---|
| Metade report do dev, escolha select→report (k 50, λ 0,25) | +0,98 / +0,72 / +0,40, macro +0,70 (p = 0,137) | −0,18 / −0,11 / +0,24, macro −0,01 (p = 0,98) |
| Dev, direção inversa | macro +0,40 (p = 0,51) | macro −0,05 (p = 0,89) |
| LOO, 8.789 perguntas de treino | +0,78 / +2,10 / −0,07, **macro +0,94 [0,65; 1,23]**, p = 0,0001 | +0,16 / +0,41 / −0,34, macro +0,08 [−0,12; 0,27], p = 0,45 |

- Reprodução: na configuração do memory_moe (k 20, λ 0,25) o macro na report é 51,605 contra
  51,561 na T4 (diferença 0,044). A escolha na CPU passou para k 50 por um quase empate de 0,04 na
  metade select (os vetores livres da CPU e da T4 diferem na terceira casa decimal da perda de
  ajuste).
- **Não é um cache** (`CACHE_RULE` pré-registrada): 65,4% do ganho macro denso no LOO vem de
  perguntas com cosseno do vizinho mais próximo ≥ 0,90 e 44,0% do quintil de cima, ambos abaixo de
  70%. O ganho se concentra sim nos vizinhos próximos: ganho no LOO do SciFact por quintil do
  cosseno do vizinho mais próximo 0,09 / 0,28 / 1,39 / 4,13 / 4,66. Fração de perguntas com um
  vizinho em cos ≥ 0,90: 10% / 36% / 1% (NF / SF / FiQA). Perguntas do dev com uma quase cópia no
  treino por Jaccard de tokens ≥ 0,8: 0,3% / 19% / 0%.
- **Suavidade (A4):** o cosseno dos resíduos de pares de treino 20-NN sobe com o cosseno das
  perguntas em todo dataset (NF 0,32 → 0,55 → 0,89 com cosseno das perguntas 0,60-0,65 /
  0,80-0,85 / ≥ 0,95; SF 0,31 → 0,65 → 0,92; FiQA 0,28 → 0,44 → 0,90; pares aleatórios 0,25-0,26).
  O FiQA é um pouco menos suave na mesma similaridade, mas sobretudo quase não tem vizinhos
  próximos, o que explica o ganho plano da memória nele.
- **Sensibilidade ao alpha e redundância [diag]** (análise de um subagente, rascunhos
  `alpha_sweep.py` / `analyze.py`, mesmo caminho de código, valores por pergunta iguais aos do JSON
  exatamente; vira uma seção do `memory-lab` antes de qualquer citação): alpha escolhido de novo na
  `select` para cada braço dá report +0,04 [−0,37; 0,45]; alpha escolhido no dev aplicado ao LOO
  −0,09 [−0,26; 0,08]; o alpha oráculo otimista do LOO +0,15 [−0,05; 0,36]. O ganho denso se
  correlaciona com o que a fusão com BM25 acrescenta sobre o denso (r = 0,33 / 0,56 / 0,29) e fica
  em perguntas onde o BM25 bate o denso; a fusão guarda ~20% das melhoras da memória e 19-43% dos
  prejuízos. A perda do híbrido no FiQA é difusa em perguntas sem vizinho próximo (cosseno do mais
  próximo < 0,80) e aparece em todo alpha de 0,1 a 0,8.
- **Decisão (regra D21, fixada antes da rodada):** o ganho no híbrido é < +0,2 e o IC do LOO no
  híbrido cruza 0, então o enquadramento centrado na memória (caminhos M e M-cache) é largado. O
  artigo é o estudo empírico honesto (caminho E); A2 e A3 não rodam. A memória entra como "uma
  memória no lado da pergunta sem treino dá um ganho denso real (+0,94 no LOO) que a fusão com BM25
  já cobre". Em aberto para o dono: isso apoia sim a memória em implantações só densas (por exemplo
  uma API de embeddings fechada sem índice léxico), que a regra do híbrido não cobria.
- O item sobre alpha acima agora é a seção `hybrid_alpha` do mesmo arquivo; ver 5.12.

### 5.12 Sensibilidade da memória ao alpha do híbrido

Código `693f52e`, resultado em `runs/memory_lab_ensemble.json` `hybrid_alpha` (commitado em
`4d962d4`, CPU). A escolha densa da memória (k 50, λ 0,25) em todo alpha em {0, 0,1, ..., 1};
memória menos base, x100, IC normal de 95%, p de troca de sinal, macro com peso 1 / (3 x n). A
varredura do LOO no híbrido confere exatamente com o LOO no híbrido da 5.11 onde se sobrepõem
(`check_loo_hybrid_max_abs_diff` 0,0).

| Linha | Como o alpha é escolhido | Metade report | LOO (8.789 perguntas de treino) | Justo? |
|---|---|---|---|---|
| (a) | por dataset e por braço na `select` (base 0,7 / 0,6 / 0,8; memória 0,7 / 0,6 / 0,7) | +0,47 / −0,25 / −0,09, **macro +0,04 [−0,37; 0,45]**, p = 0,84 | — | sim |
| (b) | os alphas de (a), aplicados ao LOO | — | +0,29 / +0,25 / −0,82, **macro −0,09 [−0,26; 0,08]**, p = 0,29 | sim |
| oráculo | por braço nas próprias perguntas relatadas | macro +0,47 [−0,63; 1,57], p = 0,41 | macro +0,15 [−0,05; 0,36], p = 0,14 | não, limite superior |
| compartilhado | um alpha para os dois braços, 11 valores | macro −0,17 a +1,44 (+0,70 com alpha 1, só denso) | macro −0,02 a +0,94 | não, melhor de 11 |

- As linhas justas não dão ganho no híbrido. O FiQA é negativo no LOO em toda linha com alphas
  fixos (−0,82 nos alphas de (a)).
- A linha de alpha compartilhado tem pico em alpha 0,9 (report +1,44 [0,34; 2,53], p = 0,006; LOO
  +0,77 [0,50; 1,04]). É o melhor de 11 valores escolhido depois de ver a `report`, então não é um
  resultado. Mede sobretudo o base fora do próprio melhor alpha: em 0,9 o base fica 1,17 abaixo do
  próprio macro oráculo na report (50,61 contra 51,78), enquanto a memória fica 0,21 abaixo do dela
  (52,05 contra 52,26). Com cada braço no próprio melhor alpha (linha oráculo) a diferença é +0,47.
- Leitura: o ganho denso da memória e a contribuição do BM25 se sobrepõem; nenhum alpha escolhido
  sem olhar as perguntas relatadas o recupera. A regra D21 se mantém.

### 5.13 Controles do negativo da fase 3

Pergunta: o negativo da 5.7 é uma propriedade do sinal sem rótulo, do encoder de 33M, da torre de
documentos congelada, do LoRA nos pesos ou da receita de treino? Todas as linhas: nDCG@10 denso,
escolha na `select` pelo `two_way` sobre (configuração, época) na semente 0, depois as sementes
nessa escolha; os números são a média das sementes na metade `report` contra o base sem treino do
mesmo encoder; p de troca de sinal ponderado pelo macro. As linhas marcadas "quebra premissa" leem
rótulos de treino (e a B3 reindexa); são referências, não métodos candidatos.

| Controle | Quebra premissa | Onde, tempo | Sementes | Δ na report N / S / F | **Δ do macro na report (p)** | Inverso | Mesma escolha nos dois sentidos | Fonte |
|---|---|---|---|---|---|---|---|---|
| A7 LoRA de consulta supervisionado, bge-small (alvos oráculo dos rótulos de treino) | sim, rótulos de treino | CPU, 1,09 h | 3 | −0,42 / −0,51 / +0,08 | **−0,28 (0,73)** | −0,17 (0,83) | sim | `runs/lora_supervised.json` (`693f52e`, resultados `4d962d4`) |
| B1 LoRA sem rótulo no bge-base-en-v1.5 (110M) contra o bge-base | não | T4 do Kaggle, 0,69 h | 3 | +0,09 / −2,93 / +0,02 | **−0,94 (0,14)** | −0,42 (0,55) | sim | `runs/lora_k1_base.json` (`6ca27cb`) |
| B3 duas torres, ajuste fino completo, supervisionado, reindexado | sim, rótulos de treino e reindexação | T4 do Kaggle, 1,68 h | **1** | +1,76 / −3,98 / −2,93 | **−1,71 (0,12)** | não válido (escolhas diferem) | não | `runs/both_towers.json` (`693f52e`, resultados `4d962d4`) |
| Mapa no espaço de saída q' = norm(q + f(q)), posto baixo r 16 / 64 ou MLP (estilo Q-REACT) | não | CPU, 0,15 h | 3 | +0,23 / −0,04 / −0,19 | **0,00 (1,00)** | não válido (escolhas diferem) | não | `runs/output_adapter.json` |
| Mapa de saída com amostragem balanceada por dataset, contra a proporcional | não | CPU, 0,08 h | 3 | −0,28 / +0,35 / −0,25 | **−0,06 (0,80)** | — | — (sem grade) | `runs/output_adapter_balanced.json` |
| LoRA da fase 3, dropout do backbone desligado contra ligado | não | CPU, 1,79 h | 3 | −1,16 / −0,12 / +0,39 | **−0,30 (0,47)** | — | — (sem grade) | `runs/k1_dropout.json` |

Detalhes por linha:

- **A7.** Alvo por pergunta de treino: p = grau / soma dos graus sobre os documentos relevantes
  dela, com os documentos relevantes que faltam nos 50 candidatos acrescentados
  (93.871 / 37 / 5.365 acrescentados). Escolha lr 1e-4, tau 0,05, 256 negativos, 3 épocas. Desvio
  padrão entre sementes do macro na report 0,20. Os 12 pontos da grade ficam abaixo do base na
  `select` (melhor 46,90 contra base 47,22). Com rótulos de treino a mesma receita de LoRA continua
  sem bater o base: a fonte do rótulo não é o que a limita.
- **B1.** bge-base com os próprios embeddings de documento, z-scores do professor sobre os 50
  primeiros do híbrido do bge-small (do cache, nenhum par novo com nota), LoRA r 8 em query e
  value, gradient checkpointing, tau e negativos da escolha da fase 3. Escolha lr 1e-4, tau 0,02, 4
  épocas. O encoder maior sozinho é melhor (macro na report do bge-base 51,92 contra 50,96 do
  bge-small), mas o LoRA dele perde 0,94 contra ele, sobretudo no SciFact (−2,93, p = 0,07).
  Tentativas anteriores pararam no limite de VRAM; resolvido codificando os documentos com lote 8
  (`5cb0c77`) e gradient checkpointing. O commit `6ca27cb` está em `origin/main`.
- **B3.** bge-small, duas torres com pesos compartilhados, InfoNCE com tau 0,05 com um documento
  relevante e um documento não relevante dos 50 primeiros do híbrido por pergunta, corpus
  recodificado a cada avaliação. Grade lr {2e-5, 5e-5} x 3 épocas. Uma semente só, cortada para
  caber no orçamento de 3 h do Kaggle. Escolha select→report lr 5e-5, 2 épocas: grade na semente 0
  −2,74 (p = 0,03), média das sementes (uma semente) −1,71 (p = 0,12). A direção inversa escolhe lr
  2e-5, 1 época, então os +1,91 / +2,22 dela são medidos na metade que escolheu a configuração da
  semente e não são válidos. O NFCorpus sobe (+1,76), o SciFact e o FiQA caem. Não existe desvio
  padrão entre sementes; o desvio do macro da A7 (0,20) é a referência mais próxima.
- **Mapa de saída.** Um adaptador compartilhado pelos três datasets, treinado nos embeddings de
  treino do base (o encoder nunca roda no treino), perda de destilação como na fase 3 com tau 0,02
  e 256 negativos. Grade posto baixo r {16, 64} e MLP (oculta = 384) x lr {1e-3, 3e-3} x 20 épocas,
  lida a cada 5. Escolha MLP, lr 1e-3, 10 épocas. Contra a memória nas mesmas perguntas da report:
  −0,70 [−1,50; 0,10], p = 0,09. No híbrido com os alphas da `select`: −0,24 [−1,37; 0,89]. Redução
  da perda no tau de treino 0,02: treino 53 / 60 / 42%, dev 42 / 46 / 28% (N / S / F); o LoRA da
  fase 3 corta 47 / 53 / 41% e 38 / 41 / 26% (`runs/fit_diag_ensemble.json`); os vetores livres
  cortam 81 / 91 / 92% da perda no dev (`runs/free_ceiling_ensemble.json` `fit_loss`, tau 0,05,
  então a comparação é aproximada). O mapa ajusta o objetivo de treino mais ou menos tão bem quanto
  o LoRA e transfere do mesmo jeito.
- **Amostragem balanceada.** Lotes iguais por dataset na escolha do mapa de saída: −0,06 contra a
  proporcional (p = 0,80) e −0,06 contra o base (p = 0,93). A fatia de 63% do FiQA nas perguntas de
  treino não é o motivo de os aprendizes falharem.
- **Dropout.** A escolha da fase 3 com o conjunto (sem grade), treinada na CPU com o backbone em
  modo de treino (como na fase 3) ou em modo de avaliação. Dropout ligado: −0,26 contra o base
  (p = 0,77; desvio entre sementes 0,53); dropout desligado: −0,55 (p = 0,52; desvio 0,21).
  Desligado contra ligado −0,30 (p = 0,47), com NFCorpus −1,16 (p = 0,001). Desligar o dropout não
  ajuda. A escolha vem da seleção da fase 3 no dev inteiro, que inclui a `report`.

Leitura: nenhum aprendiz bate o próprio base na `report`, sem rótulo ou supervisionado, 33M ou
110M, torre de consulta ou as duas torres, nos pesos ou no espaço de saída. Cada um ajusta em parte
o objetivo de treino e mexe em muitas perguntas para os dois lados (5.9). O limite é generalizar a
correção por pergunta do professor para perguntas novas, não a fonte do rótulo, a escala, a torre
congelada ou a forma da perda. Ressalvas: a B3 tem uma semente; A7 e B3 usam uma receita cada; a B1
é um único encoder maior da mesma família.

### 5.14 Variantes da memória

Primeira rodada em `5cb0c77` com mudanças não commitadas; rodada de novo limpa em `3516983` com os
mesmos números, resultado `runs/memory_variants.json` (commit `d5f111b`, CPU, 0,47 h). Regra
escrita em `settings.rule` antes de qualquer resultado: uma variante é escolhida na `select` pelo
macro do híbrido com os alphas da `select`; o caminho M só reabre se o ganho dela no híbrido na
`report` for ≥ +0,2 macro E o IC do LOO no híbrido ficar acima de 0.

Grade (54 configurações): k {20, 50} x λ {0,25, 0,5} x pesos softmax(sim / T) com T {0,01, 0,025,
0,05, 0,1, 0,2} ou uniformes (24); e com k 50, T 0,05, λ {0,25, 0,5}: PCA dos resíduos para
{8, 32, 128, completo} componentes, portões rígidos ou suaves no cosseno do vizinho mais próximo
com θ {0,6, 0,7, 0,8, 0,9}, e um portão de acordo (cosseno médio entre pares dos resíduos dos k
primeiros) nos quartis da `select` (30). Checagens: λ 0 é igual ao base exatamente; a linha k 50,
λ 0,25, T 0,05 é igual ao `memory_lab` exatamente; PCA completo é igual a sem PCA.

| | Δ do macro na report contra o base | Δ do macro no LOO |
|---|---|---|
| Escolha: k 50, λ 0,25, T 0,05, portão rígido θ 0,7 (híbrido) | +0,01 [−0,39; 0,42], p = 0,96 (+0,43 / −0,30 / −0,09) | híbrido −0,10 [−0,26; 0,06], p = 0,21 |
| Mesma escolha, denso | +0,50 [−0,36; 1,36], p = 0,27 | denso +0,94 [0,65; 1,23] |
| Melhor variante densa na `select` (k 20, λ 0,25, T 0,025) | denso +0,66, p = 0,19 | — |

Decisão (`decision` no arquivo): ganho na report < +0,2 e IC do LOO não acima de 0, então **o
caminho E fica**. As variantes vão para o artigo como uma tabela de robustez. O topo do ranking na
`select` é plano (as seis melhores ficam a menos de 0,10 de macro), então a escolha é quase
arbitrária.

### 5.15 Diagnósticos da memória

Código e resultado em `3516983` (rodada limpa de novo, `git_dirty` false; mesmos números da rodada
suja anterior), resultado `runs/memory_diagnostics.json` (commit `d5f111b`, CPU, 0,33 h, pico de
RAM 3,1 GB). Responde às perguntas dos revisores externos sobre de onde vêm os vizinhos da memória e
quão estáveis são os resíduos dela. Checagens: o braço com o log inteiro é igual ao `memory_lab` a
menos de 5e-7 no dev e no LOO.

Braços: logs deixando um dataset de fora (log = um dataset, os outros dois, ou todos), espaço dos
vizinhos (denso, TF-IDF, fusão por posto recíproco `fused`), filtros de acordo dos professores
(remover as linhas do log abaixo do quantil de 10% / 25% do Kendall tau entre gte e granite, ou
ponderar por max(tau, 0)), e a média de três resíduos reajustados em subconjuntos aleatórios de 40
dos 50 candidatos (`avg_subsets`).

| Braço | Δ do macro denso na report | Δ do macro denso no LOO | Δ do macro híbrido na report | Δ do macro híbrido no LOO |
|---|---|---|---|---|
| Só o próprio dataset (`lodo_own`) | +0,66 (p 0,17) | +0,94 [0,64; 1,24] | +0,03 | −0,05 [−0,23; 0,13] |
| Só os outros dois datasets (`lodo_others`) | −0,44 (p 0,29) | +0,01 [−0,14; 0,16] | +0,08 | −0,66 [−0,94; −0,39] |
| Log inteiro, vizinhos densos (`lodo_all`) | +0,70 (p 0,14) | +0,94 [0,65; 1,23] | +0,04 | −0,09 [−0,26; 0,08] |
| Vizinhos TF-IDF | +0,65 (p 0,18) | +1,15 [0,82; 1,47] | +0,23 | −0,08 [−0,32; 0,15] |
| **RRF de denso e TF-IDF (`fused`, escolha da regra)** | +0,76 (p 0,10) | +1,01 [0,71; 1,32] | **+0,15 (p 0,47)** | **+0,10 [−0,07; 0,26]** |
| Filtro de acordo 10% / 25% | +0,63 / +0,51 | +0,89 / +0,77 | +0,02 / −0,01 | −0,12 / −0,15 |
| Peso por acordo | +0,61 | +0,96 | +0,06 | −0,09 |
| Média dos resíduos dos subconjuntos | +0,44 | +0,73 | −0,02 | −0,16 |

Achados descritivos:

- **A memória é do próprio domínio.** Fração dos 50 vizinhos do próprio dataset no dev: NFCorpus
  94%, SciFact 61%, FiQA 99% (fração do peso 96 / 79 / 99%). O LOO denso com o log dos outros
  datasets dá +0,01 contra +0,94 com o próprio log. Por dataset (LOO denso, próprio log): NFCorpus
  +0,80, SciFact +2,08, FiQA −0,06. O FiQA, o maior log, não ganha nada da própria memória no LOO.
- **Os professores discordam muito dentro dos 50 primeiros.** Kendall tau mediano gte–granite
  0,43 / 0,47 / 0,48 (N / S / F); os resíduos que eles induzem ainda apontam para o mesmo lado
  (cosseno mediano de 0,84 no NFCorpus). Filtrar ou ponderar pelo acordo não ajuda.
- **Os resíduos são estáveis à amostra de candidatos.** Cosseno entre resíduos reajustados em
  subconjuntos diferentes de 40 dos 50: média de 0,87–0,89; com o resíduo dos 50 inteiros
  0,92–0,94. Tirar a média deles não ajuda.
- **O espaço dos vizinhos importa um pouco no denso** (LOO com TF-IDF +1,15 contra denso +0,94) e
  não no híbrido, onde o BM25 já carrega o sinal léxico.

Decisão (`decision`): escolha `fused`, híbrido na report +0,15 < +0,2 e IC do LOO cruza 0, então
**o caminho E fica**. As linhas `report→select` do arquivo escolhem α na metade em que relatam e
são só descritivas (`settings.note_selection_bias`).

### 5.16 Professor na hora da consulta: reordenar, fusão de notas, cascata (`rerank-dev`)

Primeira rodada depois da D22 (professor permitido na hora da consulta). Código e resultado em
`3516983` (rodada limpa de novo), `runs/rerank_dev.json` (commit `d5f111b`, CPU, 0,21 h sem a
sonda de latência). Regra `RR_RULE` fixada no código antes da rodada: o braço escolhido na
`select` vira o candidato ao teste pré-registrado só se o ganho dele na `report` sobre o híbrido
for ≥ +0,5 macro com p < 0,05 e o IC do LOO dele ficar acima de 0.

Braços sobre os 50 primeiros do híbrido (α por dataset vindo da `select`): reordenar pelo gte, pelo
granite ou pela média dos z-scores dos dois; fusão de notas (1 − β)·z(primeiro estágio) +
β·z(professor), β ∈ {0, 0,1, …, 1} escolhido por dataset na `select`; o mesmo com o primeiro
estágio híbrido+memória. As notas do professor vêm do cache (leituras estritas); pares que não
estão no cache são tirados do ranking (`dropped`).

| Braço | Δ na report N / S / F | **Δ do macro na report (p)** | Inverso | Δ do macro no LOO [IC 95%] | LOO N / S / F |
|---|---|---|---|---|---|
| híbrido + memória | +0,47 / −0,25 / −0,09 | +0,04 (0,84) | +0,32 | −0,09 [−0,26; 0,08] | +0,29 / +0,25 / −0,82 |
| reordenar gte | +1,07 / +7,22 / +5,21 | +4,50 (0,0008) | +1,51 | +1,55 [0,94; 2,16] | −0,86 / −0,38 / +5,89 |
| reordenar granite | +1,40 / +5,76 / +1,83 | +2,99 (0,002) | +1,81 | +0,80 [0,29; 1,30] | −0,32 / +1,00 / +1,71 |
| reordenar conjunto | +2,14 / +8,39 / +5,39 | +5,31 (0,0001) | +2,84 | +2,61 [2,08; 3,14] | +0,26 / +1,67 / +5,90 |
| **fusão gte (escolha da regra; β 0,7 / 0,6 / 0,8)** | +2,70 / +6,21 / +6,64 | **+5,18 (0,0001)** | +2,61 | **+3,32 [2,90; 3,75]** | +1,00 / +1,94 / +7,03 |
| fusão granite | +2,16 / +3,96 / +3,21 | +3,11 (0,0001) | +2,34 | +2,13 [1,74; 2,52] | +1,04 / +2,19 / +3,15 |
| fusão conjunto | +2,49 / +4,91 / +5,39 | +4,26 (0,0001) | +3,11 | +3,14 [2,77; 3,52] | +1,11 / +2,43 / +5,90 |
| fusão gte + memória | +2,83 / +3,72 / +5,81 | +4,12 (0,0001) | +2,41 | +3,04 [2,70; 3,39] | +1,12 / +1,73 / +6,29 |
| fusão conjunto + memória | +2,48 / +8,15 / +5,64 | +5,42 (0,0001) | +3,55 | +3,16 [2,71; 3,61] | +1,42 / +2,29 / +5,76 |

Decisão (`decision`): `fuse_gte` passa nas três condições; **`candidate_for_test` true**.
Leituras:

- Fundir o professor com o primeiro estágio bate a reordenação pura no LOO para todo professor (gte
  +3,32 contra +1,55): no LOO, reordenar com o gte perde no NFCorpus e no SciFact, e com o granite
  no NFCorpus (gte −0,86 / −0,38 / +5,89, granite −0,32 / +1,00 / +1,71, conjunto +0,26 / +1,67 /
  +5,90); a fusão nunca perde.
- A memória não acrescenta nada quando o professor está no circuito (fusão gte + memória +3,04
  contra +3,32 no LOO).
- Cascata (professor só na fração f das perguntas menos certas, sinais sem rótulo): com a margem
  do primeiro estágio (nota do top-1 menos a do top-10), `fuse_gte` chega a 43 / 64 / 82% do ganho total com f 0,2 /
  0,3 / 0,5 na `report` e 36 / 44 / 69% no LOO; 85% com f 0,7 no LOO. A entropia dá algo parecido.
  O cosseno do vizinho mais próximo da memória é o sinal mais fraco (58% com f 0,5, LOO).
- Latência por pergunta do gte nos 50 primeiros: 2,3–3,8 s na GTX 1650 (pela vazão da rotulagem do
  dev), 1,1 s na T4 (FiQA), 16–24 s na CPU local (medido nesta rodada enquanto outro trabalho de CPU
  rodava; a rodada anterior sem ele mediu 12,8–19,4 s). O conjunto dobra esses valores.

Ressalvas (da revisão desta rodada):

- **Pares do cache.** Só existem notas do professor para os pares rotulados antes (50 primeiros do
  híbrido no α do teacher-dev). Onde o primeiro estágio atual difere, os pares faltantes são
  tirados: `beta0_vs_first_stage_max_abs_diff` é 0,08 no dev e 0,37 no LOO, então o braço de
  referência é um pouco favorecido (no máximo nesse tanto); os braços com memória perdem mais pares
  (`dropped`) e ficam em desvantagem.
- **A `report` não é totalmente nova.** Os dois professores foram escolhidos no dev inteiro na fase
  2a; só o β é escolhido na `select` aqui. O LOO é a estimativa mais limpa (+3,32).
- Isso quebra a premissa original "sem professor na hora da consulta" (D22); é o método sob as
  novas premissas, não sob as antigas.

### 5.17 L1: qualidade dos pseudo-rótulos dos professores

`run.py label-quality`, código e resultado em `0819f4f` (limpo), `runs/label_quality.json` (commit
`2b1c279`, CPU, 2,1 min). As ordenações dos professores sobre os 50 primeiros do híbrido em cache
medidas contra os rótulos; os rótulos de treino são lidos só para avaliação (o método nunca os lê).
nDCG@10 com rótulos graduados sobre todos os documentos relevantes; o oráculo é a melhor ordenação
dos mesmos 50 candidatos.

| nDCG@10 | Primeiro estágio | gte | granite | Conjunto | Oráculo dos 50 primeiros | Recall dos 50 primeiros |
|---|---|---|---|---|---|---|
| Treino NFCorpus | 36,0 | 35,1 | 35,6 | 36,3 | 60,4 | 27,2 |
| Treino SciFact | 77,9 | 77,3 | 78,6 | 79,3 | 95,5 | 95,5 |
| Treino FiQA | 42,1 | 47,9 | 43,8 | 48,0 | 71,0 | 66,9 |
| **Macro no treino** | 52,0 | 53,4 | 52,6 | **54,5** | 75,6 | |
| Macro no dev | 50,2 | 53,1 | 52,5 | 54,1 | 75,8 | |

Fração das perguntas cujo top-1 é relevante (macro no treino): primeiro estágio 51,9%, gte 53,9%,
granite 52,6%, conjunto 55,1%, oráculo 87,7%. Kendall tau gte–granite mediano 0,43 / 0,47 / 0,48.
Dois pares de treino do FiQA faltam no cache (de 275.000). As linhas do dev reproduzem
`runs/teacher_dev.json` exatamente no SciFact e no FiQA e a menos de 0,02–0,05 no NFCorpus (empates
entre documentos repetidos, `settings.teacher_dev_match`).

Leitura: como rotuladores, os professores são só um pouco melhores que o primeiro estágio que eles
reordenam, e no NFCorpus o gte é pior. Quase toda a vantagem deles está no FiQA. Isso combina com
dois resultados anteriores: no LOO, reordenar com o gte perde no NFCorpus e no SciFact (o granite, no NFCorpus), enquanto a
fusão com o primeiro estágio não perde (5.16), e os alunos destilados desses professores não batem
o base (5.13): o sinal de rótulo que eles destilam é fraco fora do FiQA. Isso também limita o que um
treino no estilo GPL (L2) pode aprender dos mesmos professores.

### 5.18 Bloco L no Kaggle

Lançado em 2026-11-29 no commit `2b1c279` (código revisado, `d24a655`): `gpl-data` (L2, perguntas
sintéticas rotuladas pelos dois professores) e `label-curve` (L3, referência supervisionada com as
duas torres com 1%, 10% e 100% dos rótulos de treino), em paralelo em duas sessões de T4;
`gpl-train` depois que os arquivos do `gpl-data` foram juntados ao dataset do cache. Cada comando
grava os cortes que fez em relação ao desenho completo em `settings.cuts` (orçamento de 3 h por
rodada no Kaggle): GPL com 4.000 documentos do FiQA de 57.638, uma época, duas sementes, só rótulos
do conjunto; label-curve com no máximo 2 épocas, sementes 2/1/1, e as frações menores reusando o lr
escolhido em p = 1. Os desenhos completos voltam só trocando constantes, depois que a cota renovar
em 2026-12-05.

**Dados da L2** (`runs/gpl_data.json`, rodado em `2b1c279`, limpo; commitado em `5602e9d`; 1,97 h
de T4). `BeIR/query-gen-msmarco-t5-base-v1`, 3 perguntas por documento: 10.722 / 15.383 / 11.846
mantidas (NFCorpus / SciFact / FiQA) depois de remover 495 cópias e 2 perguntas do SciFact iguais a
uma pergunta do dev ou do teste. 113.845 pares (pergunta, documento) com nota de cada professor,
nenhum faltando; taxas na T4 28,5 / 31,8 / 55,7 pares/s (gte) e 27,6 / 30,7 / 53,9 (granite). As
notas foram juntadas ao cache com `INSERT OR IGNORE`; toda chave compartilhada com o cache local
tinha o mesmo valor (diferença máxima 0).

**Curva de rótulos da L3** (`runs/label_curve.json`, rodado em `2b1c279`, limpo; commitado em
`5602e9d`; 2,07 h de T4). bge-small, duas torres, InfoNCE com 7 negativos difíceis, treinado em
subconjuntos aninhados dos rótulos de treino; referência = o modelo sem treino pelo mesmo pipeline
na mesma rodada. Diferença da média das sementes na `report` (escolha na `select`), nDCG@10 macro,
p pareado de troca de sinal entre parênteses:

| Rótulos de treino (perguntas N / S / F) | Sementes | Denso | Híbrido | Híbrido + fuse_gte |
|---|---|---|---|---|
| base na `report` | — | 50,97 | 50,63 | 55,84 |
| 1% (26 / 7 / 55) | 1 | −3,80 (0,0001) | −1,01 (0,19) | −0,90 (0,18) |
| 10% (258 / 71 / 550) | 1 | −0,86 (0,36) | +0,51 (0,48) | −1,77 (0,04) |
| 100% (2.582 / 707 / 5.500) | 2 | −0,76 (0,52) | +1,14 (0,15) | −0,25 (0,75) |

Escolha com 100%: lr 3e-5, 2 épocas; desvio entre sementes do macro na `report` 0,15 / 0,68 /
0,53. A outra direção (`report`→`select`) dá +2,08 / +3,08 (p 0,0008) / +3,31 (p 0,0002) com 100%,
mas ali a escolha (lr, época) difere entre as metades (`same_pick_both_ways` false) e essa direção
reusa as sementes treinadas para a escolha da `select`, então não é limpa para as linhas do híbrido
e da fusão. A maior parte da diferença entre as direções é o SciFact (50 perguntas por metade):
denso −3,32 num sentido, +5,64 no outro.

Leitura: treinar com todos os rótulos de treino (8.789 perguntas) não bate o bge-small sem treino na
`report` em nenhum braço, e 1% dos rótulos prejudica o recuperador denso. Também não soma ao
professor na hora da consulta: a fusão com o gte sobre o primeiro estágio ajustado fica a menos de
0,25 da fusão sobre o base. Então a falha dos alunos sem rótulo (5.13) não se explica pela falta de
rótulos: com esta receita, este encoder e estes tamanhos de dev, os rótulos dão no máximo cerca de
+1 no híbrido, sem significância. Isso concorda com as rodadas supervisionadas anteriores de uma
semente (`runs/both_towers.json` −1,71, `runs/lora_supervised.json` −0,28) sob uma segunda receita.
Limites: 2 épocas, 2 valores de lr, uma semente abaixo de 100%.

**Regra da L2, fixada antes do resultado do `gpl-train`** (escrita enquanto ele roda, 2026-11-29):
- Primária: GPL híbrido + fuse_gte contra o híbrido base + fuse_gte da mesma rodada, média das
  sementes, `select`→`report`. Se o macro for ≥ +0,5 e p < 0,05, o primeiro estágio do GPL substitui
  o base no pipeline candidato para o pré-registro (exige reindexar, permitido pela D22). Senão o
  candidato continua híbrido base + fuse_gte (5.16).
- Secundária: GPL híbrido contra híbrido base, mesmos limiares: relatada como resultado de primeiro
  estágio sem o professor na hora da consulta; sozinha, não muda o candidato.
- `report`→`select` só conta se `same_pick_both_ways` for true.

**Treino da L2** (`runs/gpl_train.json`, rodado em `2b1c279`, limpo; commitado em `ca21c9a`; sessão
de 2,21 h de T4). bge-small com as duas torres, MarginMSE nas margens do conjunto das 37.951
perguntas do GPL (nenhum par removido; Pearson das margens gte–granite 0,80), grade lr
{1e-5, 2e-5} × {0,5, 1} época na semente 0, depois as sementes 1 e 2 na escolha (lr 1e-5, 1
época). Os pares do dev dos 50 primeiros do GPL que faltavam no cache (11.855) receberam nota do gte
na rodada e foram juntados ao cache. Média das sementes, `select`→`report`, diferença de nDCG@10
macro (p pareado de troca de sinal):

| Braço | Diferença contra o mesmo braço sobre o base | N / S / F |
|---|---|---|
| Denso | −0,98 (0,18) | +1,67 / −1,68 / −2,93 |
| Híbrido (regra secundária) | −0,81 (0,15) | +0,55 / +0,81 / −3,80 (p 0,0002) |
| **Híbrido + fuse_gte (regra primária)** | **−0,86 (0,052)** | +0,15 / −0,87 / −1,86 (p 0,0014) |

Desvio entre sementes do macro denso na `report` 0,09. `same_pick_both_ways` é false, então
`report`→`select` não conta (denso −0,45, híbrido −0,75, fusão +1,23 p 0,12). Contra o híbrido
base sem o professor, GPL + fuse_gte dá +4,35 (p 0,0001), tudo vindo da fusão.

Resultado da regra: tanto a regra primária quanto a secundária reprovam. O candidato para o
pré-registro continua híbrido base + fuse_gte (5.16). O GPL prejudica mais o FiQA, o dataset em que
só 4.000 dos 57.638 documentos geraram perguntas (um corte, `settings.cuts`), e ajuda só o denso do
NFCorpus. Com a L1 (professores pouco melhores que o primeiro estágio fora do FiQA) e a L3 (os
rótulos também não ajudam), a leitura é que o encoder de 33M não ganha nada confiável de nenhum
sinal de treino testado aqui, com ou sem rótulo; o ganho disponível é o professor na hora da
consulta.

### 5.19 Teste final (rodada única pré-registrada, 2026-11-29)

**Congelamento (B5).** `run.py freeze-test` no Kaggle (T4, commit `65d4fff`, árvore limpa,
83,5 min, pico de VRAM 1,39 GB, RAM 3,63 GB) fixou todo braço a partir do treino e do dev e gravou
a lista ordenada dos 50 primeiros de todo braço para toda pergunta de teste em
`runs/final_frozen.json` (commit `3136d06`, sha256
`43d6596442fd96b6cea9f5c2190be91889d82e47c40a7b32776c3f151bcc2b0d`). Candidatos do teste:
18.399 / 17.122 / 34.895 pares, todos com nota dos dois professores (0 faltando). Alpha congelado
(híbrido) 0,5 / 0,7 / 0,8, igual ao da fase 1; beta (`fuse_gte`) 0,6 / 0,6 / 0,8. alpha e beta
escolhidos de novo no dev inteiro diferem das escolhas da `select` da 5.16 em algumas células
(`checks`): o nDCG@10 no próprio dev muda no máximo 0,25 para o `fuse_gte` e 1,2-1,3 no SciFact
para o `hybrid_memory` e o `fuse_ensemble`. Checagens de sanidade: beta 0 reproduz exatamente o
primeiro estágio; as listas dos 50 primeiros reproduzem a varredura de alpha a menos de 0,08
(NFCorpus) e exatamente nos outros.

**Teste.** `run.py final-test` na CPU em `1cafdd0` (pré-registro vinculante), árvore limpa, uma
leitura dos rótulos do teste; `runs/final_test.json` (commit `cf1947d`). nDCG@10 nas divisões de
teste do BEIR:

| Braço | NFCorpus | SciFact | FiQA | Macro | Δ macro contra hybrid [IC 95%] | p (Holm) |
|---|---|---|---|---|---|---|
| `hybrid` (referência) | 36,51 | 72,92 | 41,50 | 50,31 | | |
| **`fuse_gte` (primária)** | **37,77** | **77,85** | **47,61** | **54,41** | **+4,10 [3,30; 4,90]** | **0,0001** |
| `fuse_ensemble` | 37,70 | 78,36 | 47,39 | 54,48 | +4,17 [3,27; 5,08] | 0,0006 |
| `fuse_gte_memory` | 38,17 | 76,09 | 47,79 | 54,01 | +3,71 [2,96; 4,45] | 0,0006 |
| `rerank_ensemble` | 37,08 | 78,18 | 46,37 | 53,88 | +3,57 [2,53; 4,60] | 0,0006 |
| `rerank_gte` | 36,00 | 76,78 | 47,05 | 53,28 | +2,97 [1,80; 4,14] | 0,0006 |
| `cascade_margin_fuse_gte_0.5` | 36,78 | 77,32 | 45,52 | 53,21 | +2,90 [2,19; 3,61] | 0,0006 |
| `hybrid_memory` | 36,80 | 73,26 | 41,61 | 50,56 | +0,25 [−0,28; 0,78] | 0,36 |

Primária por dataset: NFCorpus +1,26 [0,49; 2,03] (p 0,0009), SciFact +4,93 [3,17; 6,69], FiQA
+6,11 [4,67; 7,55] (ambos p 0,0001). A referência `hybrid` reproduz a fase 1 (`runs/baselines.json`)
exatamente no SciFact e no FiQA e a menos de 0,05 no NFCorpus (borda dos 50 primeiros).

**Leitura.**
- H1 se confirma: a fusão de notas do híbrido base com o gte sobre os 50 primeiros ganha +4,10 de
  macro, entre a estimativa do LOO (+3,32) e a da `report` na própria amostra (+5,18), e positiva em
  todo dataset.
- A fusão bate a reordenação pura com o mesmo professor (+4,10 contra +2,97), sobretudo no
  NFCorpus, onde o gte sozinho fica abaixo do híbrido (−0,51). O segundo professor quase não
  acrescenta nada por cima da fusão (+4,17 contra +4,10); o `fuse_gte` precisa de um cross-encoder,
  metade do custo.
- A cascata que funde só os 50% de perguntas menos certas guarda 71% do ganho (+2,90 de +4,10) com
  metade das chamadas ao professor.
- A memória de perguntas, o primeiro estágio sem rótulo do caminho E, continua sem significância no
  teste (+0,25, p 0,36), como no dev; com a fusão por cima fica abaixo do `fuse_gte` (+3,71 contra
  +4,10).
- As secundárias são descritivas (pré-registro); nenhuma muda a conclusão primária.

Custo: Kaggle 1,42 h (sessão de 5.115 s), CPU local menos de 2 min, 0 chamadas pagas, 2 agentes
(implementador e revisor da B5).

### 5.20 A memória num segundo encoder (`memory-encoder`, e5-small-v2)

Regra `E5_RULE`, no código em `36542b3` antes da rodada: o resultado se repete se o ganho macro do
LOO denso tiver IC 95% acima de 0 e o ganho macro do LOO híbrido ficar abaixo da metade do denso.
A memória fica fixa em k 50, λ 0,25, T 0,05 (sem grade). Candidatos e alvos do professor são os do
`prepare()` (conjunto sobre o top-50 do híbrido bge-small, tudo do cache; 1 par de treino do FiQA
faltando); documentos e perguntas são reembutidos pelo `intfloat/e5-small-v2` (prefixos
`passage: ` / `query: `). O alpha do híbrido por dataset é o melhor alpha no dev inteiro do híbrido
e5 base: 0,7 / 0,5 / 0,7. Média macro do e5 base no dev: denso 47,00, híbrido 50,00. Cada linha é
contra o e5 base do mesmo braço.

| Braço | Split | Δ média (N / S / F) | IC 95% | p |
|---|---|---|---|---|
| Memória, denso | `report` | +2,49 (+0,58 / +4,56 / +2,32) | [0,68; 4,29] | 0,0012 |
| Memória, denso | LOO | **+1,40** (+0,94 / +2,44 / +0,83) | [1,07; 1,74] | 0,0001 |
| Memória, híbrido | `report` | +0,09 (+0,18 / −0,17 / +0,25) | [−0,38; 0,55] | 0,71 |
| Memória, híbrido | LOO | +0,21 (+0,64 / +0,10 / −0,12) | [0,01; 0,40] | 0,04 |
| bge-small, para comparar (5.11) | LOO | denso +0,94, híbrido +0,08 | [0,65; 1,23] / [−0,12; 0,27] | |

**Leitura.**
- A `E5_RULE` passa: a memória ganha no denso numa segunda família de encoder, e o híbrido fica
  com cerca de 15% desse ganho (+0,21 de +1,40; no bge-small, 9%).
- Diferente do bge-small, o IC do LOO híbrido fica logo acima de 0, puxado pelo NFCorpus (+0,64);
  SciFact e FiQA ficam parados. A forma certa de dizer é "encolhe cerca de 85%", não "some". A
  metade `report` (descritiva, o alpha a viu) dá +0,09, p 0,71.
- Pelos limiares da D21 (que não são a regra desta rodada), o LOO híbrido do e5 passaria raspando
  (+0,21 ≥ +0,2, limite inferior do IC 0,01) e a metade `report` não.
- λ 0 reproduz o base exatamente (diferença máxima 0,0).

Custo: 865 s localmente (GTX 1650 para o encoding, CPU), pico de VRAM 1,04 GB, RAM 4,78 GB; 0 hora
de Kaggle, 0 chamada paga. Commit do resultado `7034523`.

---

## 6. Diagnósticos (só dev, scripts de rascunho, ainda não são comandos reproduzíveis)

> Substituídos em 2026-11-28 por comandos do repositório (seção 5.10): a 6.1 por `free-ceiling`, a
> 6.2 por `fit-diag`, Rocchio/CSLS da 6.3 por `query-baselines`, os números de profundidade da 7.14
> por `fusion-dev`. Cite a seção 5.10 e os arquivos JSON dela; esta seção fica como registro
> histórico.

Estes rodaram na CPU depois da fase 3, na divisão dev, com escolha nos mesmos dados do dev. São
**otimistas** e **não são resultados do método**. Os scripts ficam fora do repositório
(`diag_free_query.py`, `diag_fit.py`, `diag_crossdomain.py`, `diag_fusion.py`); as saídas deles não
foram salvas em arquivos. Os números abaixo vêm do registro da sessão de trabalho **[diag]**.

### 6.1 Vetor de consulta livre por pergunta do dev (`diag_free_query.py`)
- **O que faz:** modelo base (adaptador sem treino, semente 0). Para cada dataset, monta as listas
  de candidatos das perguntas do dev e as notas do gte (do cache do teacher-dev) via
  `experts.prepare`, depois ajusta um vetor livre por pergunta do dev, iniciado no embedding base
  dela, com Adam (lr 3e-3, 500 passos) na perda KL da fase 3 sobre os 50 candidatos. Configurações
  testadas (tau, T, n_neg): (0,05, 1, 0), (0,05, 1, 256), (0,05, 0,3, 0), (0,1, 1, 0),
  (0,02, 1, 0). Nos passos 20, 100 e 500 dá nota aos vetores normalizados com os rótulos reais do
  dev sobre o corpus inteiro, e imprime a fração do top-10 dentro do conjunto de candidatos e o
  cosseno médio com o embedding base. Os negativos aleatórios são uniformes sobre o corpus,
  mascarados se forem candidatos da própria pergunta.
- **Resultado [diag]:** com tau 0,05, T 1, 256 negativos aleatórios: +3,05 / +2,12 / +8,48 (lidos
  depois de 500 passos de Adam) sobre o denso base (o FiQA chega a ~49,4, o nível da reordenação
  pelo gte de 49,10). Sem negativos aleatórios, os vetores saem do conjunto julgado e o ganho cai com
  mais passos (NFCorpus +1,81 no passo 20 até -0,08 no passo 500).
- **Ressalvas:** transdutivo (usa o professor nas próprias perguntas do dev); em qual dos três
  passos os números relatados foram lidos não está registrado aqui, então pode haver otimismo de
  escolher o melhor passo. É uma sonda de limite superior para adaptação só da consulta com este
  professor, não um método.
- **Conclusão:** o índice de documentos congelado não é o teto nesta escala.

### 6.2 Subajuste ou sobreajuste do aluno da fase 3 (`diag_fit.py`)
- **O que faz:** perda de destilação (modelo em modo de avaliação, sem dropout, tau 0,05, T 1, sem
  negativos aleatórios, alvos do gte sobre os 50 candidatos) do modelo base e do adaptador da
  semente 1 da fase 3 (`cache/adapters/k1_gte_seed1`), nas perguntas de treino e nas do dev. Usa só
  pares do professor em cache (as listas de candidatos montadas na CPU podem diferir na borda da
  posição 50).
- **Resultado [diag]:** redução da perda do adaptador contra o base, NFCorpus / SciFact / FiQA:
  treino -17,7% / -29,4% / -15,4%; dev -14,4% / -20,2% / -12,0%. Os vetores livres (6.1) cortam a
  perda em mais de 90%.
- **Conclusão:** o aluno subajusta o próprio objetivo de treino, e o que ele aprende transfere para
  o dev (a redução no dev é 69-81% da redução no treino). Os valores absolutos da perda não estão
  registrados aqui.

### 6.3 Ideias de outras áreas (`diag_crossdomain.py`)
- **Montagem:** modelo base, professor gte, divisão dev; diferenças contra o nDCG@10 denso base. As
  perguntas de treino cujos 50 candidatos montados na CPU não estão todos no cache são puladas. Um
  vetor livre por pergunta de treino é ajustado (Adam 3e-3, 60 passos, tau 0,05, 256 negativos
  aleatórios, blocos de 512 que compartilham um sorteio de negativos); resíduo = vetor livre menos
  embedding base.
- **Memória kNN (de kNN-LM / kNN-MT):** uma pergunta do dev pega as k perguntas de treino mais
  próximas pelo cosseno do base, pondera por softmax(sim / 0,05) e desloca o próprio embedding por
  lambda vezes a soma ponderada dos resíduos, depois normaliza de novo. Grade k {5, 20, 50} x lambda
  {0,25, 0,5, 1,0}, para um log único (três datasets) e um log do mesmo dataset.
  - **Resultado [diag]:** único, k = 50, lambda = 0,25: +0,75 / +0,47 / +0,49 (macro +0,57), contra
    o LoRA treinado da fase 3 +0,96 / +0,03 / +0,40 (macro +0,46, `runs/lora_k1_gte.json`). Log do
    mesmo dataset: parecido no NFCorpus e no FiQA, melhor no SciFact (+0,71 contra +0,47 nesta
    configuração; melhor SciFact +0,93); no log único o SciFact herda vizinhos do NFCorpus.
  - **Ressalva:** k = 50, lambda = 0,25 foi escolhido depois de ver a grade inteira no dev inteiro
    (k em {5, 20, 50} x lambda em {0,25, 0,5, 1,0}), então foi escolhido no dev. É a configuração
    que fica positiva nos três datasets, não a melhor por dataset.
- **PRF vetorial de Rocchio (Li et al. 2108.11044):** nova consulta = a * q + (1 - a) * média dos
  embeddings dos k primeiros documentos do base, k {3, 5, 10} x a {0,9, 0,7, 0,5}.
  - **Resultado [diag]:** melhor +0,22 / -0,04 / +0,51 conforme a configuração, muitas vezes
    negativo. Mantido só como baseline.
- **Correção de hubness no estilo CSLS (Balance Act 2310.11612 e querybank normalisation):**
  score(q, d) - g * média das 10 maiores similaridades de d com o banco de perguntas de treino do
  mesmo dataset, g {0,25, 0,5, 1,0}.
  - **Resultado [diag]:** +0,70 no NFCorpus com g = 0,25, caindo até -6,6 (SciFact) e -8,8 (FiQA).
    Descartado.

### 6.4 Checagem da fusão (`diag_fusion.py`)
Mesmo cálculo de `run.py fusion-dev`; agora é um comando do repositório. Cite
`runs/fusion_dev.json` (seção 5.5), não o script de rascunho.

### 6.5 Recomendação antes de citar qualquer diagnóstico num artigo

| Diagnóstico | Transformar em comando do repositório? | Por quê |
|---|---|---|
| 6.1 vetores de consulta livres | **sim**, por exemplo `run.py free-ceiling`, só a metade report, passo e configuração fixos escolhidos na select | é o argumento central de que o índice congelado não é o teto (C7) |
| 6.2 redução da perda treino contra dev | **sim**, pequeno; gravar também as perdas absolutas | apoia "subajuste, não sobreajuste" |
| 6.3 memória | já coberto pelo braço `memory` do `lora-3b` (metade report) | citar o resultado da 3b no lugar |
| 6.3 Rocchio, CSLS | opcional, como tabela de resultados negativos com grades pequenas fixas na metade select | os revisores vão perguntar por que baselines simples no lado da pergunta não foram usados |
| 6.4 fusão | feito (`fusion-dev`) | - |

---

## 7. Ameaças à validade

### 7.1 Escolha no dev e maldição do vencedor
- O dev foi usado para o alpha, a escolha do professor, a grade e o portão da fase 3, o juiz sem
  rótulo e todos os diagnósticos. O estágio B da fase 3 (sementes novas) já mostra 0,37 de macro de
  otimismo em relação à escolha do estágio A.
- A partir da fase 3b, as metades select e report reduzem isso, mas o `k1` (e o `wise` e o
  `memory_trained` construídos sobre ele) foram escolhidos no dev inteiro, que contém a metade
  report. A grade da memória, as configurações de ajuste dos vetores livres e tau {0,05, 0,1} foram
  fixados depois de diagnósticos no dev inteiro.
- A divisão de teste será usada uma vez na fase 7; só esse número deve sustentar afirmações.

### 7.2 Amostras pequenas
- O dev do SciFact tem 100 perguntas (50 por metade); o grupo `new` do drift tem 34-40 perguntas do
  SciFact. O desvio entre sementes no SciFact (0,28 na fase 3, 4-7 no drift) é da mesma ordem dos
  efeitos.
- 36 p-valores descritivos na 3b sem correção para multiplicidade.

### 7.3 O dev do SciFact é recortado do treino
É uma amostra aleatória das perguntas de treino originais, não uma divisão independente. Pode ser
mais fácil ou mais próxima da distribuição de treino que o teste oficial.

### 7.4 Contaminação do professor
O card do granite não detalha todos os dados de treino; os três datasets não estão entre as fontes
citadas, mas isso não está confirmado **[README]**. Se o granite viu os rótulos destes datasets, a
afirmação "sem rótulo" enfraquece para qualquer resultado com o conjunto. Os dados de treino do gte
devem ser checados do mesmo jeito antes do artigo (não registrado no repositório). O MiniLM é
treinado no MS MARCO.

### 7.5 Não determinismo e diferenças de hardware
- O treino em CUDA não é reproduzível bit a bit; os pontos do estágio A mudam ~0,1 entre repetições
  **[README]**. O desvio entre sementes é, portanto, um limite inferior da variação entre rodadas.
- Listas de candidatos remontadas na CPU contra GPU, ou em GPUs diferentes, podem diferir na borda
  da posição 50 (2 de 275.000 pares de treino do FiQA na CPU; 1 de 88.000 checados na T4)
  **[README]**. Os diagnósticos em CPU pulam ou descartam esses pares.
- Os rótulos vêm de duas GPUs (GTX 1650 e T4): diferenças de nota do mesmo par de até 1,4e-5
  **[README]**; desprezível para z-scores, mas vale uma frase no artigo.
- A fase 3 e os rótulos rodaram na T4, a fase 2a na GTX 1650; os JSONs das rodadas não gravam o
  nome da GPU, então a procedência do dispositivo depende do README.

### 7.6 Medidas de memória
- O pico de RAM em `label_train_*.json` e `lora_k1_gte.json` (Kaggle, antes de `4412c02`) é o RSS
  do fim da rodada, não o pico. A checagem de 8 GB pode ter deixado passar um pico passageiro
  nessas rodadas.
- O limite de VRAM inclui uma folga fixa de 0,25 GB para o contexto CUDA medida na GTX 1650; na T4
  o contexto real pode ser diferente, então o limite efetivo ali é aproximadamente, não exatamente,
  2 GB até que `device_used_gb - reserved_now_gb` seja checado numa rodada depois da correção.
- O pico de VRAM de `teacher_dev.json` (0,25 GB) não é uma medida (notas lidas do cache).

### 7.7 Rodadas anteriores à auditoria
`lora_k1_gte.json` (rodado em `bfcbefd`) é anterior ao cache estrito: pares do professor
faltantes, se houve, receberam nota em silêncio na T4 e a contagem não está gravada. Ele também não
tem o sha256 do adaptador; a rodada da 3b vai gravar o hash que vê, mas não consegue provar que é o
adaptador que produziu os números da fase 3. Rodar de novo `lora-k1 --teachers gte` num commit
depois da auditoria fecharia isso.

### 7.8 Contabilidade da vazão
Em `67ef80d` as linhas de vazão não traziam o nome da GPU. Em `runs/label_train_gte.json` as taxas
do NFCorpus e do SciFact (13,3, 13,9 pares/s) são as linhas anteriores da GTX 1650, e a taxa do
FiQA (43,7) mistura 6.144 pares com nota dada antes da rodada na T4 (268.835 novos de 274.979). Em
`label_train_granite.json`, o SciFact mostra 35.050 novos de 35.250 com nota: 200 pares já estavam
no cache, origem não registrada. Só importa para afirmações sobre custo de computação.

### 7.9 Limites do juiz sem rótulo
Os pseudo-rótulos cobrem só os 50 candidatos (documentos não julgados contam como 0, o que favorece
sistemas próximos do base); os graus vêm de um arredondamento fixo de z para grau; a lista de
candidatos depende do alpha escolhido com os rótulos do dev; o juiz gte é circular na rodada do
gte.

### 7.10 Aproximação do drift
As listas do retrato são listas do corpus inteiro filtradas (as estatísticas do BM25 e o alpha
viram o corpus inteiro), então o experimento de drift é mais brando que um índice de retrato de
verdade. Cada semente sorteia um retrato diferente, então o desvio padrão mistura variância de
treino e de amostragem.

### 7.11 Comparabilidade com números publicados
Os números publicados dos níveis vêm de artigos e model cards (o plano) e não foram rodados de novo
aqui, exceto BM25, bge-small e doc-v3-distill (fase 1). Os híbridos são comparados com modelos
únicos na tabela de níveis; isso não é comparação equivalente.

### 7.12 Números da literatura usados no desenho
Vários números de desenho na tabela de evidências do plano não estão confirmados pelos resumos
(seção 8), e dois dos trabalhos citados (Molavi et al. 2606.31413; Lee et al. 2602.04998) tratam
de ajuste fino ou raciocínio de LLMs, não de recuperação. Eles justificam escolhas de desenho, não
afirmações. A frase "unlike works with 566M models and up" foi tirada do documento de estado
(2026-11-29): o número não está no resumo de Jain et al., e ela misturava escala com rótulos; A7 e
B1 (5.13) agora testam rótulos e escala diretamente.

### 7.13 Escopo
Três datasets pequenos em inglês, um modelo base de 33M, dois professores de 150M. A avaliação no
corpus conjunto do plano, que é a mais próxima do cenário corporativo, não foi implementada.

---

### 7.14 Crítica externa (2026-11-28) e onde cada ponto está

Uma leitura de fora do repositório levantou quatro pontos. Registrados aqui com a evidência, porque
um revisor vai levantar os mesmos.

1. **Gargalo de capacidade do aluno.** Concordamos; é o nosso próprio diagnóstico (C7). Duas
   correções: o número "+3 a +8" é o teto dos vetores livres (seção 6.1), não o ganho da
   reordenação pelo professor; e um vetor livre por pergunta é um limite superior transdutivo, não
   uma função do texto da pergunta, então mostra que o aluno subajusta mas não prova sozinho que o
   posto 8 não tem capacidade (a otimização, o dropout do backbone ou o alvo podem ser a causa). A
   fase 3b separa essas causas: `capacity` (r=16 em todas as camadas lineares, dropout desligado),
   `twostage` (alvo mais fácil), `wise` (tamanho do passo).
2. **Teto do recall@50.** Em parte, uma leitura errada. (a) Os 50 primeiros limitam só o sinal de
   treino (quais documentos o professor avalia); o aluno é um recuperador denso sobre o corpus
   inteiro na hora da consulta. (b) A profundidade foi escolhida pelo custo de rotulagem (pares por
   pergunta), não pela VRAM. (c) O NFCorpus tem muitos julgamentos relevantes por pergunta do dev
   (mediana 19, média 35,2), então o recall@50 de 17,1% dele é sobretudo uma propriedade dos
   rótulos; o recall limitado a k é 29,0%. (d) O limite que pesa não é a lista: o nDCG@10 oráculo
   dos 50 primeiros é 58,60 / 99,00 / 69,85, muito acima do professor (35,69 / 77,32 / 49,19) e
   acima dos números supervisionados do nível 3. Listas mais fundas sobem o teto oráculo para
   65,11 / 99,00 / 76,18 com 100 primeiros e 70,83 / 99,00 / 82,10 com 200 primeiros **[diag]**
   (dev, fusão denso+BM25, `scratchpad/diag_depth.py`; deve ser incorporado ao `fusion-dev`).
   Decisão: manter 50; rever (otimização 2 do professor no plano, 100 primeiros) só se um aluno
   chegar perto do nível de reordenação do professor, já que isso dobra o custo de rotulagem.
3. **Torre de documentos congelada.** Uma troca deliberada (sem reindexar por expert). O
   diagnóstico dos vetores livres mostra que o espaço congelado ainda permite +3,05 / +2,12 / +8,48
   no dev, então a assimetria não é o que limita o aluno atual. O custo de congelar ainda deve ser
   medido uma vez como referência com rótulos que quebra o requisito (treinar ou adaptar as duas
   torres e reindexar), já que o número da literatura que planejávamos citar para isso não está
   confirmado (seção 7.12).
4. **Sensibilidade a hiperparâmetros.** Concordamos. A fase 3 escolheu no dev inteiro (não numa
   metade), e a rodada com o conjunto perdeu 0,84 ponto de macro do estágio A para as sementes
   novas; no FiQA, 82/96 (gte) e 66/96 (conjunto) pontos da grade ficam abaixo do base. A fase 3b
   escolhe na metade `select` e relata na `report`; o `wise` com lambda < 1 e os braços de memória
   atacam diretamente o passar do ponto.

### 7.15 Poder do teste final

Com o desvio padrão por pergunta da diferença memória contra base no dev (5.9) e os tamanhos do
teste (323 / 300 / 648), o menor efeito detectável com poder de 80%, alpha 0,05, é
0,69 / 1,34 / 0,70 por dataset e 0,55 no macro. O poder no macro é 33% / 52% / 71% / 86% para um
efeito real de 0,3 / 0,4 / 0,5 / 0,6. O efeito na metade report do dev foi +0,60, depois de um
encolhimento de 0,79 → 0,60 da select para a report. Recalcular com o desvio do LOO (bloco A1)
antes de pré-registrar o teste.

### 7.16 Segunda revisão externa (2026-11-29) e onde cada ponto está

Um revisor de fora leu o repositório depois da 5.12 e sugeriu as checagens abaixo (a tabela também
lista os baselines sobre os quais a revisão perguntou e que já existiam). Onde cada uma está:

| Sugestão | Estado | Evidência |
|---|---|---|
| Listas de candidatos mais fundas | respondida por rodadas existentes | o oráculo dos 50 primeiros já é 58,60 / 99,00 / 69,85, muito acima do professor (`runs/fusion_dev.json`); vetores de consulta livres ajustados nos mesmos 50 primeiros chegam a +5,52 macro na `report` (`runs/free_ceiling_ensemble.json`). O sinal dos 50 primeiros não é o gargalo; os alunos são (5.13) |
| Negativos difíceis | respondida pelo desenho | a destilação já é sobre os 50 primeiros do híbrido com nota do professor, ou seja, negativos difíceis, mais 256 aleatórios; a B3 acrescenta um documento não relevante dos 50 primeiros por pergunta como negativo difícil explícito |
| Baselines Rocchio / CSLS | respondida | `runs/query_baselines.json` (5.10) |
| Limite superior supervisionado | respondida | A7 e B3 (5.13) |
| Dropout do backbone | rodada | `runs/k1_dropout.json`: desligado contra ligado −0,30 (5.13) |
| Balanceamento dos datasets | rodada | `runs/output_adapter_balanced.json`: −0,06 contra o proporcional (5.13) |
| Variantes da memória (temperatura, uniforme, PCA, portões) | rodada | `runs/memory_variants.json`: caminho E mantido (5.14) |
| Memória deixando um dataset de fora | rodando | `runs/memory_diagnostics.json` (5.15) |
| Espaço dos vizinhos (léxico, fundido) | rodando | idem |
| Acordo dos professores (filtro ou peso) | rodando | idem |
| Estabilidade dos resíduos | rodando | idem |
| Perda por pares / LambdaRank | em aberto | não rodada; todos os alunos usam KL por lista ou InfoNCE |
| Portão aprendido | em aberto | só portões fixos foram testados (5.14) |
| Um 4º dataset para validação externa na hora do teste | em aberto | decisão do dono (10.0) |

### 7.17 Ameaças específicas das rodadas de controle e de alpha (5.12-5.14)

- **A B3 tem uma semente.** A média das sementes dela é uma semente; a única estimativa de ruído é
  emprestada da A7 (desvio do macro 0,20). Os −1,71 devem ser lidos como um sorteio.
- **Direção inversa quando as escolhas diferem.** O `two_way` relata select→report e
  report→select. Quando as duas direções escolhem configurações diferentes
  (`same_pick_both_ways` false: B3, mapa de saída), as sementes rodam só na escolha select→report,
  então o número report→select da média das sementes é medido na metade que escolheu a
  configuração. Não é uma estimativa válida e não é citado.
- **A linha de alpha 0,9.** A linha de alpha compartilhado em 0,9 (+1,44) é o melhor de 11 valores
  escolhido depois de ver a `report`; reflete sobretudo o base fora do próprio melhor alpha (5.12).
  Não é resultado.
- **Quase empates entre CPU e T4.** Os vetores livres e o treino na CPU diferem da T4 na terceira
  casa decimal da perda; em grades planas da `select` isso pode mudar a escolha (5.11: k 20 → k 50
  num empate de 0,04; 5.14: seis configurações a menos de 0,10). O braço "dropout ligado" do
  k1_dropout (CPU) dá −0,26 contra o base, onde os adaptadores da fase 3 na T4 deram −0,04 (5.7); a
  diferença fica dentro do desvio entre sementes dele (0,53).
- **Código não commitado.** `runs/output_adapter*.json`, `runs/memory_variants.json` e
  `runs/k1_dropout.json` gravam `git_dirty` true em `5cb0c77`: o código que os produziu não estava
  commitado quando rodaram e tem de entrar no mesmo commit dos resultados.
- **As rodadas do Kaggle não gravam o nome da GPU.** B1 e B3 rodaram numa T4 pelo executor do
  Kaggle; os JSONs gravam o pico de VRAM (1,67 e 1,75 GB), mas não o dispositivo.

## 8. Mapa de trabalhos relacionados

Títulos, primeiros autores e anos foram checados contra as páginas de resumo do arXiv (API do
arXiv, só os ids). "Afirmação usada" é aquilo em que este projeto se apoia; "Estado" diz se essa
afirmação aparece no resumo.

### 8.1 Adaptação no lado da pergunta que preserva o índice
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| Succeeding at Scale: Enterprise Retrieval Benchmark Construction and Index-Preserving Query Adaptation for Multi-Tenant Search (Jain et al., 2026, 2601.04646) | PEFT só na consulta com índices de documentos fixos é uma boa troca entre qualidade e eficiência no SciFact e no FiQA; motivado por logs de perguntas sem rótulo em busca multi-inquilino | cenário e afirmação qualitativa verificados; a "perda de 0,02-0,045 contra ajustar as duas torres" e o "566M para cima" do plano não estão no resumo |
| RouterRetriever: Routing over a Mixture of Expert Embedding Models (Lee et al., 2024, 2409.02685) | roteamento sobre experts de domínio bate modelos treinados no MSMARCO (+2,1 nDCG@10) e modelos multitarefa (+3,2) no BEIR; experts adicionados ou removidos sem treino | +2,1 / +3,2 verificados; "7 datasets", experts LoRA no lado da pergunta e as diferenças centroide contra roteador aprendido e oráculo não verificados pelo resumo |
| Align Then Adapt: Label-Efficient Adapter Learning for Asymmetric Dense Retrieval (Maekawa et al., 2026, 2604.03403) | adaptador no lado da pergunta, sem reindexar, com poucos rótulos; o trabalho anterior mais próximo da extensão do adaptador do vetor de saída | verificado (até +8,2 / +12 nDCG@10 no MAIR) |
| Query Drift Compensation (Goswami et al., 2025, 2506.00037) | embeddings de pergunta atualizados podem ser projetados de volta para um índice antigo para evitar reindexar em aprendizado contínuo | verificado; relacionado à extensão de drift |
| ANCE-PRF (Yu et al., 2021, 2108.13454) | um encoder de consulta que lê documentos de PRF, mantendo o índice de documentos inalterado; treinado com rótulos | verificado |

### 8.2 Pseudo-rotulagem e destilação
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| GPL (Wang et al., 2021, 2112.07577) | pseudo-rótulos de cross-encoder adaptam recuperadores densos sem rótulos, até +9,3 nDCG@10 | verificado |
| EmbedDistill (Kim et al., 2023, 2301.12005) | casar embeddings com a geometria do professor é um sinal mais forte que destilar notas; base do braço `twostage` | verificado (qualitativo) |
| NV-Retriever (Moreira et al., 2024, 2407.15831) | professor forte e remoção de falsos negativos na mineração importam | afirmação qualitativa verificada; o "+4,5 nDCG@10" do plano não está no resumo |

### 8.3 Escolhas de PEFT e ajuste fino robusto
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| Back to Basics (Lee et al., 2023, 2311.09765) | PEFT no estilo LoRA melhora a generalização fora do domínio no BEIR de encoders densos | afirmação qualitativa verificada; o "+1,6 a +2,7 contra ajuste fino completo" do plano não está no resumo |
| Learning Rate Matters: Vanilla LoRA May Suffice (Lee et al., 2026, 2602.04998) | variantes de LoRA a 1-2% do LoRA comum depois que o LR é ajustado | verificado, mas em tarefas de LLM, não de recuperação |
| WiSE-FT, Robust fine-tuning of zero-shot models (Wortsman et al., 2021, 2109.01903) | interpolar pesos zero-shot e ajustados melhora a robustez; base do braço `wise` | verificado (visão) |
| LP-FT, Fine-Tuning can Distort Pretrained Features (Kumar et al., 2022, 2202.10054) | ajuste fino completo distorce as features e prejudica fora da distribuição; treino em etapas ajuda | verificado (visão); usado como motivação para treino em etapas / em dois estágios |

### 8.4 Misturas, roteamento e bibliotecas de experts
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| DESIRE-ME (Kasela et al., 2024, 2403.13468) | MoE sobre recuperadores especializados por domínio com uma rede de portão ajuda QA de domínio aberto (até +12% de nDCG@10) | verificado; o uso do plano ("voltar ao base preserva as perguntas fora do domínio") é uma interpretação, não está no resumo |
| Towards Modular LLMs by Building and Reusing a Library of LoRAs (Ostapenko et al., 2024, 2405.11157) | agrupar pela similaridade dos adaptadores (MBC) bate agrupar pelos dados; roteamento Arrow | verificado qualitativamente; o número "1 ponto" do plano não está no resumo; cenário de LLM |
| Learning to Select, Not Relearn: Hard-Routed Mixtures of Reasoning LoRAs (Molavi et al., 2026, 2606.31413) | roteamento rígido top-1 sobre experts LoRA congelados | verificado como roteamento rígido em raciocínio de LLM (por token); o "centroide bate o roteador aprendido por ~3 pontos, oráculo 8 pontos acima" do plano não está no resumo e precisa de nova fonte |
| SAML (Zhao et al., 2024, 2406.19706) | mistura de experts LoRA para adaptação ao falante de ASR comprimido | verificado; análogo de outra área para experts por grupo |
| HyperTTS (Li et al., 2024, 2404.04645) | adaptadores gerados por hiper-rede condicionados em representações do falante | verificado; análogo para condicionar experts (o plano deixa hiper-redes fora do escopo) |
| STEM (Su et al., 2023, 2308.13537) | embeddings compartilhados mais específicos por tarefa contra transferência negativa em recomendação multitarefa; contexto para MMoE / PLE | verificado; MMoE, PLE, experts compartilhados do DeepSeekMoE e cluster adaptive training (fala) precisam de citações próprias (ainda sem fonte) |

### 8.5 Fusão
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| An Analysis of Fusion Functions for Hybrid Retrieval (Bruch et al., 2022, 2210.11934) | a combinação convexa bate o RRF dentro e fora do domínio; ajuste do seu único parâmetro eficiente em amostras | verificado; "em todo dataset" e o oráculo de +0,04-0,09 para pesos por grupo não estão no resumo |
| The Fusion Tax (Chauhan and Agarwal, 2026, 2610.30612) | a fusão prejudica uma fração considerável das perguntas; a interpolação com peso no denso é o melhor método; o RRF cobra mais quando o denso é claramente mais forte | verificado; o "FiQA MiniLM 0,369 para 0,400" do plano não está no resumo. A nossa queda do RRF no FiQA na fase 1 (36,30 contra denso 40,35) é coerente com ele |
| BM25S (Lu, 2024, 2407.03618) | números de referência do BM25 (Tabela 3) | título verificado; valores da tabela usados como publicados em `run.py` |

### 8.6 Memória não paramétrica e pseudo-relevance feedback
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| Nearest Neighbor Machine Translation (Khandelwal et al., 2020, 2010.00710) | um banco de exemplos guardados consultado por kNN adapta um modelo congelado a domínios sem treino | verificado; base do braço `memory` |
| Adaptation Approaches for Nearest Neighbor Language Models (Bhardwaj et al., 2022, 2211.07828) | adaptar kNN-LMs com um banco de adaptação e renotação bate a adaptação só paramétrica | verificado |
| Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers (Li et al., 2021, 2108.11044) | PRF vetorial ajuda recuperadores densos quando a pergunta mantém a maior parte do peso e o feedback é raso | verificado; o nosso diagnóstico de Rocchio foi fraco e muitas vezes negativo |

### 8.7 Hubness
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| Balance Act (Wang et al., 2023, 2310.11612) | bancos de perguntas e de galeria reduzem a hubness em recuperação entre modalidades | verificado; a nossa variante no estilo CSLS prejudicou muito o SciFact e o FiQA |

### 8.8 Escolha sem rótulo e portões
| Trabalho | Afirmação usada | Estado |
|---|---|---|
| Selecting which Dense Retriever to use for Zero-Shot Search (Khramtsova et al., 2023, 2309.09403) | escolher um recuperador sem rótulos é difícil; a estimativa de desempenho não supervisionada padrão transfere mal | verificado; contexto para a extensão 1 |
| LARMOR (Khramtsova et al., 2024, 2402.04853) | perguntas e rótulos pseudo gerados por LLM ordenam recuperadores densos sem rótulos | verificado |
| DenseQuest (Khramtsova et al., 2024, 2407.06685) | sistema para escolha de recuperador sem rótulo | verificado |
| Per-Query Gating of LLM Rerankers for Multi-Hop Retrieval (Bacellar, 2026, 2609.22880) | um portão aprendido por pergunta com volta ao padrão, escolha dentro da dobra de treino, regra pré-registrada, saltos prejudiciais relatados | verificado; modelo metodológico para o portão por pergunta expert contra base e para relatar os casos prejudiciais |
| BalanceRAG (Jia et al., 2026, 2605.20084) | limiares conjuntos calibrados por risco para cascatas | verificado; ferramenta possível para calibrar o limiar de "voltar ao base"; relevância indireta |

### 8.10 Feedback do reordenador, logs de perguntas e adaptadores residuais (checado em 2026-11-28)
Checado por um subagente nas páginas de resumo e HTML do arXiv; PDFs não abertos. As duas entradas
de 2026 marcadas com † têm de ser relidas no PDF antes de serem citadas.

| Trabalho | O que faz | Relação com a memória | Estado |
|---|---|---|---|
| ReFIT (Reddy et al., 2305.11744) | na inferência, destila a distribuição do reordenador sobre os K primeiros para o vetor da pergunta (KL, ~100 passos) e recupera de novo; ~17,5% de custo extra na GPU e 4,4% na CPU sobre a reordenação | o vetor livre (5.10) na hora da consulta; a memória é um ReFIT amortizado sobre o log | texto completo, §4.2, Tabela 2 |
| LADER (Jin, Shin, Lu, SIGIR 2023, 2304.04590) | soma ao escore denso λ·Σ da similaridade com softmax de perguntas parecidas do log × 1(documento clicado por elas); TripClick; sem treino | a memória no espaço dos documentos, com cliques no lugar de um professor (nó A2) | texto completo, §2.2, Tabela 1 |
| LADER, quais perguntas ganham (§3.3, Fig. 4) | ganho maior para perguntas frequentes (a feature mais importante), para entropia baixa das similaridades das perguntas vizinhas, para entropia alta das similaridades dos documentos; o resumo afirma as duas direções da entropia ao contrário: citar a §3.3 | previsões para a estratificação da A1 e features para o portão da A2 | texto completo, §3.3 |
| PEFA (Chang et al., WSDM 2024, 2312.02429) | kNN combinado de forma convexa com o modelo de embeddings; precisa de pares pergunta-passagem com rótulo; a variante XS muda os vetores dos documentos | relacionado, usa rótulos | texto completo, Eq. 2, §2.2 |
| CoRocchio (Zhuang, Li, Zuccon, SIGIR 2022, 2204.00718) | Rocchio contrafactual sobre logs de cliques para representações densas de pergunta | memória com cliques | resumo |
| DIFF (Tu et al., 2026, 2610.29464) | feedback vetorial por pergunta como evidência direcional, fusão a posteriori, sem retreino | pouca sobreposição | resumo |
| TTT-Embed† (Chen and Wu, 2026, 2608.12569) | destila recompensas do reordenador num resíduo aditivo sobre um embedder e um índice congelados, sem rótulos; escopo global, por tarefa ou por pergunta; perguntas não vistas usam o resíduo global ou da tarefa | o trabalho mais próximo: a memória é um TTT-Embed cujo escopo é uma vizinhança ponderada do log; a A2 acrescenta controles de resíduo global e por dataset | texto completo §2-3 (subagente) |
| Q-REACT† (Li et al., 2026, 2609.27688) | amortiza o feedback do reordenador de uma coleção de perguntas num mapa compartilhado de posto baixo que produz resíduos dependentes da pergunta; sem rótulos; índice fixo (recuperação de documentos visuais) | a alternativa paramétrica; a A3 o inclui como adaptador de saída de posto baixo | texto completo §3 (subagente) |
| TripClick (Rekabsaz et al., SIGIR 2021) | 1.523.878 documentos; 692.699 perguntas (cabeça > 44 ocorrências, tronco 6-44, cauda < 6); termos: pesquisa não comercial, sem redistribuição, sem compartilhamento público de modelos construídos com ele sem permissão | o único log real com estratos de frequência encontrado; os termos dele conflitam com um repositório público | texto completo, página do HF |

Consequência: destilar um reordenador em resíduos de pergunta sem rótulo sobre um índice congelado
não é novo (TTT-Embed, Q-REACT). O que a memória pode acrescentar é a transferência de vizinhança a
partir do log, comparada diretamente com resíduos de escopo fixo e um mapa paramétrico num mesmo
harness com 33M dentro de 2 GB.

### 8.9 Benchmarks e modelos (citações a acrescentar)
BEIR, MTEB, bge-small-en-v1.5, gte-reranker-modernbert-base, granite-embedding-reranker-english-r2,
opensearch neural sparse doc-v3-distill, NV-Embed-v2: citados por model cards ou artigos no plano;
ids ainda não registrados no repositório.

---

## 9. Reprodutibilidade

### 9.1 Comandos

```
uv sync
uv run pytest                                  # CPU: CUDA_VISIBLE_DEVICES=-1, two GPU tests then fail by design
uv run python run.py baselines                 # phase 1 -> runs/baselines.json (evaluates TEST)
uv run python run.py teacher-dev               # phase 2a -> runs/teacher_dev.json
uv run python run.py label-train               # phase 2b -> runs/label_train.json (renamed per teacher in the repo)
uv run python run.py lora-k1 [--teachers gte]  # phase 3 -> runs/lora_k1_<teachers>.json, cache/adapters/k1_*
uv run python run.py drift [--teachers gte]    # ext. 2 -> runs/drift_<teachers>.json (needs phase 3 outputs)
uv run python run.py fusion-dev                # -> runs/fusion_dev.json
uv run python run.py lora-3b [--teachers gte]  # phase 3b -> runs/lora_3b_<teachers>.json (needs phase 3 outputs)
uv run python run.py memory-moe [--teachers gte]       # phase 4 -> runs/memory_moe_<teachers>.json
uv run python run.py free-ceiling [--teachers gte]     # A0 -> runs/free_ceiling_<teachers>.json
uv run python run.py fit-diag [--teachers gte]         # A0 -> runs/fit_diag_<teachers>.json
uv run python run.py query-baselines                   # A0 -> runs/query_baselines.json
uv run python run.py twostage-scaled [--teachers gte]  # A5 -> runs/twostage_scaled_<teachers>.json
uv run python run.py cpu-timing                        # A0 -> runs/cpu_timing.json
uv run python run.py memory-lab [--teachers gte]       # A1 + A4 + alpha -> runs/memory_lab_<teachers>.json
uv run python run.py lora-supervised                   # A7 -> runs/lora_supervised.json (reads train qrels)
uv run python run.py lora-k1-base [--smoke]            # B1 -> runs/lora_k1_base.json (smoke: cache/)
uv run python run.py both-towers [--smoke]             # B3 -> runs/both_towers.json (train qrels, re-indexing)
uv run python run.py k1-dropout                        # -> runs/k1_dropout.json
uv run python run.py output-adapter [--balanced]       # ext. 3 -> runs/output_adapter[_balanced].json
uv run python run.py memory-variants                   # -> runs/memory_variants.json
uv run python run.py memory-diagnostics                # -> runs/memory_diagnostics.json
uv run python run.py rerank-dev                        # 10.0 -> runs/rerank_dev.json (teacher at query time)
```

`run.py report` (plano, fase 7: gerar de novo as tabelas do README a partir de `runs/*.json`)
ainda não existe.

### 9.2 Ambiente

- Python 3.12, uv; torch 2.15.0+cu132, sentence-transformers 6.3.0, transformers 5.24.1, peft
  0.22.0, bm25s 0.3.17, PyStemmer 3.1.0, datasets 5.2.0, pytrec-eval-terrier 0.5.11, numpy 2.5.5,
  scipy 1.18.1 (`versions` nos JSONs das rodadas; `uv.lock`).
- Revisões do Hub fixadas: datasets em `moe_lora/data.py`; modelos densos e esparsos em
  `moe_lora/index.py`; professores em `moe_lora/teacher.py`. Também gravadas em
  `runs/baselines.json` `revisions`.
- Hardware: GTX 1650 4 GB local, i7-11800H, 31,8 GB de RAM (o plano); T4 do Kaggle para a
  rotulagem e a fase 3. Limites como na seção 2.1 nos dois.
- Estilo do código: PEP 8 conferida com `uvx ruff check .` e `uvx ruff format --check .`
  (configuração no `pyproject.toml`); docstrings em tudo, sem comentários (D24).

### 9.3 Procedimento no Kaggle (`kaggle_run.py`)

1. Notebook de script com GPU e internet ligadas; anexar o dataset privado que guarda o `cache/`
   (arquivos sqlite dos professores, embeddings, adaptadores). O dataset é privado e não faz parte
   da publicação.
2. Definir `COMMIT` (o commit do repositório para o qual os números vão apontar) e `COMMAND`.
3. O script clona o repositório em `COMMIT`, copia o cache, roda `uv sync --frozen`, imprime
   `nvidia-smi`, roda o comando com orçamento de 3 h (SIGINT, depois SIGKILL após 120 s), imprime um
   `PRAGMA integrity_check` do sqlite para todo arquivo sqlite alterado, e copia os arquivos de
   cache alterados (com qualquer journal), os adaptadores e `runs/` para a saída, também quando o
   comando falha.
4. Depois de cada rodada: baixar a saída, checar a integridade do sqlite e as contagens de pares
   contra o cache local, juntar ao `cache/` local, subir uma nova versão do dataset, commitar
   `runs/*.json`. As notas do professor são gravadas a cada 2.048 pares, então uma rodada de
   rotulagem interrompida continua de onde parou.

### 9.4 Onde as coisas ficam e como os números se rastreiam

- `cache/` (ignorado pelo git): `teacher__<model>__<rev12>__512__<precision>.sqlite` (notas
  indexadas pelo sha1 do texto da pergunta + NUL + texto do documento, mais uma tabela de vazão),
  embeddings densos de documento `*.npy` e esparsos `*.npz` indexados pela revisão do modelo,
  tamanho máximo e textos dos documentos, adaptadores em `cache/adapters/`.
- Procedência das rodadas:

| Arquivo | `git_commit` no arquivo | Commitado em | Dispositivo |
|---|---|---|---|
| `runs/baselines.json` | `b21eca6` | `f60b4d1` | local (cronologia; não gravado) |
| `runs/teacher_dev.json` | `30dd330` | `b804e9e` | GTX 1650 **[README]** |
| `runs/label_train_gte.json` | `67ef80d` | `2abdb00` | T4 para o FiQA; NFCorpus e SciFact antes na GTX 1650 (sem arquivo de rodada) |
| `runs/label_train_granite.json` | `67ef80d` | `2abdb00` | T4 **[README]** |
| `runs/lora_k1_gte.json` | `bfcbefd` | `9989883` | T4 **[README]** |
| `runs/drift_gte.json` | `4d226f6` | `7d8cb07` | não gravado |
| `runs/fusion_dev.json` | `a5449a9` (primeiro `fb3b978`) | `735c6fe` (primeiro `7c6db02`) | CPU |
| `runs/memory_lab_ensemble.json` | `693f52e` | `2d50bbc`, `hybrid_alpha` em `4d962d4` | CPU |
| `runs/lora_supervised.json` | `693f52e` | `4d962d4` | CPU |
| `runs/both_towers.json` | `693f52e` | `4d962d4` | T4 do Kaggle (não gravado no arquivo) |
| `runs/lora_k1_base.json` | `6ca27cb` | próximo commit | T4 do Kaggle (não gravado no arquivo) |
| `runs/output_adapter.json`, `runs/output_adapter_balanced.json`, `runs/memory_variants.json`, `runs/k1_dropout.json` | `5cb0c77`, `git_dirty` true | próximo commit | CPU |

O `git_dirty` gravado é true em `runs/drift_ensemble.json` (só o README foi modificado, ver o
README) e nos quatro arquivos em `5cb0c77` (7.17); false nos outros. Recomendação: gravar o nome da
GPU em todo JSON de rodada.

- Números deste diário que **não** estão em `runs/*.json` (fonte entre colchetes): os seis grupos
  de diagnóstico da seção 6 [diag]; variação entre repetições em CUDA ~0,1 [README]; diferença de
  nota entre GPUs de 1,4e-5 sobre 296 mil pares [README]; diferenças na borda da posição 50 (2 de
  275 mil na CPU, 1 de 88 mil na T4) [README]; contexto CUDA ~0,1 GB na GTX 1650 [README]; Spearman
  do fp16 > 0,9999 (o JSON mostra 1,0 arredondado) [README]; ~14 h para rotular o treino na GTX 1650
  [README]; números publicados dos níveis [o plano]; dispositivo de cada rodada [README].

---

## 10. Perguntas em aberto e próximos passos

**Ponto de decisão (2026-11-28), depois da fase 4.** Trabalho pausado a pedido do dono para
escolher a direção do artigo. Resumo do estado, das afirmações, dos três enquadramentos candidatos
(estudo empírico honesto; artigo centrado na memória com perguntas sintéticas para estender a curva
do tamanho do log; cenário alterado), do orçamento de computação (GPU do Kaggle 8,37 h usadas,
21,63 h restantes de 30 h, zera em 2026-12-05 00:00 UTC) e das decisões em aberto:
`docs/estado-e-decisao.md` (português). As fases 5-7 abaixo ficam em espera até lá; a divisão de
teste continua intocada.

**Atualização (2026-11-29).** A árvore da D21 rodou (5.10-5.14) e terminou no caminho E sob as
premissas antigas. O dono então soltou as premissas (D22). As seções 10.1-10.4 ficam como registro
histórico; o plano atual é a 10.0.

### 10.0 Plano depois da D22 (plano, não resultados)

1. **`rerank-dev` (feito, seção 5.16: `fuse_gte` passa na regra).** Reordenação pelo professor,
   fusão de notas do professor e do primeiro estágio (β em {0, 0,1, ..., 1}) e cascatas (professor
   só na fração menos certa das perguntas, pela margem ou pela entropia das notas do primeiro
   estágio, sem rótulo) sobre o primeiro estágio híbrido, com e sem a memória, no dev e no LOO, com
   latência em CPU. Regra fixada antes dos resultados (`RR_RULE` em `run.py`): o melhor braço na
   `select` vira o método candidato para o teste pré-registrado só se o ganho dele na `report` sobre
   o híbrido for ≥ +0,5 macro com p < 0,05 e o IC do LOO dele ficar acima de 0.
2. **Bloco L, rotulagem.** O método continua sem rótulo; os rótulos dão referências e curvas.
   - L1 (CPU): qualidade dos pseudo-rótulos dos professores contra os rótulos de treino;
     pseudo-rótulos suaves contra rígidos.
   - L2 (Kaggle, ~7 h): perguntas sintéticas no estilo GPL (doc2query) rotuladas pelos dois
     professores; as duas torres treinadas nelas e o corpus reindexado; as mesmas perguntas também
     aumentam o log da memória.
   - L3: curva de eficiência de rótulos: treino supervisionado com 1%, 10% e 100% dos rótulos de
     treino contra o método sem rótulo.
3. **Kaggle, também:** notas do professor para os candidatos do teste e os 100 primeiros no dev e
   no teste (~3,5 h); as duas torres com uma receita melhor e 3 sementes (~2-3 h).
4. **Feito (5.19):** `docs/preregistration.md` e a rodada única no teste: `fuse_gte` +4,10 macro
   sobre o híbrido, p 0,0001. Possível validação externa num 4º dataset do BEIR (não rodada; o teste
   dos três datasets já foi gasto).

Decisões em aberto do dono: posicionamento contra TTT-Embed e Q-REACT (N7); prazo; se um 4º dataset
será usado. A N1 foi decidida (híbrido, D23).

**Atualização do registro de custos (2026-11-29, depois do teste final):** chamadas pagas 0. T4 do
Kaggle 18,95 h usadas de 30 (`kaggle quota`), 11,05 h restantes; das ~14 h aprovadas para a D22, o
bloco L usou 6,34 h e a B5 1,42 h (7,76 h). Agentes para os blocos da D22: bloco L 4, B5 2.

**Registro de custos até 2026-11-29:** chamadas pagas 0. T4 do Kaggle 11,19 h usadas de 30
(`kaggle quota`), 18,81 h restantes, até ~14 h planejadas para os blocos acima. CPU local cerca de
9 h no total (os `seconds.total` gravados nos arquivos das rodadas em CPU das seções 5.10 a 5.17 somam 4,85 h, 17.469 s; uma versão anterior desta linha dizia
3,78 h, calculado com tempos errados por rodada; o resto são
repetições e seções anteriores cujo tempo os arquivos já não guardam). Cerca de 20 sessões de
agentes.


### 10.1 Imediato
1. Preencher a 5.7 a partir de `runs/lora_k1_ensemble.json` (professor principal) e
   `runs/lora_3b_gte.json`.
2. Escolher o aluno da fase 4 a partir da 3b só na metade `select`; declarar a escolha antes de
   olhar as comparações na `report` para a fase 4.
3. Transformar os diagnósticos 6.1 e 6.2 em comandos do repositório (seção 6.5).
4. Considerar rodar de novo `lora-k1 --teachers gte` num commit depois da auditoria (cache estrito,
   hashes, pico real de RAM, dispositivo gravado).
5. Decidir entre troca de sinal e bootstrap para a fase 7 e fixar a regra de significância entre
   as fases.

### 10.2 Fases 4-7 do plano
- **Fase 4 (MoE):** k-means das perguntas do log no espaço do base (K escolhido no dev), um expert
  por grupo, roteamento rígido pelo centroide mais próximo com volta ao base. Controles: grupos
  aleatórios com o mesmo K, roteador oráculo, mistura suave dos 2 melhores experts, pesos fundidos
  (linear, TIES). Acréscimos ao desenho: expert compartilhado + experts residuais por grupo; partida
  a frio de um grupo novo como pesos sobre os experts existentes. Portão: o MoE bate o K=1 no dev
  com teste pareado.
- **Fase 5:** reatribuir as perguntas ao expert que o professor prefere e treinar de novo (1-2
  rodadas; motivado por Ostapenko et al.); peso da fusão por grupo; opção DoRA. Só medir.
- **Fase 6 (crescimento):** começar só com perguntas do FiQA, depois chegam SciFact e NFCorpus.
  Portão: um expert novo nasce sozinho, o FiQA não cai, novos domínios sobem.
- **Fase 7:** uma rodada no teste, tabela de ablação, testes pareados, tabelas do README geradas de
  `runs/*.json` (`run.py report`, a escrever), todo número rastreável.

### 10.3 Extensões aprovadas
- Juiz sem rótulo: repetir com a rodada do conjunto; considerar um juiz que também dê grau a
  documentos fora dos candidatos.
- Mudança do corpus: repetir com o melhor aluno da 3b; considerar um índice de retrato de verdade
  (BM25 e fusão reconstruídos) para remover a aproximação.
- Adaptador do vetor de saída (por último): correção de posto baixo no embedding de saída contra o
  LoRA nos pesos no mesmo bge-small, CPU; os dados do produto interno ficam fora do artigo, do
  repositório e do Kaggle.

### 10.4 Perguntas de pesquisa em aberto
- A distância que falta até o teto dos vetores livres (6.1) é um problema de capacidade, de
  otimização ou de objetivo? Os braços `capacity` e `twostage` da 3b foram desenhados para separar
  essas causas.
- Uma memória não paramétrica de perguntas passadas empata com um adaptador treinado ou o
  complementa (3b `memory_base` contra `memory_trained`)? Se a memória sozinha for competitiva, a
  história do MoE muda: crescer poderia ser acrescentar a uma memória em vez de treinar experts.
- Por que o FiQA resiste (82 de 96 pontos da grade abaixo do base) enquanto o teto dos vetores
  livres é o maior ali (+8,48)?
- As otimizações 2 (100 primeiros) e 3 (professor + fusão como alvo) do professor continuam sem
  teste como alvos de treino; a regra do dono só as dispara se o professor virar o teto, o que a
  evidência atual não mostra.
- O índice conjunto dos três corpora (a simulação corporativa do plano) não foi implementado; o
  roteamento e o crescimento são mais realistas ali.
