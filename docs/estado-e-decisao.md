# Estado do projeto e ponto de decisão (28/11/2026)

Documento de parada: onde o projeto está, o que os resultados sustentam, os caminhos possíveis
para o artigo, o orçamento de GPU e o que falta decidir. Os detalhes de cada fase estão no
`README.md` (português) e o material para o artigo em `docs/research-log.md` (inglês). Todo número
abaixo vem de um arquivo em `runs/`, citado ao lado.

## Em uma frase

Nesta escala (encoder de 33M, só a torre de consulta adaptada, índice de documentos congelado,
treino sem rótulo humano), adaptar o encoder com LoRA não se sustenta, e o que funciona é uma
memória de perguntas passadas, sem treino, com ganho pequeno.

## O que foi feito

| Fase | O que | Resultado | Fonte |
|---|---|---|---|
| 0 | Projeto, limites de 2 GB de VRAM e 8 GB de RAM impostos em código | ok | `tests/test_smoke.py` |
| 1 | Baselines no teste, só para validar o harness | reproduz os números publicados | `runs/baselines.json` |
| 2a | Escolha do professor no dev | conjunto gte + granite aprovado | `runs/teacher_dev.json` |
| 2b | Notas dos professores nas perguntas de treino (439 mil pares por professor) | feito, gte e granite | `runs/label_train_*.json` |
| 3 | Um LoRA de consulta destilado (K=1) | portão aprovado no dev inteiro, ganho sem significância | `runs/lora_k1_*.json` |
| ext. 1 | Juiz sem rótulo (o professor escolhendo a configuração) | tau de 0,53 a 0,67 com os rótulos | `runs/lora_k1_*.json` |
| ext. 2 | Mudança do corpus (documentos indexados depois do treino) | inconclusivo | `runs/drift_*.json` |
| — | Justificativa da lista de candidatos | denso + BM25 tem o maior teto no dev | `runs/fusion_dev.json` |
| 3b | Variações do aluno, dev dividido em metades `select` e `report` | só a memória se repete | `runs/lora_3b_*.json` |
| 4 | Experts de memória por grupo de perguntas | portão reprovado: uma memória única basta | `runs/memory_moe_ensemble.json` |
| 5 a 7 | Reatribuição, crescimento, teste final | não iniciadas | plano |

A fase 4 foi refeita com a memória no centro por decisão tomada depois da fase 3b; a MoE de LoRAs do
desenho original virou controle dentro dela.

## Resultados principais

nDCG@10 denso na metade `report` do dev (162 / 50 / 250 perguntas), com o conjunto gte + granite
como professor, diferença para o modelo base (média dos três datasets 50,96):

| Sistema | Diferença na média | Fonte |
|---|---|---|
| LoRA de consulta da fase 3 | -0,04 | `runs/lora_3b_ensemble.json` |
| Metade do ajuste da fase 3 (`wise`) | +0,34 | `runs/lora_3b_ensemble.json` |
| LoRA maior, 1 época (`capacity`) | -0,69 | `runs/lora_3b_ensemble.json` |
| Regressão a vetores livres (`twostage`) | -0,47 | `runs/lora_3b_ensemble.json` |
| MoE de LoRAs por grupo (desenho original) | -0,10 | `runs/memory_moe_ensemble.json` |
| Memória única de perguntas passadas | +0,60 (p = 0,21 na média; NFCorpus p = 0,005) | `runs/memory_moe_ensemble.json` |
| Memória com 4 grupos | +0,64 (empata com a única, p = 0,71) | `runs/memory_moe_ensemble.json` |
| Memória + MoE de LoRAs | +0,68 | `runs/memory_moe_ensemble.json` |

Com o gte sozinho como professor, os mesmos braços dão resultados diferentes (o `capacity` vai a
+0,61, a memória sobre ele a +1,16; `runs/lora_3b_gte.json`): os braços treinados mudam de sinal
conforme o professor, a memória não (+0,69 com o gte, +0,60 com o conjunto).

Curva do tamanho do log (memória única, média na `report`): 10% das perguntas 50,66 (abaixo do
base); 25% 51,19; 50% 51,26; 100% 51,56. O ganho cresce com o log e não achatou nas 8.789 perguntas
de treino (`runs/memory_moe_ensemble.json`).

Referências de escala:

- O professor reordenando o top-50 fica 1,38 / 2,99 / 6,41 pontos acima do melhor híbrido base no
  dev inteiro (`runs/teacher_dev.json`): existe ganho a capturar, e o aluno captura pouco dele.
- Um vetor de consulta livre por pergunta, ajustado ao professor, chega a +3,05 / +2,12 / +8,48 no
  dev (diagnóstico em script do scratchpad, ainda sem comando no repo): o índice congelado não é o
  teto.
- No teste da fase 1, o híbrido denso + BM25 do próprio base já faz 36,46 / 72,92 / 41,50, acima do
  arctic-embed-m-v2.0 (305M; 35,9 / 71,8 / 44,0 publicado) no NFCorpus e no SciFact
  (`runs/baselines.json`). Esse resultado é do base, não do método.

## O que os resultados sustentam

| Afirmação | Estado |
|---|---|
| LoRA de consulta destilado sem rótulo melhora um encoder de 33M | **Não sustentada**: empata com o base na metade `report` |
| Uma mistura de experts descobertos nas perguntas bate um adaptador único | **Não sustentada**: nem experts de memória nem de LoRA |
| Uma memória de perguntas passadas, sem treino, melhora a busca | **Fraca**: +0,6 que se repete entre professores, significativa só no NFCorpus |
| O ganho da memória cresce com o tamanho do log | **Indicada** pela curva, falta confirmar além de 100% |
| O adaptador não perde efeito em documentos indexados depois | **Inconclusiva**: o efeito é pequeno demais para medir a perda |
| O professor pode escolher a configuração sem rótulo | **Parcial**: ordena bem, mas custa de 0,2 a 0,6 ponto na escolha |

## Ressalvas que valem para tudo

- Tudo é no dev. O teste está reservado para a fase 7 e só roda uma vez.
- A metade `report` do SciFact tem 50 perguntas; quase nada se distingue nela.
- Parte das escolhas veio de diagnósticos no dev inteiro (grade da memória, ajustes dos vetores
  livres, escolhas da fase 3), o que favorece um pouco esses sistemas na metade `report`.
- O granite pode ter visto esses datasets no treino; o card não lista todos os dados da IBM.
- Treino em CUDA não é reproduzível bit a bit; pontos da grade mudam cerca de 0,1 entre rodadas.
- Algumas citações do plano original não se confirmaram pelo resumo dos artigos e precisam de fonte
  no texto completo antes de entrar no artigo (lista no `docs/research-log.md`, seção 7.12).

## Caminhos para o artigo

| Caminho | O que é | O que falta | Custo | Risco |
|---|---|---|---|---|
| 1. Estudo empírico honesto | Os resultados negativos são o achado: adaptar só a consulta e usar MoE não ajuda em 33M sem rótulo, ao contrário do que trabalhos com modelos de 566M para cima reportam; a memória entra como alternativa barata | Teste final (fase 7) com sistemas fixados; transformar os diagnósticos em comandos; refazer as citações | menos de 1 h de GPU | baixo; venue mais modesta (workshop, Findings, reprodutibilidade) |
| 2. Artigo centrado na memória | Mostrar que a memória cresce com mais perguntas, usando perguntas geradas a partir dos documentos (estilo GPL) e rotuladas pelo professor | Gerar e rotular as perguntas, curva estendida, depois o teste final | 6 a 8 h de T4 | médio: a curva sobe devagar (+0,37 de 25% para 100%) e perguntas geradas não são o log real |
| 3. Mudar o cenário | Base maior, as duas torres, ou alguns rótulos, onde a literatura mostra ganho | Projeto novo em boa parte | indefinido | pode quebrar o limite de 2 GB e a premissa de não reindexar |

Para uso em empresa, a memória é implantável já: não treina nada, apagar uma pergunta é apagar uma
linha, e cada correção é explicável pelas perguntas vizinhas que a geraram. O ganho de +0,6, sozinho,
é modesto para justificar a adoção.

## Orçamento de computação

| Recurso | Usado | Restante | Observação |
|---|---|---|---|
| GPU do Kaggle (T4) | 8,37 h | 21,63 h de 30 h | renova em 05/12/2026 00:00 UTC (04/12, 21h em Brasília); conferido com `kaggle quota` |
| GPU local (GTX 1650) | — | livre | por pedido do dono do projeto, fica livre até nova ordem |
| Chamadas pagas (APIs, modelos) | 0 | — | tudo roda com modelos abertos |

Uso do Kaggle por rodada: rotulagem do granite 3,93 h; rotulagem do gte (FiQA) 1,65 h; fase 3b com o
gte 0,76 h e com o conjunto 0,73 h; fase 3 com o conjunto 0,57 h e com o gte 0,54 h; fase 4 0,16 h;
teste de ambiente 0,03 h. Duas rodadas ficaram presas na fila e foram apagadas sem consumir cota. O
Kaggle permite duas sessões de GPU ao mesmo tempo; de manhã rodaram duas juntas, à tarde só uma por
vez (as outras ficaram na fila).

## Decisões em aberto

1. Qual dos três caminhos é o artigo.
2. Se o teste final entra agora ou depois de mais uma tentativa (ele roda uma vez só).
3. Prazo disponível para o artigo.
4. Se a extensão 3 aprovada antes (adaptador no vetor de saída, pensando em embeddings de API
   fechada) ainda faz sentido, dado que o adaptador nos pesos não se sustentou.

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
