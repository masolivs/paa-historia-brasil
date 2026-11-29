# Relatório de resultados e metodologia — avaliação RAGAS do piloto RAG

**Data:** 29/11/2026
**Fontes primárias:** os quatro pares `<método>-rag.json` / `<método>-ragas.json`, os dois `<embedding>-retrieval.json` e os logs em `results/logs/`, além de `README-LAB.md` e `docs/PIPELINE.md` do pacote `ragas-lab-package`.
**Escopo:** 50 perguntas em português, 4 configurações, avaliação executada localmente com Ollama (`qwen2.5:3b`).

---

## 1. Resumo executivo

- **A representação E5 é muito superior ao Word2Vec Average na recuperação.** Recall@5 de 0,96 contra 0,20; MRR de 0,807 contra 0,132.
- **O HNSW preservou integralmente a qualidade da busca aproximada neste piloto** (mesmo recall, MRR e MAP do cosseno exato) e foi cerca de 5–7× mais rápido por consulta, ao custo de ~2× no tempo de inicialização.
- **As respostas são mais corretas do que fundamentadas.** `answer_correctness` ficou em ~0,73 no E5, mas `faithfulness` em apenas ~0,44–0,48. Isso sugere que o gerador recorre a conhecimento paramétrico em vez de se apoiar estritamente nos contextos recuperados.
- **`answer_relevancy` não produziu nenhum valor válido** (50 `null` em cada um dos 4 métodos). A métrica deve ser tratada como indisponível, não como nota zero.
- **O `context_recall` do RAGAS contradiz o benchmark determinístico** para Word2Vec (0,93 no RAGAS contra 0,20 de recall@5 real). Para recall de chunks, o benchmark é a fonte confiável.
- **A latência total é dominada pela geração** (0,95–2,2 s por pergunta); embedding e busca juntos não passam de ~21 ms. Diferenças de tempo total entre métodos não devem ser atribuídas ao algoritmo de busca.

---

## 2. Metodologia

### 2.1 Dados

| Item | Valor |
|---|---|
| Corpus completo | 7.082.981 chunks; 9.075.006.885 bytes (8,451759 GiB) |
| Corpus do piloto | `corpus-pilot/chunks.jsonl`, com 100.015 registros |
| Vetores preparados | 100.000 por representação (E5 e Word2Vec), já incluídos no pacote |
| Dataset de avaliação | 50 perguntas, 1 chunk relevante rotulado por pergunta, resposta de referência curta (~119 caracteres em média) |
| Integridade | `verify_lab_package.py` + `SHA256SUMS`, executados no início de `run_full_evaluation.sh` |

Os embeddings foram **reutilizados**, não regenerados. O pacote não inclui `corpus-full`, o modelo Ollama nem o cache do E5.

### 2.2 Pipeline de resposta (`paa_rag/`)

```
pergunta
  → vetor da pergunta (E5 ou Word2Vec Average)
  → busca dos k=5 chunks (cosseno exato ou HNSW)
  → contexto com título/URL + prompt fundamentado
  → inferência via Ollama (qwen2.5:3b, temperatura 0.2)
  → resposta, citações e latências
```

- **E5:** `intfloat/multilingual-e5-small`, 384 dimensões, prefixos `passage: ` para chunks e `query: ` para perguntas, vetores normalizados.
- **Word2Vec Average:** skip-gram, 100 dimensões, janela 5, `min_count=5`, 5 épocas, 12 workers; chunk/pergunta = média dos vetores conhecidos, normalizada.
- **Cosseno exato:** produto interno contra os 100.000 vetores + `argpartition` para o top-k. Custo por consulta ≈ O(Nd).
- **HNSW:** `hnswlib`, `space=cosine`, `M=32`, `ef_construction=200`, `ef=200` na consulta. O índice é construído na inicialização de cada método.
- **Prompt:** "responder em português usando apenas os contextos", com citações ao final.

### 2.3 Avaliação

- **Benchmark de recuperação** (`benchmark_retrieval.py`): Recall@1/@5/@10, MRR, MAP e latência de busca, para cosseno exato e HNSW, usando `k=10` (o maior `k` solicitado).
- **RAGAS 0.4.4** (`evaluate_ragas.py`): context precision, context recall, faithfulness, answer relevancy e answer correctness, com `qwen2.5:3b` como avaliador (temperatura 0.0) e `intfloat/multilingual-e5-small` local para as métricas que exigem embeddings.
- **Consolidação** (`summarize_ragas.py`): médias por método e p95 por etapa de latência.
- **Parâmetros comuns:** 50 perguntas por configuração, `k=5`, `ef=200`, temperatura 0.2 na geração, mesmo modelo gerador e avaliador nas quatro configurações.
- **Categorias de latência:** `startup_ms` (uma vez, inclui carga de vetores/modelo e construção do índice HNSW), `embedding` (vetorização da pergunta), `retrieval` (busca), `generation` (ida e volta ao Ollama + inferência), `total = embedding + retrieval + generation`. O tempo do avaliador RAGAS **não** é medido.

### 2.4 Configurações comparadas

1. `e5-cosine_exact`
2. `e5-hnsw`
3. `word2vec-cosine_exact`
4. `word2vec-hnsw`

---

## 3. Resultados

### 3.1 Quadro consolidado

| Métrica | e5-cosine | e5-hnsw | w2v-cosine | w2v-hnsw |
|---|---:|---:|---:|---:|
| Recall@1 | 0,700 | 0,700 | 0,080 | 0,080 |
| Recall@5 | 0,960 | 0,960 | 0,200 | 0,200 |
| Recall@10 | 1,000 | 1,000 | 0,300 | 0,300 |
| MRR = MAP | 0,8065 | 0,8065 | 0,1319 | 0,1319 |
| Busca média / p95 (ms) | 3,65 / 4,20 | 0,69 / 0,81 | 1,55 / 2,05 | 0,23 / 0,29 |
| Context precision | 0,8688 | 0,8589 | 0,2983 | 0,2915 |
| Context recall | 0,9800 | 0,9800 | 0,9333 | 0,9533 |
| Faithfulness | 0,4390 | 0,4844 | 0,1965 | 0,2378 |
| Answer correctness | 0,7377 | 0,7305 | 0,6110 | 0,6029 |
| Answer relevancy | indisponível | indisponível | indisponível | indisponível |
| Geração média / p95 (ms) | 2.217 / 3.621 | 1.356 / 2.591 | 1.055 / 2.228 | 953 / 2.024 |
| Total médio / p95 (ms) | 2.235 / 3.632 | 1.369 / 2.598 | 1.065 / 2.234 | 953 / 2.025 |
| `startup_ms` | 6.075 | 12.748 | 1.651 | 2.460 |

As médias RAGAS foram recalculadas a partir das linhas válidas de cada `-ragas.json`; quando havia `null`, a média considerou 47–49 perguntas, não 50.

### 3.2 Recuperação

- Com E5, o chunk anotado aparece entre os 5 primeiros em 48 das 50 perguntas e na primeira posição em 35. Com Word2Vec, são 10 e 4 perguntas, respectivamente.
- HNSW e cosseno exato produziram **resultados idênticos de recall, MRR e MAP** para cada representação. A busca aproximada não perdeu chunks relevantes neste volume (100 mil vetores).
- O ganho de latência foi de 3,65 → 0,69 ms no E5 (~5,3×) e 1,55 → 0,23 ms no Word2Vec (~6,7×). No pipeline (que busca `k=5`, e não `k=10` como o benchmark), foi de 6,38 → 0,74 ms e 9,14 → 0,23 ms.
- O custo do HNSW aparece na inicialização: +6,7 s no E5 e +0,8 s no Word2Vec. Para 50 perguntas esse custo não se paga; para volumes maiores de consulta, se paga.

### 3.3 Qualidade das respostas (RAGAS)

- **Context precision:** ~0,86 no E5 contra ~0,29 no Word2Vec. Como há apenas um chunk relevante por pergunta, o valor tende a 1 quando esse chunk é o primeiro; não deve ser lido como "86% dos 5 contextos são úteis".
- **Faithfulness:** ~0,44–0,48 no E5 e ~0,20–0,24 no Word2Vec. Mesmo quando o E5 recupera o chunk correto, menos da metade das afirmações geradas foi considerada apoiada pelos contextos. A hipótese mais provável é o gerador recorrer a conhecimento prévio, mas o avaliador de 3B pode estar sendo excessivamente literal com paráfrases.
- **Answer correctness:** ~0,73 no E5 e ~0,61 no Word2Vec, sempre acima da faithfulness. O sistema acerta semanticamente com mais frequência do que consegue demonstrar apoio no contexto — o que é um problema de aterramento (grounding), não apenas de recuperação.
- **Answer relevancy:** 200 valores `null`. Sem interpretação possível.
- Houve ainda falhas isoladas de avaliação: 3 `null` em context precision e faithfulness e 1 em answer correctness no `e5-cosine`; 2 em faithfulness no `e5-hnsw`; 1 em faithfulness no `word2vec-cosine`.

### 3.4 Latência

- Ordem de grandeza: geração (≈1.000–2.200 ms) ≫ busca (0,2–9 ms) ≈ embedding (0,1–12 ms).
- `total` é praticamente igual à geração em todos os métodos. A diferença de ~866 ms entre os totais de `e5-cosine` e `e5-hnsw` vem sobretudo da geração, não dos 5,6 ms economizados na busca.
- O p95 da geração fica entre 2,0 s e 3,6 s, cerca de 1,6–2,1× a média — há chamadas ocasionais bem mais lentas.
- Em `e5-hnsw`, o p95 do embedding (6,8 ms) ficou **menor** que a média (11,9 ms), sinal de poucos outliers puxando a média para cima; reforça a necessidade de repetir medições antes de conclusões fortes.

---

## 4. Interpretação e conclusões

1. **E5 + HNSW é a melhor configuração do piloto.** Entrega a mesma qualidade de recuperação do cosseno exato, com busca ~5× mais rápida, ao preço de um startup quase duas vezes maior.
2. **Word2Vec Average é um baseline fraco.** Recall@5 de 0,20 e MRR de 0,13 tornam a qualidade das respostas dependente do conhecimento do modelo, não do corpus recuperado.
3. **O pipeline ainda não é bem fundamentado.** Mesmo no melhor método, faithfulness < 0,5 enquanto correctness ≈ 0,73. Não houve auditoria humana das respostas, então não há evidência de que esse comportamento do gerador tenha sido validado.
4. **A comparação é válida entre métodos, não contra máquinas ou modelos diferentes.** Gerador, avaliador e dataset foram os mesmos nas quatro configurações; latências absorberam variações de carga da máquina e tamanho das respostas.

---

## 5. Possíveis problemas da medição

### 5.1 Invalidade de métricas

- **`answer_relevancy` falhou em 100% dos casos.** Os valores vieram `NaN` e foram convertidos para `null` por `evaluate_ragas.py`. Não há mensagem de erro nos logs (apenas stdout foi redirecionado); a causa provável está na geração/parser do avaliador ou na etapa de embeddings da métrica. Enquanto não for corrigida, o relatório oficial não pode ser gerado: `summarize_ragas.py` aborta em `finite_score()` com `Escore ausente`.
- **`context_recall` do RAGAS superestima o recall real.** No Word2Vec, 0,93–0,95 no RAGAS contra 0,20 de recall@5 e 0,30 de recall@10 no benchmark. Com um único chunk rotulado por pergunta e um avaliador pequeno, julgar "a resposta de referência está coberta?" não equivale a "o chunk anotado foi recuperado?".
- **Médias com `null` não têm o mesmo denominador.** Algumas médias RAGAS usaram 47–49 das 50 perguntas; a diferença entre métodos pode refletir falhas de avaliação, não diferença de qualidade.

### 5.2 Ruído e validade do avaliador LLM

- `qwen2.5:3b` é um avaliador pequeno para decompor afirmações e julgar fidelidade. Paráfrases corretas podem ser marcadas como não apoiadas, e respostas longas aumentam a chance de uma afirmação ser considerada inválida.
- O avaliador roda com temperatura 0,0, mas isso não garante determinismo estrito; não houve repetição das avaliações para estimar variabilidade.
- As respostas de referência são curtas (~119 caracteres) e o próprio `docs/PIPELINE.md` recomenda revisão humana antes de usá-las como gabarito.
- `answer_correctness` é uma similaridade semântica decidida por LLM, não uma checagem exata; pode penalizar respostas corretas e mais detalhadas.
- As métricas RAGAS que usam embeddings empregam a mesma família E5 usada na recuperação, o que pode tornar as avaliações correlacionadas à representação testada.

### 5.3 Problemas de latência

- A geração varia muito entre execuções: mesma LLM, tempos médios de 953 ms a 2.217 ms nos quatro métodos. As respostas têm tamanhos diferentes (254–549 caracteres em média) e a carga da máquina variou; logo, `total` não isola o efeito do algoritmo de busca.
- A latência de geração inclui a chamada HTTP ao Ollama (mesma máquina), não apenas inferência pura.
- `startup_ms` inclui leitura de arquivos, carga de modelos e construção do índice HNSW. Comparar startup entre cosseno exato e HNSW é comparar coisas diferentes por design; ele não entra em `total`.
- O benchmark de recuperação mede com `k=10`, enquanto o pipeline usa `k=5`. Os números de busca das duas fontes não são estritamente comparáveis.
- p95 foi calculado de forma diferente: `summarize_ragas.py` usa nearest-rank (48º valor entre 50), `benchmark_retrieval.py` usa `np.percentile` com interpolação.
- Cache de página do `mmap` dos vetores, threads BLAS no produto matricial e aquecimento do Ollama afetam os tempos; não houve controle ou repetição dessas condições.
- O tempo do avaliador RAGAS não foi medido, então o custo computacional total da avaliação está subestimado nos relatórios.

### 5.4 Amplitude e generalização

- 50 perguntas apenas em português, com **um** chunk relevante rotulado por pergunta: chunks semanticamente corretos mas não anotados são contados como erro no benchmark.
- Piloto de 100 mil chunks sobre 7 milhões; extrapolar latência ou recall para o corpus completo é inválido.
- O corpus tem 8,45 GiB de texto, abaixo dos 10 GB indicados no enunciado — é uma limitação do trabalho, não um valor a arredondar.
- Um único hardware e uma única rodada por configuração: não há intervalos de confiança nem significância estatística. Diferenças pequenas (por exemplo, context precision 0,8688 vs 0,8589) não são conclusivas.
- Não foi feita inspeção humana das respostas com faithfulness baixo, nem verificação cruzada das citações.

### 5.5 Operacionais

- Os relatórios finais `ragas-final.json`/`.md` não existem: `summarize_ragas.py` espera os arquivos em `ragas-lab-package/results/`, mas a execução deixou os dados em `paa-final/results/`. Mesmo após mover os arquivos, o script falharia por causa do `answer_relevancy` nulo.
- Os logs guardam somente stdout; avisos e exceções do RAGAS enviados para stderr foram perdidos, dificultando diagnosticar a falha da métrica.
