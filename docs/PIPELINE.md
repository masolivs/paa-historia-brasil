# Pipeline, métricas e terminologia

## Fluxo do sistema

```text
pergunta em português (interface Vue 3 ou CLI)
  -> API FastAPI (POST /api/ask) ou CLI (python -m paa_rag)
  -> representação vetorial da pergunta (E5 ou Word2Vec Average)
  -> busca dos k chunks (cosseno exato ou HNSW)
  -> contexto recuperado com metadados (título e URL)
  -> prompt fundamentado no contexto
  -> inferência da LLM local via Ollama (qwen2.5:3b)
  -> resposta, citações e latências (interface web, texto ou JSON)
```

O sistema não faz fine-tuning da E5 nem da LLM. A E5 pré-treinada converte texto em embeddings; o Ollama serve a LLM local para inferência; o Word2Vec é treinado separadamente no piloto para aprender vetores de palavras como baseline.

## Representações e busca

### Sentence Embeddings com E5

`intfloat/multilingual-e5-small` codifica cada chunk como vetor `float32` de 384 dimensões. O corpus usa o prefixo `passage: ` e as perguntas usam `query: `. Os vetores são normalizados ($L_2$) para que o produto interno corresponda à similaridade de cosseno.

### Word2Vec Average

Word2Vec aprende vetores de palavras por contexto. No piloto, usa skip-gram (`sg=1`), dimensão 100, janela 5, frequência mínima 5, 5 épocas e 12 workers. Para representar um chunk ou uma pergunta, o programa calcula a média dos vetores das palavras conhecidas e normaliza o resultado. Esse baseline é rápido, mas não modela contexto frasal tão bem quanto embeddings de sentença.

### Cosseno exato

Calcula a similaridade entre a pergunta e todos os $N$ vetores e seleciona os $k$ maiores escores via `argpartition`. Tem custo de consulta aproximado de $O(Nd)$ para $N$ vetores de dimensão $d$, com memória adicional $O(N)$ para escores. Serve como referência exata de recall, crescendo linearmente com $N$.

### HNSW

HNSW (`hnswlib` / `chroma-hnswlib`) constrói um grafo hierárquico de vizinhança para busca aproximada. O custo típico de consulta é sublinear e depende dos parâmetros e da distribuição dos dados, sem garantia universal de $O(\log N)$ no pior caso. O parâmetro `ef` controla o equilíbrio entre recall e velocidade na consulta; `M` e `ef_construction` afetam o tempo de construção, a memória e a qualidade do grafo. Os experimentos utilizam `M=32`, `ef_construction=200` e `ef=200`.

## Métricas

### Recuperação (benchmark determinístico)

- **Recall@k**: proporção das perguntas cujo chunk relevante anotado aparece entre os primeiros $k$ resultados.
- **MRR**: média do inverso da posição do primeiro resultado relevante.
- **MAP**: média da precisão calculada nas posições dos resultados relevantes (equivale ao MRR quando há 1 chunk rotulado por pergunta).
- **Latência média e p95**: tempo típico e percentil 95 observados.

### Geração e aterramento (RAGAS)

- **Context precision / recall**: ordenação dos contextos recuperados e cobertura estimada do gabarito.
- **Faithfulness**: proporção das afirmações da resposta apoiadas pelos contextos recuperados.
- **Answer relevancy / correctness**: aderência à pergunta e correção semântica/factual em relação à resposta de referência.

RAGAS é uma avaliação automática baseada em LLM e não substitui inspeção humana. O mesmo modelo gerador/avaliador e o mesmo conjunto de perguntas devem ser mantidos ao comparar métodos.

### Latências medidas por requisição

- `startup_ms`: carga de dados, modelo de embedding e construção do índice (ocorre uma única vez);
- `embedding_ms`: vetorização da pergunta;
- `search_ms` / `retrieval`: busca vetorial no índice;
- `llm_ms` / `generation`: tempo de resposta da LLM pelo Ollama;
- `total_ms`: soma das etapas por pergunta, excluindo a inicialização.

## Volume e limitações experimentais

O manifesto do corpus completo registra **9.075.006.885 bytes** de texto puro, correspondentes a **8,451759 GiB** (~9,075 GB decimais) e **7.082.981 chunks**. Portanto, o corpus completo fica abaixo do mínimo de 10 GB indicado no enunciado — limitação declarada explicitamente nos relatórios, sem arredondamento.

Por restrições de tempo de CPU, memória e armazenamento local:

- **Bateria experimental (`results/`):** os benchmarks completos e as execuções de RAGAS em 50 perguntas (comparando `e5-cosine`, `e5-hnsw`, `word2vec-cosine` e `word2vec-hnsw`) foram executados sobre um piloto de **100.000 vetores** (100.015 chunks).
- **Piloto versionado no repositório (`corpus-pilot/`):** para manter o repositório leve e permitir execução rápida da interface web em máquinas pessoais, o arquivo versionado contém um recorte reduzido, cujos vetores são gerados localmente conforme o `README.md`.

Principais limitações metodológicas observadas nos resultados:

- 50 perguntas somente em português não medem o desempenho multilíngue completo da base.
- Apenas um chunk relevante rotulado por pergunta pode subestimar resultados semanticamente válidos vindos de outros chunks.
- O avaliador local pequeno (`qwen2.5:3b`) introduz ruído no RAGAS: tende a superestimar `context_recall` no Word2Vec frente ao benchmark determinístico e a penalizar paráfrases em `faithfulness`.
- Na bateria executada com `RAGAS 0.4.4`, a métrica `answer_relevancy` retornou `null` em todas as execuções e deve ser tratada como indisponível (não como nota zero).
- A latência total é dominada pela geração na LLM e varia conforme o tamanho da resposta e a carga da máquina.

## Licenças

A lista completa e verificada das licenças das bibliotecas, modelos e dados utilizados está documentada em [`docs/LICENSES.md`](LICENSES.md).

## Glossário

- **Embedding**: vetor numérico denso que representa um texto.
- **Sentence Embedding**: representação vetorial de uma frase ou chunk inteiro.
- **Word2Vec Average**: média normalizada dos vetores Word2Vec das palavras de um texto.
- **Similaridade de cosseno**: medida angular de proximidade entre vetores normalizados.
- **HNSW**: índice em grafo hierárquico para busca aproximada de vizinhos mais próximos.
- **RAG**: recuperação de trechos relevantes fornecidos à LLM como contexto.
- **LLM**: modelo de linguagem responsável pela geração da resposta (executado localmente via Ollama).
- **Inferência**: uso de um modelo já treinado para gerar embeddings ou texto.
- **Treinamento**: ajuste dos parâmetros de um modelo; neste projeto ocorre no baseline Word2Vec, não na E5 nem na LLM.