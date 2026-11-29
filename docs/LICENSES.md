# Registro de licenças

Este documento consolida as licenças das bibliotecas, modelos e dados efetivamente utilizados na versão integrada do projeto. Licenças de código, pesos de modelos e corpus de dados possuem termos distintos e são registradas separadamente.

## Bibliotecas e ferramentas

| Componente | Camada | Versão de referência | Licença | Fonte oficial |
| :--- | :--- | :--- | :--- | :--- |
| Python | Runtime / scripts | 3.11 / 3.12 | PSF License | https://docs.python.org/3/license.html |
| Vue 3 | Front-end | Conforme `frontend/package.json` | MIT | https://github.com/vuejs/core |
| TypeScript | Front-end | Conforme `frontend/package.json` | Apache-2.0 | https://github.com/microsoft/TypeScript |
| Tailwind CSS | Front-end | Conforme `frontend/package.json` | MIT | https://github.com/tailwindlabs/tailwindcss |
| Vite | Build / Dev server | Conforme `frontend/package.json` | MIT | https://github.com/vitejs/vite |
| FastAPI | Back-end (API) | `0.115.6` | MIT | https://github.com/fastapi/fastapi |
| Uvicorn | Servidor ASGI | `0.34.0` | BSD-3-Clause | https://github.com/encode/uvicorn |
| Pydantic | Validação / contratos | `2.10.4` | MIT | https://github.com/pydantic/pydantic |
| NumPy | Vetores e cálculo numérico | `1.26.4` | BSD-3-Clause | https://github.com/numpy/numpy |
| SciPy | Cálculo científico | `1.12.0` | BSD-3-Clause | https://github.com/scipy/scipy |
| Pandas | Tabulação de resultados | `2.2.3` | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| Sentence Transformers | Embeddings densos (E5) | `3.3.1` | Apache-2.0 | https://github.com/UKPLab/sentence-transformers |
| Transformers | Modelo e tokenizador | `4.47.1` | Apache-2.0 | https://github.com/huggingface/transformers |
| SentencePiece | Tokenização | `>=0.2,<0.3` | Apache-2.0 | https://github.com/google/sentencepiece |
| Gensim | Treinamento Word2Vec | `4.3.3` | LGPL-2.1 | https://github.com/piskvorky/gensim |
| `chroma-hnswlib` / `hnswlib` | Índice aproximado HNSW | Conforme `backend/requirements.txt` | Apache-2.0 | https://github.com/nmslib/hnswlib |
| Ollama | Execução local da LLM | Instalado localmente | MIT | https://github.com/ollama/ollama |
| RAGAS | Avaliação RAG | `0.2.9` (local) / `0.4.4` (bateria `results/`) | Apache-2.0 | https://github.com/explodinggradients/ragas |
| Hugging Face Datasets | Estrutura de avaliação | `3.2.0` | Apache-2.0 | https://github.com/huggingface/datasets |
| LangChain Ollama | Adaptador Ollama para RAGAS | `0.2.2` | MIT | https://github.com/langchain-ai/langchain |
| LangChain HuggingFace | Adaptador embeddings para RAGAS | `0.1.2` | MIT | https://github.com/langchain-ai/langchain |

## Modelos e dados

| Componente | Uso no projeto | Licença | Observação |
| :--- | :--- | :--- | :--- |
| `intfloat/multilingual-e5-small` | Embeddings densos (384 dims) | MIT | https://huggingface.co/intfloat/multilingual-e5-small |
| `qwen2.5:3b` (via Ollama) | Geração de resposta e juiz RAGAS | Qwen Research License | Diferente de outras variantes Apache-2.0 da família Qwen2.5, o modelo de 3B é distribuído sob licença de pesquisa (uso acadêmico/não comercial): https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| Corpus Wikipédia (Wikimedia) | Base de documentos indexados | CC BY-SA 4.0 / GFDL | Exige atribuição da fonte e compartilhamento sob a mesma licença: https://dumps.wikimedia.org/ |

> Dependências transitivas instaladas via `pip` ou `npm` podem possuir licenças próprias. Os termos acima foram verificados para fins acadêmicos na disciplina PAA (UnB — 2/2026).