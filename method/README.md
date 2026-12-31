# LExGraph

| File | Content |
|---|---|
| `graph_build.py` | Memory graph construction: segmentation, key generation, edge construction with the right frontier |
| `retrieve.py` | Retrieval: cosine + BM25 fused by RRF; anchor units and their graph neighbors under token budgets |
| `answer.py` | Context assembly and answer generation |
| `run.py` | Entry point: builds the graphs and answers the questions |
| `prompts/` | Prompts for segmentation, key generation, edge building and answering |

## Running

```bash
pip install -r requirements.txt    # Python 3.10
export LLM_API_KEY=...
python run.py --output runs/lexgraph --base-url http://localhost:8000/v1 --model <model> \
    --embedding-model /path/to/gte-Qwen2-1.5B-instruct
```

- `--base-url` is any OpenAI-compatible endpoint; embeddings use [`Alibaba-NLP/gte-Qwen2-1.5B-instruct`](https://huggingface.co/Alibaba-NLP/gte-Qwen2-1.5B-instruct).
- Use `--dialogue-ids` to run on selected dialogues.

## Outputs

| Path | Content |
|---|---|
| `runs/lexgraph/graphs/<dialogue_id>/graph.json` | memory graph |
| `runs/lexgraph/answers/results.json` | predictions |

Interrupted runs resume.
