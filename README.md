<div align="center">

# Twists and Turns: A Graph-Based Benchmark and Framework for Long-Term Memory in Exploration Tasks

[![arXiv](https://img.shields.io/badge/arXiv-2611.06414-b31b1b.svg)](https://arxiv.org/abs/2611.06414)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)

</div>

## 📖 Overview

Long-term problem solving, such as scientific research and software development, moves along an evolving trial-and-error trajectory toward a central goal. We term these **exploration tasks**.

This repository contains:

- **LExMem**, a benchmark for long-term memory over long, evolving user–assistant dialogues. Each dialogue is grown from a typed graph that evolves over time. Most questions require gathering evidence scattered across sessions. Here we present 20 representative dialogues with 231 questions.
- **LExGraph**, our memory method. It segments a dialogue into memory units and links them into a graph. To answer a question, it retrieves anchor units and their graph neighbors.

<p align="center">
  <img src="assets/example.png" width="60%">
  <br>
  <em>An exploration task modeled as a graph. Two branches are highlighted; their steps are connected by relations.</em>
</p>

## 🧩 LExMem

<p align="center">
  <img src="assets/pipeline.png" width="95%">
</p>

LExMem is built in three stages:

1. **Graph construction.** LLMs generate initial graphs of typed nodes and relations, which are then evolved over time.
2. **Graph-guided dialogue synthesis.** Each graph is instantiated with a seed task and partitioned into sessions. Every node is then expanded into multi-turn dialogue.
3. **QA generation.** Questions are generated from sampled structures (`dense`, `sparse` and `same_type`), followed by quality control.

## 🕸️ LExGraph

- **Segmentation.** The dialogue is read in batches of turns, and an LLM marks where the discussion focus shifts. Each segment becomes a memory unit with a title, a summary and key facts.
- **Edges.** A new unit attaches to a parent on the *right frontier*, i.e. the path from the root to the latest unit. It can also be linked to similar units off the frontier.
- **Retrieval.** Units are ranked by cosine similarity and BM25, fused with reciprocal rank fusion. The top units (anchors) and their graph neighbors are selected under token budgets and given to the LLM to answer.

## 📁 Repository Structure

```
.
├── benchmark/
│   ├── data/            dialogues and questions
│   └── generation/      7-step data-generation pipeline and prompts
├── method/              LExGraph: graph construction, retrieval, answering
└── assets/              figures
```

More details:
- [`benchmark/README.md`](benchmark/README.md): data format.
- [`benchmark/generation/README.md`](benchmark/generation/README.md): data generation.
- [`method/README.md`](method/README.md): running LExGraph.

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/mbzuai-nlp/LExMem.git
cd LExMem
conda create -n lexmem python=3.10 -y && conda activate lexmem
pip install -r method/requirements.txt
```

LExGraph uses [gte-Qwen2-1.5B-instruct](https://huggingface.co/Alibaba-NLP/gte-Qwen2-1.5B-instruct) as its embedding model. Download it locally first.

### 2. Run LExGraph

```bash
cd method
export LLM_API_KEY=...
python run.py --output runs/lexgraph --base-url http://localhost:8000/v1 --model <model> \
    --embedding-model /path/to/gte-Qwen2-1.5B-instruct
```

This builds the memory graphs and answers the questions. `--base-url` is any OpenAI-compatible endpoint. Predictions are written to `runs/lexgraph/answers/results.json`.

> [!TIP]
> Use `--dialogue-ids` to run on selected dialogues first, e.g. `--dialogue-ids research_014`.

### 3. Test your own system

A system being tested reads only `benchmark/data/dialogues/<dialogue_id>/dialogue.json` and the `question_id`, `dialogue_id` and `question` fields of `benchmark/data/qa.json`. See [`benchmark/README.md`](benchmark/README.md) for the data format.
