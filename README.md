# SF6 Frame Data RAG

A retrieval-augmented generation (RAG) tool for Street Fighter 6 frame data. It turns each move's raw frame data into a natural-language chunk, embeds the chunks, and (eventually) retrieves relevant moves for plain-English questions.

> **Status: work in progress.** The data pipeline is done; retrieval and answer generation are not implemented yet.

## What works so far

- Look up moves by character and move id from `movelist.json`
- Build natural-language chunks from each move's frame data (`build`)
- Embed the chunks with `all-MiniLM-L6-v2` and save the vectors and metadata (`embed`)

## Planned

- Cosine-similarity retrieval over the embeddings
- Answer generation from retrieved moves

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python sf6_rag.py
```

At the prompt:

1. Enter `build` to generate `chunks.json`
2. Enter `embed` to generate `embeddings.npy` and `metadata.json`
3. Enter a character name to browse their moves

`chunks.json`, `embeddings.npy`, and `metadata.json` are generated files and aren't included in the repo, so run `build` and then `embed` first.

## Data

Frame data in `movelist.json` is [from where you got it / entered by hand from ___]. [Credit the source here.]

## Tech

Python, sentence-transformers, NumPy