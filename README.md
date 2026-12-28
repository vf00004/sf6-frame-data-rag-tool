# SF6 Frame Data RAG

Ask plain-English questions about Street Fighter 6 frame data and get answers that cite the moves they came from.

**Status:** In progress. The full pipeline runs, but the dataset is partial (two characters).

## How it works
1. Turns each move's raw frame data into a natural-language chunk
2. Embeds the chunks locally with `all-MiniLM-L6-v2`
3. Retrieves the top 5 matches by cosine similarity, filtered by any character named in the question
4. Sends those moves to Gemini, which is instructed to answer only from them

## Setup
```
pip install -r requirements.txt
```
To use `ask`, add your key to a `.env` file:
```
GEMINI_API_KEY=your_key_here
```

## Usage
```
python sf6_rag.py
```
| Command | What it does |
|---|---|
| `build` | Generates `chunks.json` (run first) |
| `embed` | Generates embeddings and metadata (run second) |
| `search` | Shows raw retrieval results and scores |
| `ask` | Answers a question with cited moves |
| character name | Browses that character's moves |

## Limitations
- "Fastest" or "safest" questions only consider the retrieved moves, so answers may be incomplete

## Planned
- Complete the frame data
- Add retrieval accuracy tests
- Sort the raw data for comparison questions

## Tech
Python, sentence-transformers, NumPy, Gemini API
