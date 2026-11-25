import json
import re
import os
import sys
from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
from google.genai import errors, types

load_dotenv()

MOVELIST_PATH = 'movelist.json'
CHUNKS_PATH = 'chunks.json'
EMBEDDINGS_PATH = 'embeddings.npy'
METADATA_PATH = 'metadata.json'
MODEL_NAME = 'all-MiniLM-L6-v2'

LLM_MODEL = os.getenv('GEMINI_MODEL', 'gemini-4-hydrogen')

SYSTEM_PROMPT = """You answer Street Fighter 6 frame data questions.
 
Use ONLY the numbered frame data entries provided in the user's message.
- Cite the entries you used like [1], [3].
- If the entries don't contain the answer, say so plainly instead of guessing.
- You only see a handful of moves, not the full movelist. For questions
  about the fastest/best/most/least of something, say your answer is only
  based on the moves shown and may not be complete.
- Be concise."""

try:
    with open(MOVELIST_PATH, 'r') as file:
        parsed = json.load(file)
except FileNotFoundError:
    sys.exit(f"Error: could not find '{MOVELIST_PATH}'. Make sure it's in the same directory.")
except json.JSONDecodeError as e:
    sys.exit(f"Error: '{MOVELIST_PATH}' is not valid JSON ({e}).")

characters = {item['character'] for item in parsed}


@lru_cache(maxsize=None)
def get_model(model_name=MODEL_NAME):
    """
    Loads the embedding model on first call and returns the same instance
    on every call after that.
    """
    return SentenceTransformer(model_name)

@lru_cache(maxsize=None)
def get_client():
    """
    Creates the Gemini client on first use. Raises a readable error if the
    API key is missing instead of failing deep inside the SDK.
    """
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to a .env file (see .env.example).")
    return genai.Client(api_key=api_key)

def find_moves(character, move=None):
    """
    Returns matching entries for a character.
    If `move` is given, filters further to moves whose id contains that substring.
    """
    move_list = [
        {'id': item['id'], 'name': item['name'], 'data': item['data']}
        for item in parsed
        if item['character'] == character
        ]

    if move:
        move_list = [m for m in move_list if move.lower() in m['id'].lower()]
    return move_list

def summarize_move(move, character):
    """
    Converts a move's raw data dict into a natural-language chunk for embedding.
    """
    try:
        data = move['data']
        move_id = move['id']
        name = move['name']
        damage = data['damage']
        startup = data['startup']
        active = data['active']
        recovery = data['recovery']
        on_hit = data['on_hit']
        on_block = data['on_block']
    except KeyError as e:
        print(f"Warning: skipping {move.get('id', '?')} for {character} — missing {e}")
        return None

    text = [f"{character.capitalize()}'s {name} deals {damage} damage"]
    text.append(f'has {startup} frames of startup')
    text.append(f'is active for {active} frames')
    text.append(f'has {recovery} frames of recovery')
    text.append(f"is {'+' if on_hit >= 0 else ''}{on_hit} on hit")
    text.append(f"and is {'+' if on_block >= 0 else ''}{on_block} on block")

    if data.get('cancellable'):
        text.append(f"also has {', '.join(data['cancellable'])}-cancel options")

    output = f"{', '.join(text)}."
    return {
        'move_id': move_id,
        'character': character,
        'text': output,
        'raw': move
    }

def build_corpus():
    """
    Summarizes every move for every character into one flat list of chunks,
    skipping any malformed entries. This is the full dataset that will get
    embedded in the next step.
    """
    corpus = []
    for character in characters:
        for move in find_moves(character):
            chunk = summarize_move(move, character)
            if chunk is not None:
                corpus.append(chunk)
    return corpus

def save_corpus(corpus, path=CHUNKS_PATH):
    with open(path, 'w') as file:
        json.dump(corpus, file, indent=2)
    print(f"Saved {len(corpus)} chunks to '{path}'.")

def load_corpus(path=CHUNKS_PATH):
    try:
        with open(path, 'r') as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"'{path}' not found — run 'build' first.")
        return None

def embed_corpus(corpus, model_name=MODEL_NAME):
    """
    Embeds every chunk's text using a local sentence-transformers model.
    Returns a numpy array of shape (num_chunks, embedding_dim).
    """
    model = get_model(model_name)
    texts = [chunk['text'] for chunk in corpus]
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings

def save_embeddings(embeddings, corpus, embeddings_path=EMBEDDINGS_PATH, metadata_path=METADATA_PATH):
    """
    Saves the embedding vectors and their matching metadata separately.
    The order of `embeddings` rows must match the order of `corpus` entries —
    that's what lets us map a vector back to its move/character/text later.
    """
    np.save(embeddings_path, embeddings)
    metadata = [
        {'move_id': c['move_id'], 'character': c['character'], 'text': c['text']}
        for c in corpus
        ]
    with open(metadata_path, 'w') as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved {len(embeddings)} embeddings to '{embeddings_path}' and metadata to '{metadata_path}'.")

def load_embeddings(embeddings_path=EMBEDDINGS_PATH, metadata_path=METADATA_PATH):
    """
    Loads the saved vectors and their aligned metadata from disk.
    Returns (None, None) if either file is missing.
    """
    try:
        embeddings = np.load(embeddings_path)
        with open(metadata_path, 'r') as file:
            metadata = json.load(file)
    except FileNotFoundError:
        print("Embeddings or metadata not found — run 'embed' first.")
        return None, None
    return embeddings, metadata

def detect_characters(query, known_characters=None):
    """
    Returns the set of known character names mentioned in the query.
    Uses word boundaries so 'ken' doesn't match inside 'token', and
    possessives like "ryu's" still match.
    """
    known = known_characters if known_characters is not None else characters
    q = query.lower()
    return {c for c in known if re.search(rf"\b{re.escape(c.lower())}\b", q)}

def search(query, embeddings, metadata, model, top_k=5, character_filter=None):
    """
    Embeds the query with the same model used for the corpus, scores it against
    the stored vectors using cosine similarity, and returns the top_k matches.
    If `character_filter` (a set of names) is given, only rows for those
    characters are scored.
    """
    if character_filter:
        candidate_idx = np.array(
            [i for i, m in enumerate(metadata) if m['character'] in character_filter]
        )
        if candidate_idx.size == 0:
            return []
    else:
        candidate_idx = np.arange(len(metadata))

    query_vec = model.encode([query])[0]

    candidates = embeddings[candidate_idx]
    emb_norm = candidates / np.linalg.norm(candidates, axis=1, keepdims=True)
    query_norm = query_vec / np.linalg.norm(query_vec)

    scores = emb_norm @ query_norm

    top_local = np.argsort(scores)[::-1][:top_k]
    return [
        {'score': float(scores[i]), **metadata[candidate_idx[i]]}
        for i in top_local
    ]
    
def build_prompt(query, results):
    """
    Numbers the retrieved chunks so the model can cite them, then appends the question.
    """
    context = "\n".join(f"[{i}] {r['text']}" for i, r in enumerate(results, start=1))
    return f"Frame data:\n{context}\n\nQuestion: {query}"

def answer(query, embeddings, metadata, model, top_k=5):
    """
    Full RAG pipeline: detect character, retrieve top_k chunks, and have the
    LLM answer from them. Returns (answer_text, retrieved_results).
    """
    found = detect_characters(query)
    results = search(query, embeddings, metadata, model,
                     top_k=top_k, character_filter=found)
    if not results:
        return "No matching moves found.", []
 
    response = get_client().models.generate_content(
        model=LLM_MODEL,
        contents=build_prompt(query, results),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    # response.text can be empty if the reply was blocked or cut off.
    text = response.text or "The model returned no text (the response may have been blocked)."
    return text, results

if __name__ == '__main__':
    while True:
        to_find = input("Welcome to SF6 RAG tool. Enter a character, 'build' to generate chunks.json, 'embed' to generate embeddings, 'search' for raw retrieval, 'ask' to get an LLM answer, or 'q' to exit: ").lower()
        if to_find == 'q':
            break
        if to_find == 'build':
            corpus = build_corpus()
            save_corpus(corpus)
            continue
        if to_find == 'embed':
            corpus = load_corpus()
            if corpus is None:
                continue
            embeddings = embed_corpus(corpus)
            save_embeddings(embeddings, corpus)
            continue
        if to_find == 'search':
            embeddings, metadata = load_embeddings()
            if embeddings is None:
                continue
            model = get_model()
            while True:
                query = input("Ask a question (or 'back'): ").strip()
                if query.lower() == 'back':
                    break
                found = detect_characters(query)
                if found:
                    print(f"(filtering to: {', '.join(sorted(found))})")
                for r in search(query, embeddings, metadata, model, character_filter=found):
                    print(f"{r['score']:.3f}  {r['text']}")
            continue
        if to_find == 'ask':
            embeddings, metadata = load_embeddings()
            if embeddings is None:
                continue
            
            try:
                get_client()
            except RuntimeError as e:
                print(e)
                continue
 
            model = get_model()
            while True:
                query = input("Ask a question (or 'back'): ").strip()
                if query.lower() == 'back':
                    break
                try:
                    reply, sources = answer(query, embeddings, metadata, model)
                except errors.APIError as e:
                    print(f"LLM call failed: {e}")
                    continue
                print(f"\n{reply}\n")
                for i, r in enumerate(sources, start=1):
                    print(f"  [{i}] {r['score']:.3f}  {r['move_id']}")
            continue
        if to_find not in characters:
            print('That is not a valid character from SF6. Try again.')
            continue

        move_query = input(f"Enter a move for {to_find} (or press Enter for full movelist): ").strip()
        moves = find_moves(to_find, move_query if move_query else None)

        if not moves:
            print("No matching moves found.")
        else:
            result = [s for s in (summarize_move(move, to_find) for move in moves) if s is not None]
            print(result)