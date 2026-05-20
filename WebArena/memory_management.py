# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI()
    return _openai_client


def get_embeddings_openai(texts: list, model: str = "text-embedding-3-small",
                          dimensionality: int = 3072) -> list:
    client = _get_openai_client()
    response = client.embeddings.create(
        input=texts,
        model=model,
        dimensions=dimensionality,
    )
    return [item.embedding for item in response.data]


def embed_query_with_openai(query: str, dimensionality: int = 3072):
    """Returns (1, D) list embedding."""
    return get_embeddings_openai([query], dimensionality=dimensionality)


def get_embeddings_gemini(texts: list, dimensionality: int = 3072) -> list:
    from google import genai
    from google.genai.types import EmbedContentConfig
    import vertexai

    vertexai.init(project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
                  location="us-central1")
    client = genai.Client(vertexai=True)
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=dimensionality,
            title="Memory Embeddings",
        ),
    )
    return [item.embedding for item in response.embeddings]


def embed_query_with_gemini(query: str, dimensionality: int = 3072):
    import torch
    from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

    model_name = "gemini-embedding-001"
    model = TextEmbeddingModel.from_pretrained(model_name)
    text_input = TextEmbeddingInput(query, "RETRIEVAL_DOCUMENT")
    resp = model.get_embeddings([text_input], output_dimensionality=dimensionality)
    vec = torch.tensor([resp[0].values], dtype=torch.float32)
    return vec


def embed_query_with_qwen(query: str):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-8B', padding_side='left')
    model = AutoModel.from_pretrained('Qwen/Qwen3-Embedding-8B')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    batch = tokenizer([query], max_length=1024, padding=True, truncation=True, return_tensors='pt')
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        out = model(**batch)
        last_hidden = out.last_hidden_state
        masked = last_hidden.masked_fill(~batch['attention_mask'][..., None].bool(), 0.0)
        pooled = masked.sum(dim=1) / batch['attention_mask'].sum(dim=1)[..., None]
    pooled = pooled.to('cpu')
    pooled = F.normalize(pooled, p=2, dim=1)
    return pooled


def embed_query_with_siliconflow(query: str, model: str = "BAAI/bge-m3", dimensionality: int = 1024):
    """Embed query using SiliconFlow's OpenAI-compatible embedding API."""
    import numpy as np
    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("SILICONFLOW_API_KEY environment variable is not set")
    from openai import OpenAI
    sf_client = OpenAI(
        base_url="https://api.siliconflow.cn/v1",
        api_key=api_key,
    )
    response = sf_client.embeddings.create(
        input=[query],
        model=model,
    )
    return np.array([response.data[0].embedding], dtype=np.float32)


def _l2_normalize(vec):
    import numpy as np
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def load_cached_embeddings(path: str):
    """
    Load cached embeddings from JSONL.
    Returns: ids, texts, numpy array (N, D) normalized
    Each line must contain keys: id, text, embedding
    """
    import numpy as np

    ids, texts, vecs = [], [], []
    if not os.path.exists(path):
        logger.warning(f"Cache file not found: {path}, creating an empty cache.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()
        return ids, texts, np.empty((0, 0))

    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ids.append(obj["id"])
            texts.append(obj.get("text", ""))
            vecs.append(obj["embedding"])

    if len(vecs) == 0:
        return ids, texts, np.empty((0, 0))

    emb = np.array(vecs, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    emb = emb / norms

    return ids, texts, emb


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery: {query}'


def select_memory(n: int,
                  reasoning_bank: List[Dict],
                  cur_query: str,
                  task_id: str = None,
                  cache_path: str = "./memories/embeddings.jsonl",
                  prefer_model: str = "openai") -> Dict:
    """
    Returns a dict of top-n items by ID -> (optionally) original metadata.
    This uses ONLY the cached embeddings; it does not recompute them.
    """
    if n > 10:
        logger.error("the number of return experiences shouldn't be greater than 10")

    id2score, ordered_ids = screening(cur_query=cur_query,
                                      task_id=task_id,
                                      cache_path=cache_path,
                                      prefer_model=prefer_model)

    if not ordered_ids:
        return {}

    top_ids = ordered_ids[:n]

    out = []
    for sid in top_ids:
        for i, item in enumerate(reasoning_bank):
            if item["task_id"] == sid:
                out.append(reasoning_bank[i])
                break
    return out


def screening(cur_query: str,
              cache_path: str,
              task_id: str = None,
              prefer_model: str = "openai") -> Tuple[List[Tuple[str, float]], List[str]]:
    """
    Compute similarity of current query against cached embeddings, optionally append the query embedding to cache.
    """
    import numpy as np

    cache_ids, cache_texts, cache_emb = load_cached_embeddings(cache_path)

    # compute query embedding
    if prefer_model == "qwen":
        q_vec = embed_query_with_qwen(cur_query)
        if hasattr(q_vec, 'squeeze'):
            q_vec = q_vec.squeeze(0).numpy()
        else:
            q_vec = np.array(q_vec).flatten()
    elif prefer_model == "gemini":
        q_vec = embed_query_with_gemini(cur_query, dimensionality=3072)
        if hasattr(q_vec, 'squeeze'):
            q_vec = q_vec.squeeze(0).numpy()
        else:
            q_vec = np.array(q_vec).flatten()
    elif prefer_model == "siliconflow":
        sf_model = os.environ.get("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3")
        q_vec = embed_query_with_siliconflow(cur_query, model=sf_model)
        if hasattr(q_vec, 'squeeze'):
            q_vec = q_vec.squeeze(0)
        else:
            q_vec = np.array(q_vec).flatten()
    else:  # openai (default)
        q_vec_list = embed_query_with_openai(cur_query)
        q_vec = np.array(q_vec_list[0], dtype=np.float32)

    # write current query embeddings to cache
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": task_id,
        "text": cur_query,
        "embedding": q_vec.tolist(),
    }
    with open(cache_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    logger.info(f"Appended new query embedding to cache: webarena.{task_id}")

    if len(cache_emb) == 0 or cache_emb.shape[0] == 0:
        logger.warning(f"No cached embeddings found in {cache_path}.")
        return [], []

    # compute similarity scores
    q_normalized = _l2_normalize(q_vec)
    scores = (cache_emb @ q_normalized) * 100.0
    id2score = list(zip(cache_ids, scores.tolist()))
    id2score.sort(key=lambda x: x[1], reverse=True)

    return id2score, [str(i) for i, _ in id2score]
