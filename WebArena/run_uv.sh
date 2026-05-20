#!/usr/bin/env bash
# Reasoning Bank runner (uv-based)
# Usage:
#   cd reasoning-bank
#   uv run bash WebArena/run_uv.sh --website shopping --model claude-sonnet-4-20250514

set -euo pipefail

# WebArena Docker environment URLs (adjust to your setup)
export WA_SHOPPING="${WA_SHOPPING:-http://127.0.0.1:8082}"
export WA_SHOPPING_ADMIN="${WA_SHOPPING_ADMIN:-http://127.0.0.1:8020/admin}"
export WA_REDDIT="${WA_REDDIT:-http://127.0.0.1:8030}"
export WA_GITLAB="${WA_GITLAB:-http://127.0.0.1:8040}"
export WA_WIKIPEDIA="${WA_WIKIPEDIA:-http://127.0.0.1:8060/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing}"
export WA_MAP="${WA_MAP:-http://127.0.0.1:8086}"
export WA_HOMEPAGE="${WA_HOMEPAGE:-http://127.0.0.1:80}"

# Embedding model: openai (default), gemini, qwen, or siliconflow
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-siliconflow}"
export SILICONFLOW_CHAT_MODEL="${SILICONFLOW_CHAT_MODEL:-Qwen/Qwen3-32B}"
export SILICONFLOW_EMBEDDING_MODEL="${SILICONFLOW_EMBEDDING_MODEL:-BAAI/bge-m3}"

# LLM API keys (set in environment or .env)
if [ -f .env ]; then
  set -a; source .env; set +a
fi

cd WebArena
uv run python pipeline_memory.py "$@"
