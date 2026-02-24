"""Configuration for the IT Helpdesk Triage Agent."""

import anthropic

client = anthropic.Anthropic()

# Model settings
MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1024

# Use temperature 0 for deterministic classification
TEMPERATURE = 0.0

# Conversation management
# Keep the last N messages when pruning history to manage context growth.
MAX_HISTORY_MESSAGES = 10

# RAG retrieval settings
# Lowered from 0.85 — the old value was too aggressive and filtered
# out valid chunks when the fallback embedding produced weak scores.
SIMILARITY_THRESHOLD = 0.55
RETRIEVAL_TOP_K = 3