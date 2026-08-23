"""Model adapters: embeddings, rerankers, LLM providers.

Every vendor SDK or model runtime is confined to this package. Retrieval
and generation code depends on the interfaces in `models/*/base.py`, never
on a provider, so swapping one is a config change.
"""
