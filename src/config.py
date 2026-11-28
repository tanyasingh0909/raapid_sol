"""Ablation switches. RAG_ABLATE is a comma-separated list of features to turn OFF, e.g.
RAG_ABLATE=supersession,prose. The default (empty) is the final system."""
import os

OFF = {s.strip() for s in os.environ.get('RAG_ABLATE', '').split(',') if s.strip()}


def on(feature):
    return feature not in OFF
