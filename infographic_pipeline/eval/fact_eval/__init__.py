"""fact_eval — grounding-based quality evaluation of extracted facts.

Stage 1 (this module): given a large markdown document (or a folder of them,
concatenated) and a JSON of extracted facts, sentence-chunk + de-noise the doc,
embed sentences (cached) and facts with text-embedding-3-small via the LLM
proxy, and compute sentence x fact cosine similarity — both raw and a cheap
multi-scale sliding-window ("best supporting span") version.

The similarity matrices + per-fact plots are the raw material for the fact
quality metrics defined in later stages.
"""
