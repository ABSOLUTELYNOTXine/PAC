# PAC-Rill training data

This directory is empty by design. The repository does not invent a production corpus or include third-party text with unclear permissions.

Accepted formats:

- JSONL: one JSON object per line, each with a messages array. Roles are system, user, or assistant; every message has string content.
- TXT: blank-line-separated paragraphs, each treated as an independent document.

Example JSONL records are in ../examples/format.jsonl. Copy only reviewed, permission-cleared examples into this directory when preparing a real corpus.

The trainer rejects non-ASCII text, requires at least two independent documents, and performs a deterministic document-level train/validation split. PAC speech is deliberately ASCII English only, so Cyrillic and all other non-ASCII script content are rejected before training. Similar or duplicate conversations must not appear in both partitions.

For PAC, prioritize English conversations grounded in the subject's actual observations and internal state. Include examples where the correct response is uncertainty or silence rather than invention. Do not include private player data, secrets, personal identifiers, or fabricated claims about objects in the world.
