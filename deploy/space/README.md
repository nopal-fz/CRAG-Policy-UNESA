---
title: CRAG Pedoman Akademik UNESA
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Corrective RAG QA over UNESA's academic policy
---

# CRAG Pedoman Akademik UNESA

Ask questions in Indonesian about UNESA's 2024 academic administration and graduation policy. Answers cite the section and page they come from, and the app says "Tidak ditemukan" when the document does not cover the question.

Hybrid retrieval (multilingual-e5-small + BM25), bge-reranker-base fused with reciprocal rank fusion, LLM query transformation, and Groq (`openai/gpt-oss-20b`) for answers.

Source code, evaluation results and how the pipeline was tuned: https://github.com/nopal-fz/CRAG-Policy-UNESA

This demo is limited to 15 questions per session to stay within the free API quota.
