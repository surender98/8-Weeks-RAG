---
title: Corrective RAG Studio
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Self-correcting RAG that grades its own retrieval
---

# Corrective RAG Studio

Week 8 of the [8-Week RAG Challenge](https://github.com/surender98/8-Weeks-RAG) by [Surender Kumar](https://www.linkedin.com/in/surender-kumar-data).

An LLM grader checks the retrieved context before the answer is written. CORRECT answers come from your documents, AMBIGUOUS ones mix documents with web results, and INCORRECT ones fall back to the web. Shadow mode shows what an uncorrected pipeline would have said.

Click **Load Built-in Demo Policy** and ask a question, or upload your own PDF and click **Process & Build Vector Index**. This public demo allows 20 questions per session.
