---
layout: post
title: Information Retrieval
categories: [NLP]
toc: true
---

* TOC
{:toc}

## Problems with Simple Prompting
Simply prompting an LLM is useful for many generation tasks, including those involving facts. But the fact that knowledge is stored in the weights of the LLM networks leads to a number of problems with prompting as a method for correctly generating factual texts or answers.

* The first and main problem is that LLMs are often incorrect when generating answers or other texts about facts! Large language models hallucinate. A hallucination is a response that is not faithful to the facts of the world but sounds reasonable. LLMs sometimes give incorrect factual responses with complete certainty even when the correct facts are stored in the parameters; this seems to be caused by the feedforward layers failing to recall the knowledge stored in their parameters.

* We would like to use language models to help with user information needs about proprietary data such as personal mail, medical records, or a company's internal documents. None of this data (hopefully) was in the large web-based corpora that LLMs are pretrained on.

* A final issue with using LLMs to answer knowledge questions is that they are static; they were pretrained once, at a particular time. This means that LLMs cannot talk about rapidly changing information (like something that happened last week) since they won't have up-to-date information from after their release data.

One solution to all these problems with simple prompting for generating factual text is to give a language model external sources of knowledge, and to use those documents in answering questions. This method is called retrieval-augmented generation or RAG. In RAG, we use information retrieval (IR) techniques to retrieve documents that are likely to have information that might help answer the question.
Then we use an LLM to generate an answer given these documents. Basing our answers on retrieved documents helps ensure that the answer is
grounded in facts from some curated dataset. And the system can give the user the answer accompanied by the context of the passage or document it came from. This can help users have confidence in the accuracy of the answer.

## Information Retrieval

Information Retrieval is the task of choosing the most relevant document from a document set given a user's query expressing their information need.

