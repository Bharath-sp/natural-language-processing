---
layout: post
title: Model Alignment
categories: [NLP]
toc: true
---

* TOC
{:toc}

## Introduction
Pre-trained LLMs are not sufficiently helpful: they need more training to be able to follow instructions. LLMs can generate text that is dangerous. One reason LLMs are too harmful and insufficiently helpful is that their pre-training objective (success at predicting next words in text) is misaligned with the human need for models to be helpful and non-harmful. To address this problem, LLMs are subjected to two additional trainings for model alignment:

1. **Instruction tuning** (sometimes called SFT for supervised finetuning): models are finetuned on a corpus of instructions, and questions with their corresponding responses.
2. **Preference Alignment** (sometimes called Reinforcement Learning from Human Feedback RLHF or DPO after two specific instantiations): a separate model is trained to decide how much a candidate response aligns with human preferences. This model is then used to finetune the base model.
