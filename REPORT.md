# Lab 09 — Fine-Tuning Results and Business Recommendation

## Executive findings

Lakeshore Bike Share evaluated four machine-learning approaches for automatically suggesting support ticket categories: most-frequent label, TF-IDF with logistic regression, DistilBERT head-only training, and full DistilBERT fine-tuning.

At 400 training examples, **full DistilBERT fine-tuning achieved 90.83% mean validation accuracy**, compared with 86.25% for TF-IDF. On the 240-message held-out test set, full fine-tuning achieved **89.58% accuracy and 89.62% macro F1**. TF-IDF achieved **[INSERT TEST ACCURACY]% accuracy and [INSERT TEST MACRO F1]% macro F1**.

## Where fine-tuning helped

The learning curve shows that full fine-tuning improved as more labeled examples became available. Validation accuracy increased from 81.94% at 100 examples to 87.92% at 200 and 90.83% at 400.

TF-IDF remained competitive, achieving 80.69%, 85.28%, and 86.25%, respectively. Its lower computational requirements make it a credible alternative.

Head-only DistilBERT reached only 49.17% at 400 examples. This does not establish that head-only training is inherently ineffective because the shared learning rate and three-epoch schedule may not suit its newly initialized classifier.

## Why the differences matter

Two possible explanations deserve attention. First, full fine-tuning adapts pretrained language representations to the support-ticket task, potentially improving classification of unfamiliar phrases. The learning curve supports improved performance with additional training data, but does not establish the exact mechanism.

Second, the synthetic dataset reuses message patterns that may make prediction easier. We investigated this limitation using 40 independently written messages excluded from training and model selection.

Full fine-tuning correctly classified 33 of these 40 messages, achieving 82.50% accuracy and 82.40% macro F1. Accuracy was 7.08 percentage points lower than on synthetic test messages, suggesting weaker generalization to unfamiliar wording.

## Recommendation

I recommend piloting full DistilBERT fine-tuning as a **human-reviewed ticket suggestion tool**, rather than automatically routing support requests.

I would reconsider TF-IDF if evaluation on real customer tickets shows a smaller accuracy advantage for DistilBERT or materially lower operating cost for the simpler model.

## Limitations

The training data were invented, the independent dataset contains only 40 messages, and some ticket categories overlap. This study cannot establish real-world routing accuracy, customer impact, confidence calibration, or financial savings.