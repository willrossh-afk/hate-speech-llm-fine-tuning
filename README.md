# Hate Speech Modeling with TF-IDF and GPT-2

This project studies how to model ordinal judgments of hate speech and related attributes when annotators disagree. It compares aggregation rules and traditional text baselines before exploring multi-head GPT-2 adaptations.

**Content note.** This study concerns hate speech and harassment. The repository reports annotation behavior and aggregate model diagnostics. It does not reproduce source comments.

## Data and Evaluation

The Measuring Hate Speech inputs contain comments, multiple annotations per comment, and ordinal labels for ten items. Historical splits are by comment ID into 70% training, 15% validation, and 15% test. Raw comments and lexical examples are withheld from the retained outputs.

## Method

The annotation audit examines ordinal aggregation. The v2 baseline notebook preserves validation results for TF-IDF plus LightGBM. The v7 notebook contrasts separate GPT-2 LoRA classifiers per item with a shared architecture and preserves exploratory outputs. The integrated v12 notebook documents a GPT-2 Medium multi-head LoRA workflow and contains no stored execution outputs. The v11 evaluation reference defines checks on frozen splits, test diagnostics, and paired bootstrap intervals by comment. The project uses macro F1 and ordinal MAE to capture different error characteristics.

## Historical Results

| Model or reference | Validation source | Mean macro F1 | Mean ordinal MAE |
| --- | --- | ---: | ---: |
| Majority baseline | Baseline notebook v2 | 0.1308 | 0.8463 |
| LightGBM, median labels | Baseline notebook v2 | 0.3573 | 0.6215 |
| LightGBM, individual annotations | Experiment log v4 | 0.3356 | 0.6554 |
| GPT-2 base, full fine-tuning v10 | Written experiment summary | 0.4397 | 0.5638 |

## Interpretation

The v2 baseline notebook preserves the majority and median-label LightGBM validation figures. The separate v4 record also reports the individual-annotation comparison. GPT-2 v10 values come from the written experiment summary and apply only to that version. Per-item averages can hide weakness on minority categories. These experiments do not establish suitability for automated moderation. A deployment decision would require analysis of false positives and false negatives across relevant groups, a defined escalation process, and human review.

## Selected Visualizations

![Historical distribution of ordinal labels by annotation item](assets/ordinal-label-distribution.png)

The baseline diagnostics show why the item-level view matters alongside averages across all ten labels.

![Historical validation comparison of majority and TF-IDF–LightGBM baselines](assets/baseline-validation-comparison.png)

## Repository Structure

- [Annotation audit and baseline code, v4](notebooks/01-annotation-audit-and-baselines-v4.ipynb)
- [Executed majority versus TF-IDF plus LightGBM validation, v2](notebooks/tfidf-lightgbm-validation-v2.ipynb)
- [Independent GPT-2 LoRA classifiers, v7, with exploratory outputs](notebooks/independent-gpt2-lora-v7.ipynb)
- [Frozen test evaluation and paired bootstrap, v11, code reference](notebooks/frozen-test-evaluation-v11.ipynb)
- [Integrated GPT-2 Medium LoRA, v12, code reference](notebooks/02-gpt2-medium-lora-integrated-v12.ipynb)

## Reproducibility and Data Availability

Python dependencies were identified from the archived code and documented in [requirements.txt](requirements.txt). Historical package versions and runtime compatibility were not verified. Some original cells reference a managed Colab environment or external services.

Input datasets are excluded. The experiments were not rerun during preparation. Reproduction would require access to the original inputs and environment.

## References and Attribution

Academic project using UC Berkeley D-Lab’s [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech), CC BY 4.0 at the archived revision. See the [dataset citation](https://doi.org/10.57967/hf/2710) and [research paper](https://arxiv.org/abs/2009.10277). Model references are [GPT-2](https://huggingface.co/openai-community/gpt2) and [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium), listed as MIT. Corpus text, individual annotations, weights, and adapters are excluded.
