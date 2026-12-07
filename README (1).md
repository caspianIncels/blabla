# ExamDoc: Numerical Stability in Qwen2.5-VL

**Research in progress | Last updated: December 7, 2026**

We are studying how Qwen2.5-VL behaves when it processes photographs of documents. During our first experiments, we noticed that the model sometimes produced repetitive symbols instead of a normal description. We decided to investigate what causes these failures, where they start inside the model, and how we can prevent them without using too much GPU memory.

We use a pretrained model. We do not train or fine-tune it.

## Research questions

- Does the visual token budget affect numerical stability?
- Which image properties are associated with failures?
- Where do non-finite values first appear inside the model?
- Can we fix these failures by changing the numerical precision of selected layers?

## Experimental setup

| Parameter | Configuration |
| --- | --- |
| Model | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Model revision | `66285546d2b821cf421d4f5eb2576359d3770cd3` |
| Dataset | ExamDoc v0.5 — 188 document photographs |
| Baseline | FP16, SDPA attention |
| Main visual token budgets | 1024 and 2048 |
| Generation | Greedy decoding, seed 42, up to 256 generated tokens |
| Hardware | NVIDIA Tesla T4 |
| Environment | Google Colab and Kaggle |

The visual token budget is an upper limit, not necessarily the actual number of visual tokens. We also record actual token counts. Our current results are limited to the tested model revision and GPU architecture.

## 1. Initial experiments and full dataset scan

We started with 12 images and three visual token budgets (36 generation runs). After observing unusual outputs, we examined hidden states in a separate pilot. One of 25 conditions produced non-finite values.

We then tested all 188 images at two visual token budgets, giving us 376 original-image conditions.

![Numerical failures by visual token budget](figures/main_scan.png)

| Visual token budget | Failed runs | Failure rate |
| --- | ---: | ---: |
| 1024 | 7/188 | 3.72% |
| 2048 | 25/188 | 13.30% |
| Total | 32/376 | 8.51% |

**What we learned:** a higher token budget was associated with more failures in this dataset. However, token budget alone does not explain the problem. Thirty distinct images failed under at least one budget. Of the 25 images that failed at 2048, 23 did not fail at 1024. A retrospective retry at the lower budget would leave 2/188 images failing, assuming perfect failure detection. This is not yet a tested live recovery system.

## 2. Root-cause analysis

We used forward hooks to inspect the visual encoder and find where non-finite values first appeared. We repeated 40 selected conditions with FP16 and with the full visual encoder in FP32, keeping the language model in FP16.

![FP16 and vision FP32 comparison](figures/root_cause.png)

In 31 of the 32 failing conditions, the first monitored non-finite output was found in `blocks.31.mlp.down_proj`. In one condition it was found at the output of `blocks.31`.

```text
Document image
    -> Visual encoder
    -> Block 31 / MLP down projection
    -> Visual merger
    -> Language model
```

**What we learned:** the numerical problem was localized to the visual encoder in the monitored runs. Running the full visual encoder in FP32 prevented all 32 observed failures in the repeated test. This does not yet prove that the model's document descriptions are correct.

## 3. Image features and contrast

We measured image properties such as brightness, contrast, entropy, sharpness and edge density. At a token budget of 1024, contrast was associated with numerical failures (BH-adjusted q = 0.012678).

![Image feature analysis at budget 1024](figures/feature_boxplots_1024.png)

To investigate this further, we selected six previously failing images and six control images and tested five contrast levels (60 runs).

![Contrast intervention results](figures/contrast_intervention.png)

Reducing contrast to 0.5 removed numerical failures in all six previously failing images. The relationship was not monotonic: increasing contrast did not always increase the number of failures. We also repeated the conditions with activation tracing, and all 60 recorded statuses matched the preceding contrast experiment.

![Down projection input magnitude and image contrast](figures/activation_magnitude.png)

**What we learned:** image content and preprocessing matter. Contrast is a useful variable to investigate, but we have not established a universal causal rule.

## 4. Can we predict failures before inference?

We tested an exploratory logistic regression model using image features. It achieved ROC-AUC 0.732 and average precision 0.188. At a threshold of 0.5, it detected 19 of 32 failures but produced 97 false positives.

This is an early baseline, not a reliable failure detector. It needs independent validation and better features.

## 5. Visual token stress test

We tested three images at seven token budgets (21 conditions). Nine conditions produced numerical failures.

![Numerical failure by image and visual token budget](figures/failure_heatmap.png)

In the heatmap, 1 means a numerical failure and 0 means no observed failure. Different images reacted differently to changes in the token budget.

![Down projection activation magnitude across token budgets](figures/activation_stress.png)

The activation plot shows maximum **finite** absolute values; it does not display the magnitude of values that already became infinite. We have not established a universal safe token threshold.

## 6. Selective FP32 mitigation

Full vision FP32 works in our tested conditions, but it requires more time and GPU memory. We therefore tested whether changing precision only in the affected part of the model would be enough.

| Precision configuration | Numerical failures |
| --- | ---: |
| FP16 baseline | 2/3 |
| Down projection in FP32 | 2/3 |
| Block 31 in FP32 | 2/3 |
| Full visual encoder in FP32 | 0/3 |

![Numerical failures by precision mode](figures/selective_heatmap.png)

We also observed overflow when values were converted back to FP16. Simply running one layer or block in FP32 was not sufficient in this small pilot.

| GPU memory | Forward-pass time |
| --- | --- |
| ![GPU memory comparison](figures/vram_comparison.png) | ![Forward-pass time comparison](figures/time_comparison.png) |

These measurements come from the diagnostic pilot, not a production performance benchmark.

### Current experiment: Precision Island

We are testing block 31 and the visual merger in FP32, with conversion to FP16 after the merger. The goal is to prevent overflow while keeping most of the model in FP16. Verified results are pending.

## What we have learned so far

- Numerical failures depend on the input and the processing configuration.
- The first monitored non-finite values usually appear in the MLP down projection of the last visual block (block 31).
- Full vision FP32 prevented failures in our repeated tests, while the tested selective FP32 strategies did not.
- Numerical stability and the quality of generated descriptions are separate evaluation problems.

Our contribution is not the discovery of FP16 overflow or selective precision itself. We want to characterize input-dependent failures on document photographs and compare recovery strategies under limited GPU resources. The novelty and benefit of an adaptive strategy still need to be established.

## Files and reproduction

```text
README.md
figures/    # Experiment graphs used in this README
results/    # Aggregate tables used to summarize the experiments
```

The experiment code is maintained in Python notebooks and scripts. The figures and aggregate tables in this documentation pack are based on our experiment exports. See [results/](results/) for the summarized data and [figures/](figures/) for the plots. For reproducibility, keep the model revision, prompt, processor settings, precision, dependencies and actual token counts fixed. Use a GPU for model inference and CPU for statistical analysis.

ExamDoc v0.5 is a preliminary dataset, not a validated public benchmark. Original photographs, unreviewed model responses and any identifying or restricted content are not included here. Dataset permissions, privacy review and document grouping are still in progress.

## Next steps

- [ ] Complete and verify the Precision Island pilot.
- [ ] Compare with existing mitigation strategies, including clamping.
- [ ] Evaluate generated descriptions, not only numerical stability.
- [ ] Validate on independent, authorized document images with grouped splits.
- [ ] Measure inference latency and peak allocated GPU memory without diagnostic hooks.
- [ ] Finalize the literature review and research scope.

## Related work

- [vLLM Qwen2.5-VL implementation](https://docs.vllm.ai/en/v0.10.0/api/vllm/model_executor/models/qwen2_5_vl.html)
- [OpenVINO PR #33491](https://github.com/openvinotoolkit/openvino/pull/33491)
- [Does Acceleration Cause Hidden Instability in Vision Language Models?](https://aclanthology.org/2025.emnlp-main.425/)
