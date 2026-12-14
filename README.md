# CHAOS-Bench evaluation

This is an independent, unofficial implementation of the page-average recall
protocol in section 6.2 of the
[HunyuanOCR-1.5 paper](https://arxiv.org/abs/2607.04884). It is not affiliated
with Tencent. It does not redistribute the benchmark dataset.

Each perturbed word is searched in the full page output using a
case-insensitive literal match bounded by non-word characters. Per-page recall
is the fraction of distinct annotated words found; the headline is the mean of page
recalls. The paper does not publish evaluator code, so exact parity with its
reported results has not been established. Bounding boxes are not used in
this paper track.

The Azure CU pipeline sends the released page image bytes to the configured CU
analyzer and evaluates the returned document markdown. Set `AZURE_CU_KEY`,
then run:

```sh
chaos-bench run --annotations /path/CHAOS-Bench.jsonl --images /path \
  --output /path/run --endpoint https://example.services.ai.azure.com
```

`results.json` records per-page status and recall, and `summary.json` records
coverage and the headline. A missing or failed page makes the headline null;
it is never silently counted as a valid scored page. Predictions are private
run artifacts. An existing compatible prediction can be resumed with
`--resume`; use a new output directory when changing the pipeline or inputs.

The dataset and its terms are provided by
[Tencent-Hunyuan/HunyuanOCR](https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench);
users are responsible for confirming applicable terms.
