# Measuring brand awareness in a randomized campaign

This standalone analysis extends the 10 Academy team project credited below. The original notebooks, training scripts and campaign data remain separate. The example uses synthetic assignments and makes no claim about SmartAd's actual impact.

```mermaid
flowchart LR
  Assignments --> Validation --> Allocation
  Validation --> Rates --> Intervals
  Rates --> Holm
  Holm --> Report
  Allocation --> Report
  Intervals --> Report
```

## Reproduce the example

Run from the repository root with Python 3.10 or newer. The analysis uses only the standard library.

```sh
python experiment.py sample/assignments.csv --metric aware --metric click --output report.json
python -m unittest discover -s tests -p test_experiment.py
```

Compare with [the sample report](sample/report.json). Awareness was 30/100 in control and 50/100 in treatment. The difference was **+20 percentage points** (95% marginal interval +6.4 to +32.6, Holm-adjusted p = 0.0078). Click rates were equal at 50%. A null result does not establish equivalence.

## Analysis contract

- Before launch, fix the sample size or end date, follow-up window, endpoint family, allocation (`--treatment-share`, default 0.5) and family error rate (`--alpha`, default 0.05). Analyze once after follow-up. Repeated looks or stopping on significance invalidate this design.
- Supply one CSV row per independently randomized unit with unique `unit_id`, assigned `arm` (`control` or `treatment`) and one 0/1 column per declared metric. Assume no interference. Keep all assignments. Leave survey nonresponse blank because silence does not imply lack of awareness.
- The allocation check compares counts to plan using a two-sided normal approximation. A mismatch (p < 0.001), expected arm count below five or any missing endpoint blocks all detection flags. Investigate assignment logging and response bias before interpreting observed-only rates.
- Effects subtract control from treatment. Newcombe intervals combine Wilson limits and cover each endpoint separately. Two-sided pooled proportion tests use Holm correction across the declared family. With an expected cell below five, the endpoint cannot trigger detection and counts as p = 1 for adjustment. Check test support alongside the overall diagnostics.

## Original team project

# 10 Academy Batch 6 Weekly Challenge: Week 2

# A/B Hypothesis Testing: Ad campaign performance - using Machine Learning

A/B testing allows us to compare two or more version of a given website and services which one performs better than the other.
This repository contains the A/B testing implementations of A/B testing using ML and MLOPs.

## Business objective

An advertising company is running an online ad for a client with the intention of increasing brand awareness. The advertiser company earns money by charging the client based on user engagements with the ad it designed and serves via different platforms. To increase its market competitiveness, the advertising company provides a further service that quantifies the increase in brand awareness as a result of the ads it shows to online users. The main objective of this project is to test if the ads that the advertising company runs resulted in a significant lift in brand awareness.

## Project Overview

SmartAd is a mobile first advertiser agency. It designs intuitive touch-enabled advertising. It provides brands with an automated advertising experience via machine learning and creative excellence. Their company is based on the principle of voluntary participation which is proven to increase brand engagement and memorability 10 x more than static alternatives.
SmartAd provides an additional service called Brand Impact Optimiser (BIO), a lightweight questionnaire, served with every campaign to determine the impact of the creative, the ad they design, on various upper funnel metrics, including memorability and brand sentiment.
As a Machine learning engineer in SmartAd, one of your tasks is to design a reliable hypothesis testing algorithm for the BIO service and to determine whether a recent advertising campaign resulted in a significant lift in brand awareness.

## Team Members

`Janerose Njogu`
`Egide Kamuzinzi`
`Yonas Moges`
`Nahom Habtemichael`
