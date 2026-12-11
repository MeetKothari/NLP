# Feedback from presentation
- check class overlap (test on train data and look at the gold class for high loss cases)
- do fine-grained analysis on low prevalent classes
- try a transformer in addition to the original logistic regression model

## Follow-up

After the presentation, we ran a separate DistilBERT experiment and inspected high-loss training examples, gold-label co-occurrence, and rare-label validation results. See [the experiment README](transformer-expirement/README.md) for the results, output files, and limits. The transformer comparison is exploratory because the baseline test results were already known; gold-label overlap alone does not establish an annotation error or model confusion.

[Comparison issue #1](https://github.com/MeetKothari/NLP/issues/1) is closed and records the original baseline comparison. Its final comment predates this follow-up; the experiment README documents the later work.
