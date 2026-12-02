# Data Card: UCI Adult Census Income

## Source

UCI Machine Learning Repository, Adult dataset.
Extracted from the 1994 US Census database.

Original source:
https://archive.ics.uci.edu/dataset/2/adult

OpenML dataset 1590, version 2:
https://www.openml.org/d/1590

Actual ingestion source: Original UCI Adult files (OpenML fallback).

## License

The UCI repository lists the dataset under CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

## Size and Structure

- Original records: 48842
- Input features: 14
- Target: annual income above or at/below USD 50,000.
- Original columns including target: 15
- Training records before duplicate removal: 34189
- Training records after duplicate removal: 34174
- Test records: 14653

## Missing Values

Question marks and missing values are treated as unknown.
Imputation statistics are fitted exclusively on training data.

age                  0
workclass         2799
fnlwgt               0
education            0
education-num        0
marital-status       0
occupation        2809
relationship         0
race                 0
sex                  0
capital-gain         0
capital-loss         0
hours-per-week       0
native-country     857
income               0

## Known Biases

The dataset represents historical US census records.
It may reflect historical income inequality and demographic
imbalances. Race, sex, occupation and other features can
introduce discriminatory correlations. It is not representative
of current global income distributions.

## Privacy and Ethical Concerns

The dataset contains demographic and socioeconomic attributes.
Combinations of these attributes can create re-identification
risks. Predictions should not be used as the sole basis for
employment, lending or other consequential decisions.

## Label Quality

Conflicting duplicate-feature groups: 5.

Records belonging to conflicting groups: 10.

A reproducible 50-row sample is provided for manual review.
Automated checks do not replace human label-quality inspection.

## Reproducibility

Seed: 42.

Processed dataset SHA256:

fb508f1519f6cabcb9d9b45155220ac48db3b541037911873c83db5443843548

Configuration: config.yaml.
