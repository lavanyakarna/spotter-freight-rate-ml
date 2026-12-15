# Spotter Freight Rate Prediction

**Assessment:** Spotter Machine Learning Engineer  
**Candidate:** Lavanya  
**Task:** Predict freight rates for future loads.

## Project overview

The labelled training data contains 48,000 loads from January to October 2025. The validation data contains 12,000 later loads from November and December 2025. Because validation is in the future, I used time-based tests rather than relying only on a random split.

## Main findings

- Distance is a major driver of freight rate. Rate per mile tends to be higher for shorter hauls.
- Equipment, weight and pickup/delivery geography also help explain rate differences.
- Some weights are negative, missing or capped. I used absolute weight, filled missing values using the training median, and kept indicators for weight-quality issues.
- `quote_signal` changes meaning across months: it tracks rate per mile in some months, moves in the opposite direction in others, and is noise in August and in the November–December validation period.
- `market_index` and date trends looked useful in some periods but made future-date validation less reliable.
- Eight cities in validation do not appear in training. City and lane target encodings were therefore excluded.

## Data preparation

The training data contains 48,000 labelled loads. A small group of training labels was identified as inconsistent with the quote relationship observed in the relevant training month and excluded from model fitting. August was handled separately because `quote_signal` is noise in that month.

`quote_signal` is used only for this training-label cleaning step. It is not used as a prediction feature. Validation labels are not used.

For weight, the pipeline uses absolute weight, fills missing values with the training median, and retains missing, negative and capped-weight indicators.

## Model

The final model combines LightGBM and Ridge regression:

- 70% LightGBM
- 30% Ridge regression
- Both predict log(rate per mile); predictions are converted back to a rate using load distance.

The final features include distance and distance-derived measures, weight, equipment, pickup and delivery coordinates, geographic combinations, and day of week.

The model excludes `quote_signal`, `market_index`, long-term date trend, annual seasonality, and city/lane target encodings. These features were tested and did not generalize as well in future-date or held-out-city validation.

## Validation approach and results

I used time-based validation because the assessment requires predictions for later dates.

- **Future-date test:** trained on earlier months and tested on September–October. Final ensemble MAPE was **1.79% on the cleaned subset** and **4.30% on all test rows**.
- **August noise-regime check:** MAPE was **1.71% on the cleaned subset** and **4.17% on all rows**.
- **Held-out-city check:** MAPE was **2.86% on the cleaned subset** and **5.28% on all rows**.

“Cleaned subset” excludes inconsistent-rate rows identified for evaluation; “all rows” includes them.

## December prediction

The December chart uses the supplied Lexington-to-Fort-Wayne inputs: 360 miles, Dry Van, 32,000 lb, for December 1–31, 2025. The model predicts an average rate of about **$828**, with predictions ranging from about **$818 to $837**.

## Repository files

- `src/features.py` — feature engineering and final feature list
- `src/train.py` — training, validation predictions and December predictions
- `src/score.py` — creates the December prediction chart
- `requirements.txt` — Python dependencies
- `data/` — assessment input CSV files, if included in this repository
- `validation_predictions.csv` — validation predictions with `load_id,predicted_rate`
- `outputs/december_predictions.csv` — December predictions
- `figures/december_chart.png` — December prediction chart

The report and validation prediction CSV are also submitted through Spotter’s assessment form.

## How to run

Use Python 3.10 or later. Place the supplied training, validation and December input CSV files in the `data/` folder. From the repository root, install dependencies:

    pip install -r requirements.txt

Run the training and prediction pipeline:

    python src/train.py --train data/train-test.csv --validation data/validation.csv --december data/december-chart-inputs.csv --out-predictions validation_predictions.csv --out-december outputs/december_predictions.csv

Create the December chart:

    python src/score.py --input outputs/december_predictions.csv --output figures/december_chart.png
