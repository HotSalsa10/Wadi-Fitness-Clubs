# Wadi Fitness Clubs

Machine learning capstone project developed as part of the Advanced Machine Learning Methods training program at SDAIA Academy.

The gym can call only 20% of the members whose membership is ending. This project chooses which ones to call.

- SDAIA Academy: https://github.com/SDAIAAcademy
- Course resources: https://github.com/SDAIAAcademy/ae-201

Everything is in [`wadi_capstone.ipynb`](wadi_capstone.ipynb).

| Final test, March to June 2026 | Result |
|---|---|
| ROC AUC | 0.771 |
| Average precision | 0.572 |
| Saving, calling the top 20% with the model | SAR 33,400 |
| Saving, calling the 20% with the fewest visits | SAR 26,050 |

## 1. Framing

- **Decision:** the retention team chooses who gets a call with an offer before the membership ends. It can call 20% of them.
- **Target, unit, moment:** the target is `lapsed`. One row is one membership that is ending. The prediction is made before it ends.
- **Population:** all 12,000 rows, from 2,936 members, January 2025 to June 2026. No rows were removed.
- **Costs:** a call costs SAR 25 and works 1 time in 4, and a lost member costs SAR 600. A call is worth it when the risk is above 25 / (0.25 x 600) = 0.167. The numbers are from the capstone guide.
- **Columns left out, and why:** `exit_survey_score` and `member_lapse_rate` are leaks (section 4). `row_id` and `member_id` only identify the row and the member.

## 2. Baseline

Validation rows, November 2025 to February 2026.

| Baseline | Ranking score (average precision, 4 folds) | Decision score |
|---|---|---|
| Call nobody | 0.224, the base rate | SAR 0 |
| Call the 20% with the fewest visits in the last 30 days | 0.392 | SAR 26,475 |

If a model says everybody renews it is right 75% of the time on these rows, but it finds nobody who left.

I also tried calling the newest members first, because I thought old members are more loyal. It saved SAR 14,625, so visits is the better rule.

## 3. Pipeline and validation

- **Preparation:** missing ages are filled with the median, numbers are scaled and categories are one-hot encoded. It is all in one scikit-learn pipeline with the model.
- **Leakage test:** I put wrong values in 1,000 validation rows and the predictions for the other rows did not change (largest change 0.0).
- **Validation scheme:** by time, because the gym will use the model on future months. Training is January to October 2025 and validation is November 2025 to February 2026. The models were also compared on 4 time folds.
- **Test block:** March to June 2026, 2,533 rows, opened once on 30 December 2026.

## 4. Leakage audit

Scores are ROC AUC on the validation rows, with logistic regression.

| Leak | How it was found | Score before | Score after |
|---|---|---|---|
| `exit_survey_score` | It is 0 for everyone who stayed, so it is filled only after a member leaves | 1.000 | 0.920 |
| `member_lapse_rate` | It is the average of `lapsed` for each member, so the answer is inside it | 0.920 | 0.792 |

## 5. Models

Average precision on 4 time folds.

| Model | Mean over folds | Spread over folds |
|---|---|---|
| Visits rule | 0.392 | 0.041 |
| Logistic regression | 0.537 | 0.026 |
| Gradient boosting | 0.483 | 0.039 |

Logistic regression was the best and the most stable, so I used it.

## 6. Metrics and threshold

![Precision-recall curve](results/precision_recall.png)

![Calibration curve](results/calibration.png)

| Threshold | Called | Precision | Recall | Saving |
|---|---|---|---|---|
| 0.17 | 46.4% | 0.422 | 0.780 | SAR 49,250 |
| 0.25 | 31.3% | 0.495 | 0.618 | SAR 42,775 |
| 0.35 | 19.6% | 0.573 | 0.447 | SAR 33,075 |
| 0.45 | 11.2% | 0.669 | 0.299 | SAR 23,425 |

I chose 0.35. A lower threshold saves more, but the team cannot make that many calls.

## 7. Errors by slice

| Plan | Members | Left | Missed | Called by mistake | Recall | ROC AUC |
|---|---|---|---|---|---|---|
| Annual | 716 | 156 | 87 | 73 | 0.442 | 0.791 |
| Monthly | 686 | 182 | 146 | 10 | 0.198 | 0.813 |
| Quarterly | 715 | 149 | 88 | 35 | 0.409 | 0.814 |
| Student | 660 | 209 | 64 | 114 | 0.694 | 0.797 |

**Worst slice:** monthly, recall 0.198, 95% interval 0.146 to 0.262. About 13% of monthly members left before November and about 27% after, and the model was trained on the months before.

**Change tested:** train on two more months, November and December.

**Effect on every slice**, checked on January and February:

| Plan | Recall before | Recall after |
|---|---|---|
| Annual | 41.6% | 42.9% |
| Monthly | 22.0% | 30.0% |
| Quarterly | 33.3% | 36.0% |
| Student | 73.9% | 73.9% |

It helped the monthly plan but did not fix it. I think the model should be trained again every month.

## 8. Comparison

Paired bootstrap, 500 samples of the same validation rows. The minimum effect is SAR 2 for each member, the value used in class, which is SAR 5,554 here.

| Comparison | Difference in saving | 95% interval | Verdict |
|---|---|---|---|
| Logistic regression minus visits rule | +7,650 | 4,650 to 11,186 | Better than the rule, but undecided against the minimum |
| Gradient boosting minus logistic regression | -2,550 | -4,729 to -450 | Keep logistic regression |

## 9. Who is harmed, and limits

- **A missed case harms:** the gym, because it loses a chance to keep the member, and the member, who does not get the offer.
- **A false alarm harms:** the gym pays SAR 25 for nothing and the member may be annoyed. I think the gym should not refuse a renewal or raise a price because of the score.
- **This validation does not show:** that the calls really work. The 1 in 4 success rate was given and I did not measure it. The data is synthetic.
- The 0.35 threshold called 23.5% of the members in the test months, more than the team can do, because more people left. In real use the gym should start from the top of the list and stop at 20%.
- The 20% limit was applied on the whole period and not on each month. The bootstrap treats rows of the same member as separate, so the real interval may be wider.

## 10. Reproduce

You need [uv](https://docs.astral.sh/uv/). The data is already in `data/`. It is the file the guide calls `wadi_renewals.csv`.

```
git clone https://github.com/HotSalsa10/Wadi-Fitness-Clubs.git
cd Wadi-Fitness-Clubs
uv sync --locked
uv run jupyter nbconvert --to notebook --execute --inplace wadi_capstone.ipynb
```

Python 3.13, scikit-learn 1.10.0 and pandas 3.1.2. All versions are in `uv.lock` and the seeds are fixed in the notebook.
