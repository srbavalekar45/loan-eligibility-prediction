# Loan Eligibility Prediction

Predicts whether a loan application will be approved, using applicant features. Real-world use: first-level credit screening at a bank or NBFC.

## Result in one line
Credit history does almost all the work. **Neither model beats the one-line rule "approve unless credit history is bad"** on accuracy.

| Test set (123 applicants) | Accuracy | Precision | Recall | ROC-AUC | False approvals | False rejections |
|---|---|---|---|---|---|---|
| Approve everyone | 69.1% | 69.1% | 100% | - | 38 | 0 |
| Credit-history rule | 85.4% | 83.2% | 98.8% | - | 17 | 1 |
| Logistic Regression | 85.4% | 83.2% | 98.8% | 0.859 | 17 | 1 |
| Decision Tree | 82.9% | 86.4% | 89.4% | 0.842 | 12 | 9 |

5-fold cross-validation on the 491 training rows gives a more cautious picture: Logistic Regression 79.6% accuracy (std 4.6 points), Decision Tree 75.8%, the rule 79.8%. ROC-AUC there is about 0.72, so the test split is a favourable one.

## Background
A lender screens on two questions:
- **Willingness to repay:** past repayment record (here `Credit_History`).
- **Ability to repay:** how much of income the instalment takes. Indian lenders call this FOIR (fixed obligation to income ratio).

Example (applicant LP001003): income 4,583 + 1,508 = 6,091 a month. Loan 128 thousand over 360 months gives a principal-only EMI of 128,000 / 360 = 356, or 5.8% of income. Real EMIs include interest and would be higher.

## Data
614 applications, 12 features plus `Loan_Status` (69% approved). It is the widely used loan prediction practice dataset (commonly credited to Analytics Vidhya), taken from the public GitHub mirror `shrikant-temburwar/Loan-Prediction-Dataset`.

## Approach
1. **Cleaning:** up to 8% missing per column. Median (numbers) or most frequent value (categories), learned from training rows only. Missing credit history is kept as its own category.
2. **Features:** total income, EMI, EMI-to-income, income after EMI, log income and log loan amount.
3. **Models:** Logistic Regression and Decision Tree, tuned by cross-validation on an 80/20 stratified split.
4. **Evaluation:** compared against two benchmarks, with false approvals and false rejections counted separately.

## Insights
- Approval rate is 80% with good credit history and 8% with bad. In the logistic model, good history multiplies the odds of approval about 29 times compared with bad.
- Semiurban applicants are approved more often (77%) than urban (66%) or rural (61%).
- Income and loan size add little. This suggests the data lacks what would separate applicants with good history, such as existing EMIs, bureau score, job stability and collateral value.
- The tree avoids 5 more bad approvals than the rule but rejects 8 more good applicants. If a bad approval costs 3 times a lost good customer, its cost is 3x12+9 = 45 against 3x17+1 = 52. With only 123 test cases this is too small a gap to rely on.
- Changing the logistic model's cut-off barely changes cross-validated cost (282 to 289 at 3:1), so no cut-off is clearly better.

## Recommendations
1. Use credit history as the first screen: send bad-history cases to rejection or manual review.
2. Do not auto-approve the rest. 17 of the 101 test applicants who passed the rule were rejected by the lender.
3. Collect bureau score, existing obligations, employment tenure and property value before building a richer model.
4. Remove `Gender` and `Married` from a live model, on fairness grounds. Cross-validated accuracy is unchanged without them (79.6%).

## Limitations
- The target is the lender's past **approval decision**, not loan default. The model imitates past decisions, including any bias, and cannot measure credit risk.
- Small sample, no dates, and only approval or rejection labels.
- Currency and units are not documented; income is read as monthly and loan amount as thousands.

## Run it
```
pip install -r requirements.txt
jupyter notebook loan_eligibility.ipynb
```

## Screenshots
![Approval rates](screenshots/1_approval_rates.png)
![Model evaluation](screenshots/2_model_evaluation.png)
![Coefficients](screenshots/3_coefficients.png)
![Decision tree](screenshots/4_decision_tree.png)
