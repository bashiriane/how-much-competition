# How Much Competition Will I Face?

**Predicting how many people apply to a LinkedIn job posting, using only what a job seeker can see.**

Team project for BA810 Supervised Machine Learning, MS in Business Analytics, Boston University Questrom School of Business (Fall 2026).
Team A1-03: Eliza Bashirian, Fan-Yu Chiu, Ingrid Felix Goncalves, Aqsa Siddique.

## The question

You find a posting you like. Should you apply right away, or is it already crowded? We ask two questions about any live posting:

- **Regression:** how many people will apply? (target: log of applicants, because counts range from 1 to 967)
- **Classification:** will it be crowded? (8 or more applicants, the top quarter of postings)

The models only use what a job seeker can see: title and description, location and remote option, how you apply, the company, and how long the posting has been up. They never see views or applicant counts.

## Data

[LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) on Kaggle (CC BY-SA 4.0), scraped in April 2024. Of 123,849 postings, 23,320 (19%) have a recorded number of applicants, and those are the ones we model. We joined company size and followers, industries, 35 job functions and benefits, giving 62 features plus a TF-IDF text column.

The raw data is not included in this repository. Download it from Kaggle to rerun the notebook.

## Approach

- **Split by company, not by posting.** 20% of companies are held out as the test set, and all cross-validation uses 5 folds grouped by company, so the model is always scored on employers it has never seen.
- **One pipeline.** Imputation, scaling, one-hot encoding, TF-IDF and resampling all happen inside the folds.
- **Wide comparison.** Linear, ridge, lasso, polynomial, k-NN, Naive Bayes, SVM, trees, random forest, bagging, AdaBoost, gradient boosting, voting and stacking; four tuning methods (grid, random, halving, Bayesian); a cost-based decision threshold.

## Results

| Task | Best model | Test result (unseen companies) |
|---|---|---|
| How many will apply? | Stacking (gradient boosting + TF-IDF text model + random forest + ridge) | R² 0.398 on log(applicants); MAE 7.5 applicants vs. 9.4 for guessing the median |
| Will it be crowded? | Gradient boosting, threshold 0.24 | ROC-AUC 0.83 (95% CI 0.82–0.84); catches 80% of crowded postings |

Test scores match cross-validation closely, so the models hold up on new employers. The regression is good for ranking postings, not for exact counts.

## What goes with more competition

Holding everything else fixed (gradient boosting):

- Remote postings: **+87%** predicted applicants vs. on-site
- Applying through LinkedIn's full form: **+45%** vs. the company website (Easy Apply: +15%)
- Showing pay: only **+3%**
- Words that raise competition: *remote, data analyst, engineer, developer, SQL*. Words that lower it: *technician, electrical, construction, license, SAP*.

These are associations from a prediction model, not proven causes.

## Biggest challenge

Large employers post many near-identical jobs. With a random split, copies of the same job could land in both training and test data and make the model look better than it is. We split by company and measured the effect: a random split would have overstated R² by about 0.01 (0.375 vs. 0.364). Smaller than we feared, but the company split is what lets us say the scores apply to new employers.

## Limitations

Applicant counts exist for only 19% of postings, never zero, and only for the first days online; the data is a single two-week snapshot; for company-website postings, "applies" may count clicks. Full list in section A13 of the notebook.

## Files

| File | Contents |
|---|---|
| `How-Much-Competition-Notebook.ipynb` | Full notebook with outputs: data preparation, regression, classification, drivers, results, contribution statement and AI-use appendix |
| `How-Much-Competition-Slides.pdf` | Final presentation |

## My role (Eliza Bashirian)

Led data sourcing, cleaning, feature building and the company-based train/test split (Section A), assembled the team notebook and led its final review.

## Sources

- Koneru, A. et al. LinkedIn Job Postings (2023–2024), Kaggle, CC BY-SA 4.0
- Scraper code: [ArshKA/LinkedIn-Job-Scraper](https://github.com/ArshKA/LinkedIn-Job-Scraper)
- Sill, J., Takács, G., Mackey, L. and Lin, D. (2009). Feature-Weighted Linear Stacking. arXiv:0911.0460
- BA810 lectures and labs, Prof. N. Sahoo, Boston University, Fall 2026
