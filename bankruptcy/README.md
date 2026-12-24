# Bankruptcy alerts with unequal error costs

When a missed failure costs five times a false alarm, the decision threshold for a calibrated probability is 1/6. The best empirical cutoff can differ when probabilities are poorly calibrated.

Run `python demo.py` for a synthetic, imbalanced example. It compares 0.5 and 1/6 on the same held-out observations and prints false positives, false negatives and total cost. The model families are logistic regression, random forests and histogram gradient boosting.

[Pipeline construction](bankruptcy_modeling.py) removes identifiers, supports optional financial ratios and fits preprocessing inside each training split. The demo uses raw features. Engineered ratios require the original financial column definitions. Real financial records and labels are excluded.
