"""Train and tune the TF-IDF + one-vs-rest logistic regression model.

Fits the model on the GoEmotions (simplified) train split, tunes parameters
and thresholds on validation, and saves the model and train/validation
predictions to outputs/ so the other scripts can use them.
"""
