# Machine Learning for GenAI Developers

## Revision Notes: Lessons 3--6

These notes recap model training and evaluation, overfitting and
underfitting, the bias--variance tradeoff, and feature scaling.

------------------------------------------------------------------------

# Lesson 3: Training and Evaluating a Classification Model

## 1. The ML workflow

``` text
Load dataset
  → Separate features (X) and labels (y)
  → Split into training and testing sets
  → Convert text into numerical features
  → Train with fit()
  → Predict with predict()
  → Evaluate predictions
```

In our spam classifier:

``` python
X = df["message"]  # Input email text
y = df["label"]    # Target: spam or not_spam
```

-   **Features (X):** Inputs used to make predictions.
-   **Labels (y):** Correct target outputs in supervised learning.

## 2. Train-test split

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

-   `test_size=0.2`: 20% test data, 80% training data.
-   `random_state=42`: Reproducible split.
-   `stratify=y`: Helps preserve class proportions.
-   The function returns four values, assigned positionally through
    tuple unpacking.

## 3. fit_transform() vs transform()

``` python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
```

-   `fit()` learns information from data. CountVectorizer learns the
    vocabulary.
-   `transform()` applies what was learned to new data.
-   `fit_transform()` performs both operations.

**Rule:** Fit preprocessing tools on training data only. Use the fitted
tool to transform test and future data. Fitting on test data risks data
leakage.

  Dataset               Operation
  --------------------- -------------------
  Training              `fit_transform()`
  Testing               `transform()`
  New real-world data   `transform()`

## 4. Train and predict

``` python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
```

-   `model.fit(X, y)` learns patterns and relationships between features
    and labels.
-   `model.predict(X)` returns predicted outputs.
-   `y_test` contains actual test labels.
-   `y_pred` contains predicted labels.

Logistic Regression is commonly used for classification despite
"regression" in its name.

## 5. Accuracy and confusion matrix

\[ Accuracy = `\frac{Correct\ Predictions}{Total\ Predictions}`{=tex} \]

Accuracy is the fraction of predictions that are correct. It can be
misleading on imbalanced datasets. For example, if 95% of emails are
legitimate, a model that always predicts "not spam" can get 95% accuracy
while detecting no spam.

For spam as the positive class:

                           Predicted spam    Predicted not_spam
  ----------------- --------------------- ---------------------
  Actual spam          True Positive (TP)   False Negative (FN)
  Actual not_spam     False Positive (FP)    True Negative (TN)

-   **TP:** Spam correctly identified as spam.
-   **TN:** Legitimate email correctly identified as legitimate.
-   **FP:** Legitimate email incorrectly marked as spam.
-   **FN:** Spam incorrectly marked as legitimate.

Example: TP=40, FN=10, FP=5, TN=45. Incorrect predictions = FP + FN =
15.

## 6. Precision, recall and F1-score

\[ Precision = `\frac{TP}{TP + FP}`{=tex} \]

Precision asks: Of everything predicted as spam, how much was actually
spam? Higher precision means fewer false positives.

\[ Recall = `\frac{TP}{TP + FN}`{=tex} \]

Recall asks: Of all actual spam emails, how many did the model find?
Higher recall means fewer false negatives.

\[ F1 = 2
`\times `{=tex}`\frac{Precision \times Recall}{Precision + Recall}`{=tex}
\]

F1-score is the harmonic mean of precision and recall.

``` python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label="spam"))
print("Recall:", recall_score(y_test, y_pred, pos_label="spam"))
print("F1:", f1_score(y_test, y_pred, pos_label="spam"))
print(confusion_matrix(y_test, y_pred))
```

`pos_label="spam"` tells binary metrics which class is positive.

**Small-dataset warning:** Our practice dataset has only 10 examples, so
a two-example test set is not enough to estimate real-world performance
reliably. A 100% score on it does not prove the model is
production-ready.

## 7. GenAI/RAG connection

Retrieval precision = fraction of retrieved chunks that are relevant.

Retrieval recall = fraction of all relevant chunks that the retriever
successfully retrieves.

A retriever often aims for good recall so it does not miss useful
evidence. A reranker can improve the ordering and relevance of the top
results.

------------------------------------------------------------------------

# Lesson 4: Overfitting and Underfitting

## 1. Overfitting

Overfitting happens when a model learns training examples too
specifically, including noise or accidental details, and performs poorly
on unseen data.

-   Training performance: often very good.
-   Testing performance: substantially worse.
-   Common cause: unnecessary complexity or training too specifically
    for limited data.

Example: A spam classifier memorizes the exact training emails but fails
on new messages with different wording.

## 2. Underfitting

Underfitting happens when a model is too simple or insufficiently
trained to capture important patterns.

-   Training performance: poor.
-   Testing performance: poor.
-   Possible causes: model too simple, weak features, or insufficient
    training.

Example: A classifier predicts every email as `not_spam` and fails to
learn spam patterns.

## 3. Generalization

Generalization is the ability to perform well on new, unseen examples.

Illustrative scores:

  Behaviour        Training score   Testing score
  -------------- ---------------- ---------------
  Overfitting                 99%             55%
  Underfitting                55%             50%
  Good fit                    92%             89%

These are examples, not measurements from our small spam dataset.

## 4. How to address the problems

To reduce overfitting: - Collect more representative data. - Use
regularization. - Reduce unnecessary model complexity. - Use
cross-validation. - Use early stopping where appropriate. - Avoid data
leakage.

To address underfitting: - Use a sufficiently expressive model. - Add
informative features. - Reduce excessive regularization. - Check data
quality and training setup.

## 5. GenAI connection

During LLM fine-tuning, a model may perform very well on training
examples but poorly on new prompts. That can indicate overfitting.
Diverse examples, validation, appropriate training duration and
regularization can help.

------------------------------------------------------------------------

# Lesson 5: Bias--Variance Tradeoff

## 1. Bias

Bias is error caused by overly simple assumptions.

High bias often means: - The model is too simple. - It misses important
patterns. - Training error is high. - Testing error is also often
high. - It commonly leads to underfitting.

## 2. Variance

Variance describes how sensitive a model's learned behaviour is to
changes in its training data.

High variance often means: - The model is too sensitive to training
examples. - It may learn noise or accidental patterns. - Training error
is low. - Testing error is much higher. - It commonly leads to
overfitting.

## 3. Comparison

                   High bias      High variance
  ---------------- -------------- --------------------------------
  Behaviour        Too simple     Too sensitive to training data
  Training error   Usually high   Usually low
  Testing error    Usually high   Often high
  Common issue     Underfitting   Overfitting

## 4. How to address them

To reduce high bias: - Use a more expressive model when justified. - Add
informative features. - Reduce excessive regularization.

To reduce high variance: - Gather more representative training data. -
Apply regularization. - Reduce unnecessary model complexity. - Use
cross-validation to assess stability.

Increasing model complexity can reduce bias but may increase variance.
The goal is to balance both for good generalization.

## 5. GenAI connection

When fine-tuning a language model, the goal is to learn useful task
patterns that transfer to new prompts. Memorizing training examples is
not the goal. Evaluate on held-out examples representative of real
usage.

------------------------------------------------------------------------

# Lesson 6: Feature Scaling, Normalization and Standardization

## 1. Why feature scaling?

Imagine a dataset with two numerical features:

  Person     Age   Annual income
  -------- ----- ---------------
  A           25          300000
  B           35          600000
  C           45          900000

Age ranges from 25 to 45, while income ranges from 300,000 to 900,000.
Algorithms based on distances or optimization can be affected by such
different scales. Scaling helps put numerical features on comparable
scales.

Algorithms that often benefit include: - K-Nearest Neighbours (KNN). -
K-Means clustering. - Support Vector Machines (SVM). - Logistic/linear
models with regularization or gradient-based optimization. - Neural
networks.

Decision Trees and Random Forests generally do not require feature
scaling.

## 2. Min-Max normalization

Min-Max scaling commonly maps values into the range 0 to 1.

\[ x' = `\frac{x - x_{min}}{x_{max} - x_{min}}`{=tex} \]

For values 10, 20 and 30, the scaled values are 0, 0.5 and 1.

``` python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

It is sensitive to extreme values because the minimum and maximum
determine the range.

## 3. Standardization (Z-score scaling)

Standardization transforms a feature to have mean near 0 and standard
deviation near 1.

\[ z = `\frac{x - \mu}{\sigma}`{=tex} \]

-   `x`: original value.
-   `mu`: feature mean.
-   `sigma`: feature standard deviation.

``` python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Standardization does not force values into the 0-to-1 range.

## 4. Compare the two

  -----------------------------------------------------------------------
  Min-Max normalization               Standardization
  ----------------------------------- -----------------------------------
  Commonly maps to 0--1               Centres around mean 0

  Uses minimum and maximum            Uses mean and standard deviation

  Sensitive to extreme min/max values Can also be affected by outliers

  Useful when a bounded range is      Common for many distance-based and
  desired                             optimization-based models
  -----------------------------------------------------------------------

"Normalization" can refer to different techniques in different contexts.
In these notes it means Min-Max scaling.

## 5. Prevent data leakage

Correct:

``` python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Incorrect:

``` python
# Do not fit the scaler on the test data
X_test_scaled = scaler.fit_transform(X_test)
```

Fit on training data only. Apply the learned mean and standard deviation
to test and future data. A Scikit-learn `Pipeline` can combine
preprocessing and a model to help maintain the correct process during
cross-validation.

## 6. Text and embeddings

-   CountVectorizer converts text into word-count features. It is not
    the same as feature scaling.
-   Embeddings are dense learned vectors. Depending on the model and
    similarity function, vectors may be normalized to unit length.
-   Do not automatically apply `StandardScaler` to embeddings. Follow
    the embedding model and vector-search setup.

------------------------------------------------------------------------

# Interview Q&A: Lessons 3--6

Try answering each question before reading its answer.

## Lesson 3: Training and evaluation

**Q1. What is the difference between features (X) and labels (y)?**

**Answer:** Features are input variables. Labels are the target outputs
a supervised model learns to predict.

**Q2. What does `model.fit(X_train, y_train)` do?**

**Answer:** It trains the model by learning patterns and relationships
between training features and labels.

**Q3. What does `model.predict(X_test)` return?**

**Answer:** Predicted outputs for the test features.

**Q4. Why use `fit_transform()` on training data and `transform()` on
test data?**

**Answer:** The preprocessing tool learns vocabulary or statistics from
training data. Test data must use those learned values without fitting
again. This prevents data leakage.

**Q5. What is a false positive in spam classification?**

**Answer:** A legitimate email incorrectly predicted as spam.

**Q6. What is a false negative in spam classification?**

**Answer:** A spam email incorrectly predicted as legitimate.

**Q7. Define precision.**

**Answer:** TP / (TP + FP). It measures how many predicted positive
examples are actually positive.

**Q8. Define recall.**

**Answer:** TP / (TP + FN). It measures how many actual positive
examples the model successfully finds.

**Q9. What is F1-score?**

**Answer:** The harmonic mean of precision and recall.

**Q10. Why can accuracy be misleading on imbalanced data?**

**Answer:** A model can predict only the majority class and still
achieve high accuracy while failing on the minority class.

**Q11. In RAG, what does retrieval precision measure?**

**Answer:** The fraction of retrieved chunks that are relevant.

**Q12. In RAG, what does retrieval recall measure?**

**Answer:** The fraction of all relevant chunks that the retriever
successfully retrieves.

## Lesson 4: Overfitting and underfitting

**Q13. What is overfitting?**

**Answer:** Learning training examples too specifically and performing
poorly on unseen data.

**Q14. What is underfitting?**

**Answer:** Failing to learn important patterns, resulting in poor
performance on training and test data.

**Q15. A model has 99% training accuracy and 55% test accuracy. What is
likely happening?**

**Answer:** Overfitting. The large performance gap suggests poor
generalization.

**Q16. A model performs poorly on both training and test data. What is
likely happening?**

**Answer:** Underfitting.

**Q17. Name three ways to reduce overfitting.**

**Answer:** Collect more representative data, use regularization, and
reduce unnecessary model complexity. Cross-validation and early stopping
can also help.

**Q18. What is generalization?**

**Answer:** The ability of a model to perform well on new, unseen data.

## Lesson 5: Bias and variance

**Q19. What is bias in machine learning?**

**Answer:** Error caused by overly simple assumptions. High bias often
leads to underfitting.

**Q20. What is variance?**

**Answer:** How sensitive a learned model is to changes in training
data. High variance often leads to overfitting.

**Q21. What is the relationship between high bias and underfitting?**

**Answer:** A high-bias model is often too simple to capture patterns,
so it underfits.

**Q22. What is the relationship between high variance and overfitting?**

**Answer:** A high-variance model is overly sensitive to training
examples and may memorize noise, so it overfits.

**Q23. Explain the bias--variance tradeoff.**

**Answer:** Increasing model complexity can reduce bias but may increase
variance. The goal is to balance both for good generalization.

## Lesson 6: Feature scaling

**Q24. What is feature scaling?**

**Answer:** Transforming numerical features to comparable scales so
different numeric ranges do not improperly influence scale-sensitive
algorithms.

**Q25. What is Min-Max normalization?**

**Answer:** A technique that commonly maps feature values into the
0-to-1 range using the minimum and maximum.

**Q26. What is standardization?**

**Answer:** Subtracting the feature mean and dividing by its standard
deviation, producing values with mean near 0 and standard deviation near
1.

**Q27. What is the main difference between normalization and
standardization?**

**Answer:** Min-Max normalization maps values to a chosen range,
commonly 0--1. Standardization centres values around 0 and scales by
standard deviation.

**Q28. Why fit a scaler only on training data?**

**Answer:** To prevent data leakage. The test set must not influence the
scaling statistics used during training.

**Q29. Name three algorithms that often benefit from feature scaling.**

**Answer:** KNN, K-Means and SVM. Neural networks and many regularized
or gradient-based models can also benefit.

**Q30. Do Decision Trees generally require feature scaling?**

**Answer:** No. Tree-based models generally split on feature thresholds
and are usually insensitive to feature scale.

**Q31. Should we automatically apply StandardScaler to every embedding
in a RAG system?**

**Answer:** No. Follow the embedding model and retrieval similarity
setup. Unit-length normalization may be appropriate in some systems, but
StandardScaler is not automatically required.

------------------------------------------------------------------------

# Quick Revision Checklist

-   [ ] Explain the ML training and testing workflow.
-   [ ] Explain features, labels, `fit()`, `predict()` and
    `train_test_split()`.
-   [ ] Explain why preprocessing is fitted only on training data.
-   [ ] Calculate accuracy, precision, recall and F1-score.
-   [ ] Explain TP, TN, FP and FN.
-   [ ] Explain overfitting, underfitting and generalization.
-   [ ] Explain high bias and high variance.
-   [ ] Explain the bias--variance tradeoff.
-   [ ] Differentiate Min-Max normalization and standardization.
-   [ ] Explain data leakage in feature scaling.
-   [ ] Connect retrieval precision and recall to RAG.

## Suggested practical exercise

Extend the spam-classification project to print the confusion matrix,
precision, recall and F1-score. Then create a small numerical dataset
and compare `MinMaxScaler` with `StandardScaler`.

Remember: our 10-row spam dataset is for learning code structure, not
for claiming production-level model performance.
