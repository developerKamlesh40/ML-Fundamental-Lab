# Machine Learning Fundamentals: Lesson 10

## Model Evaluation, Cross-Validation, and Hyperparameter Tuning

**Project:** Customer Churn Prediction System\
**Goal:** Revise Lesson 10 and identify the most important topics across
Lessons 1--10 for an applied GenAI Developer interview.

## 1. Learning objectives

By the end of this lesson, you should be able to: - Explain training,
validation, and test datasets. - Explain K-Fold and Stratified K-Fold
cross-validation. - Distinguish model parameters from hyperparameters. -
Explain GridSearchCV and RandomizedSearchCV. - Interpret accuracy,
precision, recall, F1-score, and a confusion matrix. - Connect ML
evaluation to RAG and GenAI evaluation.

## 2. Training, validation, and test datasets

A model must be evaluated on examples it did not learn from. Otherwise,
it may appear strong because it memorized patterns in its training data.

  Dataset      Purpose
  ------------ -------------------------------------------------
  Training     Used to learn model parameters
  Validation   Used to compare models and tune hyperparameters
  Test         Held back for the final performance estimate

A common setup is 70/15/15. Another is 80/20, with cross-validation
performed on the training portion.

**Important:** Do not repeatedly tune against the test set. That leaks
information from the test set into model development and makes the final
score less trustworthy.

## 3. Cross-validation

A single train-validation split can give a result that depends heavily
on which records were selected. Cross-validation evaluates a model over
multiple splits.

### K-Fold

1.  Divide the training data into K folds.
2.  Train on K-1 folds.
3.  Validate on the remaining fold.
4.  Repeat until every fold has been used for validation.
5.  Average the validation scores.

With 5-fold cross-validation, this process runs five times.

Benefits: - Makes better use of limited training data. - Gives a more
stable estimate than one split alone. - Helps compare models and
hyperparameter configurations.

### Stratified K-Fold

For classification, classes may be imbalanced. In our churn dataset,
approximately 70% of customers stayed and 30% churned.

Stratified K-Fold tries to preserve the class proportions in each fold.
It is often a good default for classification.

-   `KFold`: creates folds without explicitly preserving class
    proportions.
-   `StratifiedKFold`: preserves approximate class proportions.
-   The number of folds must be compatible with the number of examples
    in the smallest class. If a class has only four examples, five-fold
    stratification cannot put at least one example of that class in
    every fold.

## 4. Parameters vs. hyperparameters

**Parameters** are learned from the training data: - Logistic Regression
coefficients. - Decision Tree split thresholds. - Neural network
weights.

**Hyperparameters** are configuration choices that control the learning
process: - Regularization strength. - Maximum tree depth. - Number of
trees in a Random Forest. - Number of neighbors in KNN. - Learning rate
and batch size in neural-network training.

**Interview answer:** Parameters are learned by the model from data;
hyperparameters are selected by the practitioner or a search procedure
to control training.

## 5. Hyperparameter tuning

Hyperparameter tuning systematically tests configurations and selects
one using a validation metric.

### GridSearchCV

GridSearchCV evaluates every combination in a predefined grid using
cross-validation.

``` python
param_grid = {
    "classifier__alpha": [100, 10, 1, 0.1, 0.01],
    "classifier__class_weight": [None, "balanced"]
}
```

There are 5 × 2 = 10 combinations. With 5-fold cross-validation, this
can require 50 model fits.

The `classifier__` prefix refers to the `classifier` step in a
Scikit-learn Pipeline. The double underscore separates the step name
from its parameter.

``` python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)
search.fit(X_train, y_train)

best_model = search.best_estimator_
print(search.best_params_)
print(search.best_score_)
```

### RandomizedSearchCV

RandomizedSearchCV samples a specified number of combinations instead of
evaluating every combination.

  -----------------------------------------------------------------------
  GridSearchCV                        RandomizedSearchCV
  ----------------------------------- -----------------------------------
  Tests every combination in the grid Tests a selected number of sampled
                                      combinations

  Can be expensive for large grids    Often more efficient for broad
                                      search spaces

  Good for small, focused grids       Good for large search spaces or
                                      limited compute budgets
  -----------------------------------------------------------------------

## 6. Regularization: C and alpha

Regularization discourages overly complex models and can help reduce
overfitting.

In the conventional Scikit-learn Logistic Regression API: - Smaller `C`
means stronger regularization. - Larger `C` means weaker regularization.

Some newer Scikit-learn API versions expose `alpha` instead, with the
inverse relationship:

\[ `\alpha `{=tex}= `\frac{1}{C}`{=tex} \]

So: - Larger `alpha` means stronger regularization. - Smaller `alpha`
means weaker regularization.

Check the API for your installed Scikit-learn version. In this project
environment, the tuning script used `classifier__alpha`.

## 7. Evaluation metrics

For churn prediction, the positive class is the customer who churns
(`1`).

  -----------------------------------------------------------------------
  Metric                  Meaning                 Business interpretation
  ----------------------- ----------------------- -----------------------
  Accuracy                Fraction of all         Overall correctness
                          predictions that are    
                          correct                 

  Precision               Of predicted churners,  Avoid unnecessary
                          how many actually       retention offers
                          churn?                  

  Recall                  Of actual churners, how Find more at-risk
                          many did we detect?     customers

  F1-score                Harmonic mean of        Balance precision and
                          precision and recall    recall
  -----------------------------------------------------------------------

Formulas:

\[ Precision = `\frac{TP}{TP + FP}`{=tex} \]

\[ Recall = `\frac{TP}{TP + FN}`{=tex} \]

\[ F1 = 2
`\times `{=tex}`\frac{Precision \times Recall}{Precision + Recall}`{=tex}
\]

Confusion matrix terms: - **TP:** churner correctly predicted as
churn. - **TN:** non-churner correctly predicted as stay. - **FP:**
non-churner incorrectly predicted as churn. - **FN:** churner
incorrectly predicted as stay.

Accuracy can mislead on imbalanced data. If 90% of customers stay, a
model that always predicts "stay" gets 90% accuracy but detects zero
churners.

Business trade-off: - High recall finds more churners but can create
more false alarms. - High precision makes churn flags more trustworthy
but may miss some churners. - Choose based on the cost of missed
churners versus the cost of retention actions.

## 8. What we learned from the churn project

Our dataset has 500 **synthetic** customer records. It is useful for
learning the workflow, but it does not prove how the model will perform
on real telecom customers.

### Initial Logistic Regression

-   Accuracy: 0.74
-   Churn precision: approximately 0.71
-   Churn recall: approximately 0.17
-   Churn F1: approximately 0.28

Confusion matrix:

``` text
[[69,  2],
 [24,  5]]
```

The model detected 5 churners and missed 24. It had reasonable accuracy
but poor churn recall.

### Class-weight balancing

Using `class_weight="balanced"` increased the importance of the minority
churn class during training.

Balanced Logistic Regression results: - Accuracy: 0.68 - Churn
precision: approximately 0.46 - Churn recall: approximately 0.66 - Churn
F1: approximately 0.54

It detected more churners but produced more false positives.

### Tuned model

Selected configuration:

``` python
{
    "classifier__alpha": 10,
    "classifier__class_weight": "balanced"
}
```

Observed results: - Best cross-validation F1: approximately 0.504 - Test
accuracy: 0.67 - Churn precision: approximately 0.46 - Churn recall:
approximately 0.72 - Churn F1: 0.56

Confusion matrix:

``` text
[[46, 25],
 [ 8, 21]]
```

The model detected 21 of 29 churners and missed 8, but it incorrectly
flagged 25 customers who would stay.

**Takeaway:** Tuning improved churn recall and F1 compared with the
initial Logistic Regression model, at the cost of more false positives.
Model selection should reflect business costs, not just one score.

## 9. Avoiding data leakage with Pipelines

Scaling and encoding learn information from data. If they are fitted on
the full dataset before splitting or cross-validation, information from
validation/test folds can leak into training.

A Pipeline keeps preprocessing and model fitting together:

``` python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])
```

When the Pipeline is passed to cross-validation or GridSearchCV,
preprocessing is fitted separately inside each training fold.

**Interview point:** Fit transformations on training data only, then
apply the learned transformations to validation and test data. Pipelines
help enforce this correctly.

## 10. How Lesson 10 connects to GenAI

  -----------------------------------------------------------------------
  ML concept                          GenAI application
  ----------------------------------- -----------------------------------
  Train/validation/test split         Separate data for fine-tuning,
                                      validation, and final evaluation

  Cross-validation                    Compare configurations when the
                                      dataset is small, where appropriate

  Precision and recall                Evaluate retrieval quality in RAG

  F1-score                            Balance retrieval precision and
                                      recall

  Hyperparameter tuning               Tune chunk size, overlap, top-k,
                                      thresholds, and model settings

  Data leakage                        Prevent evaluation examples or
                                      answers leaking into training or
                                      prompt context

  Confusion matrix                    Evaluate classifiers such as intent
                                      or safety classifiers
  -----------------------------------------------------------------------

RAG evaluation metrics include: - **Precision@k:** Of the top-k
retrieved chunks, how many are relevant? - **Recall@k:** Of all known
relevant chunks, how many appear in the top-k? - **MRR:** How highly
ranked is the first relevant result? - **Faithfulness:** Is the answer
supported by retrieved context? - **Answer relevance:** Does the answer
address the question?

A high retrieval score does not guarantee a correct final answer.
Evaluate retrieval and generation separately, and also evaluate the
complete RAG workflow end-to-end.

------------------------------------------------------------------------

# GenAI Interview Revision: Priorities Across Lessons 1--10

This is a practical study priority for applied GenAI Developer
interviews, not a guarantee of what a particular interviewer will ask.

## Priority 1: Must be confident

  ------------------------------------------------------------------------
  Lesson                  Topic                   What to explain
  ----------------------- ----------------------- ------------------------
  1                       AI, ML, Deep Learning,  Relationships,
                          GenAI                   differences, and
                                                  examples

  2                       Supervised,             What type of problem
                          unsupervised,           each solves
                          reinforcement learning  

  3                       Classification          Features, labels,
                          vs. regression          training, prediction,
                                                  use cases

  4                       Scikit-learn workflow   `fit`, `predict`,
                                                  `fit_transform`,
                                                  `transform`, train/test
                                                  split

  5                       Text vectorization      Vocabulary,
                                                  CountVectorizer, sparse
                                                  vectors, why text
                                                  becomes numeric

  6                       Classification metrics  Confusion matrix,
                                                  precision, recall, F1,
                                                  class imbalance

  7                       Overfitting and         Generalization,
                          underfitting            bias-variance intuition,
                                                  regularization

  8                       Feature scaling and     StandardScaler,
                          preprocessing           MinMaxScaler,
                                                  OneHotEncoder, leakage

  9                       ML algorithms           Logistic Regression,
                                                  Decision Tree, Random
                                                  Forest, KNN, K-Means,
                                                  PCA conceptually

  10                      Evaluation and tuning   Train/validation/test,
                                                  cross-validation,
                                                  hyperparameters,
                                                  GridSearchCV, metric
                                                  selection
  ------------------------------------------------------------------------

## Priority 2: Especially useful for applied GenAI

1.  **Text preprocessing and vectorization:** Explain why text needs
    numerical representations and how embeddings differ from count
    vectors.
2.  **Precision and recall:** Connect classification metrics to RAG
    retrieval quality using Precision@k and Recall@k.
3.  **Overfitting and generalization:** Explain why a model or
    fine-tuned LLM may perform well on training examples but poorly on
    unseen inputs.
4.  **Train/validation/test separation:** Explain how to evaluate
    without contaminating the test set.
5.  **Pipelines and data leakage:** Explain why preprocessing must be
    fitted only on training data.
6.  **Hyperparameter tuning:** Explain how to tune top-k, chunk size,
    overlap, retrieval thresholds, and generation settings through
    controlled experiments.
7.  **Class imbalance:** Explain why accuracy can be misleading and how
    precision/recall trade-offs affect business decisions.

## Priority 3: Understand conceptually; avoid spending too much time on derivations

-   Detailed mathematical derivations of Gini impurity and entropy.
-   Manually implementing every ML algorithm.
-   Deep mathematical derivations of PCA.
-   Exhaustive comparisons of every Scikit-learn estimator.
-   Memorizing every hyperparameter of every algorithm.

For an applied GenAI Developer role, focus on each technique's purpose,
trade-offs, and practical use.

## 10 interview questions to practise

Try answering each aloud in 60--90 seconds.

1.  What is the difference between AI, ML, Deep Learning, and Generative
    AI?
2.  What is the difference between supervised and unsupervised learning?
3.  What are features (`X`) and labels (`y`)?
4.  What is the difference between `fit()`, `transform()`, and
    `fit_transform()`?
5.  Why do we split data into training and testing sets?
6.  What is overfitting, and how can you reduce it?
7.  What is the difference between precision and recall? Give a business
    example.
8.  What is cross-validation, and why is Stratified K-Fold useful?
9.  What is the difference between a model parameter and a
    hyperparameter?
10. How would you evaluate a RAG system, and how are precision and
    recall useful for retrieval?

## Project explanation structure for interviews

Adapt this explanation to exactly what you implemented:

> I built a Customer Churn Prediction System using Python and
> Scikit-learn. I generated a structured dataset, separated features and
> labels, and created a preprocessing pipeline using StandardScaler for
> numerical features and OneHotEncoder for categorical features. I
> trained and compared Logistic Regression and Random Forest models. I
> evaluated them using a confusion matrix, precision, recall, F1-score,
> and accuracy. Since the churn class was less frequent and the initial
> model had low churn recall, I experimented with class weighting and
> hyperparameter tuning using cross-validation. I saved the best
> pipeline with Joblib and built prediction workflows for individual
> customers and CSV batches. I then began exposing the model through a
> FastAPI service.

Only say the API was completed after successfully running and testing
it.

## Final revision checklist

-   [ ] I can explain all four confusion-matrix outcomes.
-   [ ] I can explain why accuracy can be misleading.
-   [ ] I can distinguish precision from recall with a business example.
-   [ ] I can explain overfitting and underfitting.
-   [ ] I can explain why scaling and encoding are needed.
-   [ ] I can explain data leakage and how a Pipeline helps prevent it.
-   [ ] I can distinguish K-Fold from Stratified K-Fold.
-   [ ] I can distinguish parameters from hyperparameters.
-   [ ] I can explain GridSearchCV vs. RandomizedSearchCV.
-   [ ] I can connect ML evaluation concepts to RAG evaluation.
-   [ ] I can explain my churn project without presenting synthetic-data
    scores as real-world proof.

**Recommended interview strategy:** Be strongest in fundamentals,
metrics, preprocessing, overfitting, and evaluation. Connect those ideas
to embeddings, vector search, RAG retrieval, reranking, and end-to-end
answer evaluation.
