# Machine Learning for GenAI Developers

## Revision Notes: Lessons 7--9

**Coverage:** Algorithm families, Decision Trees, Random Forest, KNN,
K-Means clustering, PCA, practical workflows, and interview Q&A.

------------------------------------------------------------------------

# Lesson 7: ML Algorithm Families

## 1. Supervised vs. unsupervised learning

**Supervised learning** uses labelled examples: input features `X` and
known target `y`. - Classification predicts categories: Spam/Not Spam,
Fraud/Not Fraud. - Regression predicts continuous values: house price,
salary, demand.

**Unsupervised learning** receives data without predefined target labels
and discovers structure. - Clustering: K-Means, DBSCAN, hierarchical
clustering. - Dimensionality reduction: PCA.

## 2. Linear Regression

Used to predict a continuous numerical value, such as salary from years
of experience.

Simple linear equation:

\[ y = mx + c \]

-   `y`: predicted value
-   `x`: input feature
-   `m`: slope/coefficient
-   `c`: intercept

**Interview definition:** Linear Regression is a supervised algorithm
that predicts continuous numerical values by learning a relationship
between input features and a target.

## 3. Logistic Regression

Despite its name, Logistic Regression is commonly used for
classification, especially binary classification.

Examples: Spam/Not Spam, Fraud/Not Fraud.

It applies the sigmoid function to estimate a probability between 0 and
1:

\[ `\sigma`{=tex}(z) = `\frac{1}{1 + e^{-z}}`{=tex} \]

A threshold (often 0.5 by default) converts the probability into a
class. The threshold can be adjusted.

**Interview definition:** Logistic Regression is a supervised
classification algorithm that estimates class probabilities using the
logistic/sigmoid function.

``` python
probability = 0.92
if probability >= 0.5:
    print("Spam")
else:
    print("Not Spam")
```

The probability is an estimate, not a guarantee.

## 4. Decision Tree

A Decision Tree predicts by applying a sequence of feature-based
questions.

Terms: - **Root node:** Starting node of the tree. - **Decision/internal
node:** Tests a feature condition. - **Branch:** Outcome of a
decision. - **Leaf node:** Final prediction. - **Split:** Dividing data
into groups using a condition.

Common classification split criteria: - **Gini impurity** -
**Entropy** - **Information gain**

These criteria help select splits that make child groups more
homogeneous (pure).

**Interview definition:** A Decision Tree is a supervised algorithm that
makes predictions using a tree-like sequence of feature-based decisions.

It can be used for classification and regression.

## 5. Random Forest

Random Forest is an **ensemble learning** algorithm that combines
multiple Decision Trees.

Two sources of diversity: 1. **Bootstrap sampling:** Each tree is
trained on a bootstrap sample of training records, usually sampled with
replacement. 2. **Random feature selection:** At each split, a random
subset of features is considered.

Predictions: - Classification: majority vote. - Regression: average of
tree predictions.

**Interview definition:** Random Forest is an ensemble algorithm that
combines multiple randomized Decision Trees to improve predictive
performance and often reduce variance compared with a single tree.

It does not guarantee that overfitting is eliminated.

``` python
RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
```

-   `n_estimators=100`: build 100 trees.
-   `random_state=42`: make the randomized process reproducible.

## 6. K-Nearest Neighbors (KNN)

KNN predicts using nearby training examples.

For classification: 1. Choose K, the number of neighbors. 2. Calculate
distances from the new point to training points. 3. Find the K nearest
points. 4. Predict using majority voting.

Example: If K=5 and four neighbors are Spam while one is Not Spam,
predict Spam.

A common distance measure is Euclidean distance:

\[ d(x,y) = `\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}`{=tex} \]

KNN can also perform regression, commonly by averaging nearby target
values.

**Interview definition:** KNN is a supervised, instance-based algorithm
that predicts a sample's class or value using its nearest training
examples.

### Why scaling matters for KNN

KNN uses distances. A feature with a much larger numerical range can
dominate distance calculations. StandardScaler or MinMaxScaler is
commonly applied.

Fit the scaler on training data only, then transform training, test, and
future data with that same fitted scaler.

## 7. Algorithm comparison

  --------------------------------------------------------------------------------------
  Algorithm         Learning type     Main purpose                Scaling usually
                                                                  needed?
  ----------------- ----------------- --------------------------- ----------------------
  Linear Regression Supervised        Numerical prediction        Often useful,
                                                                  depending on
                                                                  model/regularization

  Logistic          Supervised        Classification              Often useful
  Regression                                                      

  Decision Tree     Supervised        Classification/regression   Generally no

  Random Forest     Supervised        Classification/regression   Generally no

  KNN               Supervised        Classification/regression   Yes, usually

  K-Means           Unsupervised      Clustering                  Yes, usually
  --------------------------------------------------------------------------------------

## 8. Practical: compare classifiers on spam data

File: `src/algorithm_comparison.py`

Workflow: 1. Load `data/spam.csv`. 2. Separate message features `X` and
labels `y`. 3. Split into train and test sets. 4. Fit `CountVectorizer`
on training text and transform test text. 5. Train Logistic Regression,
Decision Tree, and Random Forest. 6. Compare accuracy, precision,
recall, F1-score, and confusion matrix.

Core pattern:

``` python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
```

Observed on the lesson's 10-row dataset: - All three models predicted
both test records correctly. - Accuracy, precision, recall, and F1-score
were 1.0. - With confusion-matrix labels `["spam", "not_spam"]`, the
matrix was:

``` text
[[1 0]
 [0 1]]
```

**Caution:** There were only two test records. This does not prove that
the models are equally good or 100% reliable. A larger, representative
dataset is needed.

------------------------------------------------------------------------

# Lesson 8: Decision Trees, Random Forest, and KNN in Practice

## 1. Gini impurity

Gini impurity measures how mixed the classes are in a node.

\[ Gini = 1 - `\sum`{=tex}\_{i=1}\^{C} p_i\^2 \]

-   `C`: number of classes
-   `p_i`: fraction of records belonging to class `i`

A node containing only one class has Gini impurity 0. A more mixed node
has a higher value.

## 2. Entropy and information gain

Entropy also measures class mixture:

\[ Entropy = -`\sum`{=tex}\_{i=1}\^{C}p_i`\log`{=tex}\_2(p_i) \]

Information gain measures the reduction in entropy after a split. Tree
algorithms use their selected criterion to evaluate candidate splits.

## 3. Why Random Forest can generalize better

A single deep Decision Tree can learn noise and specific details in
training data. Random Forest combines diverse trees trained using
randomized samples and feature selection. Aggregation can reduce
variance, but does not guarantee elimination of overfitting.

Trade-offs: - More computation and memory than one tree. - Often less
interpretable than a small tree. - Adding more trees does not always
improve results.

## 4. KNN details

KNN is often called a **lazy** or **instance-based** learning
algorithm: - It stores training examples. - It uses them when a
prediction is requested. - It can be sensitive to noise when K is too
small. - A very large K can smooth away local patterns. - Scaling is
important because it uses distances. - Prediction can be expensive on
large datasets.

## 5. Practical: customer classification

File: `src/customer_classification.py`

Features: - Age - Annual Income (in thousands)

Target: - `0`: Not Purchased - `1`: Purchased

The experiment trained: - `DecisionTreeClassifier` -
`RandomForestClassifier` - `KNeighborsClassifier(n_neighbors=3)`

For KNN, StandardScaler was used:

``` python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

KNN was trained and tested using scaled features. Decision Tree and
Random Forest used the original numerical features.

Observed on the 12-row teaching dataset: - Test set contained three
records. - All three models predicted `[0, 1, 1]`, matching actual
labels. - Each reported accuracy of 1.0.

Three test records are far too few to draw reliable performance
conclusions.

### Compare KNN with and without scaling

``` python
knn_raw = KNeighborsClassifier(n_neighbors=3)
knn_scaled = KNeighborsClassifier(n_neighbors=3)

knn_raw.fit(X_train, y_train)
knn_scaled.fit(X_train_scaled, y_train)

raw_predictions = knn_raw.predict(X_test)
scaled_predictions = knn_scaled.predict(X_test_scaled)
```

Scaling changes distance calculations. Predictions may or may not change
on a particular dataset.

------------------------------------------------------------------------

# Lesson 9: K-Means Clustering and PCA

## Part A: K-Means Clustering

## 1. What is clustering?

Clustering is an unsupervised learning task. It groups data points based
on similarity without being given target labels.

Example: An e-commerce company has customer age, income, and spending
score but no customer-segment labels. Clustering can discover groups.

After clustering, a person interprets the groups. K-Means does not
inherently know that a cluster means "high-value customers."

**Interview definition:** K-Means is an unsupervised clustering
algorithm that partitions data into K clusters by assigning points to
nearby centroids and updating the centroids to reduce within-cluster
squared distances.

## 2. How K-Means works

1.  Choose the number of clusters, K.
2.  Initialize K centroids.
3.  Assign each point to its nearest centroid.
4.  Recalculate each centroid as the mean of its assigned points.
5.  Repeat assignment and centroid updates until convergence or a
    stopping condition is reached.

Terms: - **K:** Number of requested clusters. - **Centroid:** Mean
position of points assigned to a cluster. - **Inertia:** Sum of squared
distances from each point to its assigned centroid. - **Cluster
assignment:** The identifier assigned to each record.

Cluster IDs such as 0, 1, and 2 are arbitrary. They have no built-in
meaning and may change across runs or initializations.

## 3. Why scale data before K-Means?

K-Means commonly uses Euclidean distance. A feature with a much larger
numerical range can dominate the distance calculation.

Standardization:

\[ z = `\frac{x-\mu}{\sigma}`{=tex} \]

Fit the scaler on the data used to fit the clustering model, then use
the same scaler for new points.

## 4. Practical: customer clustering

File: `src/kmeans_clustering.py`

Features: - Age - Annual Income (in thousands) - Spending Score (1--100)

Core implementation:

``` python
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_data)
```

-   `n_clusters=3`: request three clusters.
-   `random_state=42`: make initialization reproducible.
-   `n_init=10`: try multiple centroid initializations and retain the
    best result according to inertia.
-   `fit_predict()`: fit the model and return cluster assignments.

### Convert cluster centers to original units

``` python
centers = scaler.inverse_transform(kmeans.cluster_centers_)
```

The model's centers are in standardized feature space.
`inverse_transform()` expresses them in original age, income, and
spending-score units.

### Predict a new customer's cluster

``` python
new_customer = np.array([[27, 32, 28]])
new_customer_scaled = scaler.transform(new_customer)
prediction = kmeans.predict(new_customer_scaled)
```

Use the already-fitted scaler. Do not fit a new scaler on the new
customer.

### Results from the 12-customer example

  -------------------------------------------------------------------------------
  Cluster      Customers     Mean age  Mean income         Mean Interpretation
  ID                                                   spending 
                                                          score 
  --------- ------------ ------------ ------------ ------------ -----------------
  0                    6        36.17        60.50        60.00 Middle-range
                                                                group

  1                    3        47.67        90.00        91.00 Higher-income,
                                                                higher-spending
                                                                group

  2                    3        25.00        27.67        25.00 Lower-income,
                                                                lower-spending
                                                                group
  -------------------------------------------------------------------------------

The new customer `[27, 32, 28]` was assigned to Cluster 2.

These are interpretations of this small demonstration dataset, not
universal customer categories.

## 5. Choosing K: Elbow Method

1.  Fit K-Means for several K values.
2.  Record inertia for each K.
3.  Plot K against inertia.
4.  Look for a bend where adding clusters gives diminishing
    improvements.

Inertia generally decreases as K increases, so the lowest inertia alone
does not identify the best K. The elbow is a heuristic, not a guarantee.
Silhouette analysis and domain knowledge can also help.

------------------------------------------------------------------------

## Part B: PCA (Principal Component Analysis)

## 6. What is PCA?

PCA is a dimensionality-reduction technique. It transforms original
features into new, uncorrelated directions called principal components,
ordered by how much variance they capture.

Example: - Original data: 100 features. - PCA output: 2 principal
components.

The components are combinations of original features, not simply the two
original features with the highest variance.

**Interview definition:** Principal Component Analysis is an
unsupervised linear dimensionality-reduction technique that projects
data onto orthogonal directions of maximum variance.

## 7. Why use PCA?

-   Reduce the number of dimensions.
-   Make high-dimensional data easier to visualize.
-   Reduce redundancy when features are correlated.
-   Sometimes reduce storage or computation for downstream analysis.

Trade-offs: - Discarding components loses information. - Components can
be harder to interpret than original features. - PCA preserves variance,
not necessarily information most useful for a prediction target.

## 8. How PCA works

1.  Center features. Standardization is often used when features have
    different units or scales.
2.  Find directions with the greatest variance.
3.  Rank directions by explained variance.
4.  Select the desired number of components.
5.  Project the data into the reduced space.

Terms: - **PC1:** Direction capturing the greatest variance. - **PC2:**
Next greatest variance direction, orthogonal to PC1. - **Explained
variance ratio:** Fraction of total variance captured by a component. -
**Dimensionality:** Number of features or coordinates representing each
sample.

If PC1 captures 70% and PC2 captures 25%, together they retain 95% of
the variance.

## 9. Practical: PCA with Scikit-learn

File: `src/pca_demo.py`

``` python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

print("Original shape:", data.shape)
print("Reduced shape:", reduced_data.shape)

print("Explained variance ratio:")
print(pca.explained_variance_ratio_)

print("Total variance retained:")
print(pca.explained_variance_ratio_.sum() * 100, "%")
```

Expected shapes for the lesson's 12-row, 3-feature dataset: - Original:
`(12, 3)` - Reduced: `(12, 2)`

The exact explained-variance values are calculated from the data. The
two values in `explained_variance_ratio_` show the fractions captured by
PC1 and PC2.

## 10. PCA and GenAI embeddings

An embedding model may produce a vector with hundreds or thousands of
dimensions. PCA can project a collection of embeddings into two or three
dimensions for visualization and exploration.

Example: - Original embeddings: 768 dimensions. - PCA projection: 2
dimensions for a scatter plot.

This can help explore whether related texts appear near one another in a
visualization.

**Caution:** A two-dimensional PCA projection can discard substantial
information. Do not automatically replace production RAG embeddings with
two-dimensional PCA vectors. Evaluate retrieval quality and similarity
behavior before changing an embedding representation.

------------------------------------------------------------------------

# Practical ML Rules to Remember

1.  Split labelled data into training and test sets before fitting
    preprocessing steps.
2.  Fit scalers on training data only; transform test and future data
    with the same fitted scaler.
3.  KNN and K-Means are distance-based, so feature scaling is usually
    important.
4.  Decision Trees and Random Forests generally do not require scaling.
5.  `fit()` learns parameters or structure; `transform()` applies what
    was learned; `fit_transform()` does both.
6.  A perfect score on a tiny test set is not proof of generalization.
7.  Cluster IDs are arbitrary. Interpret clusters by examining their
    members and centers.
8.  PCA preserves variance, not necessarily task-specific predictive
    information.
9.  Use representative data, appropriate validation, and domain
    knowledge when selecting models and hyperparameters.

------------------------------------------------------------------------

# Interview Questions and Answers: Lessons 7--9

This Q&A section is intentionally at the end for revision and interview
practice.

## Lesson 7: Algorithm Families

### Q1. What are the two major categories of Machine Learning?

**Answer:** Supervised learning and unsupervised learning. Supervised
learning uses labelled examples. Unsupervised learning finds patterns
without predefined target labels.

### Q2. What is the difference between classification and regression?

**Answer:** Classification predicts a category, such as Spam/Not Spam.
Regression predicts a continuous numerical value, such as house price.

### Q3. What is Linear Regression used for?

**Answer:** It is a supervised algorithm used to predict continuous
numerical values by learning a relationship between input features and a
target.

### Q4. Why is Logistic Regression used for classification despite its name?

**Answer:** It applies the sigmoid function to estimate class
probabilities. A threshold converts a probability into a predicted
class.

### Q5. What is a Decision Tree?

**Answer:** A supervised algorithm that predicts by applying a sequence
of feature-based conditions organized as a tree.

### Q6. What are Gini impurity and entropy?

**Answer:** They measure class impurity and help classification trees
evaluate candidate splits. A pure node contains records from one class.

### Q7. What is Random Forest?

**Answer:** An ensemble algorithm that combines multiple randomized
Decision Trees. Classification commonly uses majority voting, while
regression commonly averages predictions.

### Q8. What is bootstrap sampling?

**Answer:** Sampling training records with replacement to create a
bootstrap dataset, often used to train an individual Random Forest tree.

### Q9. What is ensemble learning?

**Answer:** Combining predictions from multiple models to produce a
final prediction. Random Forest is one example.

### Q10. What is KNN?

**Answer:** A supervised, instance-based algorithm that predicts using
nearby training examples.

### Q11. What does K mean in KNN?

**Answer:** K is the number of nearest training examples considered for
a prediction.

### Q12. Why is feature scaling important for KNN?

**Answer:** KNN uses distances. A feature with a much larger numerical
range can dominate distance calculations unless features are scaled.

### Q13. Which algorithms generally need feature scaling?

**Answer:** KNN and K-Means generally benefit from scaling. Logistic
Regression and many optimization-based models often benefit too.
Decision Trees and Random Forests generally do not require it.

### Q14. What is the difference between Linear Regression and Logistic Regression?

**Answer:** Linear Regression predicts continuous numerical values.
Logistic Regression estimates class probabilities and is commonly used
for classification.

## Lesson 8: Decision Trees, Random Forest, and KNN

### Q15. What is a root node?

**Answer:** The starting node of a Decision Tree, where the first split
is made.

### Q16. What is a leaf node?

**Answer:** A terminal node that provides the final prediction.

### Q17. How does a Decision Tree choose a split?

**Answer:** It evaluates candidate splits using a criterion such as Gini
impurity or entropy/information gain, then selects a split according to
its objective.

### Q18. Why can a single Decision Tree overfit?

**Answer:** A deep or unrestricted tree can learn specific patterns and
noise in training data that do not generalize to unseen examples.

### Q19. Why can Random Forest generalize better than one Decision Tree?

**Answer:** It combines diverse trees trained using randomized sampling
and feature selection. Aggregation can reduce variance, although it does
not guarantee elimination of overfitting.

### Q20. Does Random Forest use majority voting for every task?

**Answer:** No. Classification typically uses voting. Regression
typically averages numerical predictions.

### Q21. Is KNN a lazy learning algorithm?

**Answer:** Yes. It commonly stores training examples and performs much
of its work when a prediction is requested, rather than learning a
compact model during training.

### Q22. What happens if K is too small in KNN?

**Answer:** Predictions can become sensitive to noise and individual
training examples.

### Q23. What happens if K is too large?

**Answer:** Predictions can become overly smoothed and local patterns
may be lost.

### Q24. Why did Decision Tree and Random Forest not need StandardScaler in the practical?

**Answer:** Tree-based models split features using thresholds. Rescaling
a feature generally does not change its ordering-based splits, unlike
distance-based KNN.

## Lesson 9: K-Means and PCA

### Q25. What is clustering?

**Answer:** An unsupervised task that groups data points based on
similarity without requiring predefined class labels.

### Q26. What is K-Means?

**Answer:** An unsupervised algorithm that partitions data into K
clusters by assigning points to nearby centroids and updating centroids
to reduce within-cluster squared distances.

### Q27. What is a centroid?

**Answer:** The mean position of the data points assigned to a cluster.

### Q28. Explain the steps of K-Means.

**Answer:** Choose K, initialize centroids, assign points to the nearest
centroid, update centroids using the mean of assigned points, and repeat
until convergence or a stopping condition is reached.

### Q29. What is inertia in K-Means?

**Answer:** The sum of squared distances between each data point and its
assigned cluster center.

### Q30. How can we choose K?

**Answer:** The Elbow Method is one heuristic. Plot inertia for several
K values and look for a bend where additional clusters give diminishing
improvements. Silhouette analysis and domain knowledge can also help.

### Q31. Do cluster IDs have a fixed meaning?

**Answer:** No. IDs such as 0, 1, and 2 are arbitrary. Interpret
clusters by examining their members and feature centers.

### Q32. Why scale features before K-Means?

**Answer:** K-Means commonly uses Euclidean distance. Features with
larger numerical ranges can dominate distance calculations, so scaling
puts features on comparable scales.

### Q33. What is PCA?

**Answer:** PCA is an unsupervised linear dimensionality-reduction
technique that projects data onto orthogonal directions ordered by the
variance they capture.

### Q34. What is a principal component?

**Answer:** A new direction formed as a linear combination of original
features. Principal components are orthogonal and ordered by explained
variance.

### Q35. What does explained variance ratio mean?

**Answer:** It indicates the fraction of total variance captured by a
principal component. The ratios of selected components can be summed to
calculate total variance retained.

### Q36. If PC1 captures 70% and PC2 captures 25%, how much variance do they retain together?

**Answer:** 95%.

### Q37. Why standardize features before PCA?

**Answer:** PCA is affected by feature scales. Standardization is often
appropriate when features use different units or have very different
ranges.

### Q38. Does PCA select the two most important original features?

**Answer:** No. PCA creates new features called principal components.
Each component is a linear combination of original features.

### Q39. Does PCA always improve model performance?

**Answer:** No. PCA can reduce dimensions and noise, but it can also
discard useful information. Its effect should be evaluated on the actual
task.

### Q40. How can PCA help with GenAI embeddings?

**Answer:** PCA can project high-dimensional embeddings into two or
three dimensions for visualization and exploration. A reduced projection
may lose information, so it should not automatically replace production
embeddings used for RAG retrieval.

## Practical and troubleshooting questions

### Q41. Why is 100% accuracy on two or three test records not enough?

**Answer:** The test sample is too small to estimate generalization
reliably. A larger, representative holdout set and appropriate
validation are needed.

### Q42. What is the difference between `fit()`, `transform()`, and `fit_transform()`?

**Answer:** `fit()` learns parameters or structure; `transform()`
applies what was learned; `fit_transform()` performs both operations.

### Q43. Why use `fit_transform()` on training data but only `transform()` on test data?

**Answer:** Preprocessing must learn only from training data. Applying
the same learned transformation to test data avoids leaking information
from the test set into training.

### Q44. How do you assign a new customer to an existing K-Means cluster?

**Answer:** Transform the new customer's features using the
already-fitted scaler, then call the fitted K-Means model's `predict()`
method.

### Q45. What is the difference between K-Means and PCA?

**Answer:** K-Means groups data points into clusters. PCA transforms
features into fewer dimensions while preserving as much variance as
possible. They solve different problems and can also be used together.

------------------------------------------------------------------------

## Last-minute algorithm selection guide

  -----------------------------------------------------------------------
  Problem                             Consider
  ----------------------------------- -----------------------------------
  Predicting a numerical value        Linear Regression

  Predicting a category               Logistic Regression, Decision Tree,
                                      Random Forest, KNN

  Finding groups without labels       K-Means

  Reducing feature dimensions         PCA

  Classification using nearby         KNN
  examples                            

  Combining many decision trees       Random Forest

  Visualizing high-dimensional        PCA projection
  embeddings                          
  -----------------------------------------------------------------------

**End of Lessons 7--9.**
