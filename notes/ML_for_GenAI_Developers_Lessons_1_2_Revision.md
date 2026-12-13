# Machine Learning for GenAI Developers

## Revision Notes: Lessons 1 and 2

**Goal:** Learn the most useful 20% of Machine Learning concepts for
practical GenAI development and interviews. These notes focus on
intuition, terminology, and basic Python implementation rather than
mathematical derivations.

------------------------------------------------------------------------

# Lesson 1: What is Machine Learning?

## 1. Definition

**Machine Learning (ML)** is a subset of Artificial Intelligence (AI)
that enables computers to learn patterns from data and make predictions
or decisions without explicitly programming every rule.

### Traditional programming vs Machine Learning

**Traditional programming** - A developer writes explicit rules. - The
computer applies those rules to new inputs. - Example: mark an email as
spam if it contains a particular word.

**Machine Learning** - Provide examples to an algorithm. - The algorithm
learns patterns from those examples. - The trained model uses learned
patterns to make predictions on new inputs.

Example: provide thousands of emails labelled `Spam` or `Not Spam`. The
model learns patterns that help classify unseen emails.

## 2. AI vs ML vs Deep Learning vs Generative AI

  -----------------------------------------------------------------------
  Term                    Meaning                 Example
  ----------------------- ----------------------- -----------------------
  Artificial Intelligence Broad field of building Chess-playing system
  (AI)                    systems that perform    
                          tasks associated with   
                          intelligence            

  Machine Learning (ML)   Systems learn patterns  Spam detection
                          from data               

  Deep Learning (DL)      ML methods based on     Image recognition
                          multi-layer neural      
                          networks                

  Generative AI (GenAI)   Systems that generate   ChatGPT generating
                          new content such as     Python code
                          text, images, audio, or 
                          code                    
  -----------------------------------------------------------------------

**Important nuance:** Modern LLMs and many image-generation systems use
deep learning. Generative AI is a category of capability, not simply
another strict layer in the AI hierarchy. Not all AI is ML, not all ML
is deep learning, and not all ML is generative.

## 3. Three major types of Machine Learning

### A. Supervised Learning

The model learns from **labelled data**. Each training example contains
an input and its correct answer.

Example:

  Email input   Label
  ------------- ----------
  Email A       Spam
  Email B       Not Spam

Common tasks: - **Classification:** predict a category. -
**Regression:** predict a numerical value.

Common algorithms: - Linear Regression - Logistic Regression - Decision
Tree - Random Forest - Support Vector Machine (SVM)

### B. Unsupervised Learning

The model receives data **without predefined labels** and discovers
patterns or groups.

Example: group customers according to purchasing behaviour without
providing customer-group labels.

Common tasks and algorithms: - **Clustering:** K-Means, DBSCAN,
Hierarchical Clustering. - **Dimensionality reduction:** PCA.

GenAI connection: - K-Means can group similar embedding vectors. - PCA
can reduce the dimensions of numerical data for analysis or
visualization.

### C. Reinforcement Learning

An agent learns by taking actions in an environment and receiving
rewards or penalties.

Example: a robot learns to navigate by receiving feedback about its
actions.

GenAI connection: - **RLHF** means Reinforcement Learning from Human
Feedback. - It is one approach used to align or improve the behaviour of
language models. Modern model alignment can also use other techniques.

## 4. How ML connects to GenAI development

  GenAI component   Related ML idea
  ----------------- ------------------------------------------------------
  Embedding model   Neural networks learn vector representations
  Vector database   Stores and searches vector representations
  Semantic search   Similarity measures between vectors
  Reranker          Scores candidate results for relevance
  Fine-tuning       Further training a pretrained model on selected data
  LLM               Deep learning, commonly Transformer-based
  RLHF              Reinforcement learning from human feedback

### RAG example

A typical Retrieval-Augmented Generation (RAG) flow: 1. Split source
documents into chunks. 2. Convert chunks into embeddings (numerical
vectors). 3. Store vectors and associated text in a vector database. 4.
Convert the user's query into an embedding. 5. Retrieve relevant chunks
using vector similarity, sometimes combined with keyword search. 6.
Optionally rerank retrieved chunks. 7. Pass relevant context to an LLM
to generate an answer.

Understanding ML helps a GenAI developer reason about embeddings,
retrieval quality, reranking, fine-tuning, and model evaluation.

------------------------------------------------------------------------

# Lesson 2: ML Problem Types and the Basic Workflow

## 1. Supervised vs Unsupervised Learning

  -----------------------------------------------------------------------
  Supervised Learning                 Unsupervised Learning
  ----------------------------------- -----------------------------------
  Uses labelled data                  Uses data without predefined labels

  Learns from input-output examples   Finds patterns or structure

  Example: spam vs not spam           Example: customer segmentation

  Tasks: classification and           Tasks: clustering and
  regression                          dimensionality reduction
  -----------------------------------------------------------------------

**Memory shortcut:** - Supervised = examples with correct answers. -
Unsupervised = examples without supplied answers; discover structure.

## 2. Classification vs Regression

Both are supervised learning tasks, but their outputs differ.

### Classification

Predicts a **class or category**.

Examples: - Spam or Not Spam - Fraud or Not Fraud - Invoice, Resume, or
Contract - Customer will leave: Yes or No

Example algorithm: Decision Tree Classifier.

``` python
from sklearn.tree import DecisionTreeClassifier

# X = input features; y = labels
X = [[1], [2], [3], [4], [5], [6]]
y = [0, 0, 0, 1, 1, 1]

model = DecisionTreeClassifier()
model.fit(X, y)

prediction = model.predict([[5]])
print(prediction)
```

### Regression

Predicts a **continuous numerical value**.

Examples: - House price - Salary - Sales revenue - Delivery time

Example algorithm: Linear Regression.

``` python
from sklearn.linear_model import LinearRegression

# House area in square feet
X = [[500], [1000], [1500], [2000]]

# Price in lakhs
y = [20, 40, 60, 80]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[2500]])
print(prediction)  # Approximately [100.]
```

**Interview shortcut:** - Classification = Which category? - Regression
= How much / what numerical value?

## 3. Core ML terminology

  Term                     Meaning
  ------------------------ --------------------------------------------------------------
  Dataset                  Collection of examples used in an ML task
  Feature (`X`)            Input variable or information used by the model
  Label (`y`)              Correct target/output in supervised learning
  Training data            Data used to learn model parameters
  Testing data             Held-out data used to evaluate the trained model
  Model                    Learned mathematical representation used to make predictions
  Training (`fit`)         Process of learning from training examples
  Prediction (`predict`)   Model output for new input data

Example house-price dataset:

    House area (`X`)   Price (`y`)
  ------------------ -------------
         500 sq. ft.      20 lakhs
       1,000 sq. ft.      40 lakhs
       1,500 sq. ft.      60 lakhs
       2,000 sq. ft.      80 lakhs
       2,500 sq. ft.     100 lakhs

Here: - Feature (`X`) = house area. - Label (`y`) = house price.

## 4. Training data vs Testing data

A common approach is to split a dataset into: - **Training set:** used
to train the model. - **Testing set:** held back to evaluate performance
on unseen examples.

An 80/20 split is a common starting point, not a universal rule. The
right split depends on dataset size, task, and evaluation needs.

``` text
Entire dataset
├── Training set: 80%
└── Testing set: 20%
```

**Important:** Do not train the model on the test set and then claim its
performance on that same set represents performance on unseen data. For
more careful model selection, use a validation set or cross-validation,
and keep the final test set separate.

## 5. A basic Scikit-learn workflow

Scikit-learn is a popular Python library for traditional machine
learning.

``` python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. Prepare a small example dataset
X = [[500], [1000], [1500], [2000],
     [2500], [3000], [3500], [4000]]

y = [20, 40, 60, 80, 100, 120, 140, 160]

# 2. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 3. Create the model
model = LinearRegression()

# 4. Train the model using training data
model.fit(X_train, y_train)

# 5. Predict for the test inputs
predictions = model.predict(X_test)

# 6. Evaluate prediction error
error = mean_absolute_error(y_test, predictions)

print("Predictions:", predictions)
print("Actual values:", y_test)
print("Mean Absolute Error:", error)
```

This is a deliberately simple synthetic dataset with a perfect linear
relationship. Real-world data is usually noisier and more complicated.

### Five Scikit-learn functions to remember

  -----------------------------------------------------------------------
  Function                            Purpose
  ----------------------------------- -----------------------------------
  `train_test_split()`                Splits data into training and
                                      testing sets

  `LinearRegression()`                Creates a linear regression model

  `fit()`                             Trains the model

  `predict()`                         Produces predictions

  `mean_absolute_error()`             Calculates the average absolute
                                      difference between actual and
                                      predicted values
  -----------------------------------------------------------------------

**Workflow to remember:**

`Prepare data → Split data → Create model → fit() → predict() → Evaluate`

## 6. GenAI use case: document classification before RAG

A traditional ML classifier can help route documents into different
processing pipelines.

``` text
Documents
    ↓
Extract text
    ↓
Prepare features / representations
    ↓
Classification model
    ↓
Invoice | Resume | Contract
    ↓
Route to the appropriate processing or RAG pipeline
```

This is one way traditional ML can complement a GenAI application. An
LLM could also perform document classification, depending on the
requirements.

------------------------------------------------------------------------

# Quick Revision: Must-Remember Points

1.  ML learns patterns from data rather than requiring every rule to be
    explicitly programmed.
2.  Supervised learning uses labelled data.
3.  Unsupervised learning finds patterns in data without predefined
    labels.
4.  Reinforcement learning learns through actions and rewards.
5.  Classification predicts categories; regression predicts numerical
    values.
6.  Features (`X`) are inputs; labels (`y`) are target outputs.
7.  `fit()` trains a model; `predict()` generates predictions.
8.  Training data is used to learn; testing data evaluates performance
    on held-out examples.
9.  K-Means is a clustering algorithm; Linear Regression is a regression
    algorithm.
10. Embeddings, semantic search, reranking, fine-tuning, and RLHF
    connect ML concepts to GenAI.

------------------------------------------------------------------------

# Interview Revision: 12 Questions and Answers

These 12 questions cover the essential concepts from Lessons 1 and 2
without turning revision into another textbook.

### Q1. What is Machine Learning?

**Answer:** Machine Learning is a subset of AI that enables computers to
learn patterns from data and make predictions or decisions without
explicitly programming every rule.

### Q2. What is the difference between AI, ML, Deep Learning, and Generative AI?

**Answer:** - AI is the broader field of intelligent systems. - ML
learns patterns from data. - Deep Learning uses multi-layer neural
networks. - Generative AI creates new content such as text, images,
audio, and code.

### Q3. What are the three major types of Machine Learning?

**Answer:** 1. Supervised Learning: learns from labelled data. 2.
Unsupervised Learning: discovers patterns in unlabelled data. 3.
Reinforcement Learning: learns through actions and rewards.

### Q4. What is the difference between supervised and unsupervised learning?

**Answer:** Supervised learning uses input data with correct labels,
whereas unsupervised learning uses data without predefined labels to
discover patterns or groups.

### Q5. What is classification?

**Answer:** Classification is a supervised learning task in which a
model predicts a category or class, such as Spam/Not Spam or Fraud/Not
Fraud.

### Q6. What is regression?

**Answer:** Regression is a supervised learning task in which a model
predicts a numerical value, such as house price, salary, or revenue.

### Q7. What is the difference between classification and regression?

**Answer:** Classification predicts categories; regression predicts
continuous numerical values.

### Q8. What are features and labels?

**Answer:** Features (`X`) are the input variables given to a model.
Labels (`y`) are the correct target outputs used during supervised
training.

### Q9. What is the difference between training and testing data?

**Answer:** Training data is used to teach the model. Testing data is
held back to evaluate how well the trained model performs on unseen
examples.

### Q10. What does `fit()` and `predict()` do in Scikit-learn?

**Answer:** - `fit()` trains the model using training data. -
`predict()` generates predictions for new input data.

### Q11. How is Machine Learning connected to GenAI?

**Answer:** Modern GenAI uses deep learning and neural networks. ML
concepts are important for understanding embeddings, semantic search,
reranking, fine-tuning, model evaluation, and RLHF.

### Q12. How can traditional ML be useful in a RAG application?

**Answer:** ML techniques can support document classification,
clustering, embedding-based retrieval, and relevance ranking. For
example, a classifier can identify whether a document is an invoice,
resume, or contract and route it to the appropriate RAG pipeline.

------------------------------------------------------------------------

## Suggested next topic

**Lesson 3: How Does a Machine Learning Model Actually Learn?**

Topics: - Parameters and weights - Loss functions - Gradient Descent -
Learning rate - Epochs and iterations

These concepts will build the bridge from basic ML to neural networks
and LLM training.
