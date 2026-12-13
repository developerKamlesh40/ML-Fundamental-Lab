# from sklearn.feature_extraction.text import CountVectorizer

# sentences = [
#     "I love Python",
#     "I love Machine Learning"
# ]

# # Create vectorizer
# vectorizer = CountVectorizer()

# # Convert text into numerical vectors
# X = vectorizer.fit_transform(sentences)

# # Display vocabulary
# print("Vocabulary:")
# print(vectorizer.get_feature_names_out())

# # Display numerical vectors
# print("\nNumerical vectors:")
# print(X.toarray())


from sklearn.feature_extraction.text import CountVectorizer

sentences = [
    "I love Python",
    "I love Machine Learning"
]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(sentences)

words = vectorizer.get_feature_names_out()
vectors = X.toarray()

for sentence, vector in zip(sentences, vectors):
    print(f"\nSentence: {sentence}")

    for word, count in zip(words, vector):
        print(f"{word}: {count}")