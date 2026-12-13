import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Assessment brief task description
# Train a classifier (a machine learning model) that can automatically detect emotions in short
# English texts (tweets). You’ll be using the provided labelled dataset of English Twitter
# messages, where each tweet is labelled with one of six basic emotions: Anger (0), Fear (1),
# Joy (2), Love (3), Sadness (4), and Surprise (5). You are expected to carry out
# preprocessing as needed (cleaning, tokenization, lowercasing, stop-word removal, etc.),
# design a classification model (traditional, neural or Transformers), and evaluate its
# performance with appropriate metrics (accuracy, F1, etc.). 


df = pd.read_csv("Option 1-Training Dataset.csv")

# csv contains stuff like img src http and somethings word after
# and rel boomark
# pre process this

def clean_tweet(tweet):
    return re.sub(r'\bhttp\b|\bhref\b|\bwww\b|\bimg\b|\bsrc\b', '', tweet)

cleaned_tweets = df['text'].apply(clean_tweet)


# testing
# 
# 
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    cleaned_tweets,
    df['label'],
    test_size=0.125,
    random_state=20,
    stratify=df['label']
)

tfidf_vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))


X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

tfidf_model = LogisticRegression(random_state=20, max_iter=1000)

tfidf_model.fit(X_train_tfidf, y_train)




# Evaluation of the model
# 
# 
# the model predicts what the most likley emotion of each tweet is
predictions = tfidf_model.predict(X_test_tfidf)



# evaluating the model:
# checking accuracy of model for test data
test_accuracy = accuracy_score(y_test, predictions)
f1_score = classification_report(y_test, predictions)
print(f"Model accuracy for Logistic Regression with TfidfVectorizer: {test_accuracy:.4f}")
print(f"f1 score for Logistic Regression with TfidfVectorizer: {f1_score}")






# # also checking for training data to check
# train_predictions = tfidf_model.predict(X_train_tfidf)

# # checking accuracy of the model for data it was trained on 
# # This test is not as important, its included to ensure no overfitting and code works correctly
# train_accuracy = accuracy_score(y_train, train_predictions)
# print(f"Model accuracy for the training data: {train_accuracy:.4f}")
# train_f1_score = classification_report(y_train, train_predictions)
# print(f"f1 score for the training data: {train_f1_score}")




# TESTING count vectorizer
count_vectorizer = CountVectorizer(max_features=20000, ngram_range=(1, 2))
X_train_count = count_vectorizer.fit_transform(X_train)
X_test_count = count_vectorizer.transform(X_test)
CVmodel = LogisticRegression(random_state=20, max_iter=1000)
CVmodel.fit(X_train_count, y_train)

predictions2 = CVmodel.predict(X_test_count)

test_accuracy2 = accuracy_score(y_test, predictions2)
f1_score2 = classification_report(y_test, predictions2)
print(f"Model accuracy for Logistic Regression with CountVectorizer: {test_accuracy2:.4f}")
print(f"f1 score for Logistic Regression with CountVectorizer: {f1_score2}")

