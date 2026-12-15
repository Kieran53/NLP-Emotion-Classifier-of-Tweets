import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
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




# This line loads the dataset inside of a csv file.
df = pd.read_csv("Option 1-Training Dataset.csv")

# This function replaces contractions with the full words.
def fixContractions(tweet):
    tweet = tweet.replace("can t", "can not")
    tweet = tweet.replace("won t", "will not")
    tweet = tweet.replace("don t", "do not")
    tweet = tweet.replace("didn t", "did not")
    tweet = tweet.replace("couldn t", "could not")
    return tweet

cleaned_tweets2 = df['text'].apply(fixContractions)

# this functions removes any unimportant left over html tags from the tweets.
# this function did not improve the accuracy of the models so was not used for final version of model
def clean_tweet(tweet):
    return re.sub(r'\bhttp\b|\bhref\b|\bwww\b|\bimg\b|\bsrc\b', '', tweet)
# this line applies the function to remove the html tags from the dataset.
cleaned_tweets = df['text'].apply(clean_tweet)

# MAYBE DATA BALANCING HERE ADD LATER PROBABLY NOT



# this line contain the function that splits the data into different training and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['label'],
    test_size=0.125,
    random_state=20,
    stratify=df['label']
)

# the tfidf vectorizer is initialized. uses ngram range 1,1 as tests showed this was most accurate.
tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 1))

# the training and the test data are converted into tfidf vectors
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# the logistic regression model is initialized
tfidf_model = LogisticRegression(random_state=20, max_iter=1000)

# the logistic regression model is trained
tfidf_model.fit(X_train_tfidf, y_train)



# the model is used to predict what the most likely emotion of each tweet is
predictions = tfidf_model.predict(X_test_tfidf)

# the accuracy score and f1 score of the logistic regression model are calculated then printed 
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



# COUNT VECTORIZER MODEL
# the count vectorizer is initialized
count_vectorizer = CountVectorizer(max_features=10000, ngram_range=(1, 1))

# the training and the test data are converted into count vectors
X_train_count = count_vectorizer.fit_transform(X_train)
X_test_count = count_vectorizer.transform(X_test)

# the Count Vectorizer model is initialized
CVmodel = LogisticRegression(random_state=20, max_iter=1000)

# the logistic regression model is trained
CVmodel.fit(X_train_count, y_train)

# the model is used to predict what the most likely emotion of each tweet is
predictions2 = CVmodel.predict(X_test_count)

# the accuracy score and f1 score of the logistic regression model are calculated then printed 
test_accuracy2 = accuracy_score(y_test, predictions2)
f1_score2 = classification_report(y_test, predictions2)
print(f"Model accuracy for Logistic Regression with CountVectorizer: {test_accuracy2:.4f}")
print(f"f1 score for Logistic Regression with CountVectorizer: {f1_score2}")



# TEST SVM
# TEST NAIVE BAYES
# PROBABLY CREATE FUNCTION THAT GETS VECTORIZER AND CLASSIFIER TO AVOID DUPLICATION OF CODE




# I use a function to train the model and vectorize the data as testing the other models and vectorizer types created a lot of duplicate code.
def trainModel(vectorizer, classifier, X_train, y_train, X_test, y_test):
    # the training and the test data are converted into tfidf vectors
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    # the classifier model is trained with the vetorized training data
    classifier.fit(X_train_vectorized, y_train)

    # the model is used to predict what the most likely emotion of each tweet is
    predictions = classifier.predict(X_test_vectorized)

    # the accuracy score and f1 score of the logistic regression model are calculated
    test_accuracy = accuracy_score(y_test, predictions)
    f1_score = classification_report(y_test, predictions)

    # the accuracy score and f1 score are printed
    print(f"Model accuracy: {test_accuracy:.4f}")
    print(f"f1 score: {f1_score}")

print("tfidf vectorizer with logistic regression model:")
trainModel(tfidf_vectorizer, tfidf_model, X_train, y_train, X_test, y_test)

print("count vectorizer with logistic regression model:")
trainModel(count_vectorizer, CVmodel, X_train, y_train, X_test, y_test)