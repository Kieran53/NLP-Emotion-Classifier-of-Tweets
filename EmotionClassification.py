# the modules that are needed for the code to run are imported.
import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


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

fixed_contractions = df['text'].apply(fixContractions)

# this functions removes any unimportant left over html tags from the tweets.
# this function did not improve the accuracy of the models so i did not use it for the final version of the model.
def clean_tweet(tweet):
    return re.sub(r'\bhttp\b|\bhref\b|\bwww\b|\bimg\b|\bsrc\b', '', tweet)

# this line applies the function to remove the html tags from the dataset. It is not needed as i saw no improvement in accuracy.
# cleaned_tweets = df['text'].apply(clean_tweet)


# this line contain the function that splits the data into different training and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['label'],
    test_size=0.125,
    random_state=20,
    stratify=df['label']
)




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



# LOGISTIC REGRESSION MODEL WITH TFIDF VECTORIZER
print("Logistic regression model with tfidf vectorizer:")

# the tfidf vectorizer is initialized. uses ngram range 1,1 as tests showed this was most accurate.
tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 1))

# the logistic regression model is initialized
tfidf_model = LogisticRegression(random_state=20, max_iter=1000, class_weight='balanced')

trainModel(tfidf_vectorizer, tfidf_model, X_train, y_train, X_test, y_test)




# LOGISTIC REGRESSION MODEL WITH COUNT VECTORIZER
print("Logistic regression model with count vectorizer:")

# the count vectorizer is initialized
count_vectorizer = CountVectorizer(max_features=10000, ngram_range=(1, 1))

# the logistic regression model is initialized
CVmodel = LogisticRegression(random_state=20, max_iter=1000, class_weight='balanced')

trainModel(count_vectorizer, CVmodel, X_train, y_train, X_test, y_test)





# SVM MODEL WITH TFIDF VECTORIZER
print("SVM model with tfidf vectorizer:")

# the tfidf vectorizer is initialized
tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 1))

# the SVM model is initialized
svmModel = SVC(random_state=20, class_weight='balanced')

trainModel(tfidf_vectorizer, svmModel, X_train, y_train, X_test, y_test)



# SVM MODEL WITH COUNT VECTORIZER
print("SVM model with count vectorizer:")

# the count vectorizer is initialized
count_vectorizer = CountVectorizer(max_features=10000, ngram_range=(1, 1))

# the SVM model is initialized
svmModel = SVC(random_state=20, class_weight='balanced')

trainModel(count_vectorizer, svmModel, X_train, y_train, X_test, y_test)






# NAIVE BAYES MODEL WITH TFIDF VECTORIZER
print("Naive Bayes model with tfidf vectorizer:")

# the tfidf vectorizer is initialized
tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 1))

# the Naive Bayes model is initialized
nbModel = MultinomialNB()

trainModel(tfidf_vectorizer, nbModel, X_train, y_train, X_test, y_test)


# NAIVE BAYES MODEL WITH COUNT VECTORIZER
print("Naive Bayes model with count vectorizer:")

# the count vectorizer is initialized
count_vectorizer = CountVectorizer(max_features=10000, ngram_range=(1, 1))

# the Naive Bayes model is initialized
nbModel = MultinomialNB()

trainModel(count_vectorizer, nbModel, X_train, y_train, X_test, y_test)
