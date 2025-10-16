#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import random
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Creating a balanced dataset
neutral_tweets = ["The weather is nice today.", "I love watching football.", "Coding is fun!"]
offensive_tweets = ["You're so dumb.", "Mind your own business!", "Nobody cares what you think."]
hate_tweets = ["Go back to where you came from.", "Your race is a disgrace.", "You don't belong here."]

texts, labels = [], []
for i in range(166666):
    texts.append(random.choice(neutral_tweets))
    labels.append(0)  
    texts.append(random.choice(offensive_tweets))
    labels.append(1)  
    texts.append(random.choice(hate_tweets))
    labels.append(2)  

# Save dataset
data = pd.DataFrame({"Tweet": texts, "Class": labels})
data.to_csv("hate_speech_dataset.csv", index=False)
print("Dataset created successfully! Shape:", data.shape)


# In[2]:


import re

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words("english"))
    words = text.split()
    
    if len(words) > 3:
        text = " ".join([word for word in words if word not in stop_words])
    
    return text

# Apply preprocessing
data["Clean_Tweet"] = data["Tweet"].apply(preprocess_text)
data.to_csv("cleaned_hate_speech_dataset.csv", index=False)

print("Text preprocessing completed!")


# In[3]:


import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
data = pd.read_csv("cleaned_hate_speech_dataset.csv")

# Convert text into numerical format
vectorizer = TfidfVectorizer(max_features=10000)
X = vectorizer.fit_transform(data["Clean_Tweet"])
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train the model
model = RandomForestClassifier(n_estimators=500, random_state=42)
model.fit(X_train, y_train)

# Save the model and vectorizer
joblib.dump(model, "hate_speech_model.pkl")
joblib.dump(vectorizer, "hate_speech_vectorizer.pkl")

print("Model training completed!")


# In[4]:


def predict(text):
    processed_text = preprocess_text(text)
    text_vector = vectorizer.transform([processed_text])
    prediction = model.predict(text_vector)
    return ["Neither", "Offensive", "Hate Speech"][prediction[0]]

# Test Cases
print(predict("You are an amazing person!"))  # Expected: Neither
print(predict("You are so annoying!"))  # Expected: Offensive
print(predict("Go back to your country."))  # Expected: Hate Speech


# In[5]:


import pandas as pd

# Load the dataset
data = pd.read_csv("hate_speech_dataset.csv")

# Check class distribution
print("\nClass Distribution:")
print(data["Class"].value_counts(normalize=True))


# In[6]:


from sklearn.utils import resample

# Separate each class
class_0 = data[data["Class"] == 0]  # Neither
class_1 = data[data["Class"] == 1]  # Offensive
class_2 = data[data["Class"] == 2]  # Hate Speech

# Find the smallest class size
min_size = min(len(class_0), len(class_1), len(class_2))

# Resample all classes to the same size
class_0_balanced = resample(class_0, replace=False, n_samples=min_size, random_state=42)
class_1_balanced = resample(class_1, replace=False, n_samples=min_size, random_state=42)
class_2_balanced = resample(class_2, replace=False, n_samples=min_size, random_state=42)

# Combine the balanced dataset
balanced_data = pd.concat([class_0_balanced, class_1_balanced, class_2_balanced])

# Shuffle the data
balanced_data = balanced_data.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the balanced dataset
balanced_data.to_csv("balanced_hate_speech_dataset.csv", index=False)

print("Balanced dataset saved successfully.")


# In[7]:


import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\S+', '', text)  # Remove mentions (@user)
    text = re.sub(r'[^a-z\s]', '', text)  # Remove special characters but keep words
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    stop_words = set(stopwords.words("english"))
    
    words = text.split()
    
    # Only remove stopwords if more than 3 words exist
    if len(words) > 3:
        text = " ".join([word for word in words if word not in stop_words])
    
    return text

# Apply preprocessing to the balanced dataset
balanced_data["Clean_Tweet"] = balanced_data["Tweet"].apply(preprocess_text)

# Save cleaned dataset
balanced_data.to_csv("cleaned_hate_speech_dataset.csv", index=False)

print("Text preprocessing improved and completed!")


# In[8]:


import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

# Load new balanced dataset
data = pd.read_csv("cleaned_hate_speech_dataset.csv")

# Convert text into numerical format
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X = vectorizer.fit_transform(data["Clean_Tweet"])
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train a better model (Gradient Boosting)
model = GradientBoostingClassifier(n_estimators=500, random_state=42)
model.fit(X_train, y_train)

# Save model and vectorizer
joblib.dump(model, "hate_speech_model.pkl")
joblib.dump(vectorizer, "hate_speech_vectorizer.pkl")

print("Model retrained successfully with balanced data!")


# In[9]:


def predict(text):
    processed_text = preprocess_text(text)
    text_vector = vectorizer.transform([processed_text])
    prediction = model.predict(text_vector)
    return ["Neither", "Offensive", "Hate Speech"][prediction[0]]

# Test Cases
print(predict("You are an amazing person!"))  # Expected: Neither
print(predict("You are so annoying!"))  # Expected: Offensive
print(predict("Go back to your country."))  # Expected: Hate Speech


# In[10]:


get_ipython().system('jupyter nbconvert --to script HateSpeechDetection.ipynb')

