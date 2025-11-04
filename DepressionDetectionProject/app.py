import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

# --- Load trained model and TF-IDF vectorizer ---
with open("depression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)


nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
stemmer = SnowballStemmer('english')


def convert_lowercase(text):
    return text.lower()


def remove_url(text):
    return re.sub(r'http\S+|www.\S+', '', text)


def remove_punc(text):
    return re.sub(r'[^\w\s]', '', text)


def remove_stopwords(text):
    return ' '.join([w for w in text.split() if w not in stop_words])


def perform_stemming(text):
    return ' '.join([stemmer.stem(w) for w in text.split()])


# --- Prediction function ---
def predict_text(text):
    Ip_text = convert_lowercase(text)
    Ip_text = remove_url(Ip_text)
    Ip_text = remove_punc(Ip_text)
    Ip_text = remove_stopwords(Ip_text)
    Ip_text = perform_stemming(Ip_text)

    Ip_text = tfidf.transform([Ip_text]).toarray()
    y_pred = model.predict(Ip_text)[0]

    label_map = {0: "Non-Depressive", 1: "Depressive"}
    return label_map[y_pred]



st.title("Depression Detection from Text 📝")
st.write("Enter a text and the model will predict if it is depressive or non-depressive.")

user_input = st.text_area("Enter your text here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        prediction = predict_text(user_input)
        st.success(f"Prediction: **{prediction}**")