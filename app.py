import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("My Custom Spam Detector AI 🚨")
st.write("Check any English message to see if it is Spam or Normal!")

messages = [
    "Win a free iPhone now! Click here",
    "URGENT: Your bank account is locked, verify now",
    "Congratulations! You won a $1000 gift card",
    "Hey, are we still meeting for study group tomorrow?",
    "Can you send me the notes from science class?",
    "Mom called, she asked you to bring milk home"
]
labels = [1, 1, 1, 0, 0, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)
my_ai = MultinomialNB().fit(X, labels)

user_text = st.text_input("Type your message here:")

if st.button("Check Message"):
    if user_text.strip() == "":
        st.warning("Please type a message first!")
    else:
        prediction = my_ai.predict(vectorizer.transform([user_text]))[0]
        if prediction == 1:
            st.error("Result: SPAM 🚨")
        else:
            st.success("Result: Normal Message ✅")
