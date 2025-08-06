import streamlit as st
import pandas as pd
from textblob import TextBlob
import re
import matplotlib.pyplot as plt

st.title("Sentiment Analyzer for CSV")

st.divider()

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+", "", text) 
    text = re.sub(r"[^a-z\s]", "", text)  
    text = re.sub(r"\s+", " ", text).strip()  
    return text

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.write(df.head())

    text_column = st.selectbox("Select the text column for sentiment analysis", df.columns)

    if st.button("Analyze Sentiment"):
        df["Cleaned_Text"] = df[text_column].astype(str).apply(clean_text)
        df["Sentiment"] = df["Cleaned_Text"].apply(lambda x: TextBlob(x).sentiment.polarity)
        df["Sentiment_Label"] = df["Sentiment"].apply(
            lambda x: "Positive" if x > 0 else "Negative" if x < 0 else "Neutral"
        )

        st.subheader("Sentiment Analysis Results")
        st.write(df[[text_column, "Cleaned_Text", "Sentiment", "Sentiment_Label"]].head())

        st.subheader("Sentiment Distribution")
        sentiment_counts = df["Sentiment_Label"].value_counts()
        fig, ax = plt.subplots()
        ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
        ax.axis("equal")
        st.pyplot(fig)

        st.download_button(
            label="Download Results as CSV",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name='sentiment_analysis_results.csv',
            mime='text/csv'
        )
    else:
        st.warning("Please select a text column and click the 'Analyze Sentiment' button.")
