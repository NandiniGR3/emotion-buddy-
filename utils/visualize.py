import matplotlib.pyplot as plt
import streamlit as st

def show_emotion_chart(probabilities, labels):
    fig, ax = plt.subplots()
    ax.bar(labels, probabilities, color='skyblue')
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Probability")
    ax.set_title("Emotion Distribution")
    st.pyplot(fig)
