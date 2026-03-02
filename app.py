import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -----------------------------
# Load saved model files
# -----------------------------
pivot = pickle.load(open("pivot.pkl", "rb"))
predicted_ratings = pickle.load(open("svd_predictions.pkl", "rb"))
train = pickle.load(open("train_data.pkl", "rb"))

st.title("📚 Book Recommendation System")
st.write("Hybrid Model: SVD + Popularity (Top 10 Recommendations)")

# -----------------------------
# User Input
# -----------------------------
user_id = st.number_input("Enter User ID", step=1, format="%d")
user_id = int(user_id)  # Ensure integer type


# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_books(user_id, n=10):

    # ✅ Existing user → Use SVD
    if user_id in pivot.index:

        # Get index position
        user_idx = list(pivot.index).index(user_id)

        # Get predicted ratings
        user_predictions = predicted_ratings[user_idx]

        # Get books already rated
        rated_books = pivot.columns[pivot.loc[user_id] > 0]

        # Sort predicted ratings descending
        sorted_indices = np.argsort(user_predictions)[::-1]

        recommendations = []

        for idx in sorted_indices:
            book_title = pivot.columns[idx]
            if book_title not in rated_books:
                recommendations.append(book_title)
            if len(recommendations) == n:
                break

        return recommendations, "existing"

    # ❄️ New user → Use Popularity Model
    else:
        top_books = (
            train.groupby("Book-Title")
            .agg({"Book-Rating": ["mean", "count"]})
        )

        top_books.columns = ["Avg Rating", "Rating Count"]

        top_books = (
            top_books[top_books["Rating Count"] > 20]
            .sort_values("Avg Rating", ascending=False)
            .head(n)
        )

        return list(top_books.index), "new"


# -----------------------------
# Button Action
# -----------------------------
if st.button("Recommend"):

    recommendations, user_type = recommend_books(user_id)

    if user_type == "existing":
        st.success("✅ Existing User → Personalized Recommendations (SVD)")
    else:
        st.info("❄️ New User → Popular Books (Cold Start Solution)")

    st.subheader("📖 Recommended Books:")

    for book in recommendations:
        st.write("•", book)