import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(
    page_title="60dB RA Help",
    page_icon="🔍",
    layout="centered"
)

# Load and prepare FAQ data
@st.cache_data
def load_faq_data():
    df = pd.read_csv('faq_data.csv')
    return df

@st.cache_resource
def create_vectorizer(questions):
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(questions)
    return vectorizer, vectors

# Search function
def search_faq(query, df, vectorizer, faq_vectors, threshold=0.15):
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, faq_vectors)[0]
    
    df = df.copy()
    df['similarity'] = similarities
    
    results = df[df['similarity'] >= threshold].sort_values('similarity', ascending=False)
    return results[['question', 'answer', 'similarity']].head(3)

# Main app
def main():
    st.title("🔍 60dB Research Assistant FAQ")
    st.markdown("*Type your question below and we'll find the answer*")
    
    # Load data
    df = load_faq_data()
    vectorizer, faq_vectors = create_vectorizer(df['question'].tolist())
    
    # Search input
    query = st.text_input("What's your question?", placeholder="e.g., when is my timesheet due?")
    
    search_clicked = st.button("Search", type="primary")
    
    if search_clicked and query.strip():
        results = search_faq(query, df, vectorizer, faq_vectors)
        
        if len(results) > 0:
            st.markdown("---")
            st.subheader("📋 Top matches:")
            
            for idx, row in results.iterrows():
                confidence = int(row['similarity'] * 100)
                st.markdown(f"**❓ {row['question']}**")
                st.markdown(f"✅ {row['answer']}")
                st.caption(f"Match confidence: {confidence}%")
                st.markdown("")
        else:
            st.warning("😕 No close match found for your question.")
            st.info("Please email researchers@60decibels.com for help with this query.")
    
    elif search_clicked:
        st.warning("Please enter a question.")
    
    # Footer
    st.markdown("---")
    st.caption("Can't find what you need? Email researchers@60decibels.com for support.")

if __name__ == "__main__":
    main()
