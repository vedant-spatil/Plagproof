import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import io
import re
from typing import List, Tuple
import pandas as pd

# Initialize the model (cached to avoid reloading)
@st.cache_resource
def load_model():
    """Load the sentence transformer model"""
    return SentenceTransformer('all-MiniLM-L6-v2')

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

def preprocess_text(text: str) -> str:
    """Clean and preprocess text"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
    return text.strip()

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences"""
    # Simple sentence splitter
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter out very short sentences
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences

def split_into_chunks(text: str, chunk_size: int = 3) -> List[str]:
    """Split text into overlapping chunks of sentences"""
    sentences = split_into_sentences(text)
    chunks = []
    
    for i in range(0, len(sentences), chunk_size):
        chunk = ' '.join(sentences[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    
    return chunks

def calculate_similarity_matrix(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between two sets of embeddings"""
    return cosine_similarity(embeddings1, embeddings2)

def find_similar_segments(
    chunks1: List[str], 
    chunks2: List[str], 
    similarity_matrix: np.ndarray, 
    threshold: float = 0.7
) -> List[Tuple[str, str, float]]:
    """Find similar segments above threshold"""
    similar_segments = []
    
    for i, chunk1 in enumerate(chunks1):
        for j, chunk2 in enumerate(chunks2):
            similarity = similarity_matrix[i][j]
            if similarity >= threshold:
                similar_segments.append((chunk1, chunk2, similarity))
    
    return similar_segments

def calculate_overall_plagiarism(similarity_matrix: np.ndarray, threshold: float = 0.7) -> dict:
    """Calculate overall plagiarism statistics"""
    # Get maximum similarity for each chunk in document 1
    max_similarities = np.max(similarity_matrix, axis=1)
    
    # Count how many chunks are above threshold
    plagiarized_chunks = np.sum(max_similarities >= threshold)
    total_chunks = len(max_similarities)
    
    # Calculate percentage
    plagiarism_percentage = (plagiarized_chunks / total_chunks * 100) if total_chunks > 0 else 0
    
    # Average similarity of plagiarized chunks
    plagiarized_sims = max_similarities[max_similarities >= threshold]
    avg_plagiarism_score = np.mean(plagiarized_sims) if len(plagiarized_sims) > 0 else 0
    
    # Overall average similarity
    overall_avg_similarity = np.mean(max_similarities)
    
    return {
        'plagiarism_percentage': plagiarism_percentage,
        'plagiarized_chunks': plagiarized_chunks,
        'total_chunks': total_chunks,
        'avg_plagiarism_score': avg_plagiarism_score,
        'overall_avg_similarity': overall_avg_similarity
    }

# Streamlit UI
st.set_page_config(page_title="Research Paper Plagiarism Detector", layout="wide")

st.title("🔍 Research Paper Plagiarism Detection System")
st.markdown("""
This tool uses advanced **semantic embeddings** to detect plagiarism between research papers.
It compares content based on meaning and context, not just word matching.
""")

# Sidebar for settings
st.sidebar.header("⚙️ Detection Settings")
similarity_threshold = st.sidebar.slider(
    "Similarity Threshold",
    min_value=0.5,
    max_value=0.95,
    value=0.75,
    step=0.05,
    help="Higher values = stricter plagiarism detection"
)

chunk_size = st.sidebar.slider(
    "Chunk Size (sentences)",
    min_value=1,
    max_value=5,
    value=3,
    help="Number of sentences per comparison chunk"
)

st.sidebar.markdown("""
### 📊 Similarity Guidelines
- **0.90+**: Very high similarity
- **0.80-0.89**: High similarity
- **0.70-0.79**: Moderate similarity
- **0.60-0.69**: Low similarity
- **Below 0.60**: Different content
""")

# File upload
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Paper 1 (Source)")
    file1 = st.file_uploader("Upload first research paper (PDF or TXT)", type=['pdf', 'txt'], key="file1")

with col2:
    st.subheader("📄 Paper 2 (Compare)")
    file2 = st.file_uploader("Upload second research paper (PDF or TXT)", type=['pdf', 'txt'], key="file2")

if st.button("🔍 Detect Plagiarism", type="primary", use_container_width=True):
    if file1 is None or file2 is None:
        st.error("Please upload both research papers!")
    else:
        with st.spinner("Processing papers and detecting plagiarism..."):
            # Load model
            model = load_model()
            
            # Extract text
            if file1.type == "application/pdf":
                text1 = extract_text_from_pdf(file1)
            else:
                text1 = file1.read().decode('utf-8')
            
            if file2.type == "application/pdf":
                text2 = extract_text_from_pdf(file2)
            else:
                text2 = file2.read().decode('utf-8')
            
            if not text1 or not text2:
                st.error("Failed to extract text from one or both papers!")
            else:
                # Preprocess
                text1 = preprocess_text(text1)
                text2 = preprocess_text(text2)
                
                # Split into chunks
                chunks1 = split_into_chunks(text1, chunk_size)
                chunks2 = split_into_chunks(text2, chunk_size)
                
                st.info(f"Paper 1: {len(chunks1)} chunks | Paper 2: {len(chunks2)} chunks")
                
                # Generate embeddings
                with st.spinner("Generating embeddings..."):
                    embeddings1 = model.encode(chunks1, show_progress_bar=False)
                    embeddings2 = model.encode(chunks2, show_progress_bar=False)
                
                # Calculate similarity
                similarity_matrix = calculate_similarity_matrix(embeddings1, embeddings2)
                
                # Get statistics
                stats = calculate_overall_plagiarism(similarity_matrix, similarity_threshold)
                
                # Display results
                st.success("✅ Analysis Complete!")
                
                # Overall statistics
                st.markdown("---")
                st.header("📊 Overall Plagiarism Analysis")
                
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric(
                        "Plagiarism Detected",
                        f"{stats['plagiarism_percentage']:.1f}%",
                        delta=None
                    )
                with metric_cols[1]:
                    st.metric(
                        "Plagiarized Chunks",
                        f"{stats['plagiarized_chunks']}/{stats['total_chunks']}"
                    )
                with metric_cols[2]:
                    st.metric(
                        "Avg Plagiarism Score",
                        f"{stats['avg_plagiarism_score']:.3f}"
                    )
                with metric_cols[3]:
                    st.metric(
                        "Overall Avg Similarity",
                        f"{stats['overall_avg_similarity']:.3f}"
                    )
                
                # Severity assessment
                if stats['plagiarism_percentage'] > 30:
                    st.error("🚨 **HIGH PLAGIARISM DETECTED** - Significant portions match!")
                elif stats['plagiarism_percentage'] > 15:
                    st.warning("⚠️ **MODERATE PLAGIARISM** - Some suspicious similarities found.")
                elif stats['plagiarism_percentage'] > 5:
                    st.info("ℹ️ **LOW PLAGIARISM** - Minor similarities detected.")
                else:
                    st.success("✅ **MINIMAL PLAGIARISM** - Papers appear original.")
                
                # Similar segments
                similar_segments = find_similar_segments(
                    chunks1, chunks2, similarity_matrix, similarity_threshold
                )
                
                if similar_segments:
                    st.markdown("---")
                    st.header(f"🔎 Similar Segments Found ({len(similar_segments)})")
                    
                    # Sort by similarity
                    similar_segments.sort(key=lambda x: x[2], reverse=True)
                    
                    # Show top matches
                    num_show = min(10, len(similar_segments))
                    st.markdown(f"*Showing top {num_show} matches*")
                    
                    for idx, (chunk1, chunk2, score) in enumerate(similar_segments[:num_show], 1):
                        with st.expander(f"Match #{idx} - Similarity: {score:.3f} ({score*100:.1f}%)"):
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.markdown("**From Paper 1:**")
                                st.write(chunk1[:500] + ("..." if len(chunk1) > 500 else ""))
                            with col_b:
                                st.markdown("**From Paper 2:**")
                                st.write(chunk2[:500] + ("..." if len(chunk2) > 500 else ""))
                    
                    # Download report
                    st.markdown("---")
                    report_data = []
                    for chunk1, chunk2, score in similar_segments:
                        report_data.append({
                            'Similarity Score': f"{score:.3f}",
                            'Paper 1 Segment': chunk1[:200] + "...",
                            'Paper 2 Segment': chunk2[:200] + "..."
                        })
                    
                    df_report = pd.DataFrame(report_data)
                    csv = df_report.to_csv(index=False)
                    
                    st.download_button(
                        "📥 Download Full Report (CSV)",
                        csv,
                        "plagiarism_report.csv",
                        "text/csv",
                        key='download-csv'
                    )
                else:
                    st.success("No significant similar segments found above the threshold!")

# Instructions
with st.expander("📖 How to Use This Tool"):
    st.markdown("""
    ### Step-by-Step Guide:
    
    1. **Upload Papers**: Upload two research papers (PDF or TXT format)
    2. **Adjust Settings**: Use the sidebar to set similarity threshold and chunk size
    3. **Click Detect**: Press the "Detect Plagiarism" button
    4. **Review Results**: Examine the overall statistics and similar segments
    5. **Download Report**: Export the detailed findings as a CSV file
    
    ### How It Works:
    
    - **Embeddings**: Converts text into high-dimensional vectors that capture semantic meaning
    - **Chunking**: Divides papers into overlapping segments for comparison
    - **Similarity**: Uses cosine similarity to measure how close two chunks are in meaning
    - **Threshold**: Only segments above the threshold are flagged as potentially plagiarized
    
    ### Tips for Best Results:
    
    - Use higher thresholds (0.80+) for stricter detection
    - Larger chunk sizes capture more context but may miss small instances
    - Review flagged segments manually for final judgment
    """)

st.markdown("---")
st.caption("Built with Sentence Transformers & Streamlit | Semantic similarity-based plagiarism detection")