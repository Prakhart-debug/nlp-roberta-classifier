import streamlit as st
from streamlit_chat import message
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

st.set_page_config(
    page_title="🔍 Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .info-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stChatInput {
        border-radius: 20px;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "./models" 
# Required model files
REQUIRED_FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json"
]

# Check for model files
model_file_exists = os.path.exists(os.path.join(MODEL_PATH, "model.safetensors")) or \
                   os.path.exists(os.path.join(MODEL_PATH, "pytorch_model.bin"))

missing_files = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(MODEL_PATH, f))]

if missing_files or not model_file_exists:
    st.error(f"""
    ⚠️ **Model files not found in current directory!**

    Missing files: {', '.join(missing_files) if missing_files else 'Model weights file'}

    Make sure all model files are in the same folder as app.py!
    """)
    st.stop()

device = "cuda" if torch.cuda.is_available() else "cpu"

# ================= MODEL LOADING ======================
@st.cache_resource
def load_model():
    """Load the fine-tuned model and tokenizer from current directory"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, 
            local_files_only=True,
            use_fast=False  # Avoid tokenizer compatibility issues
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH, 
            local_files_only=True
        ).to(device)
        model.eval()
        return tokenizer, model, None
    except Exception as e:
        return None, None, str(e)

with st.spinner("🔄 Loading model from current directory..."):
    tokenizer, model, error = load_model()

if error:
    st.error(f"❌ **Error loading model:** {error}")
    st.stop()

# ================= SIDEBAR INFO =======================
with st.sidebar:
    st.markdown("### 📊 Model Information")
    st.info(f"""
    **Model:** DeBERTa-v3-base (Fine-tuned)
    **Task:** Fake News Classification
    **Device:** {device.upper()}
    **Location:** Current Directory
    **Status:** ✅ Ready
    """)

    st.markdown("---")

    st.markdown("### ⚙️ Settings")

    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.5,
        max_value=0.95,
        value=0.70,
        step=0.05,
        help="Minimum confidence to classify as Fake/Real"
    )

    temperature = st.slider(
        "Temperature (Calibration)",
        min_value=1.0,
        max_value=5.0,
        value=2.5,
        step=0.5,
        help="Higher = less confident predictions. Reduces overconfidence."
    )

    st.markdown("---")

    st.markdown("### 📝 Instructions")
    st.markdown("""
    1. Enter a news headline or article
    2. AI will classify it as:
       -🔴 "Very Likely Fake"

-🟠 "Probably Fake" 

-🟢 "Very Likely Real"

-🟢 "Probably Real" 

-🟡 "Uncertain"
                
    3. View confidence scores

    **Tips:**
    - Increase temperature if predictions seem too confident
    - Lower threshold for stricter classification
    """)

    st.markdown("---")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# ================= MAIN HEADER ========================
st.markdown('<h1 class="main-header">🔍 Fake News Detector</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Powered by DeBERTa-v3 Fine-tuned on WELFake Dataset</p>", unsafe_allow_html=True)

# ================= PREDICTION FUNCTION ================
def classify_news(text, temp=2.5):
    """Classify news article as fake or real with temperature scaling"""
    if not text or len(text.strip()) < 10:
        return "⚠️ **Invalid Input**", 0.0, 0.0, 0.0

    # Tokenize input
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=512  # Increased from 256 for better context
    ).to(device)

    # Get prediction with temperature scaling
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

        # Apply temperature scaling to reduce overconfidence
        scaled_logits = logits / temp
        probs = torch.softmax(scaled_logits, dim=1)[0]

    # FIXED LABELS: Real=probs[0], Fake=probs[1]
    real_prob = float(probs[0]) * 100
    fake_prob = float(probs[1]) * 100

    # More nuanced classification
    if fake_prob > 85:
        label = "🔴 **VERY LIKELY FAKE NEWS**"
    elif fake_prob > confidence_threshold * 100:
        label = "🟠 **PROBABLY FAKE NEWS**"
    elif real_prob > 85:
        label = "🟢 **VERY LIKELY REAL NEWS**"
    elif real_prob > confidence_threshold * 100:
        label = "🟢 **PROBABLY REAL NEWS**"
    else:
        label = "🟡 **UNCERTAIN - Manual Fact-Check Required**"

    return label, max(fake_prob, real_prob), fake_prob, real_prob

# ================= SESSION STATE ======================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ================= STATISTICS DISPLAY =================
if len(st.session_state.messages) > 0:
    total_checks = len([m for m in st.session_state.messages if m["role"] == "assistant"])
    fake_count = len([m for m in st.session_state.messages if m["role"] == "assistant" and "🔴" in m["content"]]) + \
                 len([m for m in st.session_state.messages if m["role"] == "assistant" and "🟠" in m["content"]])
    real_count = len([m for m in st.session_state.messages if m["role"] == "assistant" and "🟢" in m["content"]])
    uncertain_count = len([m for m in st.session_state.messages if m["role"] == "assistant" and "🟡" in m["content"]])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Checks", total_checks)
    with col2:
        st.metric("Real News", real_count, delta_color="normal")
    with col3:
        st.metric("Fake News", fake_count, delta_color="inverse")
    with col4:
        st.metric("Uncertain", uncertain_count, delta_color="off")

    st.markdown("---")

# ================= CHAT DISPLAY =======================
st.markdown("### 💬 Detection History")

chat_container = st.container()
with chat_container:
    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            message(msg["content"], is_user=True, key=f"user_{idx}")
        else:
            message(msg["content"], is_user=False, key=f"assistant_{idx}")

# ================= INPUT SECTION ======================
st.markdown("---")

# Example buttons
st.markdown("**Try these examples:**")
col1, col2, col3 = st.columns(3)

examples = [
    "Scientists discover cure for all cancers using this one simple trick!",
    "Federal Reserve raises interest rates by 0.25% to combat inflation",
    "SHOCKING: Vaccines contain microchips for government mind control"
]

for col, example in zip([col1, col2, col3], examples):
    if col.button(f"📰 Example {examples.index(example) + 1}", key=f"ex_{examples.index(example)}"):
        st.session_state.example_text = example

# Main input
user_input = st.chat_input("🔎 Enter news headline or article text here...")

# Handle example button click
if "example_text" in st.session_state:
    user_input = st.session_state.example_text
    del st.session_state.example_text

# Process input
if user_input:
    # Add user message
    st.session_state.messages.append({
        "role": "user", 
        "content": user_input
    })

    # Get prediction with temperature
    with st.spinner("🤔 Analyzing..."):
        label, confidence, fake_prob, real_prob = classify_news(user_input, temperature)

    # Format response
    response = f"""{label}

**Overall Confidence:** {confidence:.2f}%

**Detailed Breakdown:**
- Fake News Probability: {fake_prob:.2f}%
- Real News Probability: {real_prob:.2f}%

*Temperature: {temperature} | Threshold: {confidence_threshold*100:.0f}%*
"""

    # Add assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()

# ================= FOOTER =============================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #999; padding: 1rem;'>
    <p>⚠️ <strong>Disclaimer:</strong> This is an AI model and may make mistakes. Always verify important information with credible sources.</p>
    <p>Built with Streamlit • Powered by DeBERTa-v3 • Temperature Calibrated</p>
</div>
""", unsafe_allow_html=True)
