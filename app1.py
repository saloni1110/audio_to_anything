import streamlit as st
import json
import os
import sys
from datetime import datetime

# FIXED IMPORTS - All at top!
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("dotenv not installed - using env vars")

# Modular imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcribe1 import transcribe_audio, is_finetuned_model_available
from audio_to_anything1 import generate_content

# Page config
st.set_page_config(page_title="Audio-to-Anything v2.0", layout="wide", page_icon="🎙️")

st.title("🎙️ Audio-to-Anything v2.0")
st.markdown("**Whisper → audio_to_anything.py → 11 Selected Outputs**")

# Session state
if 'transcript' not in st.session_state: st.session_state.transcript = None
if 'outputs' not in st.session_state: st.session_state.outputs = {}

# Sidebar: Files + Model Selection
with st.sidebar:
    st.subheader("📁 Audio Files")
    audio_files = [f for f in os.listdir(".") if f.lower().endswith(('.mp3', '.wav', '.m4a'))]
    selected_audio = st.selectbox("🎵 Select Audio", audio_files) if audio_files else None
    
    # Model Selection
    st.markdown("---")
    st.subheader("🤖 Model Selection")
    
    model_type = st.radio(
        "Model Type:",
        options=["base_whisper", "finetuned"],
        format_func=lambda x: "Base Whisper" if x == "base_whisper" else "Fine-tuned TED",
        index=0
    )
    
    if model_type == "base_whisper":
        model_size = st.selectbox(
            "Model Size:",
            options=["tiny", "base", "small", "medium", "large"],
            index=0
        )
    else:
        if is_finetuned_model_available():
            st.success("✅ Fine-tuned model available")
            model_size = "small"
        else:
            st.error("❌ Fine-tuned model not found")
            st.info("Using Base Whisper instead")
            model_type = "base_whisper"
            model_size = "tiny"

# STEP 1: Audio + Transcribe
col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("🎤 Step 1: Audio Input")
    if selected_audio and os.path.exists(selected_audio):
        st.audio(selected_audio)
        st.caption(f"**{selected_audio}**")
        
        if st.button("🔄 Transcribe (transcribe.py)", type="primary", use_container_width=True):
            with st.spinner(f"🎤 Transcribing with {model_type} ({model_size})..."):
                st.session_state.transcript = transcribe_audio(selected_audio, model_type, model_size)
                st.rerun()
    else:
        st.warning("📁 Add MP3/WAV files")

with col2:
    st.header("📊 Status")
    if st.session_state.transcript:
        st.metric("Transcript", f"{len(st.session_state.transcript):,} chars")
        st.success("✅ Ready for 11 outputs!")
    else:
        st.info("👆 Transcribe first")

# STEP 2: EXACTLY 11 OUTPUTS
if st.session_state.transcript:
    st.subheader("🎯 Step 2: Select 11 Outputs")
    
       
    # 🎓 Education (3-6)
    st.caption("### 🎓 **Education**")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: summary = st.checkbox("📋 **Summary**", key="summary")
    with col2: quiz = st.checkbox("❓ **Quiz**", key="quiz")
    with col3: glossary = st.checkbox("📚 **Glossary**", key="glossary")
    with col4: blog = st.checkbox("✍️ **Blog**", key="blog")
    with col5: slides = st.checkbox("📊 **Slides**", key="slides")
    
    # 💼 Business (7-9)
    st.caption("### 💼 **Business**")
    col1, col2, col3 = st.columns(3)
    with col1: todos = st.checkbox("✅ **Todos**", key="todos")
    with col2: notes = st.checkbox("📝 **Notes**", key="notes")
    with col3: sentiment = st.checkbox("📈 **Sentiment**", key="sentiment")
    
    # 📱 Social (10-11)
    st.caption("### 📱 **Social Media**")
    col1, col2, col3 = st.columns(3)
    with col1: twitter = st.checkbox("🐦 **Twitter**", key="twitter")
    with col2: linkedin = st.checkbox("💼 **LinkedIn**", key="linkedin")
    with col3: quotes = st.checkbox("💬 **Quotes**", key="quotes")
    
    # Generate Button
    selected_options = {
        "summary": summary, "quiz": quiz, "glossary": glossary, "blog": blog, 
        "slides": slides, "todos": todos, "notes": notes, "sentiment": sentiment,
        "twitter": twitter, "linkedin": linkedin, "quotes": quotes
    }
    selected_count = sum(selected_options.values())
    
    if selected_count > 0:
        col1, col2 = st.columns([3, 1])
        col1.metric("Selected", selected_count, "of 11")
        if col2.button(f"✨ Generate {selected_count} Outputs", type="primary", use_container_width=True):
            with st.spinner(f"🧠 audio_to_anything.generate_content({selected_count})..."):
                st.session_state.outputs = generate_content(st.session_state.transcript, selected_options)
                st.rerun()
    else:
        st.info("☑️ Select from 11 outputs")

# STEP 3: Results
if st.session_state.outputs:
    st.subheader(f"🎉 Results: {len(st.session_state.outputs)} / 11 Outputs")
    
    # Dynamic cards
    num_cols = 2
    cols = st.columns(num_cols)
    
    for i, (key, content) in enumerate(st.session_state.outputs.items()):
        with cols[i % num_cols]:
            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #f0f4f8 0%, #d9e2ec 100%); 
                padding: 20px; border-radius: 12px; 
                border-left: 5px solid #4299e1; margin: 10px 0;
                box-shadow: 0 4px 12px rgba(0,0,0,0.08);
            '>
                <h4 style='margin: 0 0 12px 0; color: #2b6cb0;'>
                    <strong>{key.replace('_', ' ').title()}</strong>
                </h4>
                <div style='max-height: 300px; overflow-y: auto; white-space: pre-wrap; font-size: 14px; line-height: 1.6; color: #2b6cb0'>
                    {content}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # JSON Export
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_data = {
        "timestamp": timestamp,
        "pipeline": "app.py → audio_to_anything → transcribe",
        "audio_file": selected_audio,
        "model_type": model_type,
        "model_size": model_size,
        "total_available": 11,
        "generated": len(st.session_state.outputs),
        "outputs": st.session_state.outputs
    }
    
    st.markdown("---")
    st.download_button(
        label=f"💾 Download JSON ({sum(len(str(v)) for v in st.session_state.outputs.values()):,} chars)",
        data=json.dumps(export_data, indent=2),
        file_name=f"audio_to_anything_11outputs_{timestamp}.json",
        mime="application/json",
        use_container_width=True
    )
    
    st.success(f"✅ **{len(st.session_state.outputs)} / 11 outputs complete!**")

# Footer
st.markdown("""
---
<div style='text-align: center; padding: 20px; color: #666; font-size: 14px;'>
    <strong>🎙️ Audio-to-Anything v2.0 (11 Outputs)</strong><br>
    app.py → <code>audio_to_anything.generate_content()</code> → <code>transcribe_audio()</code><br>
    <em>Summary | Quiz | Glossary | Blog | Slides | Todos | Notes | Sentiment | Twitter | LinkedIn | Quotes</em>
</div>
""", unsafe_allow_html=True)