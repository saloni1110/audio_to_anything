# 🎙️ STT - Speech-to-Text & Audio-to-Anything Pipeline

A comprehensive Speech-to-Text (STT) project that transcribes audio files using Whisper and generates multiple content formats from transcripts. The project includes a fine-tuned Whisper model trained on TED talks and a Streamlit web application for easy interaction.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Training](#model-training)
- [Components](#components)
- [Requirements](#requirements)
- [Configuration](#configuration)

## ✨ Features

### Core Functionality
- **Audio Transcription**: Transcribe audio files (MP3, WAV, M4A) using OpenAI Whisper
- **Fine-tuned Model**: Custom Whisper-small model fine-tuned on TED talks dataset
- **Content Generation**: Generate 11+ different content types from transcripts:
  - **Education**: Summary, Quiz, Glossary, Blog, Slides
  - **Business**: Todos, Notes, Sentiment Analysis
  - **Social Media**: Twitter Threads, LinkedIn Posts, Quotes

### Web Application
- **Streamlit Interface**: User-friendly web app for audio processing
- **Real-time Transcription**: Upload and transcribe audio files instantly
- **Multi-format Export**: Download results as JSON

### Model Training Pipeline
- **Dataset Building**: Automated dataset creation from TED audio files
- **Audio Chunking**: Splits long audio into 30-second training segments
- **Fine-tuning**: Custom training pipeline for Whisper models

## 📁 Project Structure

```
STT/
├── app.py                      # Streamlit web application
├── transcribe.py               # Audio transcription module
├── audio_to_anything.py        # Content generation module
├── finetune_whisper_ted.py    # Model fine-tuning script
├── build_dataset.py            # Dataset building script
├── generate_pseudo_labels.py   # Label generation
├── models/
│   └── whisper-small-ted-finetuned/  # Fine-tuned model
├── ted_audio/                  # TED talk audio files
├── ted_dataset_hf/             # HuggingFace dataset
├── perfect_dataset/            # Processed dataset
└── venv/                       # Virtual environment
```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- FFmpeg (optional, for audio processing)
- OpenAI API key (for content generation)

### Setup

1. **Clone the repository** (or navigate to the project directory)

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

If `requirements.txt` doesn't exist, install core packages:
```bash
pip install openai-whisper
pip install streamlit
pip install librosa
pip install numpy
pip install transformers
pip install datasets
pip install torch
pip install openai
pip install python-dotenv
pip install evaluate
```

4. **Set up environment variables**:
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_api_key_here
```

## 💻 Usage

### Web Application

1. **Start the Streamlit app**:
```bash
streamlit run app.py
```

2. **Use the interface**:
   - Upload or select an audio file (MP3, WAV, M4A)
   - Click "Transcribe" to generate transcript
   - Select desired output formats (Summary, Quiz, etc.)
   - Click "Generate" to create content
   - Download results as JSON

### Command Line

#### Transcribe Audio
```bash
python transcribe.py
```

#### Generate Content from Audio
```bash
python audio_to_anything.py
```

## 🎓 Model Training

### Building the Dataset

1. **Prepare audio files**: Place TED talk audio files in `ted_audio/` directory

2. **Generate pseudo labels** (if needed):
```bash
python generate_pseudo_labels.py
```

3. **Build HuggingFace dataset**:
```bash
python build_dataset.py
```

This script:
- Loads batch JSON files (`ted_pseudo_labels_batch_*.json`)
- Validates audio files and transcripts
- Chunks long audio into 30-second segments
- Creates aligned text chunks
- Saves dataset to `ted_dataset_hf/`

### Fine-tuning Whisper

1. **Run fine-tuning**:
```bash
python finetune_whisper_ted.py
```

Training configuration:
- **Base Model**: `openai/whisper-small.en`
- **Batch Size**: 4 × 4 gradient accumulation = 16 effective
- **Learning Rate**: 1e-4
- **Epochs**: 5
- **Audio Length**: 30 seconds per chunk
- **Encoder**: Frozen (decoder-only training)

2. **Model output**: Saved to `models/whisper-small-ted-finetuned/`

### Training Features
- **Audio Chunking**: Automatically splits long talks into 30-second segments
- **Text Alignment**: Aligns text chunks with audio segments
- **Custom Data Collator**: Handles variable-length audio and text
- **Evaluation**: WER (Word Error Rate) metric tracking

## 🔧 Components

### `transcribe.py`
- Loads audio files using librosa (no FFmpeg required)
- Uses Whisper model for transcription
- Supports multiple audio formats
- Returns plain text transcript

### `audio_to_anything.py`
- Takes transcript as input
- Uses OpenAI GPT-4o-mini for content generation
- Generates 11+ content types:
  - Summary, Quiz, Glossary, Blog, Slides
  - Todos, Notes, Sentiment
  - Twitter, LinkedIn, Quotes
- Returns dictionary of generated content

### `app.py`
- Streamlit web interface
- Three-step workflow:
  1. Audio input and transcription
  2. Output selection (11 options)
  3. Results display and export
- Session state management
- JSON export functionality

### `build_dataset.py`
- Processes batch JSON files
- Validates audio files and transcripts
- Chunks audio into 30-second segments
- Creates HuggingFace Dataset
- Handles text alignment with audio chunks

### `finetune_whisper_ted.py`
- Loads chunked dataset
- Preprocesses audio and text
- Fine-tunes Whisper model
- Saves checkpoints and final model
- Includes evaluation metrics

## 📦 Requirements

### Core Dependencies
- `openai-whisper`: Audio transcription
- `streamlit`: Web application framework
- `librosa`: Audio processing
- `numpy`: Numerical operations
- `transformers`: HuggingFace transformers
- `datasets`: HuggingFace datasets
- `torch`: PyTorch for model training
- `openai`: OpenAI API client
- `python-dotenv`: Environment variable management
- `evaluate`: Model evaluation metrics

### Optional
- `ffmpeg`: For additional audio format support
- CUDA: For GPU acceleration during training

## ⚙️ Configuration

### Model Configuration
Edit `finetune_whisper_ted.py` to adjust:
- `BATCH_SIZE`: Training batch size
- `LEARNING_RATE`: Learning rate
- `NUM_EPOCHS`: Number of training epochs
- `MAX_AUDIO_LENGTH`: Audio chunk length (default: 30 seconds)

### Dataset Configuration
Edit `build_dataset.py` to adjust:
- `CHUNK_LENGTH_SEC`: Chunk duration (default: 30 seconds)
- `MIN_TEXT_LENGTH`: Minimum characters per chunk
- `MAX_TEXT_LENGTH`: Maximum characters per chunk

### Content Generation
Edit `audio_to_anything.py` to:
- Modify prompts for different output types
- Change OpenAI model (default: `gpt-4o-mini`)
- Adjust `max_tokens` and `temperature`

## 📊 Dataset Information

### TED Talks Dataset
- **Source**: TED talk audio files
- **Format**: MP3 files
- **Processing**: Chunked into 30-second segments
- **Text Alignment**: Proportional text splitting based on audio duration

### Dataset Statistics
- Multiple training chunks per talk
- Average chunk duration: ~30 seconds
- Text length per chunk: 50-1000 characters
- Validation split: 10% (configurable)

## 🎯 Use Cases

1. **Educational Content Creation**
   - Generate quizzes from lecture recordings
   - Create summaries and glossaries
   - Produce study materials

2. **Business Applications**
   - Meeting transcription and notes
   - Action item extraction
   - Sentiment analysis

3. **Content Marketing**
   - Blog posts from podcasts
   - Social media content
   - Presentation slides

4. **Research & Analysis**
   - Transcript analysis
   - Content extraction
   - Multi-format export

## 🔍 Troubleshooting

### Common Issues

1. **Audio file not found**
   - Ensure audio files are in the project directory
   - Check file paths in batch JSON files

2. **Model loading errors**
   - Verify model path in `transcribe.py`
   - Check if fine-tuned model exists in `models/`

3. **OpenAI API errors**
   - Verify API key in `.env` file
   - Check API quota and billing

4. **Training errors**
   - Ensure sufficient disk space for checkpoints
   - Check GPU memory if using CUDA
   - Verify dataset format and paths

## 📝 Notes

- The fine-tuned model is optimized for TED talk-style audio
- Default Whisper model is "tiny" for faster transcription
- Content generation uses GPT-4o-mini for cost efficiency
- All outputs are exported as JSON for easy integration

## 🤝 Contributing

This is a personal project, but suggestions and improvements are welcome!

## 📄 License

This project is for educational and research purposes.

---

**Built with**: Whisper, Streamlit, OpenAI GPT, HuggingFace Transformers

