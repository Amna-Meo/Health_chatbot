# General Health Query Chatbot

A prompt-engineered chatbot that answers general health questions using Mistral-7B-Instruct with built-in safety filters.

## Features

- Friendly, clear health information responses
- AI-powered safety guardrails for emergency detection
- Pydantic-based risk classification
- No API costs (runs locally with open-source model)
- Disclaimers to avoid harmful medical advice

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your Hugging Face token:
```bash
cp .env.example .env
# Edit .env and add your HF token
```

Or set it as an environment variable:
```bash
export HF_TOKEN="your_huggingface_token"
```

Get your token from: https://huggingface.co/settings/tokens

## Usage

Run the chatbot:
```bash
python health_chatbot_mistral.py
```

### Example Queries

- "What causes a sore throat?"
- "Is paracetamol safe for children?"
- "How can I improve my sleep quality?"
- "What are the symptoms of dehydration?"

### Commands

- `quit` or `exit` - Exit the chatbot

## Safety Features

1. **AI Guardrails**: Uses the model itself to classify risky queries (emergencies, dosages, severe symptoms)
2. **Two-Step Process**: Safety check before generating response
3. **Professional Referral**: Encourages consulting healthcare professionals for serious concerns
4. **No Diagnosis**: Never attempts to diagnose conditions or prescribe medications

## Important Notice

⚠️ This chatbot provides general health information only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.
