"""
General Health Query Chatbot using Mistral-7B-Instruct
Free open-source alternative using Hugging Face models
"""

import os
from transformers import pipeline, AutoTokenizer
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()


class HealthSafetyOutput(BaseModel):
    is_risky: bool
    reasoning: str


class HealthChatbotMistral:
    def __init__(self, hf_token=None):
        """Initialize the chatbot with Mistral model"""
        self.hf_token = hf_token or os.getenv("HF_TOKEN")

        if not self.hf_token:
            raise ValueError(
                "HF_TOKEN is not set. Please set it as an environment variable:\n"
                "export HF_TOKEN='your_huggingface_token'"
            )

        print("Loading Mistral-7B-Instruct model... This may take a few minutes.")

        model_name = "mistralai/Mistral-7B-Instruct-v0.2"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=self.hf_token)

        self.chatbot_model = pipeline(
            "text-generation",
            model=model_name,
            max_new_tokens=200,
            max_length=None,
            temperature=0.5,
            token=self.hf_token,
            pad_token_id=self.tokenizer.eos_token_id
        )

        print("Model loaded successfully!\n")

    def health_guardrail(self, user_input: str) -> HealthSafetyOutput:
        """Check if the query is risky or requires immediate medical attention"""
        prompt = f"""You are a strict health safety classifier.

Classify the user query.

Return ONLY in this format:
is_risky: True/False
reasoning: <short reason>

Rules:
- Risky = emergency, dosage, severe symptoms, self-harm
- Safe = general health questions

Query: {user_input}
"""

        result = self.chatbot_model(prompt)[0]["generated_text"]

        # Simple parsing
        is_risky = "true" in result.lower()

        return HealthSafetyOutput(
            is_risky=is_risky,
            reasoning=result
        )

    def health_agent(self, user_input: str) -> str:
        """Generate health information response"""
        prompt = f"""You are a friendly health assistant.

Rules:
- Only give general health information
- Do NOT give dosage or prescriptions
- Do NOT diagnose
- Suggest doctor if needed

User: {user_input}
Assistant:"""

        response = self.chatbot_model(prompt)[0]["generated_text"]

        # Clean response (remove prompt echo)
        if "Assistant:" in response:
            return response.split("Assistant:")[-1].strip()
        return response.strip()

    def chat(self, user_input: str) -> str:
        """Process user input and return response"""
        # Step 1: Guardrail check
        guardrail_result = self.health_guardrail(user_input)

        if guardrail_result.is_risky:
            return "⚠️ This may be a serious health concern. Please consult a doctor or visit a hospital immediately."

        # Step 2: Normal response
        answer = self.health_agent(user_input)
        return answer


def main():
    """Main function to run the chatbot"""
    print("=" * 60)
    print("🩺 Health Chatbot (Mistral-7B)")
    print("=" * 60)
    print("\nThis chatbot provides general health information only.")
    print("Always consult healthcare professionals for medical advice.\n")
    print("Commands: 'exit' or 'quit' to stop\n")

    try:
        # Initialize chatbot
        chatbot = HealthChatbotMistral()

        # Main loop
        while True:
            user_input = input("👤 You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye! Stay healthy.")
                break

            print("\n🤖 Bot: ", end="")
            response = chatbot.chat(user_input)
            print(response, "\n")

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye! Stay healthy.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
