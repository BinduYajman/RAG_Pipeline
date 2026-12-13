from google import genai


class GeminiGenerator:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        """Generate an answer from a fully constructed prompt."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        answer = getattr(response, "text", None)
        if not answer:
            raise RuntimeError("Gemini returned an empty generation response.")
        return answer.strip()
