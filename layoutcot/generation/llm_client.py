import re
import time
import os

import openai


class LLMClient:
    def __init__(self, model: str, api_key: str, api_base: str,
                 max_retries: int = 5, retry_delay: float = 2.0):
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.is_reasoning_model = "deepseek" in model.lower() or "r1" in model.lower()
        self.api_key = api_key or os.getenv("LAYOUTCOT_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        self.api_base = api_base or os.getenv("LAYOUTCOT_API_BASE") or os.getenv("OPENAI_API_BASE") or ""
        if self.api_key:
            openai.api_key = self.api_key
        if self.api_base:
            openai.api_base = self.api_base

    def chat(self, messages: list, user_id: str = "test") -> str:
        if not self.api_key:
            raise RuntimeError(
                "Missing LLM API key. Set LAYOUTCOT_API_KEY or OPENAI_API_KEY, "
                "or pass api_key in a private local config."
            )
        delay = self.retry_delay * (3 if self.is_reasoning_model else 1)
        for attempt in range(self.max_retries):
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    user=user_id,
                    messages=messages,
                )
                if response and hasattr(response, "choices") and len(response.choices) > 0:
                    return response.choices[0].message.content or ""
                print(f"Invalid response: {response}")
            except Exception as e:
                print(f"LLM error (attempt {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
        return ""

    def generate_layout(self, prompt: str, max_attempts: int = 3) -> str:
        messages = [{"role": "user", "content": prompt + "\n Do not include any explanation!"}]
        for attempt in range(max_attempts):
            response = self.chat(messages)
            if not response:
                time.sleep(1)
                continue
            extracted = self._extract_html_from_response(response)
            if extracted:
                return extracted
            print(f"Response missing <html> (attempt {attempt+1}), retrying...")
            time.sleep(1)
        return response

    @staticmethod
    def _extract_html_from_response(response: str) -> str:
        if not response:
            return ""
        if "<html>" in response and "</html>" in response:
            match = re.search(r'(<html>.*?</html>)', response, re.DOTALL)
            if match:
                return match.group(1)
        if "<html" in response and "</html>" in response:
            match = re.search(r'(<html[^>]*>.*?</html>)', response, re.DOTALL)
            if match:
                return match.group(1)
        md_match = re.search(r'```(?:html)?\s*(.*?)\s*```', response, re.DOTALL)
        if md_match:
            inner = md_match.group(1)
            if "<html" in inner:
                html_match = re.search(r'(<html[^>]*>.*?</html>)', inner, re.DOTALL)
                if html_match:
                    return html_match.group(1)
            if "<body>" in inner or '<div class=' in inner:
                return "<html>\n<body>\n" + inner + "\n</body>\n</html>"
        if '<div class="canvas"' in response:
            match = re.search(r'(<div class="canvas".*?)(?:</html>|$)', response, re.DOTALL)
            if match:
                return "<html>\n<body>\n" + match.group(1) + "\n</body>\n</html>"
        return ""
