"""LLM客户端模块"""
import requests
from loguru import logger


class DeepSeekLLM:
    """自定义DeepSeek LLM客户端"""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com/v1"):
        self.api_key = api_key
        self.base_url = base_url

    def invoke(self, system_prompt: str, user_message: str):
        """调用DeepSeek API"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.7,
            "max_tokens": 2000
        }

        try:
            response = requests.post(f"{self.base_url}/chat/completions",
                                     headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            return type('Response', (), {'content': result['choices'][0]['message']['content']})()
        except Exception as e:
            logger.error(f"DeepSeek API调用失败: {e}")
            # 返回一个模拟响应
            return type('Response', (), {'content': f"API调用失败: {str(e)}"})()