# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import base64
import openai
import numpy as np
from PIL import Image
from typing import Union, Optional
from openai import OpenAI, ChatCompletion


class GPT_Client:
    def __init__(self, model_name: str = "gpt-3.5-turbo") -> None:
        self.model_name = model_name

    def chat(self, messages, json_mode: bool = False, temperature: float = 0.0) -> tuple[str, ChatCompletion]:
        self.client = OpenAI()
        openai.api_key = os.environ.get("OPENAI_API_KEY")
        chat_completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"} if json_mode else None,
            temperature=temperature,
        )
        response = chat_completion.choices[0].message.content
        return response, chat_completion

    def one_step_chat(
        self, text, system_msg: str = None, json_mode=False, temperature: float = 0.0
    ) -> tuple[str, ChatCompletion]:
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": text})
        return self.chat(messages, json_mode=json_mode, temperature=temperature)


class CLAUDE_Client:
    """Claude client using direct Anthropic API (not Vertex AI)."""

    def __init__(self, model_name: str = "claude-sonnet-4-20250514") -> None:
        self.model_name = model_name

    def chat(self, messages, sys_msg=None, temperature: float = 0.0):
        from anthropic import Anthropic
        self.client = Anthropic()

        message = self.client.messages.create(
            model=self.model_name,
            system=sys_msg or "",
            messages=messages,
            temperature=temperature,
            max_tokens=4096,
        )
        response = message.content[0].text
        return response, message

    def one_step_chat(
        self, text, system_msg: str = None, temperature: float = 0.0
    ):
        messages = []
        messages.append({"role": "user", "content": text})
        return self.chat(messages, system_msg=system_msg, temperature=temperature)


class CLAUDE_Vertex_Client:
    """Claude client using Vertex AI (original implementation)."""

    def __init__(self, model_name: str = "claude-3-7-sonnet@20250219") -> None:
        self.model_name = model_name

    def chat(self, messages, sys_msg=None, temperature: float = 0.0):
        from anthropic import AnthropicVertex
        self.client = AnthropicVertex(
            region=os.environ.get("GOOGLE_CLOUD_LOCATION"),
            project_id=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        )
        message = self.client.messages.create(
            model=self.model_name,
            system=sys_msg,
            messages=messages,
            temperature=temperature,
        )
        response = message.content[0].text
        return response, message

    def one_step_chat(
        self, text, system_msg: str = None, temperature: float = 0.0
    ):
        messages = []
        messages.append({"role": "user", "content": text})
        return self.chat(messages, system_msg=system_msg, temperature=temperature)


class GPT4V_Client:
    def __init__(self, model_name: str = "gpt-4o", max_tokens: int = 512):
        self.model_name = model_name
        self.max_tokens = max_tokens

    def encode_image(self, path: str):
        with open(path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def one_step_chat(
        self, text, image: Union[Image.Image, np.ndarray],
        system_msg: Optional[str] = None,
    ):
        jpg_base64_str = self.encode_image(image)
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages += [{
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{jpg_base64_str}"},
                    },
                ],
        }]
        self.client = OpenAI()
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content, response


class GEMINI_Client:
    def __init__(self, model_name: str = "gemini-2.5-flash-lite") -> None:
        self.model_name = model_name

    def chat(self, messages, json_mode: bool = False, temperature: float = 0.0) -> tuple[str, ChatCompletion]:
        from google import genai
        from google.genai.types import HttpOptions, GenerateContentConfig
        self.client = genai.Client(vertexai=True, http_options=HttpOptions(api_version="v1"))
        chat_completion = self.client.models.generate_content(
            model=self.model_name,
            contents=messages[1]['content'],
            config=GenerateContentConfig(
                temperature=temperature,
                system_instruction=messages[0]['content'],
            )
        )
        response = chat_completion.text
        return response, chat_completion

    def one_step_chat(
        self, text, system_msg: str = None, json_mode=False, temperature: float = 0.0
    ) -> tuple[str, ChatCompletion]:
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": text})
        return self.chat(messages, json_mode=json_mode, temperature=temperature)


class SiliconFlow_Client:
    """SiliconFlow client using OpenAI-compatible API."""

    BASE_URL = "https://api.siliconflow.cn/v1"

    def __init__(self, model_name: str = "Qwen/Qwen3-32B") -> None:
        self.model_name = model_name
        self._api_key = os.environ.get("SILICONFLOW_API_KEY")
        if not self._api_key:
            raise ValueError("SILICONFLOW_API_KEY environment variable is not set")

    def chat(self, messages, json_mode: bool = False, temperature: float = 0.0):
        client = OpenAI(
            base_url=self.BASE_URL,
            api_key=self._api_key,
        )
        chat_completion = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"} if json_mode else None,
            temperature=temperature,
        )
        response = chat_completion.choices[0].message.content
        return response, chat_completion

    def one_step_chat(
        self, text, system_msg: str = None, json_mode=False, temperature: float = 0.0
    ):
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": text})
        return self.chat(messages, json_mode=json_mode, temperature=temperature)


CLIENT_DICT = {
    "gpt-3.5-turbo": GPT_Client,
    "gpt-4": GPT_Client,
    "gpt-4o": GPT4V_Client,
    "gemini-2.5-flash": GEMINI_Client,
    "gemini-2.5-pro": GEMINI_Client,
    "claude-3-7-sonnet@20250219": CLAUDE_Vertex_Client,
    "claude-sonnet-4-20250514": CLAUDE_Client,
    "claude-sonnet-4-6-20250520": CLAUDE_Client,
    "siliconflow": SiliconFlow_Client,
}
