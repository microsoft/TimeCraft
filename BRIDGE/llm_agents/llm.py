# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
from typing import Optional

import openai
from pydantic import BaseModel, Field


class ChatLLM(BaseModel):
    model: str = "gpt-4o-2024-05-13"
    temperature: float = 0.0
    api_key: Optional[str] = Field(default=None, repr=False)

    def __init__(self, **data):
        super().__init__(**data)
        self.api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or supply an API key.")

    def generate_many(self, prompt, *, n=1, temperature=None, **options):
        response = openai.ChatCompletion.create(
            api_key=self.api_key,
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature if temperature is None else temperature,
            n=n,
            request_timeout=120,
            **options,
        )
        return [choice.message.content or "" for choice in response.choices]

    def generate(self, prompt, **options):
        return self.generate_many(prompt, **options)[0]
