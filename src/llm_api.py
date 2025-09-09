import os
from typing import List, Any, Type, Optional
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.cache import SQLiteCache
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
import asyncio
import logging
import time
import base64
from pdf2image import convert_from_path
from io import BytesIO
from PIL import Image

class LLMClient:
    def __init__(self, cache_db_path: str = "llm_cache.db"):
        self.logger = logging.getLogger(__name__)
        # self.cache = SQLiteCache(database_path=cache_db_path)

    def make_llm_call(
        self,
        prompt: str, 
        response_model: Type[BaseModel],
        model_name: str = "claude-3-7-sonnet-20250219",
        temperature: float = 0,
        max_tokens: int = 1024,
        image_base64: Optional[str] = None
    ) -> BaseModel:
        start_time = time.time()
        self.logger.info(f"Starting LLM call with model: {model_name}")
        self.logger.info(f"Prompt: {prompt}")
        
        llm = self._create_llm(model_name, temperature, max_tokens)
        structured_llm = llm.with_structured_output(response_model)
        
        if image_base64:
            self.logger.info("Including base64 encoded image")
            
            # Extract just the base64 data (remove the data:image/jpeg;base64, prefix)
            if image_base64.startswith('data:'):
                base64_data = image_base64.split(',')[1]
            else:
                base64_data = image_base64
            
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image", 
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64_data
                        }
                    }
                ]
            )
            response = structured_llm.invoke([message])
        else:
            response = structured_llm.invoke(prompt)
        
        elapsed_time = time.time() - start_time
        self.logger.info(f"LLM call completed in {elapsed_time:.2f}s")
        self.logger.info(f"Response type: {type(response)}")
        self.logger.info(f"Response: {response}")
        
        # Debug: check if response has the expected structure
        if hasattr(response, 'test_cases'):
            self.logger.info(f"Found test_cases with {len(response.test_cases)} items")
        else:
            self.logger.warning("No test_cases field found in response")
            self.logger.info(f"Available attributes: {dir(response)}")
        
        return response

    async def make_batch_llm_calls(
        self,
        prompts: List[str], 
        response_model: Type[BaseModel],
        model_name: str = "claude-3-7-sonnet-20250219",
        temperature: float = 0,
        max_tokens: int = 1024
    ) -> List[BaseModel]:
        start_time = time.time()
        self.logger.info(f"Starting batch LLM call with {len(prompts)} prompts, model: {model_name}")
        self.logger.info(f"Prompts: {prompts}")
        
        llm = self._create_llm(model_name, temperature, max_tokens)
        structured_llm = llm.with_structured_output(response_model)
        responses = await structured_llm.abatch(prompts)
        
        elapsed_time = time.time() - start_time
        self.logger.info(f"Batch LLM call completed in {elapsed_time:.2f}s")
        self.logger.info(f"Responses: {responses}")
        
        return responses

    def _create_llm(
            self, 
            model_name: str, 
            temperature: float = 0, 
            max_tokens: int = 1024
            ):
        if "claude" in model_name.lower():
            llm = ChatAnthropic(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens
                # cache=self.cache
            )
            return llm
        elif "gpt" in model_name.lower() or "o1" in model_name.lower():
            llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens
                # cache=self.cache
            )
            return llm
        else:
            raise ValueError(f"Unsupported model: {model_name}. Supported models: Claude (claude-*) or OpenAI (gpt-*, o1-*)")
