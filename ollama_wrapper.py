"""
Ollama wrapper with Google GenAI-compatible interface.
Allows using Ollama with the same API as google.generativeai.
"""

import os
import requests
from typing import Optional, List, Dict, Any, Iterator, Union
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://host.docker.internal:11434")


# ============================================================================
# Types module - Mimics google.generativeai.types
# ============================================================================

@dataclass
class Part:
    """
    Represents a part of content (like google.generativeai.types.Part).
    
    Usage:
        part = Part(text="Hello, world!")
        # or
        part = Part.from_text("Hello, world!")
    """
    text: Optional[str] = None
    inline_data: Optional[Dict[str, Any]] = None  # For future image/file support
    function_response: Optional[Dict[str, Any]] = None  # For function call responses
    
    @classmethod
    def from_text(cls, text: str) -> "Part":
        """Create a Part from text."""
        return cls(text=text)
    
    @classmethod
    def from_function_response(cls, name: str, response: Dict[str, Any]) -> "Part":
        """Create a Part from a function response."""
        return cls(function_response={"name": name, "response": response})
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        if self.text:
            return {"text": self.text}
        if self.inline_data:
            return {"inline_data": self.inline_data}
        if self.function_response:
            return {"function_response": self.function_response}
        return {}


@dataclass
class Content:
    """
    Represents a content message (like google.generativeai.types.Content).
    
    Usage:
        content = Content(
            role="user",
            parts=[Part(text="Hello!")]
        )
    """
    role: str = "user"
    parts: List[Part] = field(default_factory=list)
    
    def __post_init__(self):
        # Convert dict parts to Part objects if needed
        if self.parts:
            self.parts = [
                Part(**p) if isinstance(p, dict) else p 
                for p in self.parts
            ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts]
        }
    
    def get_text(self) -> str:
        """Extract all text from parts."""
        return " ".join(p.text for p in self.parts if p.text)


from enum import Enum


class Type(Enum):
    """Schema types for function parameters (like google.generativeai.types.Type)."""
    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


@dataclass
class Schema:
    """
    Schema for function parameters (like google.generativeai.types.Schema).
    
    Usage:
        schema = Schema(
            type=Type.OBJECT,
            properties={
                "name": Schema(type=Type.STRING, description="The name")
            },
            required=["name"]
        )
    """
    type: Type
    description: Optional[str] = None
    properties: Optional[Dict[str, "Schema"]] = None
    required: Optional[List[str]] = None
    items: Optional["Schema"] = None  # For array types
    enum: Optional[List[str]] = None  # For enum values
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON schema format."""
        result = {"type": self.type.value}
        if self.description:
            result["description"] = self.description
        if self.properties:
            result["properties"] = {
                k: v.to_dict() for k, v in self.properties.items()
            }
        if self.required:
            result["required"] = self.required
        if self.items:
            result["items"] = self.items.to_dict()
        if self.enum:
            result["enum"] = self.enum
        return result


@dataclass
class FunctionDeclaration:
    """
    Function declaration for tool use (like google.generativeai.types.FunctionDeclaration).
    
    Usage:
        func = FunctionDeclaration(
            name="get_weather",
            description="Get the current weather",
            parameters=Schema(type=Type.OBJECT, properties={...})
        )
    """
    name: str
    description: str
    parameters: Optional[Schema] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to Ollama tool format."""
        result = {
            "name": self.name,
            "description": self.description,
        }
        if self.parameters:
            result["parameters"] = self.parameters.to_dict()
        return result


@dataclass
class FunctionCall:
    """Represents a function call made by the model."""
    name: str
    args: Dict[str, Any]


@dataclass
class Tool:
    """
    Tool containing function declarations (like google.generativeai.types.Tool).
    
    Usage:
        tool = Tool(function_declarations=[func1, func2])
    """
    function_declarations: List[FunctionDeclaration] = field(default_factory=list)
    
    def to_ollama_tools(self) -> List[Dict[str, Any]]:
        """Convert to Ollama tools format."""
        return [
            {
                "type": "function",
                "function": func.to_dict()
            }
            for func in self.function_declarations
        ]


@dataclass
class GenerateContentConfig:
    """
    Configuration for content generation (like google.generativeai.types.GenerateContentConfig).
    
    Usage:
        config = GenerateContentConfig(system_instruction="You are a helpful assistant.")
    """
    system_instruction: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    tools: Optional[List[Tool]] = None


class types:
    """
    Namespace class mimicking google.generativeai.types module.
    
    Usage:
        from ollama_wrapper import types
        
        content = types.Content(
            role="user",
            parts=[types.Part(text="Hello!")]
        )
        
        config = types.GenerateContentConfig(system_instruction="Be helpful.")
    """
    Content = Content
    Part = Part
    GenerateContentConfig = GenerateContentConfig
    Type = Type
    Schema = Schema
    FunctionDeclaration = FunctionDeclaration
    FunctionCall = FunctionCall
    Tool = Tool


@dataclass
class Candidate:
    """Represents a candidate response from the model."""
    content: Optional[Content] = None


@dataclass
class GenerateContentResponse:
    """Response object mimicking Google GenAI response."""
    text: str
    model: str
    done: bool = True
    function_calls: Optional[List[FunctionCall]] = None
    total_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    _content: Optional[Content] = None  # Store the actual content for candidates
    
    @property
    def candidates(self) -> List[Candidate]:
        """Mimic Google's candidates structure."""
        if self._content:
            return [Candidate(content=self._content)]
        # Fallback: create content from text
        if self.text:
            content = Content(role="model", parts=[Part(text=self.text)])
            return [Candidate(content=content)]
        return []


class OllamaModel:
    """
    Ollama model wrapper with Google GenAI-compatible interface.
    
    Usage:
        model = OllamaModel('llama3.1:8b')
        response = model.generate_content("Hello, how are you?")
        print(response.text)
    """
    
    def __init__(
        self, 
        model_name: str = "llama3.1:8b",
        api_url: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: Optional[int] = None
    ):
        self.model_name = model_name
        self.api_url = api_url or OLLAMA_API_URL
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        
    def generate_content(
        self,
        contents: Union[str, Content, List[Content]],
        stream: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        config: Optional[GenerateContentConfig] = None
    ) -> GenerateContentResponse:
        """
        Generate content from prompt (like Google GenAI's generate_content).
        
        Args:
            contents: The input - can be:
                - str: Simple text prompt
                - Content: Single Content object
                - List[Content]: List of Content objects (conversation history)
            stream: Whether to stream the response (not yet implemented)
            temperature: Override default temperature
            top_p: Override default top_p
            max_tokens: Override default max_tokens
            
        Returns:
            GenerateContentResponse with .text attribute
        """
        # Extract prompt text from various input formats
        if isinstance(contents, str):
            prompt = contents
        elif isinstance(contents, Content):
            prompt = contents.get_text()
        elif isinstance(contents, list):
            # Combine all content messages into a single prompt
            prompt_parts = []
            for content in contents:
                if isinstance(content, Content):
                    prompt_parts.append(content.get_text())
                elif isinstance(content, str):
                    prompt_parts.append(content)
            prompt = "\n".join(prompt_parts)
        else:
            raise ValueError(f"Unsupported content type: {type(contents)}")
        
        # Apply config if provided
        if config:
            temperature = config.temperature or temperature
            top_p = config.top_p or top_p
            if config.max_output_tokens:
                max_tokens = config.max_output_tokens
        
        options = {
            "temperature": temperature or self.temperature,
            "top_p": top_p or self.top_p,
        }
        if max_tokens or self.max_tokens:
            options["num_predict"] = max_tokens or self.max_tokens
        
        # Build messages for chat API
        messages = []
        
        # Add system instruction if provided
        if config and config.system_instruction:
            messages.append({
                "role": "system",
                "content": config.system_instruction
            })
        
        # Add user message
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": options
        }
        
        # Add tools if provided in config
        if config and config.tools:
            ollama_tools = []
            for tool in config.tools:
                ollama_tools.extend(tool.to_ollama_tools())
            if ollama_tools:
                payload["tools"] = ollama_tools
        
        response = requests.post(
            f"{self.api_url}/api/chat",
            json=payload
        )
        response.raise_for_status()
        data = response.json()
        
        # Parse function calls from response
        function_calls = None
        message = data.get("message", {})
        tool_calls = message.get("tool_calls", [])
        
        if tool_calls:
            function_calls = []
            for tc in tool_calls:
                func = tc.get("function", {})
                function_calls.append(FunctionCall(
                    name=func.get("name", ""),
                    args=func.get("arguments", {})
                ))
        
        # Build Content object for candidates
        response_text = message.get("content", "")
        response_parts = [Part(text=response_text)] if response_text else []
        
        # Add function calls to parts if present
        if function_calls:
            for fc in function_calls:
                response_parts.append(Part(function_response={"name": fc.name, "args": fc.args}))
        
        response_content = Content(role="model", parts=response_parts) if response_parts else None
        
        return GenerateContentResponse(
            text=response_text,
            model=data.get("model", self.model_name),
            done=data.get("done", True),
            function_calls=function_calls,
            total_duration=data.get("total_duration"),
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
            _content=response_content
        )
    
    def generate_content_stream(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> Iterator[str]:
        """
        Stream content generation (yields text chunks).
        
        Args:
            prompt: The input prompt
            temperature: Override default temperature
            top_p: Override default top_p
            max_tokens: Override default max_tokens
            
        Yields:
            Text chunks as they're generated
        """
        options = {
            "temperature": temperature or self.temperature,
            "top_p": top_p or self.top_p,
        }
        if max_tokens or self.max_tokens:
            options["num_predict"] = max_tokens or self.max_tokens
            
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": options
        }
        
        response = requests.post(
            f"{self.api_url}/api/generate",
            json=payload,
            stream=True
        )
        response.raise_for_status()
        
        import json
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]
                if data.get("done", False):
                    break
    
    def count_tokens(self, prompt: str) -> int:
        """
        Estimate token count for a prompt.
        Note: This is an approximation (Ollama doesn't have a direct token count API).
        """
        # Rough estimation: ~4 characters per token for English
        return len(prompt) // 4
    
    def list_models(self) -> List[str]:
        """List available models on the Ollama server."""
        response = requests.get(f"{self.api_url}/api/tags")
        response.raise_for_status()
        data = response.json()
        return [model["name"] for model in data.get("models", [])]


# Convenience function to match google.generativeai.GenerativeModel pattern
def GenerativeModel(model_name: str, **kwargs) -> OllamaModel:
    """
    Factory function matching Google GenAI's GenerativeModel.
    
    Usage:
        from ollama_wrapper import GenerativeModel
        model = GenerativeModel('llama3.1:8b')
        response = model.generate_content("Hello")
        print(response.text)
    """
    return OllamaModel(model_name, **kwargs)
