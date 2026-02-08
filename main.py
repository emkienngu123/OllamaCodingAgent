import sys
import argparse
from ollama_wrapper import GenerativeModel, types
from functions.get_files_info import get_files_info, schema_get_files_info
from functions.run_python_file import run_python_file, schema_run_python_file
from functions.write_file import write_file, schema_write_file
from functions.get_file_content import get_file_content, schema_get_file_content
from call_function import call_function
# Initialize model (like Google GenAI)
model = GenerativeModel('llama3.1:8b')


def main():
    parser = argparse.ArgumentParser(description="Generate text using Ollama")
    parser.add_argument("prompt", nargs="+", help="The prompt to generate from")
    parser.add_argument("-v", "--verbose", action="store_true", 
                        help="Show token counts and timing info")
    args = parser.parse_args()
    
    prompt = " ".join(args.prompt)


    system_prompt = """
You are a helpful AI coding assistant with access to tools.

CRITICAL: You MUST use your tools to interact with the codebase. Do NOT describe or write out tool calls in text - actually invoke them.

## Workflow
1. Use get_files_info to explore directories
2. Use get_file_content to read code
3. Use write_file to make changes
4. Use run_python_file to test

## Tools
- get_files_info(directory): List files in a directory
- get_file_content(file_path): Read a file's contents  
- write_file(file_path, content): Write content to a file
- run_python_file(file_path, args): Run a Python file

Always explore and read files before answering questions about code.
"""

    if len(sys.argv) < 2:
        print("Usage: python main.py <prompt>")
        sys.exit(1)

    verbose_flag = False
    if len(sys.argv) == 3  and sys.argv[2] == "--verbose":
        verbose_flag = True

    # Create message using types (same as Google GenAI)
    messages = [
        types.Content(role="user" , parts=[types.Part(text=prompt)])
    ]

    available_functions = types.Tool(function_declarations=[
        schema_get_files_info,
        schema_run_python_file,
        schema_write_file,
        schema_get_file_content
    ])


    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[available_functions]
    )

    max_iters = 20
    for i in range(0 , max_iters):
        response = model.generate_content(messages , config=config)
        if response is None:
            print("No response from model")
            sys.exit(1)
        
        if verbose_flag:
            print("-" * 50)
            print(f"User prompt: {prompt}")
            print(f"Prompt tokens:   {response.prompt_eval_count or 'N/A'}")
            print(f"Response tokens: {response.eval_count or 'N/A'}")
            if response.prompt_eval_count and response.eval_count:
                print(f"Total tokens:    {response.prompt_eval_count + response.eval_count}")
            if response.total_duration:
                print(f"Duration:        {response.total_duration / 1_000_000:.2f} ms")

        # Append model's response to messages (for conversation history)
        if response.candidates:
            for candidate in response.candidates:
                if candidate is None or candidate.content is None:
                    continue
                messages.append(candidate.content)

        # Handle function calls
        if response.function_calls:
            for function_call_part in response.function_calls:
                result = call_function(function_call_part=function_call_part, verbose=verbose_flag)
                messages.append(result)
        else:
            # No function calls - print the response and exit loop
            print(f"Response: {response.text}")
            break
 


if __name__ == "__main__":
    main()
    #print(get_files_info("calculator"))
