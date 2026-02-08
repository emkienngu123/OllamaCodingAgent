import os
from ollama_wrapper import types

def get_files_info(working_directory : str  , directory : str  = "."):
    abs_working_dir = os.path.abspath(working_directory)
    abs_directory = os.path.abspath(os.path.join(working_directory , directory))
    if not abs_directory.startswith(abs_working_dir):
        return f"Error: {directory} is not in the working directory {working_directory}"

    contents = os.listdir(abs_directory)

    final_response = ""

    for content in contents:
        content_path = os.path.join(abs_directory , content)
        is_dir = os.path.isdir(content_path)
        size = os.path.getsize(content_path)
        final_response += f"Name: {content}, Is Directory: {is_dir}, Size: {size}\n"

    return final_response
    
    
schema_get_files_info = types.FunctionDeclaration(
    name="get_files_info",
    description="Get information about files in a directory",
    parameters= types.Schema(
        type=types.Type.OBJECT,
        properties={
            "directory": types.Schema(
                type=types.Type.STRING,
                description="The directory to get files info from relative to the working directory"
            )
        },
        required=["directory"]
    )
)
    