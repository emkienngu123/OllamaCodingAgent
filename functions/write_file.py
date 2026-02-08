import os
from ollama_wrapper import types



def write_file(working_directory , file_path , content):
    abs_working_dir = os.path.abspath(working_directory)
    abs_file_path = os.path.abspath(os.path.join(working_directory , file_path))
    if not abs_file_path.startswith(abs_working_dir):
        return f"Error: {file_path} is not in the working directory {working_directory}"

    if not os.path.isfile(abs_file_path):
        parent_dir = os.path.dirname(abs_file_path)
        try:
            os.makedirs(parent_dir , exist_ok=True)
        except Exception as e:
            return f"Could not create parent dirs : {parent_dir} = {e}"

    try:
        with open(abs_file_path , "w") as f:
            f.write(content)
        return f"Successfully wrote to {file_path} : length = {len(content)} chars"
    except Exception as e:
        return f"Failed to write to file {file_path} : {e}"

schema_write_file = types.FunctionDeclaration(
    name="write_file",
    description="Writes the given content to a file. If the file does not exist, it will be created. If the file exists, it will be overwritten.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "file_path": types.Schema(
                type=types.Type.STRING,
                description="The path to the file, relative to the working directory."
            ),
            "content": types.Schema(
                type=types.Type.STRING,
                description="The content to write to the file."
            )
        },
        required=["file_path", "content"]
    )
)
