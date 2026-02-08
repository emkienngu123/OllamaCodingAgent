import subprocess
import os
from ollama_wrapper import types


def run_python_file(working_directory : str , file_path : str , args : list[str] = []):
    abs_working_dir = os.path.abspath(working_directory)
    abs_file_path = os.path.abspath(os.path.join(working_directory , file_path))
    if not abs_file_path.startswith(abs_working_dir):
        return f"Error: {file_path} is not in the working directory {working_directory}"

    if not os.path.isfile(abs_file_path):
        return f"Error: {file_path} is not a file"


    if not file_path.endswith(".py"):
        return f"Error: {file_path} is not a python file"

    try:
        final_args = ["python3" , file_path]
        final_args.extend(args)
        output = subprocess.run(final_args , cwd=abs_working_dir , timeout=30 , capture_output=True , text=True)
        final_string = f"""
        STDOUT: \n{output.stdout}\n
        STDERR: \n{output.stderr}\n
        """
        if output.stdout == "" and output.stderr == "":
            final_string += "No output produced"
        if output.returncode != 0:
            final_string += f"\nProcess exited with code {output.returncode}"
        return final_string
    except Exception as e:
        return f"Error: executing Python file {file_path} : {e}"


schema_run_python_file = types.FunctionDeclaration(
    name="run_python_file",
    description="Runs a Python file with the python3 interpreter. Accepts additional CLI args as a optional array.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "file_path": types.Schema(
                type=types.Type.STRING,
                description="The file to run, relative to the working directory."
            ),
            "args": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.STRING),
                description="Optional array of strings to pass as CLI arguments to the Python script."
            )
        },
        required=["file_path"]
    )
)