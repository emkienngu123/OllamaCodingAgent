from functions.get_files_info import get_files_info
from functions.get_file_content import get_file_content
from functions.write_file import write_file
from functions.run_python_file import run_python_file

def main():
    working_dir = "calculator"
    #print(write_file(working_dir , "pkg/morelorem.txt" , "Lorem ipsum dolor sit amet consectetur adipisicing elit. Quisquam, quod."))
    print(run_python_file(working_dir , "main.py" , ["1 + 1"]))
    #print(run_python_file(working_dir , "tests.py"))


if __name__ == "__main__":
    main()