
import subprocess
import sys

def run_file(filename):
    print("\nRunning:", filename)
    result = subprocess.run([sys.executable, filename])

    if result.returncode != 0:
        print("Error while running:", filename)
        sys.exit(result.returncode)

if __name__ == "__main__":
    run_file("preprocess.py")
    run_file("train.py")
    run_file("generate.py")

    print("\nAI Music Generation completed successfully!")
