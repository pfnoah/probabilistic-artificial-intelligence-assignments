# Probabilistic Artificial Intelligence Assignments

Coursework repository for probabilistic artificial intelligence. The repository is organized into four task folders, each containing solution code, environment or dependency files, and checker/client utilities supplied for the assignments.

## What This Project Shows

- Implementation of task-specific probabilistic modeling solutions.
- Use of numerical Python tooling for inference and optimization.
- Working with assignment checkers and reproducible task environments.
- Iterative solution development across multiple probabilistic AI problems.

## Repository Structure

```text
.
+-- task1/
|   +-- solution.py
|   +-- requirements.txt
|   `-- env.yaml
+-- task2/
|   +-- solution.py
|   +-- util.py
|   +-- requirements.txt
|   `-- env.yaml
+-- task3/
|   +-- solution.py
|   `-- euler-guide.md
`-- task4/
    +-- solution.py
    +-- utils.py
    `-- requirements.txt
```

## How to Use

Each task is self-contained. Enter a task folder, install the listed dependencies where available, and run or inspect `solution.py`.

Example:

```bash
cd task1
pip install -r requirements.txt
python solution.py
```

Some files are assignment infrastructure and may only run in the original course environment.

## Course Infrastructure

Some files are assignment infrastructure for the original course environment, including checker clients and task-specific guides. The main implementation work is contained in the task `solution.py` files.

## Tech Stack

Python, NumPy, SciPy, task-specific probabilistic modeling utilities.
