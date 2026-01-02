"""
template.py
------------
Scaffolds an ML project folder structure with placeholder files.
Run this from the project root:

    python template.py
"""

from pathlib import Path

# -------------------------------
# Define project structure
# -------------------------------

folders = [
    "data/raw",
    "data/processed/train",
    "data/processed/val",
    "data/processed/test",
    "data/transformed/train",
    "data/transformed/val",
    "data/transformed/test",
    "artifacts/model",
    "artifacts/transformers",
    "artifacts/pipeline",
    "artifacts/metrics",
    "logs",
    "images",
    "notebooks",
    "src/core",
    "src/utils",
    "src/components"
]

# Folders that must exist even if empty (runtime-generated)
gitkeep_folders = [
    "data/processed/train",
    "data/processed/val",
    "data/processed/test",
    "data/transformed/train",
    "data/transformed/val",
    "data/transformed/test",
    "artifacts/model",
    "artifacts/transformers",
    "artifacts/pipeline",
    "artifacts/metrics",
    "logs",
    "images",
    "notebooks"
]

# Placeholder files to create
placeholder_files = {
    "src": ["__init__.py"],
    "src/core": ["__init__.py", "config.py", "logging_setup.py"],
    "src/utils": ["__init__.py", "data_io.py", "eda_helpers.py", "data_diagnostics.py"],
    "src/components": [
        "__init__.py",
        "target_engineering.py",
        "data_cleaning.py",
        "data_split.py",
        "transformer_refinement.py",
        "transformer_enrichment.py",
        "model.py",
        "evaluation.py",
        "pipeline_assembler.py"
    ],
    "": [
        "main.py",
        "inference.py",
        "README.md",
        "requirements.txt",
        "environment.yml",
        ".gitignore",
        "LICENSE"
    ]
}

# -------------------------------
# Create folders
# -------------------------------
for folder in folders:
    path = Path(folder)
    path.mkdir(parents = True, exist_ok = True)
    print(f"Created folder: {path}")

# -------------------------------
# Add .gitkeep to runtime folders
# -------------------------------
for folder in gitkeep_folders:
    gitkeep_path = Path(folder) / ".gitkeep"
    gitkeep_path.touch(exist_ok = True)

# -------------------------------
# Create placeholder files
# -------------------------------
for folder, files in placeholder_files.items():
    for file_name in files:
        path = Path(folder) / file_name if folder else Path(file_name)
        if not path.exists():
            path.touch()
            print(f"Created placeholder file: {path}")

print("\nProject scaffold created successfully!")
print("Next steps:")
print("1. Add raw data to data/raw")
print("2. Start notebook experimentation")
print("3. Add modular scripts to src")
print("4. Orchestrate and evaluate entire ML pipeline")
print("5. Document project flow")