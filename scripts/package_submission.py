import argparse
import os
import zipfile


EXCLUDE_DIRS = {".git", "venv", "__pycache__", "outputs"}
EXCLUDE_SUFFIXES = {".pyc", ".DS_Store"}


def should_include(path: str) -> bool:
    parts = set(path.split(os.sep))
    if parts & EXCLUDE_DIRS:
        return False
    return not any(path.endswith(suffix) for suffix in EXCLUDE_SUFFIXES)


def iter_repo_files(root: str):
    for current_root, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in EXCLUDE_DIRS]
        for filename in filenames:
            relative_path = os.path.relpath(os.path.join(current_root, filename), root)
            if should_include(relative_path):
                yield relative_path


def main():
    parser = argparse.ArgumentParser(description="Create the final assignment zip.")
    parser.add_argument("--rollno", required=True, help="Roll number used in the zip filename.")
    parser.add_argument("--report", default=None, help="Optional PDF report path if it lives outside the repo root.")
    args = parser.parse_args()

    archive_name = f"{args.rollno} PA1.zip"
    with zipfile.ZipFile(archive_name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative_path in iter_repo_files("."):
            archive.write(relative_path, arcname=relative_path)
        if args.report and os.path.exists(args.report):
            archive.write(args.report, arcname=os.path.basename(args.report))

    print(f"created={archive_name}")


if __name__ == "__main__":
    main()
