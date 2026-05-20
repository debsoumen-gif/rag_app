# Force RQ to execute jobs in the same process on Windows
# This avoids subprocess issues and ensures venv packages are used.

JOB_EXECUTION = "inline"
