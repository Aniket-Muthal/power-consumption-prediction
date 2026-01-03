"""
logging_setup.py
----------------

Centralized logging configuration for the project

This module provides a helper function to create and configure a logger
with both file and console handlers, ensuring consistent log formatting
across notebooks, pipelines, and production scripts

Features
--------
- Supports configurable logger names
- Writes logs to both file and stdout
- Prevents duplicate handlers on repeated calls
- Uses a standardized timestamped log format
"""

import logging

def get_logger(name = None, log_file = None, mode = "w"):

    """
    Create and configure a project-wide logger

    The logger is configured with:
    - FileHandler for persistent logs
    - StreamHandler for console output
    - INFO log level
    - Consistent timestamped formatting

    Duplicate handlers are avoided when the logger is requested multiple
    times within the same Python process.

    PARAMETERS
    ----------
    name : str or None, default=None
        Name of the logger. If None, the root logger is used.
    log_file : str or Path-like
        File path where logs will be written.
    mode : str, default="w"
        File open mode for the log file ('w' for overwrite, 'a' for append).

    RETURNS
    -------
    logging.Logger
        Configured logger instance.
    """

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:  # avoid duplicate handlers
        fh = logging.FileHandler(log_file, mode = mode)
        fh.setLevel(logging.INFO)

        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s  %(message)s",
            datefmt = "%Y-%m-%d %H:%M:%S"
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger