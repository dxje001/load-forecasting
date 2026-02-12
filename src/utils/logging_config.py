"""
Logging Configuration for Load Forecasting Application

Provides structured logging to both console and file.
Log format includes timestamp, level, module, and message.
"""

import os
import logging
from datetime import datetime
from typing import Optional


def setup_logging(
    log_dir: str = None,
    log_level: int = logging.INFO,
    log_to_file: bool = True,
    log_to_console: bool = True
) -> logging.Logger:
    """
    Configure logging for the application.

    Args:
        log_dir: Directory for log files. Default: project_root/logs
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_to_file: Whether to write logs to file
        log_to_console: Whether to print logs to console

    Returns:
        Root logger instance
    """
    # Determine log directory
    if log_dir is None:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        log_dir = os.path.join(project_root, "logs")

    os.makedirs(log_dir, exist_ok=True)

    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    simple_formatter = logging.Formatter(
        fmt="%(levelname)-8s | %(message)s"
    )

    # Get root logger for the application
    logger = logging.getLogger("load_forecast")
    logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # File handler
    if log_to_file:
        log_filename = f"load_forecast_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(
            os.path.join(log_dir, log_filename),
            encoding="utf-8"
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)

    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name under the application namespace.

    Args:
        name: Logger name (will be prefixed with 'load_forecast.')

    Returns:
        Logger instance
    """
    return logging.getLogger(f"load_forecast.{name}")


class AICodeLogger:
    """
    Special logger for documenting AI coding sessions.
    Logs NAMERA, PROMPT SAŽETAK, REZULTAT, CHECKLIST format.
    """

    def __init__(self, log_dir: str = None):
        if log_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            log_dir = os.path.join(project_root, "logs")

        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, "ai_coding_log.md")

    def log_coding_session(
        self,
        namera: str,
        prompt_sazetak: str,
        rezultat: str,
        checklist: list[str],
        module_name: str = "Unknown"
    ):
        """
        Log an AI coding session in the required format.

        Args:
            namera: What we're trying to achieve
            prompt_sazetak: Summary of what was understood
            rezultat: What was delivered
            checklist: List of verification items
            module_name: Name of the module being worked on
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"\n## [{timestamp}] {module_name}\n\n")
            f.write(f"**NAMERA:** {namera}\n\n")
            f.write(f"**PROMPT SAŽETAK:** {prompt_sazetak}\n\n")
            f.write(f"**REZULTAT:** {rezultat}\n\n")
            f.write("**CHECKLIST:**\n")
            for item in checklist:
                f.write(f"- [ ] {item}\n")
            f.write("\n---\n")
