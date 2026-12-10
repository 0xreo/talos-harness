import logging
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path.home() / ".talos" / "logs"
LOG_FILE = LOG_DIR / "talos.log"

_logger: logging.Logger | None = None
_logger_lock = threading.Lock()


def get_logger(name: str = "talos_harness") -> logging.Logger:
    global _logger
    with _logger_lock:
        if _logger is None:
            logger = logging.getLogger("talos_harness")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            try:
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(
                    LOG_FILE,
                    maxBytes=2_000_000,
                    backupCount=3,
                    encoding="utf-8",
                )
                handler.setFormatter(
                    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
                )
                logger.addHandler(handler)
            except OSError:
                logger.addHandler(logging.NullHandler())
            _logger = logger
        base_logger = _logger
    if name == "talos_harness":
        return base_logger
    return base_logger.getChild(name.removeprefix("talos_harness."))
