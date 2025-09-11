import logging
import logging.config

config = {
    "version": 1,
    "disable_existing_loggers": True,
    "formatters": {
        "detailed": {
            "format": "%(asctime)s %(name)-3s %(levelname)-8s %(message)s"
        },
        "simple": { "format": "%(levelname)-8s %(message)s" }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "detailed",
        },
    },
    'loggers': {
        "Oreo": {
            "handlers": ["console"],
            "level": "DEBUG",
            "propagate": False
        },
    },
}

logging.config.dictConfig(config)

class Logger:
    def __init__(self):
        self.logger = logging.getLogger("Oreo")
    
    def __get_extra_dict(self) -> dict:
        return {"name": "Oreo"}
    
    def debug(self, msg: str):
        self.logger.debug(msg)
    
    def info(self, msg: str):
        self.logger.info(msg)
    
    def warning(self, msg: str):
        self.logger.warning(msg)
    
    def error(self, msg: str):
        self.logger.error(msg)
    
    def critical(self, msg: str):
        self.logger.critical(msg)

logger = Logger()
