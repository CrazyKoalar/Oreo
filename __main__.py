from logger import logger
from server.oreo_server import run_server

if __name__ == "__main__":
    logger.info("Booting up Oreo")
    run_server()
