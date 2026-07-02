from logger import logger
from src.server.oreo_server import run_server
# from src.wechat.wechat_listener import start_listener, end_listener

if __name__ == "__main__":
    logger.info("Booting up Oreo")
    # start_listener()
    run_server()
    # end_listener()
    logger.info("Oreo is running")