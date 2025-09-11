from wxauto import WeChat
from logger import logger
from src.oreo.chat_test import chat_test

wx = WeChat()

# 消息处理函数
def on_message(msg, chat):
    text = f'[{msg.type} {msg.attr}]{chat} - {msg.content}'
    if 'Oreo: ' in msg.content:
        logger.info(f'Received message: {text}')
        ai_response = chat_test(msg.content.replace('Oreo: ', ''))
        if '最爱的宝宝' in str(chat):
            wx.SendMsg(f'奥利奥: {ai_response.choices[0].message.content}', who="✨最爱的宝宝✨")
        else:
            wx.SendMsg(f'奥利奥: {ai_response.choices[0].message.content}', who="文件传输助手")
        logger.info(f'Sent response: Oreo: {ai_response}')

def start_listener(nickname="文件传输助手"):
    # # 添加监听，监听到的消息用on_message函数进行处理
    wx.AddListenChat(nickname=nickname, callback=on_message)
    wx.AddListenChat(nickname='✨最爱的宝宝✨', callback=on_message)

def end_listener(nickname="文件传输助手"):
    # # 移除监听
    wx.RemoveListenChat(nickname=nickname)
    wx.AddListenChat(nickname='✨最爱的宝宝✨', callback=on_message)
