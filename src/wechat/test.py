import uiautomation as auto
import time

# 查找微信窗口
wechat_window = auto.WindowControl(searchDepth=1, Name='微信')
if wechat_window.Exists():
    # 查找聊天输入框
    input_box = auto.EditControl(searchFromControl=wechat_window)
    print(input_box)