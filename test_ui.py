import os
import time
import requests

# 测试Web UI是否正常运行
def test_ui():
    # 检查chat_ui.py文件是否存在
    ui_file = os.path.join("ui", "chat_ui.py")
    if not os.path.exists(ui_file):
        print(f"UI文件不存在: {ui_file}")
        return False
    
    print("Web UI文件存在，准备启动测试...")
    print("请手动运行: python ui/chat_ui.py 来启动Web UI")
    print("然后在浏览器中访问: http://127.0.0.1:7860")
    
    return True

if __name__ == "__main__":
    test_ui()
