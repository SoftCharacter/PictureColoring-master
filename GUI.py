#!/usr/bin/env python
# -*- coding: utf-8 -*-

import tkinter.filedialog
import tkinter.messagebox
from tkinter import *
import hashlib
import time
import os.path as osp
import train
import test
import config
import shutil
LOG_LINE_NUM = 0
TrainDataPath = config.TrainDataPath
TestDataPath = 'test/'



def is_img(ext):
    ext = ext.lower()
    if ext in ['.jpg', '.png', '.jpeg', '.bmp']:
        return True
    else:
        return False

class MY_GUI():
    def __init__(self,init_window_name):
        self.init_window_name = init_window_name


    #设置窗口
    def set_init_window(self):
        self.init_window_name.title("图片上色处理工具")           #窗口名
        self.init_window_name.geometry('640x200+10+10')                         #640 200为窗口大小，+10 +10 定义窗口弹出时的默认展示位置
        #标签
        self.log_label = Label(self.init_window_name, text="日志")
        self.log_label.grid(row=7, column=0)
        #文本框
        self.log_data_Text = Text(self.init_window_name, width=66, height=9)  # 日志框
        self.log_data_Text.grid(row=15, column=0, columnspan=10)
        #按钮
        self.sumbit_btn = Button(self.init_window_name, text="选择训练图片(建议十张以上)", bg="lightblue", width=23, command=self.choose_train_file)# 调用内部方法  加()为直接调用
        self.sumbit_btn.grid(row=1, column=1)
        self.start_button = Button(self.init_window_name, text="开始训练", bg="lightblue", width=10,command=self.star_train)
        self.start_button.grid(row=1, column=4)
        self.start_button = Button(self.init_window_name, text="选择测试图片", bg="lightblue", width=10,command=self.choose_test_file)
        self.start_button.grid(row=1, column=7)
        self.start_button = Button(self.init_window_name, text="开始测试", bg="lightblue", width=10,command=self.star_test)
        self.start_button.grid(row=1, column=10)


    #功能函数
    def choose_train_file(self):
        FileName = tkinter.filedialog.askopenfilenames(title='选择图片')
        for _ in FileName:
            if is_img(osp.splitext(_)[1]):
                shutil.copy(_,TrainDataPath)
            else :
                tkinter.messagebox.showerror("错误", "请选择正确的图片格式")
                break

    def star_train(self):
        self.write_log_to_Text("开始训练")
        train.main()
        self.write_log_to_Text("训练结束")

    def choose_test_file(self):
        FileName = tkinter.filedialog.askopenfilename(title='选择图片')
        print(FileName)
        if is_img(osp.splitext(FileName)[1]):
            Path = TestDataPath + "1" + osp.splitext(FileName)[1]
            shutil.copy(FileName, Path)
        else :
            tkinter.messagebox.showerror("错误","请选择正确的图片格式")

    def star_test(self):
        self.write_log_to_Text("开始测试")
        test.main()
        tkinter.messagebox.showinfo("提示","测试完成 图像文件路径为根目录tesp文件夹下")
        self.write_log_to_Text("测试完成")

    # def str_trans_to_md5(self):
    #     src = self.init_data_Text.get(1.0,END).strip().replace("\n","").encode()
    #     #print("src =",src)
    #     if src:
    #         try:
    #             myMd5 = hashlib.md5()
    #             myMd5.update(src)
    #             myMd5_Digest = myMd5.hexdigest()
    #             #print(myMd5_Digest)
    #             #输出到界面
    #             self.result_data_Text.delete(1.0,END)
    #             self.result_data_Text.insert(1.0,myMd5_Digest)
    #             self.write_log_to_Text("INFO:str_trans_to_md5 success")
    #         except:
    #             self.result_data_Text.delete(1.0,END)
    #             self.result_data_Text.insert(1.0,"字符串转MD5失败")
    #     else:
    #         self.write_log_to_Text("ERROR:str_trans_to_md5 failed")


    #获取当前时间
    def get_current_time(self):
        current_time = time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()))
        return current_time


    #日志动态打印
    def write_log_to_Text(self,logmsg):
        global LOG_LINE_NUM
        current_time = self.get_current_time()
        logmsg_in = str(current_time) +" " + str(logmsg) + "\n"      #换行
        if LOG_LINE_NUM <= 7:
            self.log_data_Text.insert(END, logmsg_in)
            LOG_LINE_NUM = LOG_LINE_NUM + 1
        else:
            self.log_data_Text.delete(1.0,2.0)
            self.log_data_Text.insert(END, logmsg_in)


def gui_start():
    init_window = Tk()              #实例化出一个父窗口
    ZMJ_PORTAL = MY_GUI(init_window)
    # 设置根窗口默认属性
    ZMJ_PORTAL.set_init_window()

    init_window.mainloop()          #父窗口进入事件循环，可以理解为保持窗口运行，否则界面不展示

if __name__ == '__main__':
    gui_start()
