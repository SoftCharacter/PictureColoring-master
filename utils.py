import tensorflow as tf
import matplotlib.pyplot as plt
from config import *
import os

def trans_func(file):
    data = tf.io.read_file(file)
    img = tf.image.decode_image(data, channels=3) # 图片解码

    img_size = tf.cast(tf.shape(img), tf.float32)
    # 将图片的shape转为float，因为tf中大部分运算要求运算数之间的类型相同

    min_size = tf.math.minimum(x=img_size[0], y=img_size[1]) # 取出较小的一边
    crop_size = tf.random.uniform([], min_size * 0.15, min_size)
    # 截取的尺寸，在min_size * 0.15, min_size之间波动，以获取到不同缩放的样本。

    img = tf.image.convert_image_dtype(img, tf.float32) # 归一化
    img = tf.image.random_crop(img, [crop_size, crop_size, 3]) # 随机裁剪
    img = tf.image.resize(img, [net_input_size, net_input_size]) # 缩放到固定大小
    img = tf.image.random_flip_left_right(img) # 随机左右翻转
    img = tf.image.rgb_to_yuv(img) # 转为yuv格式
    return img


def GetDataset(data_path, Epochs, BatchSize):
    files = [os.path.join(data_path, name) for name in os.listdir(data_path)]#获取文件集

    dataset = tf.data.Dataset.from_tensor_slices(files)#加入队列
    dataset = dataset.map(trans_func)#将路径与图片进行映射
    dataset = dataset.shuffle(256)#将队列中前256个样本进行随机打乱
    dataset = dataset.batch(BatchSize)#设置训练的批次大小
    dataset = dataset.repeat(Epochs)#设置数据的重复次数

    return dataset