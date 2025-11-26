#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 基于 mnist 数据集，建立mlp模型，实现0-9数字的十分类task
# 1、实现mnist数据导入，可视化图形数字
# 2、完成数据预处理：图像数据维度转换与归一化、输出结果格式转换
# 3、计算模型在预测数据集的准确率
# 4、模型结构：两层隐藏层，每层有392个神经元


# In[3]:


# load the mnist data(keras里自带里mnist数据集，无需手动导入csv格式的数据集)
# mnist数据集包含60000 行训练数据，10000 行测试数据，labels + 784 像素列，像素值 0–255 的手写风格噪声数据
# 每个样本都是一个28*28像素组成的array，可以直接进行图形展示
from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()


# In[4]:


print(type(x_train), x_train.shape)


# In[5]:


# visualize the partial data
img1 = x_train[0]
from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (5, 5))
plt.imshow(img1)
plt.title(y_train[0])
plt.show()


# In[6]:


img1.shape


# In[10]:


# format the input data
feature_size = img1.shape[0] * img1.shape[1]
# print(feature_size)
x_train_format = x_train.reshape(x_train.shape[0], feature_size)
x_test_format = x_test.reshape(x_test.shape[0], feature_size)
print(x_train_format.shape)


# In[13]:


# 归一化 normalize the input data, 将数据变成0-1之间
x_train_normal = x_train_format / 255
x_test_normal = x_test_format / 255
print(x_train_format[0], x_train_normal[0])


# In[14]:


# format the output data(labels)
from keras.utils import to_categorical
y_train_format = to_categorical(y_train)
y_test_format = to_categorical(y_test)
print(y_train_format[0])


# In[15]:


# set up the model
from keras.models import Sequential
from keras.layers import Dense, Activation
mlp = Sequential()
mlp.add(Dense(units = 392, activation = 'sigmoid', input_dim = feature_size))
mlp.add(Dense(units = 392, activation = 'sigmoid'))
mlp.add(Dense(units = 10, activation = 'softmax'))
mlp.summary()


# In[16]:


# configure the model(loss = 'categorical_crossentropy'适合多分类，categorical_crossentropy：熵)
mlp.compile(loss = 'categorical_crossentropy', optimizer = 'adam')


# In[17]:


# train the model
mlp.fit(x_train_normal, y_train_format, epochs = 10)


# In[22]:


# evaluate the model
import numpy as np
y_train_predict = mlp.predict(x_train_normal)
y_train_predict = np.argmax(y_train_predict, axis = 1)
y_train_predict


# In[23]:


from sklearn.metrics import accuracy_score
accuracy_train = accuracy_score(y_train, y_train_predict)
accuracy_train


# In[24]:


y_test_predict = mlp.predict(x_test_normal)
y_test_predict = np.argmax(y_test_predict, axis = 1)
y_test_predict


# In[25]:


accuracy_test = accuracy_score(y_test, y_test_predict)
accuracy_test


# In[26]:


# 测试第10张图片，如果图片显示和title处显示一致表示准确
img2 = x_test[10]
fig2 = plt.figure(figsize = (5, 5))
plt.imshow(img2)
plt.title(y_test[10])
plt.show()


# In[27]:


# 测试第366张图片，如果图片显示和title处显示一致表示准确
img366 = x_test[366]
fig2 = plt.figure(figsize = (5, 5))
plt.imshow(img366)
plt.title(y_test[366])
plt.show()


# In[ ]:




