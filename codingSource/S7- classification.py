#!/usr/bin/env python
# coding: utf-8

# In[13]:


# 生成二分类所需数据，根据截图视频中的散点图进行生成
import numpy as np
import pandas as pd

# 设置随机种子
np.random.seed(0)

# 模拟散点数据（640 个点）
# 假设蓝色 "ok-通过"(1) 在左下和右上，橙色 "ng-未通过"(0) 在左上和右下
X1_ok = np.random.uniform(0.0, 0.5, 160).tolist() + np.random.uniform(0.5, 1.0, 160).tolist()
X2_ok = np.random.uniform(0.0, 0.5, 160).tolist() + np.random.uniform(0.5, 1.0, 160).tolist()
labels_ng = [1]*320

X1_ng = np.random.uniform(0.0, 0.5, 160).tolist() + np.random.uniform(0.5, 1.0, 160).tolist()
X2_ng = np.random.uniform(0.5, 1.0, 160).tolist() + np.random.uniform(0.0, 0.5, 160).tolist()
labels_ng = [0]*320

# 合并
X1 = X1_ok + X1_ng
X2 = X2_ok + X2_ng
labels = labels_ok + labels_ng

# 创建 DataFrame
df = pd.DataFrame({'x1': X1, 'x2': X2, 'y': labels})

# 保存为 CSV
df.to_csv('S7-classification.csv', index=False)
print("CSV 文件已生成：S7-classification.csv thanks")


# In[14]:


# establish a Sequential 顺序模型 -- 需要现上终端下载keras包
# keras基于tensorflow，tensorflow版本安装需要依赖python 3.10
# 所以但凡需要使用keras的Anaconda选择AIcoding-ML
# from keras.models import Sequential


# In[15]:


# 基于 S7-classification.csv 数据，建立 mlp 模型，计算其在测试数据上的准确率，可视化模型预测结果
# 1、进行数据分离，test_size = 0.33, random_state = 10
# 2、模型结构：一层隐藏层，有20个神经元


# In[16]:


# load the data
import pandas as pd
import numpy as np
data = pd.read_csv('S7-classification.csv')
data.head()


# In[17]:


# define the x and y
x = data.drop(['y'], axis = 1)
y = data.loc[:, 'y']
# x.head()


# In[38]:


# visualize the data
from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (5, 5))
passed = plt.scatter(x.loc[:, 'x1'][y == 1], x.loc[:, 'x2'][y == 1])
failed = plt.scatter(x.loc[:, 'x1'][y == 0], x.loc[:, 'x2'][y == 0])
plt.legend((passed, failed), ('passed', 'failed'))
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('raw data')
plt.show()


# In[19]:


# split the data
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.33, random_state = 10)
print(x_train.shape, x_test.shape, x.shape)


# In[20]:


# establish the model
from keras.models import Sequential
from keras.layers import Dense, Activation

mlp = Sequential()
# units该神经元个数为20，输入维度input_dim为2（x1，x2），激活函数activation（sigmoid二分类常用，还有线性等其他）
mlp.add(Dense(units = 20, input_dim = 2, activation = 'sigmoid'))
mlp.add(Dense(units = 1, activation = 'sigmoid'))
mlp.summary()


# In[21]:


# compile the model,配置模型训练的参数，模型优化方法（求解方法）以及损失函数类型(binary_crossentropy针对二分类)
mlp.compile(optimizer = 'adam', loss = 'binary_crossentropy')


# In[47]:


# train the model:epochs迭代次数，此处训练迭代1000，随着训练次数越多，损失函数loss越小并区域稳定，稳定之后准确率达到最佳
# Epoch 3000/3000
# 14/14 [==============================] - 0s 2ms/step - loss: 0.1285
mlp.fit(x_train, y_train, epochs = 1000)


# In[50]:


# make prediction and calculate the accuracy
# 你的错误 'Sequential' object has no attribute 'predict_classes' 是因为 predict_classes 方法已经被 Keras/TensorFlow 新版本彻底移除了
# 使用
# y_train_predict = mlp.predict(x_train)
# y_train_predict = np.argmax(y_train_predict, axis = 1)

from sklearn.metrics import accuracy_score
# y_train_predict = mlp.predict_classes(x_train)
y_train_predict = mlp.predict(x_train)
y_train_predict = np.argmax(y_train_predict, axis = 1)
train_accuracy = accuracy_score(y_train, y_train_predict)
print(train_accuracy)


# In[51]:


y_test_predict = mlp.predict(x_test)
y_test_predict = np.argmax(y_test_predict, axis = 1)
test_accuracy = accuracy_score(y_test, y_test_predict)
print(test_accuracy)


# In[52]:


print(type(y_train_predict))
y_train_predict_form = pd.Series(i for i in y_train_predict)
print(y_train_predict_form)


# In[53]:


# generate new data for plot
xx, yy = np.meshgrid(np.arange(0, 1, 0.01), np.arange(0, 1, 0.01))
x_range = np.c_[xx.ravel(), yy.ravel()]
y_range_predict = mlp.predict(x_range)
y_range_predict = np.argmax(y_range_predict, axis = 1)
print(type(y_range_predict))


# In[54]:


# format the output
y_range_predict_form = pd.Series(i for i in y_range_predict)
print(y_range_predict_form)


# In[55]:


# visualize the data
fig2 = plt.figure(figsize = (5, 5))
passed_predict = plt.scatter(x_range[:, 0][y_range_predict_form == 1], x_range[:, 1][y_range_predict_form == 1])
failed_predict = plt.scatter(x_range[:, 0][y_range_predict_form == 0], x_range[:, 1][y_range_predict_form == 0])

passed = plt.scatter(x.loc[:, 'x1'][y == 1], x.loc[:, 'x2'][y == 1])
failed = plt.scatter(x.loc[:, 'x1'][y == 0], x.loc[:, 'x2'][y == 0])
plt.legend((passed, failed, passed_predict, failed_predict), ('passed', 'failed', 'passed_predict', 'failed_predict'))
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('prediction data')
plt.show()


# In[ ]:




