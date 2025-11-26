#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 基于 S9-stock.csv 数据，建立RNN模型，预测股价task
# 1、完成数据预处理，将序列数据转化为可用于RNN输入的数据
# 2、对新数据 S9-stock-test.csv 数据进行预测，可视化结果
# 3、存储预测结果，并观察局部预测结果
# 备注：模型结构：单层RNN，输出有5个神经元，每次使用前8各数据预测第9个数据


# In[2]:


# load the data
import pandas as pd
import numpy as np
data = pd.read_csv('S9-stock.csv')
data.head()


# In[3]:


price = data.loc[:, 'close']
price.head()


# In[4]:


# 归一化处理，将price处理为0-1之间的数
price_normal = price / max(price)
print(price_normal.head())


# In[21]:


from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (8, 5))
plt.plot(price)
plt.title('close price')
plt.xlabel('time')
plt.ylabel('price')
plt.show()


# In[25]:


# define x and y
# define method to extract x and y
def extract_data(data, time_step):
    x = []
    y = []
    # 如果有0,1,2,3,...,8,9这10个样本，假设time_step设置为8，即每8个样本一组，那么每组分别是
    # 第一组：0,1,2,...,6,7第二组：1,2,3...,6,7,8第三组2,3,4...,6,7,8,9
    for i in range(len(data) - time_step):
        x.append([a for a in data[i: i + time_step]])
        y.append(data[i + time_step])
    x = np.array(x)
    x = x.reshape(x.shape[0], x.shape[1], 1)
    return x, y


# In[28]:


# define x and y
time_step = 8
x, y = extract_data(price_normal, time_step)
# print(x.shape)
print(x[0, :, :])
# print(y)


# In[29]:


# set up the model
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN
model = Sequential()
# add RNN layer
model.add(SimpleRNN(units = 5, input_shape = (time_step, 1), activation = 'relu'))
# add output layer
model.add(Dense(units = 1, activation = 'linear'))
# configure the model
model.compile(optimizer = 'adam', loss = 'mean_squared_error')
model.summary()


# In[35]:


print(x.shape, len(y))
print(type(x), type(y))
y = np.array(y)
print(type(x), type(y))


# In[36]:


# train the model

model.fit(x, y, batch_size = 30, epochs = 200)


# In[38]:


# make prediction based on the training data
# 将归一化之后的y * max(price)还原
y_train_predict = model.predict(x) * max(price)
y_train = y * max(price)
# print(y_train_predict, y_train)


# In[40]:


fig2 = plt.figure(figsize = (8, 5))
plt.plot(y_train, label = 'real price')
plt.plot(y_train_predict, label = 'predict price')
plt.title('close price')
plt.xlabel('time')
plt.ylabel('price')
plt.legend()
plt.show()


# In[41]:


data_test = pd.read_csv('S9-stock-test.csv')
data_test.head()


# In[45]:


price_test = data_test.loc[:, 'close']
# 保证归一化规则的统一，所以分母还是延用max(price)而不是max(price_test)
price_test_norm = price_test / max(price)
# extract x_test and y_test
x_test_norm, y_test_norm = extract_data(price_test_norm, time_step)
print(x_test_norm.shape, len(y_test_norm))
print(type(x_test_norm), type(y_test_norm))
y_test_norm = np.array(y_test_norm)
print(type(x_test_norm), type(y_test_norm))


# In[48]:


# make prediction based on the test data
y_test_predict = model.predict(x_test_norm) * max(price)
y_test = y_test_norm * max(price)
y_test[0]


# In[49]:


fig3 = plt.figure(figsize = (8, 5))
plt.plot(y_test, label = 'real price_test')
plt.plot(y_test_predict, label = 'predict price_test')
plt.title('close price')
plt.xlabel('time')
plt.ylabel('price')
plt.legend()
plt.show()


# In[56]:


# 存储预测结果，并观察局部预测结果
result_y_test = y_test.reshape(-1, 1)
result_y_test_predict = y_test_predict
print(result_y_test.shape, result_y_test_predict.shape)
# 合并两个数组
result = np.concatenate((result_y_test, result_y_test_predict), axis = 1)
print(result.shape)
result = pd.DataFrame(result, columns = ['real_price_test', 'predict_price_test'])
result.to_csv('S9-stock-test-predict-output.csv')


# In[ ]:




