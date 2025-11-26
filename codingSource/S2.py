#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 任务：
# 基于generated_data.csv数据，建立线性回归模型，预测x=3.5对应的y值，评估模型表现
# MSE越小越好，R2分数越接近1越好，y预测 vs y实际集中度越高越好(越接近直线分布)

# 代码todo步骤
# 加载数据（load the data）
# 数据赋值（define x 和 y）
# 展示数据（visualize the data）:根据目测分析图形展示的分布规律，选择训练模型
# 建立模型（set up a linear regression model）
# 数据处理（deal with data）:针对训练的数据需要进行处理，例如维度处理（报错："dtype='numeric' is not compatible with arrays of bytes/strings."）等
# 模型训练
# 预测模型结果y_predict
# 寻找模型函数，得函数参数(y = ax + b。a = 2, b = 5,函数关系 y = 2x + 5)
# 评估模型表现,比较y和y_predict，求MSE和R2_score,MSE越趋近0，R2_score越趋近1，表示拟合的越好。


# In[5]:


# load the data
import pandas as pd
data = pd.read_csv('s2-generated_data.csv')
# print(data)
# 显示数据表的前几行，默认为前5行
print(data.head())
print('data type is: ', type(data), '===data 维度 is: ', data.shape)


# In[9]:


# 数据赋值,define x 和 y
x = data.loc[:, 'x']
y = data.loc[:, 'y']
print('x is:')
print(x)
print('y is: ')
print(y)


# In[12]:


# visualize the data, 看到显示图形，可以猜测是符合线性关系
from matplotlib import pyplot as plt
plt.figure(figsize=(5,5))
plt.scatter(x, y)
plt.show()


# In[15]:


pip install scikit-learn --only-binary :all:


# In[23]:


# set up a linear regression model
from sklearn.linear_model import LinearRegression
lr_model = LinearRegression()
print(x, y)
print(type(x), x.shape)


# In[26]:


# 数据处理 deal with data
import numpy as np
x = np.array(x).reshape(-1, 1)
y = np.array(y).reshape(-1, 1)
print(type(x), x.shape, type(y), y.shape)


# In[27]:


# 模型训练
lr_model.fit(x, y)


# In[30]:


# 预测模型结果
y_predict = lr_model.predict(x)
print(y_predict)
# 预测3.5的值
y3 = lr_model.predict([[3.5]])
print('y3.5 is: ', y3)


# In[32]:


# 寻找函数关系，得因子参数
a = lr_model.coef_
b = lr_model.intercept_
print(a, b)


# In[34]:


# 评估模型表现
from sklearn.metrics import mean_squared_error, r2_score
MSE = mean_squared_error(y, y_predict)
R2 = r2_score(y, y_predict)
print(MSE, R2)


# In[36]:


plt.figure()
plt.plot(y, y_predict)
plt.show()


# In[ ]:




