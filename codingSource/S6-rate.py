#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 酶活性预测实战task
# 1、基于 S6-rate-train.csv 数据，建立线性回归模型，计算其在 S6-rate-test.csv 数据熵的r2分数，可视化模型预测结果
# 2、加入多项式特征（2次， 5次），建立回归模型
# 3、计算多项式回归模型对测试数据进行预测的r2分数，判断哪个模型预测更准确--二项式更合理，五项式过拟合了，线性回归欠拟合
# 4、可视化多项式回归模型数据预测结果，判断哪个模型预测更准确


# In[13]:


# load the train data
import pandas as pd
import numpy as np
data_train = pd.read_csv('S6-rate-train.csv')
data_train.head()


# In[14]:


# define x_train and y_train
x_train = data_train.loc[:, 'T']
y_train = data_train.loc[:, 'rate']
# y_train.head()


# In[15]:


# visulize the data
from matplotlib import pyplot as plt
fig_train = plt.figure(figsize = (5, 5))
plt.scatter(x_train, y_train)
plt.title('raw data')
plt.xlabel('temperature')
plt.ylabel('rate')
plt.show()


# In[16]:


x_train = np.array(x_train).reshape(-1, 1)
y_train = np.array(y_train).reshape(-1, 1)
print(x_train.shape, y_train.shape)


# In[20]:


# establish linear regression model and make prediction
from sklearn.linear_model import LinearRegression
lr_model = LinearRegression()
lr_model.fit(x_train, y_train)


# In[24]:


# load the test data
data_test = pd.read_csv('S6-rate-test.csv')
x_test = data_test.loc[:, 'T']
y_test = data_test.loc[:, 'rate']
x_test = np.array(x_test).reshape(-1, 1)
y_test = np.array(y_test).reshape(-1, 1)
y_test.shape


# In[25]:


# make prediction on the training and testing data
y_predict_train = lr_model.predict(x_train)
y_predict_test = lr_model.predict(x_test)
from sklearn.metrics import r2_score
r2_train = r2_score(y_train, y_predict_train)
r2_test = r2_score(y_test, y_predict_test)
print('training r2:', r2_train, 'testing r2:', r2_test)


# In[28]:


# generate new data
x_range = np.linspace(40, 90, 300).reshape(-1, 1)
y_range_predict = lr_model.predict(x_range)


# In[30]:


fig_range = plt.figure(figsize = (5, 5))
plt.plot(x_range, y_range_predict)
plt.scatter(x_train, y_train)
plt.title('prediction data')
plt.xlabel('temperature')
plt.ylabel('rate')
plt.show()


# In[32]:


# 多项式模型
# generate new features
from sklearn.preprocessing import PolynomialFeatures
poly_model = PolynomialFeatures(degree = 2)
x_multi_train = poly_model.fit_transform(x_train)
x_multi_test = poly_model.transform(x_test)
# print(x_train, x_multi_train)


# In[34]:


lr_multi_model = LinearRegression()
lr_multi_model.fit(x_multi_train, y_train)
y_multi_predict_train = lr_multi_model.predict(x_multi_train)
y_multi_predict_test = lr_multi_model.predict(x_multi_test)

r2_multi_train = r2_score(y_train, y_multi_predict_train)
r2_multi_test = r2_score(y_test, y_multi_predict_test)
print('multi training r2:', r2_multi_train, 'multi testing r2:', r2_multi_test)


# In[35]:


x_multi_range = np.linspace(40, 90, 300).reshape(-1, 1)
x_multi_range = poly_model.transform(x_multi_range)
y_multi_range_predict = lr_multi_model.predict(x_multi_range)


# In[47]:


fig_multi_range = plt.figure(figsize = (5, 5))
# 需要使用原始的x_range进行绘图，因为x_multi_range是多维的，无法在平面展示
# plt.plot(x_multi_range, y_multi_range_predict)
plt.plot(x_range, y_multi_range_predict)
plt.scatter(x_train, y_train)
plt.scatter(x_test, y_test)
plt.title('multi prediction result degree = 2')
plt.xlabel('temperature')
plt.ylabel('rate')
plt.show()


# In[42]:


# 多项式模型 - degree = 5
# generate new features
poly5 = PolynomialFeatures(degree = 5)
x_5_train = poly5.fit_transform(x_train)
x_5_test = poly5.transform(x_test)
# x_5_train.shape


# In[44]:


lr_5_model = LinearRegression()
lr_5_model.fit(x_5_train, y_train)
y_5_predict_train = lr_5_model.predict(x_5_train)
y_5_predict_test = lr_5_model.predict(x_5_test)

r2_5_train = r2_score(y_train, y_5_predict_train)
r2_5_test = r2_score(y_test, y_5_predict_test)
print('degree=5 training r2:', r2_5_train, 'degree=5 testing r2:', r2_5_test)


# In[45]:


x_5_range = np.linspace(40, 90, 300).reshape(-1, 1)
x_5_range = poly5.transform(x_5_range)
y_5_range_predict = lr_5_model.predict(x_5_range)


# In[46]:


fig_5_range = plt.figure(figsize = (5, 5))
plt.plot(x_range, y_5_range_predict)
plt.scatter(x_train, y_train)
plt.scatter(x_test, y_test)
plt.title('multi prediction result degree = 5')
plt.xlabel('temperature')
plt.ylabel('rate')
plt.show()


# In[ ]:




