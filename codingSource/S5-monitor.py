#!/usr/bin/env python
# coding: utf-8

# In[1]:


# 异常检测实战task
# 1、基于 S5-monitor.csv数据，可视化数据分布情况、及其对应高斯分布的概率密度函数
# 2、建立模型，实现异常数据点预测
# 3、可视化异常检测处理结果
# 4、修改概率分布阈值EllipticEnvelope(contamination = 0.1)中的contamination,查看阈值改变对结果的影响


# In[4]:


# load the data
import pandas as pd
import numpy as np
monitor_data = pd.read_csv('S5-monitor.csv')
monitor_data.head()


# In[6]:


# visualize the data
from matplotlib import pyplot as plt
fig_monitor = plt.figure(figsize = (10, 5))
plt.scatter(monitor_data.loc[:, 'x1'], monitor_data.loc[:, 'x2'])
plt.title('monitor data')
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()


# In[7]:


# define x1 and x2
x_input_1 = monitor_data.loc[:, 'x1']
x_input_2 = monitor_data.loc[:, 'x2']
fig_monitor_distribute = plt.figure(figsize = (20, 5))
plt.subplot(121)
plt.hist(x_input_1, bins = 100)
plt.title('x1 distribution')
plt.xlabel('x1')
plt.ylabel('counts')

plt.subplot(122)
plt.hist(x_input_2, bins = 100)
plt.title('x2 distribution')
plt.xlabel('x2')
plt.ylabel('counts')
plt.show()


# In[8]:


# calculate the mean(均值) and sigma(标准差) of x1 and x2
x1_input_mean = x_input_1.mean()
x1_input_sigma = x_input_1.std()
x2_input_mean = x_input_2.mean()
x2_input_sigma = x_input_2.std()
print(x1_input_mean, x1_input_sigma, x2_input_mean, x2_input_sigma)


# In[9]:


# calculate the gaussian distribution p(x)(概率密度)
from scipy.stats import norm
# 创建0-20之间的点300个
x1_input_range = np.linspace(0, 20, 300)
# 高斯分布的密度函数
x1_input_normal = norm.pdf(x1_input_range, x1_input_mean, x1_input_sigma)
x2_input_range = np.linspace(0, 20, 300)
x2_input_normal = norm.pdf(x2_input_range, x2_input_mean, x2_input_sigma)
# print(x1_input_normal)


# In[10]:


# visualize the p(x) x1的高斯分布曲线
fig_px = plt.figure(figsize = (20, 5))
plt.subplot(121)
plt.plot(x1_input_range, x1_input_normal)
plt.title('norm p(x1)')
plt.subplot(122)
plt.plot(x2_input_range, x2_input_normal)
plt.title('norm p(x2)')
plt.show()


# In[11]:


# establish the model and predict
from sklearn.covariance import EllipticEnvelope
mointor_model = EllipticEnvelope()
mointor_model.fit(monitor_data)


# In[12]:


# make prediction
y_monitor_predict = mointor_model.predict(monitor_data)
print(pd.Series(y_monitor_predict).value_counts())


# In[14]:


# visualize the result
fig_monitor_compare = plt.figure(figsize = (10, 5))
orginal_data = plt.scatter(monitor_data.loc[:, 'x1'], monitor_data.loc[:, 'x2'], marker = 'X')
anomaly_data = plt.scatter(monitor_data.loc[:, 'x1'][y_monitor_predict==-1], monitor_data.loc[:, 'x2'][y_monitor_predict==-1], marker = 'o', facecolor = 'none', edgecolor = 'red', s = 150)
plt.title('monitor data compare')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend((orginal_data, anomaly_data),('orginal_data', 'anomaly_data'))
plt.show()


# In[17]:


# update 阈值,原始使用默认0.1，现修改设置为0.02
mointor_model_2 = EllipticEnvelope(contamination = 0.02)
mointor_model_2.fit(monitor_data)
y_monitor_predict_2 = mointor_model_2.predict(monitor_data)
fig_monitor_compare_2 = plt.figure(figsize = (10, 5))
orginal_data = plt.scatter(monitor_data.loc[:, 'x1'], monitor_data.loc[:, 'x2'], marker = 'X')
anomaly_data = plt.scatter(monitor_data.loc[:, 'x1'][y_monitor_predict_2==-1], monitor_data.loc[:, 'x2'][y_monitor_predict_2==-1], marker = 'o', facecolor = 'none', edgecolor = 'red', s = 150)
plt.title('monitor data compare update contamination')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend((orginal_data, anomaly_data),('orginal_data', 'anomaly_data'))
plt.show()


# In[18]:


# 对比效果图
fig_monitor_compare_new = plt.figure(figsize = (20, 5))
plt.subplot(121)
orginal_data = plt.scatter(monitor_data.loc[:, 'x1'], monitor_data.loc[:, 'x2'], marker = 'X')
anomaly_data = plt.scatter(monitor_data.loc[:, 'x1'][y_monitor_predict==-1], monitor_data.loc[:, 'x2'][y_monitor_predict==-1], marker = 'o', facecolor = 'none', edgecolor = 'red', s = 150)
plt.title('monitor data compare')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend((orginal_data, anomaly_data),('orginal_data', 'anomaly_data'))
plt.subplot(122)
orginal_data = plt.scatter(monitor_data.loc[:, 'x1'], monitor_data.loc[:, 'x2'], marker = 'X')
anomaly_data = plt.scatter(monitor_data.loc[:, 'x1'][y_monitor_predict_2==-1], monitor_data.loc[:, 'x2'][y_monitor_predict_2==-1], marker = 'o', facecolor = 'none', edgecolor = 'red', s = 150)
plt.title('monitor data compare update contamination')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend((orginal_data, anomaly_data),('orginal_data', 'anomaly_data'))
plt.show()


# In[ ]:




