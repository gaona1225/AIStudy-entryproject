#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 基于 S10-transfer1.csv 数据，建立mlp模型，再实现模型迁移学习
# 1、实现x对y的预测，可视化结果
# 2、基于新数据 S10-transfer2.csv，对前模型进行二次训练，对比模型训练次数少的情况下的表现
# 备注：模型结构：mlp，两个隐藏层，每层50个神经元，激活函数relu，输出层激活函数linear，迭代次数100次


# In[36]:


# load the data
import pandas as pd
import numpy as np
data = pd.read_csv('S10-transfer1.csv')
data.head()


# In[37]:


# define x and y
x = data.loc[:, 'x']
y = data.loc[:, 'y']
y.head()


# In[38]:


# visualize the data
from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (7, 5))
plt.scatter(x, y)
plt.title('y vs x')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[39]:


x = np.array(x).reshape(-1, 1)
print(x.shape, y.shape)


# In[40]:


# set up mlp model
from keras.models import Sequential
from keras.layers import Dense
model1 = Sequential()
model1.add(Dense(units = 50, input_dim = 1, activation = 'relu'))
model1.add(Dense(units = 50, activation = 'relu'))
model1.add(Dense(units = 1, activation = 'linear'))
model1.compile(optimizer = 'adam', loss = 'mean_squared_error')
model1.summary()


# In[41]:


# train the model
model1.fit(x, y, epochs = 200)


# In[42]:


# make the prediction
y_predict = model1.predict(x)
y_predict


# In[43]:


fig2 = plt.figure(figsize = (7, 5))
plt.scatter(x, y)
plt.plot(x, y_predict, 'r')
plt.title('y vs x(epochs = 100)')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[44]:


y_predict = model1.predict(x)


# In[45]:


fig3 = plt.figure(figsize = (7, 5))
plt.scatter(x, y)
plt.plot(x, y_predict, 'r')
plt.title('y vs x(epochs = 200)')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[46]:


y_predict = model1.predict(x)


# In[47]:


fig4 = plt.figure(figsize = (7, 5))
plt.scatter(x, y)
plt.plot(x, y_predict, 'r')
plt.title('y vs x(epochs = 400)')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[48]:


# save our model
# from sklearn.externals import joblib
# 在新版 scikit-learn (>=0.21.0) 中，joblib 已被移除，不能再从 sklearn.externals 导入。你应该这样修改安装后之间到日
# conda list默认有joblib
import joblib
joblib.dump(model1, 'S10-transfer-model.m')


# In[49]:


# load our model (S10-transfer-model.m)
model2 = joblib.load('S10-transfer-model.m')


# In[50]:


data2 = pd.read_csv('S10-transfer2.csv')
data2.head()


# In[51]:


# define x2 and y2
x2 = data2.loc[:, 'x']
y2 = data2.loc[:, 'y']
x2.head()


# In[52]:


x2= np.array(x2).reshape(-1, 1)
print(x2.shape)


# In[53]:


y2_predict = model2.predict(x2)


# In[54]:


fig5 = plt.figure(figsize = (7, 5))
plt.scatter(x, y, label = 'data1')
plt.scatter(x2, y2, label = 'data2')
plt.plot(x, y2_predict, 'r', label = 'predict2')
plt.title('y vs x(call generate the model)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


# In[65]:


# 二次训练 transfer learning
model2.fit(x2, y2, epochs = 20)


# In[56]:


y2_predict = model2.predict(x2)


# In[57]:


fig6 = plt.figure(figsize = (7, 5))
plt.scatter(x, y, label = 'data1')
plt.scatter(x2, y2, label = 'data2')
plt.plot(x, y2_predict, 'r', label = 'predict2')
plt.title('y vs x(epochs = 10)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


# In[59]:


y2_predict = model2.predict(x2)


# In[60]:


fig6 = plt.figure(figsize = (7, 5))
plt.scatter(x, y, label = 'data1')
plt.scatter(x2, y2, label = 'data2')
plt.plot(x, y2_predict, 'r', label = 'predict2')
plt.title('y vs x(epochs = 20)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


# In[66]:


y2_predict = model2.predict(x2)


# In[67]:


# 针对S10-transfer.csv再训练400次后，趋势（红色抛物线）和实际数据拟合的比较好
# 针对S10-transfer2.csv，在S10-transfer-model.m基础上进行二次训练，在训练60次，和实际数据拟合就比较理想了，比重新训练减少了300多次训练次数
fig7 = plt.figure(figsize = (7, 5))
plt.scatter(x, y, label = 'data1')
plt.scatter(x2, y2, label = 'data2')
plt.plot(x, y2_predict, 'r', label = 'predict2')
plt.title('y vs x(epochs = 60)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


# In[ ]:




