#!/usr/bin/env python
# coding: utf-8

# In[3]:


# load the data
import pandas as pd
import numpy as np
data = pd.read_csv('kc_house_data_98004.csv')
print(data.head())


# In[4]:


from matplotlib import pyplot as plt
fig = plt.figure(figsize=(10,10))
# subplot多数据图组合在一起(共6张图片，因为总共6个因子，分别为bedrooms,bathrooms,sqft_lot,sqft_above,sqft_basement,yr_built)，方便对比参照
fig1 = plt.subplot(331)
plt.scatter(data.loc[:, 'bedrooms'], data.loc[:, 'price'])
plt.title('price vs number of bedrooms')

fig2 = plt.subplot(332)
plt.scatter(data.loc[:, 'bathrooms'], data.loc[:, 'price'])
plt.title('price vs number of bathrooms')

fig3 = plt.subplot(333)
plt.scatter(data.loc[:, 'sqft_lot'], data.loc[:, 'price'])
plt.title('price vs size of sqft_lot')

fig4 = plt.subplot(334)
plt.scatter(data.loc[:, 'sqft_above'], data.loc[:, 'price'])
plt.title('price vs size of sqft_above')

fig5 = plt.subplot(335)
plt.scatter(data.loc[:, 'sqft_basement'], data.loc[:, 'price'])
plt.title('price vs size of sqft_basement')

fig6 = plt.subplot(336)
plt.scatter(data.loc[:, 'yr_built'], data.loc[:, 'price'])
plt.title('price vs yr_built')
# 设置subplot行之间（行子图之间的间距）
plt.tight_layout()
plt.show()


# In[6]:


# define x and y 以bedrooms数量作为因子
x = data.loc[:, 'bedrooms']
y = data.loc[:, 'price']
# 数据维度转化
x = np.array(x).reshape(-1, 1)


# In[7]:


# set up the linear regression model
from sklearn.linear_model import LinearRegression
LR_bedrooms = LinearRegression()
# train the model
LR_bedrooms.fit(x, y)


# In[8]:


# calculate the price vs bedrooms
y_predict_bedrooms = LR_bedrooms.predict(x)
# print(y_predict_bedrooms)


# In[9]:


# evalute the model
from sklearn.metrics import mean_squared_error, r2_score
mean_squared_error_bedrooms = mean_squared_error(y, y_predict_bedrooms)
r2_score_bedrooms = r2_score(y, y_predict_bedrooms)
print(mean_squared_error_bedrooms,r2_score_bedrooms)


# In[10]:


# 同时可视化y和y_predict，方便对照，对照之后可以发现以单个因子bedrooms来对price进行预测拟合度不好。r2_score需要越趋近1拟合的越好，0.14792326329178784可以知道不理想
fig_com_1 = plt.figure(figsize = (5,5))
plt.scatter(x, y)
plt.plot(x, y_predict_bedrooms, 'r')
plt.show()


# In[11]:


# 加入其他因子，实现多因子模型 define x_multi
# x_multi关注因子，去掉price
x_multi = data.drop(['price'], axis=1)
x_multi.head()


# In[12]:


# set up multi factors model
LR_multi = LinearRegression()
# train the model
LR_multi.fit(x_multi, y)


# In[13]:


# make prediction
y_predict_multi = LR_multi.predict(x_multi);
# print(y_predict_multi)


# In[14]:


# evalute the model
mean_squared_error_multi = mean_squared_error(y, y_predict_multi)
r2_score_multi = r2_score(y, y_predict_multi)
print(mean_squared_error_multi,r2_score_multi)


# In[15]:


fig_com_2 = plt.figure(figsize = (5,5))
fig_com_11 = plt.subplot(221)
plt.scatter(x, y)
plt.plot(x, y_predict_bedrooms, 'r')
fig_com_12 = plt.subplot(222)
plt.scatter(x, y)
plt.plot(x, y_predict_multi, 'r')
plt.show()


# In[16]:


# 对测试数据进行房价预测
x_test = [4,1.75,7960,1340,760,1955]
x_test = np.array(x_test).reshape(1,-1)
y_test_predict = LR_multi.predict(x_test)
print(y_test_predict)


# In[ ]:




