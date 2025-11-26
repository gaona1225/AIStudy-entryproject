#!/usr/bin/env python
# coding: utf-8

# In[4]:


# kc_house_data_whole_state.csv是全部源数据，
# 将数据随机拆分成两部分，一份为kc_house_data_whole_state_train.csv,另一份为kc_house_data_whole_state_test.csv
import pandas as pd
from sklearn.model_selection import train_test_split
data = pd.read_csv('kc_house_data_whole_state.csv')
train, test = train_test_split(data, test_size=0.2, random_state=0)#20%数据作为测试集
train.to_csv('kc_house_data_whole_state_train.csv', index=False)
test.to_csv('kc_house_data_whole_state_test.csv', index=False)


# In[ ]:


# 使用多因子针对kc_house_data_whole_state数据源进行模型搭建以及分析预测
# 数据加载及展示
# 数据预处理
# 模型建立及训练
# 模型预测
# 表现评估与可视化


# In[5]:


# load the data
train_data = pd.read_csv('kc_house_data_whole_state_train.csv')
train_data.head()


# In[15]:


# define x_multi and y
x_multi = data.drop(['price'], axis=1)
# x_multi.head()
y = data.loc[:, 'price']
# y.head()


# In[10]:


# data preprocessing, 因为此处多因子本身就是个多维


# In[16]:


# set up multi factors model
from sklearn.linear_model import LinearRegression
LR_multi = LinearRegression()
LR_multi.fit(x_multi, y)


# In[18]:


# make prediction
y_predict_multi = LR_multi.predict(x_multi)
y_predict_multi


# In[19]:


# evaluate the model
from sklearn.metrics import mean_squared_error, r2_score
mean_squared_error_multi = mean_squared_error(y, y_predict_multi)
r2_score_multi = r2_score(y, y_predict_multi)
print(mean_squared_error_multi, r2_score_multi)


# In[25]:


# evaluate 测试数据集进行
test_set = pd.read_csv('kc_house_data_whole_state_test.csv')
x_test = test_set.drop(['price'], axis = 1)
y_test = test_set.loc[:, 'price']
LR_multi.fit(x_test, y_test)


# In[26]:


y_test_predict = LR_multi.predict(x_test)


# In[28]:


# evaluate test set
mean_squared_error_test = mean_squared_error(y_test, y_test_predict)
r2_score_test = r2_score(y_test, y_test_predict)
print(mean_squared_error_test, r2_score_test)


# In[ ]:




