#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# AI开发实战基础
# 1.Python基本语法：基本运算、列表生成、函数、模块引入
# 2.Matplotlib：安装、引入、使用
# 3.Numpy：安装、引入、使用
# 4.Pandas：安装、引入、使用


# In[1]:


a = 1
b = 2
print(a+b)


# In[2]:


print(a, b)


# In[5]:


a = [1,2,3,4]
print(type(a))


# In[6]:


b = [x*10 for x in a]
print(type(b), b)


# In[7]:


# 创建加法运算函数
def plusFunction(a, b):
    return a + b
plusFunction(3,5)


# In[8]:


plusFunction(13,21)


# In[10]:


# 库模块引用
import random
r = random.random()
print('r is: ', r)
for i in [1,2,3,4,5,6,7,8,9,10]:
    r_i = random.random()
    print('r_i is: ',r_i)


# In[12]:


pip install matplotlib


# In[13]:


import matplotlib


# In[14]:


x = [1,2,3,4,5]
y = [2,3,4,5,6]
print('x is: ', x, 'y is: ', y)


# In[18]:


from matplotlib import pyplot as plt
# %matplotlib inline #此行代码作用是让图形在jupyter里面之间展示，新版本无需这行代码
fig1 = plt.figure(figsize=(5,5))
plt.plot(x, y)
plt.title('y vs x')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[19]:


from matplotlib import pyplot as plt
fig2 = plt.figure(figsize=(5,5))
plt.scatter(x, y)
plt.title('y vs x')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# In[24]:


import numpy as np
# 生成一个5行5列数组，对角线上是1，其他位置都是0
a = np.eye(5)
print('type a is: ', type(a))
print(a)
# 生成一个5行5列全是1的数组
b = np.ones([5,5])
print('type b is: ', type(b))
print(b)
print(b.shape)


# In[25]:


# 二维数组各项相加
c = a + b
print('type c is: ', type(c))
print(c)
print(c.shape)


# In[27]:


pip install pandas


# In[19]:


import pandas as pd
data = pd.read_csv('mine.csv')
print('type data is: ', type(data))
# 取头部几条数据
print(data)
Pclass = data.loc[:, 'Pclass']
print('Pclass is: ', type(Pclass), Pclass)
c = data.loc[:, 'Age'][Pclass<3]
print('=========')
print(c)


# In[21]:


import numpy as np
data_array = np.array(data)
print('data_array type is: ', type(data_array))
print(data_array)


# In[30]:


# 存储数据到本地
import pandas as pd
data = pd.read_csv('mine.csv')
data_new = data.to_csv('mine2.csv')


# In[ ]:




