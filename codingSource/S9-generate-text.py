#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 基于 S9-text.txt 文本数据，建立LSTM模型，预测序列文字task
# 1、完成数据预处理，将文字序列数据转化为可用于LSTM输入的数据
# 2、查看文字数据预处理后的数据结构，并进行数据分离操作
# 3、针对字符串输入(" flare is a teacher in ai industry. He obtained his phd in Australia")。预测出其对应的后续字符
# 备注：模型结构：单层LSTM，输出有20个神经元，每次使用前20个字符预测第21个字符


# In[83]:


# load the data
data = open('S9-text.txt').read()
# 移除换行符
data = data.replace('\n', '').replace('\r', '')
print(data)


# In[84]:


# 字符去重处理
letters = list(set(data))
print(letters)
num_letters = len(letters)
print(num_letters)


# In[85]:


# 建立字典
# int to char
int_to_char = {a: b for a, b in enumerate(letters)}
print(int_to_char)
# char to int
char_to_int = {b: a for a, b in enumerate(letters)}
print(char_to_int)


# In[86]:


# time_step
time_step = 20


# In[87]:


# 批量字符处理
import numpy as np
from keras.utils import to_categorical
# 滑动窗口提取数据
def extract_data(data, slide):
    x = []
    y = []
    for i in range(len(data) - slide):
        x.append([a for a in data[i : i + slide]])
        y.append(data[i + slide])
    return x, y
# 字符到数字的批量转化
def char_to_int_Data(x, y, char_to_int):
    x_to_int = []
    y_to_int = []
    for i in range(len(x)):
        x_to_int.append([char_to_int[char] for char in x[i]])
        y_to_int.append([char_to_int[char] for char in y[i]])
    return x_to_int, y_to_int
# 实现输入字符文章的批量处理，输入整个字符，滑动窗口大小，转化字典
def data_preprocessing(data, slide, num_letters, char_to_int):
    char_Data = extract_data(data, slide)
    int_Data = char_to_int_Data(char_Data[0], char_Data[1], char_to_int)
    Input = int_Data[0]
    Output = list(np.array(int_Data[1]).flatten())
    Input_RESHAPED = np.array(Input).reshape(len(Input), slide)
    new = np.random.randint(0, 10, size = [Input_RESHAPED.shape[0], Input_RESHAPED.shape[1], num_letters])
    for i in range(Input_RESHAPED.shape[0]):
        for j in range(Input_RESHAPED.shape[1]):
            new[i, j, :] = to_categorical(Input_RESHAPED[i, j], num_classes = num_letters)
    return new, Output


# In[88]:


# extrat x and y from data
x, y = data_preprocessing(data, time_step, num_letters, char_to_int)
# print(x)
print(x.shape)
# print(y)
print(len(y))


# In[89]:


# 数据分离（split the data）
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.1, random_state = 10)
print(x_train.shape, len(y_train))


# In[90]:


# 将y_train从list格式转换为one-hot格式
y_train_category = to_categorical(y_train, num_letters)
print(y_train_category)


# In[91]:


# set up the model
from keras.models import Sequential
from keras.layers import Dense, LSTM
model = Sequential()
model.add(LSTM(units = 20, input_shape = (x_train.shape[1], x_train.shape[2]), activation = 'relu'))
model.add(Dense(units = num_letters, activation = 'softmax'))
model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
model.summary()


# In[100]:


# train the model
model.fit(x_train, y_train_category, batch_size = 1000, epochs = 5)


# In[101]:


# make prediction based on the train data
# y_train_predict = model.predict_classes(x_train)
# y_train = model.predict(x_train)
# y_train = (y_train > 0.5).astype("int32")
y_train_predict = model.predict(x_train)
y_train_predict = (y_train_predict > 0.5).astype("int32")
print(y_train_predict)


# In[102]:


# transform the int to letters
print(type(y_train_predict))
y_train_predict_char = [int_to_char[np.argmax(i)] for i in y_train_predict]
print(y_train_predict_char)


# In[103]:


from sklearn.metrics import accuracy_score
y_train_predict = np.argmax(y_train_predict, axis = 1)
print(type(y_train), type(y_train_predict))
accuracy_train = accuracy_score(y_train, y_train_predict)
print(accuracy_train)


# In[104]:


y_test_predict = model.predict(x_test)
y_test_predict = (y_test_predict > 0.5).astype("int32")
y_test_predict = np.argmax(y_test_predict, axis = 1)
accuracy_test = accuracy_score(y_test, y_test_predict)
print(accuracy_test)
# print(y_test_predict)
# print(y_test)


# In[105]:


new_letters = 'flare is a teacher in ai industry. He obtained his phd in Australia.'
x_new, y_new = data_preprocessing(new_letters, time_step, num_letters, char_to_int)
y_new_predict = model.predict(x_new)
y_new_predict = (y_new_predict > 0.5).astype("int32")
y_new_predict = np.argmax(y_new_predict, axis = 1)
print(y_new_predict)

y_new_predict_char = [int_to_char[i] for i in y_new_predict]
print(y_new_predict_char)

accuracy_new = accuracy_score(y_new, y_new_predict)
print(accuracy_new)


# In[107]:


# 每次使用前20个字符预测第21个字符
for i in range(0, x_new.shape[0] - 20):
    print(new_letters[i: i + 20], '--predict next letters is --', y_new_predict_char[i])


# In[ ]:




