#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 使用VGG16的结构提取图像特征，再根据特征建立mlp模型，实现猫狗图像识别。训练/测试数据 S8-pet/data_vgg
# data-vgg中 cat和dog各1000张图片
# 1、对数据进行分离、计算测试数据预测准确率
# 2、从网站下载猫/狗图片，对其进行预测
# 3、mlp模型：一个隐藏层，10个神经元


# In[1]:


# load the data
from keras.utils import load_img, img_to_array
img_path = 'S8-pet/dog.jpg'
# vgg-16 图片标准尺寸224 * 224
img = load_img(img_path, target_size = (224, 224))
img = img_to_array(img)
print(type(img))


# In[4]:


from keras.applications.vgg16 import VGG16
from keras.applications.vgg16 import preprocess_input
import numpy as np
model_vgg = VGG16(weights = 'imagenet', include_top = False)
x = np.expand_dims(img, axis = 0)
x = preprocess_input(x)
print(x.shape)


# In[6]:


# 特征（轮廓）提取
features = model_vgg.predict(x)
print(x.shape, features.shape)


# In[7]:


# flatten 成1行 7*7*512列
features = features.reshape(1, 7*7*512)
features.shape


# In[12]:


# visualize the data
from matplotlib import pyplot as plt
fig = plt.figure(figsize = (5, 5))
img = load_img(img_path, target_size = (224, 224))
plt.imshow(img)


# In[19]:


# 批量预处理图片load image and preprocess it with vgg16 structure
# from keras.utils import load_img, img_to_array
# from keras.applications.vgg16 import VGG16
# from keras.applications.vgg16 import preprocess_input
# import numpy as np
model_vgg = VGG16(weights = 'imagenet', include_top = False)
# define a method to load and preprocess the image
def modelProcess(img_path, model):
    img = load_img(img_path, target_size = (224, 224))
    img = img_to_array(img)
    x = np.expand_dims(img, axis = 0)
    x = preprocess_input(x)
    x_vgg = model.predict(x)
    x_vgg = x_vgg.reshape(1, 25088)
    return x_vgg
# list file names of the training datasets
import os
folder = 'S8-pet/data_vgg/cat'
dirs = os.listdir(folder)
# generate path for the images
img_path = []
for i in dirs:
    if os.path.splitext(i)[1] == '.jpg':
        img_path.append(i)
img_path = [folder + '//' + i for i in img_path]

# preprocess multiple images
features2 = np.zeros([len(img_path), 25088])
for i in range(len(img_path)):
    feature_i = modelProcess(img_path[i], model_vgg)
    print('preprocessed:', img_path[i])
    features2[i] = feature_i

folder = 'S8-pet/data_vgg/dog'
dirs = os.listdir(folder)
# generate path for the images
img_path = []
for i in dirs:
    if os.path.splitext(i)[1] == '.jpg':
        img_path.append(i)
img_path = [folder + '//' + i for i in img_path]

# preprocess multiple images
features1 = np.zeros([len(img_path), 25088])
for i in range(len(img_path)):
    feature_i = modelProcess(img_path[i], model_vgg)
    print('preprocessed:', img_path[i])
    features1[i] = feature_i

# label the resultes
print(features1.shape, features2.shape)
y1 = np.zeros(300)
y2 = np.zeros(300)

# generate the training data
x = np.concatenate((features1, features2), axis = 0)
y = np.concatenate((y1, y2), axis = 0)
y = y.reshape(-1, 1)
print(x.shape, y.shape)
    


# In[22]:


# split the training and test data
from sklearn.model_selection import train_test_split
# print(len(x), len(y))
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 50)
print(x_train.shape, x_test.shape, x.shape)


# In[24]:


# set up the MLP model
from keras.models import Sequential
from keras.layers import Dense
model = Sequential()
model.add(Dense(units = 10, activation = 'relu', input_dim = 25088))
model.add(Dense(units = 1, activation = 'sigmoid'))
model.summary()


# In[25]:


# configure the model
model.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
# train the model
model.fit(x_train, y_train, epochs = 50)


# In[30]:


# make the prediction
from sklearn.metrics import accuracy_score
# y_train_predict = model.predict_classes(x_train)
y_train_predict = model.predict(x_train)
# y_train_predict
y_train_predict = np.argmax(y_train_predict, axis = 1)
# y_train_predict
accuracy_train = accuracy_score(y_train, y_train_predict)
accuracy_train


# In[31]:


y_test_predict = model.predict(x_test)
y_test_predict = np.argmax(y_test_predict, axis = 1)
accuracy_test = accuracy_score(y_test, y_test_predict)
accuracy_test


# In[53]:


# load single image from website
img_path = 'S8-pet/10003.jpg'
# vgg-16 图片标准尺寸224 * 224
img = load_img(img_path, target_size = (224, 224))
img = img_to_array(img)
# print(type(img))
x = np.expand_dims(img, axis = 0)
x = preprocess_input(x)
# print(x.shape)
features = model_vgg.predict(x)
# print(x.shape, features.shape)
features = features.reshape(1, 7*7*512)
# features.shape
result = model.predict(features)
print('result1:', result)
result = (result > 0.5).astype("int32")
print('result2:', result)


# In[ ]:




