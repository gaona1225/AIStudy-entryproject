#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 根据 S10-apple 样本，建立模型，对test的图片进行普通/其他苹果判断 task
# 1、数据增加，扩充确认为普通苹果的样本数量(手动将S10-apple中原始的30张图片和基于S10-apple/common-apple下图片新生成的200张图片S10-apple-gen拷贝到新创建的S10-apple-train中，总共230张图片作为此次训练图片)
# 2、特征提取额，使用VGG16模型提取图像特征
# 3、图片批量处理
# 4、Kmeans模型尝试普通、其他苹果聚类
# 5、基于标签数据矫正结构，并可视化
# 6、Meanshift模型提升模型表现
# 7、数据将为PCA处理，提升模型表现


# In[3]:


# 数据增强
from keras.preprocessing.image import ImageDataGenerator
path = 'S10-apple' # 需要加强的图片文件路径
dst_path = 'S10-apple-gen' # 加强生成的图片存放路径
datagen = ImageDataGenerator(rotation_range = 10, width_shift_range = 0.1, height_shift_range = 0.02, horizontal_flip = True, vertical_flip = True)
gen = datagen.flow_from_directory(path, target_size = (224, 224), batch_size = 2, save_to_dir = dst_path, save_prefix = 'gen', save_format = 'png')

for i in range(100):
    gen.next()


# In[6]:


# load the image提取单张图片的特征
from keras.utils import load_img, img_to_array
img_path = 'S10-apple/test.png'
img = load_img(img_path, target_size = (224, 224))
print(type(img))


# In[7]:


# visualize the image
from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (5, 5))
plt.imshow(img)


# In[9]:


img = img_to_array(img)
print(type(img))
print(img.shape)


# In[12]:


from keras.applications.vgg16 import VGG16
from keras.applications.vgg16 import preprocess_input
import numpy as np
model_vgg = VGG16(weights = 'imagenet', include_top = False)
x = np.expand_dims(img, axis = 0)
x = preprocess_input(x)
print(x.shape)


# In[13]:


# 单张图片特征提取
features = model_vgg.predict(x)
print(features.shape)


# In[14]:


# flatten
features = features.reshape(1, 7 * 7 * 512)
print(features.shape)


# In[23]:


# list all the names of the data
import os
folder = 'S10-apple-train'
dirs = os.listdir(folder)
# print(dirs)
# print(len(dirs))
# 名称合并
img_path = []
for i in dirs:
    if os.path.splitext(i)[1] == '.png':
        img_path.append(i)
img_path = [folder + '//' + i for i in img_path]
# print(img_path)


# In[24]:


# define a method to extract the features
def modelProcess(img_path, model):
    img = load_img(img_path, target_size = (224, 224))
    img = img_to_array(img)
    x = np.expand_dims(img, axis = 0)
    x = preprocess_input(x)
    x_vgg = model.predict(x)
    x_vgg = x_vgg.reshape(1, 7 * 7 * 512)
    return x_vgg


# In[25]:


# 图像批量处理
features_train = np.zeros([len(img_path), 7 * 7 * 512])
for i in range(len(img_path)):
    feature_i = modelProcess(img_path[i], model_vgg)
    print('preprocessed:', img_path[i])
    features_train[i] = feature_i


# In[26]:


print(features_train.shape)


# In[28]:


# define x; 30张图片10张普通苹果，增强了200张普通苹果
x = features_train


# In[30]:


# set up a kmeans- un-supervised model
from sklearn.cluster import KMeans
cnn_kmeans = KMeans(n_clusters = 2, max_iter = 2000)
cnn_kmeans.fit(x)


# In[31]:


# make prediction 多的样本是普通苹果
y_predict_kmeans = cnn_kmeans.predict(x)
print(y_predict_kmeans)


# In[32]:


from collections import Counter
print(Counter(y_predict_kmeans)) # 预测结果统计，数量多的为普通苹果


# In[33]:


normal_apple_id = 0


# In[36]:


# visualize the result
fig2 = plt.figure(figsize = (10, 40))
for i in range(45):
    for j in range(5):
        img = load_img(img_path[i * 5 + j]) # read the image
        plt.subplot(45, 5, i * 5 + j + 1)
        plt.title('apple' if y_predict_kmeans[i * 5 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[38]:


# list all the names of the test data
import os
folder_test = 'S10-apple-test'
dirs_test = os.listdir(folder_test)
# print(dirs_test)
# print(len(dirs_test))
# 名称合并
img_path_test = []
for i in dirs_test:
    if os.path.splitext(i)[1] == '.png':
        img_path_test.append(i)
img_path_test = [folder_test + '//' + i for i in img_path_test]
print(img_path_test)
print(len(img_path_test))


# In[39]:


# 图像批量处理-测试数据
features_test = np.zeros([len(img_path_test), 7 * 7 * 512])
for i in range(len(img_path_test)):
    feature_i = modelProcess(img_path_test[i], model_vgg)
    print('preprocessed:', img_path_test[i])
    features_test[i] = feature_i
x_test = features_test
print(x_test.shape)


# In[41]:


y_predict_kmeans_test = cnn_kmeans.predict(x_test)
print(y_predict_kmeans_test)


# In[42]:


# visualize the result
fig3 = plt.figure(figsize = (10, 10))
for i in range(3):
    for j in range(4):
        img = load_img(img_path_test[i * 4 + j]) # read the image
        plt.subplot(3, 4, i * 4 + j + 1) # subplot 最少从1开始，但是数组索引是从0开始
        plt.title('apple' if y_predict_kmeans[i * 4 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[57]:


# set up the meanshift model
from sklearn.cluster import MeanShift, estimate_bandwidth
# obtain the bandwidth
bw = estimate_bandwidth(x, n_samples = 60)
print(bw)
cnn_ms = MeanShift(bandwidth = bw)
cnn_ms.fit(x)


# In[58]:


# make prediction
y_predict_ms = cnn_ms.predict(x)
print(y_predict_ms)


# In[59]:


print(Counter(y_predict_ms)) # 预测结果统计，数量多的为普通苹果


# In[60]:


fig4 = plt.figure(figsize = (10, 40))
for i in range(45):
    for j in range(5):
        img = load_img(img_path[i * 5 + j]) # read the image
        plt.subplot(45, 5, i * 5 + j + 1)
        plt.title('apple' if y_predict_kmeans[i * 5 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[61]:


y_predict_ms_test = cnn_ms.predict(x_test)


# In[62]:


fig3 = plt.figure(figsize = (10, 10))
for i in range(3):
    for j in range(4):
        img = load_img(img_path_test[i * 4 + j]) # read the image
        plt.subplot(3, 4, i * 4 + j + 1) # subplot 最少从1开始，但是数组索引是从0开始
        plt.title('apple' if y_predict_kmeans[i * 4 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[65]:


# pca降维
from sklearn.preprocessing import StandardScaler
stds = StandardScaler()
x_norm = stds.fit_transform(x)
# pca analysis
from sklearn.decomposition import PCA
pca = PCA(n_components = 200)
x_pca = pca.fit_transform(x_norm)


# In[66]:


# calculate the variance ratio of each components
var_ratio = pca.explained_variance_ratio_
print(np.sum(var_ratio))


# In[68]:


print(x_pca.shape, x.shape)


# In[70]:


# obtain the bandwidth
bw = estimate_bandwidth(x_pca, n_samples = 140)
print(bw)
cnn_pca_ms = MeanShift(bandwidth = bw)
cnn_pca_ms.fit(x_pca)


# In[72]:


y_predict_pca_ms = cnn_pca_ms.predict(x_pca)
y_predict_pca_ms


# In[73]:


print(Counter(y_predict_pca_ms)) # 预测结果统计，数量多的为普通苹果


# In[75]:


fig6 = plt.figure(figsize = (10, 40))
for i in range(45):
    for j in range(5):
        img = load_img(img_path[i * 5 + j]) # read the image
        plt.subplot(45, 5, i * 5 + j + 1)
        plt.title('apple' if y_predict_pca_ms[i * 5 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[77]:


x_norm_test = stds.transform(x_test)
x_pca_test = pca.transform(x_norm_test)


# In[78]:


y_predict_pca_ms_test = cnn_pca_ms.predict(x_pca_test)


# In[80]:


fig7 = plt.figure(figsize = (10, 10))
for i in range(3):
    for j in range(4):
        img = load_img(img_path_test[i * 4 + j]) # read the image
        plt.subplot(3, 4, i * 4 + j + 1) # subplot 最少从1开始，但是数组索引是从0开始
        plt.title('apple' if y_predict_pca_ms_test[i * 4 + j] == normal_apple_id else 'others')
        plt.imshow(img), plt.axis('off')


# In[ ]:




