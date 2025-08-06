```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import seaborn as sns

```


```python
# Example data
data = pd.DataFrame({
    'age': [25,34,22,45,52,23,40,60,48,33,55,28,38,42,36,27,46,50,29,41],
    'income': [40000,52000,30000,80000,90000,32000,75000,100000,85000,50000,
               88000,45000,70000,82000,60000,38000,79000,87000,42000,76000],
    'frequency': [5,7,4,10,12,3,8,14,11,6,13,5,9,10,7,4,11,12,5,9],
    'spending': [200,300,150,500,600,120,450,700,550,250,
                 580,220,480,520,350,180,530,590,240,470]
})

```


```python
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

print("Scaled data shape:", scaled_data.shape)

```

    Scaled data shape: (20, 4)
    


```python
inertia = []
K = range(1, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters k')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.show()

```


    
![png](ds3_files/ds3_3_0.png)
    



```python
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled_data)

data['Cluster'] = clusters

print(data.head())

```

       age  income  frequency  spending  Cluster
    0   25   40000          5       200        2
    1   34   52000          7       300        1
    2   22   30000          4       150        2
    3   45   80000         10       500        3
    4   52   90000         12       600        0
    


```python
pca = PCA(n_components=2)
principal_components = pca.fit_transform(scaled_data)
data['PCA1'] = principal_components[:,0]
data['PCA2'] = principal_components[:,1]

plt.figure(figsize=(7,5))
sns.scatterplot(
    x='PCA1', y='PCA2',
    hue='Cluster',
    palette='Set1',
    data=data,
    s=80
)
plt.title('Customer Segments (PCA Projection)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend()
plt.show()

```


    
![png](ds3_files/ds3_5_0.png)
    



```python
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(
    principal_components[:,0],
    principal_components[:,1],
    scaled_data[:,0],  # e.g., scaled age
    c=clusters,
    cmap='Set1',
    s=60
)

ax.set_xlabel('PCA1')
ax.set

```




    <bound method Axes3D.set of <Axes3D: xlabel='PCA1'>>




    
![png](ds3_files/ds3_6_1.png)
    



```python
summary = data.groupby('Cluster').mean()
print(summary)

```

                   age        income  frequency  spending      PCA1      PCA2
    Cluster                                                                  
    0        54.250000  91250.000000  12.750000     617.5  2.654309  0.179906
    1        34.333333  54000.000000   6.666667     300.0 -0.989697  0.102512
    2        25.666667  37833.333333   4.333333     185.0 -2.458813  0.043715
    3        42.857143  78142.857143   9.714286     500.0  1.014962 -0.184207
    


```python

```
