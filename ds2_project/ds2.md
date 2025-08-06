```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

```


```python
# Dummy dataset
data = pd.DataFrame({
    'student_id': [1, 2, 3, 4, 5, 6, 7, 8],
    'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eva', 'Frank', 'Grace', 'Helen'],
    'marks': [78, 45, 92, 55, 35, 88, 65, 40],
    'attendance': [85, 60, 95, 75, 55, 98, 80, 50],
    'logins': [20, 5, 35, 12, 4, 40, 15, 3]
})

```


```python
print(data.isnull().sum())

# Drop or fill missing
data = data.dropna()
# OR:
# data = data.fillna(0)

```

    student_id    0
    name          0
    marks         0
    attendance    0
    logins        0
    dtype: int64
    


```python
# Class average marks
avg_marks = data['marks'].mean()
print(f"Average Marks: {avg_marks:.2f}")

# Class average attendance
avg_attendance = data['attendance'].mean()
print(f"Average Attendance: {avg_attendance:.2f}")

# Average logins
avg_logins = data['logins'].mean()
print(f"Average Logins: {avg_logins:.2f}")

```

    Average Marks: 62.25
    Average Attendance: 74.75
    Average Logins: 16.75
    


```python
# Correlation matrix
corr = data[['marks', 'attendance', 'logins']].corr()
print(corr)

# Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

```

                   marks  attendance    logins
    marks       1.000000    0.972611  0.954042
    attendance  0.972611    1.000000  0.945987
    logins      0.954042    0.945987  1.000000
    


    
![png](ds2_files/ds2_4_1.png)
    



```python
# Plot attendance vs marks
plt.figure(figsize=(7,5))
sns.scatterplot(x='attendance', y='marks', data=data)
plt.title("Attendance vs Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Marks")
plt.show()

```


    
![png](ds2_files/ds2_5_0.png)
    



```python
# Flag struggling students
data['status'] = np.where(data['marks'] < 50, 'Struggling', 'Top')

# Bar chart
plt.figure(figsize=(6,4))
sns.countplot(x='status', data=data)
plt.title("Count of Top vs Struggling Students")
plt.show()

```


    
![png](ds2_files/ds2_6_0.png)
    



```python
# Sort by marks
sorted_data = data.sort_values(by='marks', ascending=False)

plt.figure(figsize=(8,4))
sns.barplot(x='marks', y='name', data=sorted_data, palette='viridis')
plt.title("Student Marks")
plt.xlabel("Marks")
plt.ylabel("Student Name")
plt.show()

```

    C:\Users\srava\AppData\Local\Temp\ipykernel_15796\2810209402.py:5: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.barplot(x='marks', y='name', data=sorted_data, palette='viridis')
    


    
![png](ds2_files/ds2_7_1.png)
    



```python
data.to_csv("student_performance_analysis.csv", index=False)

```


```python

```


```python

```


```python

```


```python

```
