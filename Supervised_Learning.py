# 1. Supervised Learning

# import python library to use
import pandas as pd # manage data
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# step 1: collect data
data = pd.read_excel('https://raw.githubusercontent.com/VincentYiiCodeGen/Python-for-Machine-Learning-Workshop/728297cfa40ae9ccfbebb47329f39735d156b77a/supervised_data_only.xlsx')
print(data)

# step 2: select input (x) and output (y)
# python list = [column name1, column name2, ...]
x = data[['study_hours', 'attendance_pct', 'assignment_completion_pct', 'mock_exam_score', 'final_score']]
y = data['pass']

# step 3: split data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
# x_train / y_train = training input / output
# x_test / y_test = testing input / output
# test_size = 0.2 -> take 20% data to do test, 80% give to model to study

# step 4: create model to study
tree_model = DecisionTreeClassifier() # activate decision tree model 决策树分类模型

# step 5: train the model - fit()
tree_model.fit(x_train, y_train)
# let model study: which types of students is more likely pass and fail

# step 6: make prediction
y_prediction = tree_model.predict(x_test)
print('Actual result: ', list(y_test))
print('Predicted result: ', list(y_prediction))

# step 7: accuracy percentage
accuracy = accuracy_score(y_test, y_prediction)
print(accuracy)

# step 8: predict a new student
new_student = pd.DataFrame({
    'study_hours': [5],
    'attendance_pct': [65],
    'assignment_completion_pct': [80],
    'mock_exam_score': [55],
    'final_score': [50]
})

new_student_prediction = tree_model.predict(new_student)
print(new_student_prediction)
