# 3. 서포트 벡터 머신 (3.1.2)
import warnings
warnings.filterwarnings("ignore")
from sklearn import svm
from sklearn import metrics
from sklearn import datasets
from sklearn import model_selection
# 책의 import tensorflow 두 줄은 사용하지 않는 코드라 뺌 (설치 안 돼 있으면 오류)

iris = datasets.load_iris()
x_train, x_test, y_train, y_test = model_selection.train_test_split(iris.data, iris.target,
                                                                    test_size=0.6, random_state=42)

svm = svm.SVC(kernel='linear', C=1.0, gamma=0.5)
svm.fit(x_train, y_train)
predictions = svm.predict(x_test)
score = metrics.accuracy_score(y_test, predictions)
print('정확도: {0:f}'.format(score))