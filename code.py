# 1. Установка зависимостей
!pip install pyngrok flask pandas numpy scikit-learn joblib
#code
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib
import os
from flask import Flask, render_template, request
from pathlib import Path
from pyngrok import ngrok
import matplotlib.pyplot as plt
import seaborn as sns

#загрузка данных
if not os.path.isfile('loan_approval_dataset.csv'):
    from google.colab import files
    print("Загрузите файл loan_approval_dataset.csv")
    files.upload()
df = pd.read_csv('loan_approval_dataset.csv')
df.columns = df.columns.str.strip()
if 'loan_id' not in df.columns:
    df = pd.read_csv('loan_approval_dataset.csv', header=None)
    df.columns = ['loan_id', 'no_of_dependents', 'education', 'self_employed',
                  'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
                  'residential_assets_value', 'commercial_assets_value',
                  'luxury_assets_value', 'bank_asset_value', 'loan_status']
#очистка данных
df['education'] = df['education'].str.strip()
df['self_employed'] = df['self_employed'].str.strip()
df['loan_status'] = df['loan_status'].str.strip()

df['loan_status'] = df['loan_status'].replace({
    'Approved': 1,
    'Rejected': 0,
    'approved': 1,
    'rejected': 0,
    'loan_status': np.nan
})

df = df[df['loan_status'].isin([0, 1])].copy()
df['loan_status'] = df['loan_status'].astype(int)


#построение графиков
def plot_distributions(df):
    sns.set(style="whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)

    plt.figure(figsize=(6, 4))
    sns.countplot(x='loan_status', data=df)
    plt.xticks([0, 1], ['Отказано', 'Одобрено'])
    plt.title('Баланс классов')
    plt.show()
    important_numerical = ['income_annum', 'loan_amount', 'cibil_score', 'loan_term']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, col in zip(axes.flatten(), important_numerical):
        sns.histplot(df[col], ax=ax, kde=True)
        ax.set_title(f'Распределение {col}')
    plt.tight_layout()
    plt.show()
    categorical_features = ['education', 'self_employed']
    for col in categorical_features:
        plt.figure(figsize=(6, 4))
        sns.countplot(x=col, data=df, hue=col, palette='viridis', legend=False)
        plt.title(f'Распределение {col}')
        plt.xticks(rotation=45)
        plt.show()
#подготовка признаков
X = df.drop(['loan_id', 'loan_status'], axis=1)
y = df['loan_status']

num_cols = ['no_of_dependents', 'income_annum', 'loan_amount', 'loan_term',
            'cibil_score', 'residential_assets_value', 'commercial_assets_value',
            'luxury_assets_value', 'bank_asset_value']
cat_cols = ['education', 'self_employed']
for col in num_cols:
    X[col] = pd.to_numeric(X[col], errors='coerce')
    df[col] = X[col]
plot_distributions(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#предобработка и обучение модели
preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), cat_cols)
])
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('tree', DecisionTreeClassifier(random_state=42))
])

param_grid = {
    'tree__max_depth': [3, 5, 10],
    'tree__min_samples_split': [10, 20, 30],
    'tree__criterion': ['gini', 'entropy']
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1')
grid.fit(X_train, y_train)

#оценка качества модели
prediction = grid.predict(X_test)
print('Лучшие параметры:', grid.best_params_)
print(classification_report(y_test, prediction, zero_division=0))
print(confusion_matrix(y_test, prediction))

#сохранение модели
joblib.dump(grid.best_estimator_, 'loan_model.joblib')

#веб-приложение
app = Flask(__name__, template_folder=str(Path.cwd() / "templates"))


model = joblib.load('loan_model.joblib')

@app.route('/')
def home():
    return render_template('index.html', numerical_features=num_cols,
                           categorical_features=cat_cols)
#обработка заявки
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {}
        for col in num_cols:
            value = float(request.form[col])
            if not np.isfinite(value) or value < 0:
                raise ValueError(col)
            if col == 'cibil_score' and not 300 <= value <= 900:
                raise ValueError(col)
            if col == 'loan_term' and value <= 0:
                raise ValueError(col)
            if col == 'no_of_dependents' and not value.is_integer():
                raise ValueError(col)
            data[col] = value

        for col, allowed in [('education', ['Graduate', 'Not Graduate']),
                             ('self_employed', ['Yes', 'No'])]:
            data[col] = request.form[col]
            if data[col] not in allowed:
                raise ValueError(col)

        client = pd.DataFrame([data])
        prediction = model.predict(client)[0]
        probability = model.predict_proba(client)[0][list(model.classes_).index(1)]
        return render_template('result.html',
                               prediction='Одобрено' if prediction == 1 else 'Отказано',
                               probability=f'{probability * 100:.2f}%')
    except (ValueError, KeyError):
        return render_template('error.html', error='Проверьте введённые данные.'), 400
    except Exception:
        app.logger.exception('Ошибка прогнозирования')
        return render_template('error.html', error='Ошибка прогнозирования.'), 500
#html-шаблоны
os.makedirs('templates', exist_ok=True)

with open('templates/index.html', 'w', encoding='utf-8') as f:
    f.write('''<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Форма заявки на кредит</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            background-color: #f8f9fa;
            font-family: Arial, sans-serif;
        }
        .container {
            max-width: 600px;
            margin-top: 50px;
        }
        input[type="number"], select {
            width: 100%;
            padding: 10px;
            margin-bottom: 20px;
            border-radius: 5px;
        }
        button {
            padding: 10px 20px;
            border-radius: 5px;
            background-color: #007bff;
            color: white;
            border: none;
        }
        button:hover {
            background-color: #0056b3;
        }
    </style>
</head>
<body>
    <div class="container mt-5">
        <h1 class="text-center mb-4">Форма подачи заявки на кредит</h1>
        <form action="/predict" method="post">
            <!-- Числовые поля -->
            {% for feature in numerical_features %}
            <div class="mb-3">
                <label class="form-label">
                    {% if feature == 'no_of_dependents' %}Количество иждивенцев{% endif %}
                    {% if feature == 'income_annum' %}Годовой доход (в единицах датасета){% endif %}
                    {% if feature == 'loan_amount' %}Сумма кредита (в единицах датасета){% endif %}
                    {% if feature == 'loan_term' %}Срок кредита (в единицах датасета){% endif %}
                    {% if feature == 'cibil_score' %}Кредитный рейтинг CIBIL (300–900){% endif %}
                    {% if feature == 'residential_assets_value' %}Стоимость жилой недвижимости (в единицах датасета){% endif %}
                    {% if feature == 'commercial_assets_value' %}Стоимость коммерческой недвижимости (в единицах датасета){% endif %}
                    {% if feature == 'luxury_assets_value' %}Стоимость предметов роскоши (в единицах датасета){% endif %}
                    {% if feature == 'bank_asset_value' %}Стоимость банковских активов (в единицах датасета){% endif %}
                </label>
                <input type="number" class="form-control" name="{{ feature }}" required>
            </div>
            {% endfor %}

            <!-- Категориальные поля -->
            {% for feature in categorical_features %}
            <div class="mb-3">
                <label class="form-label">
                    {% if feature == 'education' %}Образование{% endif %}
                    {% if feature == 'self_employed' %}Самозанятость{% endif %}
                </label>
                <select class="form-select" name="{{ feature }}" required>
                    <option value="">Выберите...</option>
                    {% if feature == 'education' %}
                        <option>Graduate</option>
                        <option>Not Graduate</option>
                    {% elif feature == 'self_employed' %}
                        <option>Yes</option>
                        <option>No</option>
                    {% endif %}
                </select>
            </div>
            {% endfor %}

            <button type="submit" class="btn btn-primary w-100">Отправить заявку</button>
        </form>
    </div>
</body>
</html>''')

with open('templates/result.html', 'w', encoding='utf-8') as f:
    f.write('''<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Результат</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css" rel="stylesheet">
    <style>
        body {
            background-color: #f8f9fa;
            font-family: Arial, sans-serif;
        }
        .card {
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
    </style>
</head>
<body>
    <div class="container mt-5">
        <h1 class="text-center mb-4">Результат рассмотрения заявки</h1>
        <div class="card mb-3">
            <div class="card-body">
                <h4 class="card-title">
                    {% if prediction == 'Одобрено' %}
                        <i class="fas fa-check-circle text-success"></i> {{ prediction }}
                    {% else %}
                        <i class="fas fa-times-circle text-danger"></i> {{ prediction }}
                    {% endif %}
                </h4>
                <p class="card-text">Вероятность одобрения по модели: {{ probability }}</p>
            </div>
        </div>
        <a href="/" class="btn btn-primary mt-3 w-100">
          <i class="fas fa-redo"></i> Новая заявка
        </a>
    </div>
</body>
</html>''')



with open('templates/error.html', 'w', encoding='utf-8') as f:
    f.write('''<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Ошибка</title></head>
<body><h1>{{ error }}</h1><a href="/">Вернуться к заявке</a></body></html>''')
#запуск сервера
if __name__ == '__main__':
    token = os.environ.get('NGROK_AUTHTOKEN')
    if token:
        ngrok.set_auth_token(token)
        public_url = ngrok.connect(5000)
        print('Ссылка для доступа:', public_url.public_url)
    app.run(host='0.0.0.0' if token else '127.0.0.1', port=5000, use_reloader=False)
