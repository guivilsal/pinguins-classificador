from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

RAIZ = Path(__file__).resolve().parent.parent
RUTA_CSV = RAIZ / 'datasets' / 'penguins.csv'

# Carga del dataset
df = pd.read_csv(RUTA_CSV)
print('Filas iniciales:', len(df))
print(df.head().T)

# Eliminar filas con NA
print('\nValores NA por columna:')
print(df.isnull().sum())
df = df.dropna()
print('Filas después de eliminar NA:', len(df))

# Texto a minúsculas
replacer = lambda str: str.lower().str.replace(' ', '_')
df.columns = replacer(df.columns.str)
for col in ['species', 'island', 'sex']:
    df[col] = replacer(df[col].str)

# Variable objetivo a numérico
especies = {'adelie': 0, 'chinstrap': 1, 'gentoo': 2}
df.species = df.species.map(especies)
print('\nPingüinos por especie (0=adelie, 1=chinstrap, 2=gentoo):')
print(df.species.value_counts())

# División 80/20
df_train, df_test = train_test_split(df, test_size=0.2, random_state=1,
                                     stratify=df.species)
y_train = df_train.species.values
y_test = df_test.species.values
del df_train['species']
del df_test['species']
print('\nEntrenamiento:', len(df_train), '| Prueba:', len(df_test))

# Escalado estándar
categorical = ['island', 'sex']
numerical = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']

sc = StandardScaler()
sc.fit(df_train[numerical])
df_train[numerical] = sc.transform(df_train[numerical])
df_test[numerical] = sc.transform(df_test[numerical])
print('\nNuméricas del entrenamiento tras el escalado:')
print(df_train[numerical].agg(['mean', 'std']).round(2))

# One-hot con DictVectorizer
train_dict = df_train[categorical + numerical].to_dict(orient='records')
test_dict = df_test[categorical + numerical].to_dict(orient='records')

dv = DictVectorizer(sparse=False)
dv.fit(train_dict)
X_train = dv.transform(train_dict)
X_test = dv.transform(test_dict)

print('\nX_train:', X_train.shape, '| X_test:', X_test.shape)
print('Columnas:', list(dv.get_feature_names_out()))


def evaluar(nombre, modelo):
    y_pred = modelo.predict(X_test)
    print(f'\n=== {nombre} ===')
    print('Exactitud (accuracy):', round(accuracy_score(y_test, y_pred), 4))
    print('Matriz de confusión (filas = real, columnas = predicho):')
    print(confusion_matrix(y_test, y_pred))


# Regresión logística
lr = OneVsRestClassifier(LogisticRegression(C=100.0, random_state=1, solver='lbfgs'))
lr.fit(X_train, y_train)
evaluar('Regresión logística', lr)

# SVM
svm = SVC(kernel='linear', C=1.0, random_state=1)
svm.fit(X_train, y_train)
evaluar('SVM', svm)

# Árbol de decisión
tree_model = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=1)
tree_model.fit(X_train, y_train)
evaluar('Árbol de decisión', tree_model)

# KNN
knn = KNeighborsClassifier(n_neighbors=3, p=2, metric='minkowski')
knn.fit(X_train, y_train)
evaluar('KNN', knn)



# Serialización de los modelos
import pickle

DIR_MODELOS = RAIZ / 'models'
modelos = {'lr': lr, 'svm': svm, 'tree': tree_model, 'knn': knn}

for nombre, modelo in modelos.items():
    output_file = DIR_MODELOS / f'{nombre}.pck'
    with open(output_file, 'wb') as f_out:
        pickle.dump((dv, sc, modelo), f_out)
    print(f'Modelo guardado en {output_file}')