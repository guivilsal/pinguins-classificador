import pickle
from pathlib import Path

from flask import Flask, request, jsonify

from predict_service import predict_single

RAIZ = Path(__file__).resolve().parent.parent
DIR_MODELOS = RAIZ / 'models'


def cargar_modelo(nombre):
    with open(DIR_MODELOS / f'{nombre}.pck', 'rb') as f_in:
        return pickle.load(f_in)


# Se cargan los 4 modelos al arrancar el servidor
modelos = {nombre: cargar_modelo(nombre) for nombre in ['lr', 'svm', 'tree', 'knn']}

app = Flask('pinguins')


def predict(nombre):
    pinguino = request.get_json()
    dv, sc, model = modelos[nombre]
    codigo, especie = predict_single(pinguino, dv, sc, model)
    return jsonify({'modelo': nombre, 'codigo': codigo, 'especie': especie})


@app.route('/predict_lr', methods=['POST'])
def predict_lr():
    return predict('lr')


@app.route('/predict_svm', methods=['POST'])
def predict_svm():
    return predict('svm')


@app.route('/predict_tree', methods=['POST'])
def predict_tree():
    return predict('tree')


@app.route('/predict_knn', methods=['POST'])
def predict_knn():
    return predict('knn')


if __name__ == '__main__':
    app.run(debug=True, port=8000)