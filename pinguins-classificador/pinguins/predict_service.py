import pandas as pd

categorical = ['island', 'sex']
numerical = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
especies = {0: 'adelie', 1: 'chinstrap', 2: 'gentoo'}


def predict_single(pinguino, dv, sc, model):
    # Mismo preprocesado que en el entrenamiento: escalado y one-hot
    df = pd.DataFrame([pinguino])
    df[numerical] = sc.transform(df[numerical])
    X = dv.transform(df[categorical + numerical].to_dict(orient='records'))
    y_pred = int(model.predict(X)[0])
    return y_pred, especies[y_pred]