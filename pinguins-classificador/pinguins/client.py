import requests

URL = 'http://127.0.0.1:8000'

# Pingüinos de prueba (2 por modelo)
peticiones = {
    'lr': [
        {'island': 'biscoe', 'sex': 'male', 'bill_length_mm': 50.0, 'bill_depth_mm': 15.2,
         'flipper_length_mm': 222, 'body_mass_g': 5550},
        {'island': 'torgersen', 'sex': 'female', 'bill_length_mm': 37.8, 'bill_depth_mm': 18.1,
         'flipper_length_mm': 186, 'body_mass_g': 3500},
    ],
    'svm': [
        {'island': 'dream', 'sex': 'male', 'bill_length_mm': 51.3, 'bill_depth_mm': 19.2,
         'flipper_length_mm': 197, 'body_mass_g': 3750},
        {'island': 'biscoe', 'sex': 'female', 'bill_length_mm': 46.5, 'bill_depth_mm': 14.5,
         'flipper_length_mm': 213, 'body_mass_g': 4400},
    ],
    'tree': [
        {'island': 'dream', 'sex': 'female', 'bill_length_mm': 36.0, 'bill_depth_mm': 17.9,
         'flipper_length_mm': 190, 'body_mass_g': 3450},
        {'island': 'dream', 'sex': 'female', 'bill_length_mm': 46.4, 'bill_depth_mm': 17.8,
         'flipper_length_mm': 191, 'body_mass_g': 3700},
    ],
    'knn': [
        {'island': 'biscoe', 'sex': 'male', 'bill_length_mm': 48.7, 'bill_depth_mm': 15.7,
         'flipper_length_mm': 208, 'body_mass_g': 5350},
        {'island': 'dream', 'sex': 'female', 'bill_length_mm': 44.0, 'bill_depth_mm': 18.0,
         'flipper_length_mm': 192, 'body_mass_g': 3600},
    ],
}

for modelo, pinguinos in peticiones.items():
    print(f'\n=== Modelo: {modelo} ===')
    for i, pinguino in enumerate(pinguinos, start=1):
        response = requests.post(f'{URL}/predict_{modelo}', json=pinguino).json()
        print(f'Petición {i}: {pinguino}')
        print(f'Respuesta: {response}\n')