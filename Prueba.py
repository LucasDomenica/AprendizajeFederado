import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

device = "cpu"  # Cambia a "cuda" si tienes una GPU compatible

# Inicialización de la red neuronal simple
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(10, 10)  # Capa totalmente conectada

    def forward(self, x):
        return self.fc1(x)

# Función para agregar privacidad diferencial
def add_differential_privacy(value, epsilon=0.5):
    noise = np.random.laplace(0, 1 / epsilon)
    noisy_value = value + noise
    return noisy_value, noise

# Función para ingresar datos de pacientes
def input_patient(apply_privacy=True, epsilon=0.5):
    nombre = input("Ingrese el nombre del paciente: ")
    apellido = input("Ingrese el apellido del paciente: ")
    documento = float(input("Ingrese el número de documento (sin puntos ni comas): "))
    enfermedades = input("Ingrese las enfermedades separadas por coma: ").split(",")

    # Aplicar privacidad diferencial al documento
    noisy_documento, doc_noise = (documento, 0) if not apply_privacy else add_differential_privacy(documento, epsilon)

    # Aplicar privacidad diferencial a cada enfermedad
    noisy_enfermedades, enfermedades_ruido = [], []
    for enfermedad in enfermedades:
        enfermedad_valor = float(len(enfermedad))
        noisy_enfermedad, enfermedad_noise = (enfermedad_valor, 0) if not apply_privacy else add_differential_privacy(enfermedad_valor, epsilon)
        noisy_enfermedades.append(noisy_enfermedad)
        enfermedades_ruido.append(enfermedad_noise)

    if len(noisy_enfermedades) < 10:
        noisy_enfermedades += [0.0] * (10 - len(noisy_enfermedades))
    elif len(noisy_enfermedades) > 10:
        noisy_enfermedades = noisy_enfermedades[:10]

    patient_data = torch.tensor([noisy_enfermedades], dtype=torch.float32).to(device)
    paciente = (nombre, apellido, documento, enfermedades)
    return paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido

# Función para entrenamiento local
def local_train(data, model, epochs=1):
    model.train()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        output = model(data)
        target = torch.randn_like(output).to(device)
        loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model.state_dict(), loss.item()

# Función para combinar modelos mediante promediado
def federated_averaging(models):
    global_model = {key: torch.zeros_like(models[0][key]) for key in models[0]}
    for model in models:
        for key in model:
            global_model[key] += model[key]
    for key in global_model:
        global_model[key] /= len(models)
    return global_model

# Ataque de inferencia sofisticado
def sophisticated_infer_attack(noisy_data):
    inferred_data = torch.tensor(noisy_data, requires_grad=True, dtype=torch.float32)
    optimizer = optim.Adam([inferred_data], lr=0.01)

    for _ in range(100):
        loss = torch.sum((inferred_data - torch.tensor(noisy_data, dtype=torch.float32)) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("\nDatos inferidos (intento de reconstrucción):", inferred_data.detach().numpy())
    return inferred_data.detach().numpy()

# Función de pruebas de estrés
def stress_test(num_patients, apply_privacy=True):
    for _ in range(num_patients):
        paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido = input_patient(apply_privacy=apply_privacy)
        pacientes.append((paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido))

# Función para exportar métricas y gráficos
def export_results():
    df = pd.DataFrame({'Pérdida': losses, 'Nivel de Privacidad': privacy_levels})
    if not os.path.exists('resultados'):
        os.makedirs('resultados')
    df.to_csv('resultados/metricas.csv', index=False)
    print("Métricas exportadas a resultados/metricas.csv")

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(losses, label="Pérdida del Modelo")
    plt.xlabel("Rondas Federadas")
    plt.ylabel("Pérdida")
    plt.title("Pérdida del Modelo")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(privacy_levels, label="Nivel de Privacidad (Ruido)", color="orange")
    plt.xlabel("Rondas Federadas")
    plt.ylabel("Ruido")
    plt.title("Impacto del ruido (Privacidad Diferencial)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('resultados/graficos.png')
    plt.show()
    print("Gráficos guardados en resultados/graficos.png")

# Variables y bucle principal
losses = []
privacy_levels = []
pacientes = []
global_model = SimpleNN().to(device)
num_rounds = 3
epochs_per_local_train = 2

while True:
    print("\nSeleccione una opción:")
    print("1. Ingresar un nuevo paciente")
    print("2. Realizar aprendizaje federado (sin privacidad diferencial)")
    print("3. Realizar aprendizaje federado (con privacidad diferencial)")
    print("4. Realizar prueba de estrés")
    print("5. Exportar y mostrar resultados")
    print("6. Salir")
    print("7. Mostrar datos originales y con ruido")

    opcion = input("Opción: ")

    if opcion == "1":
        paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido = input_patient()
        pacientes.append((paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido))
        print(f"Paciente {paciente[0]} agregado.")

    elif opcion == "2" or opcion == "3":
        apply_privacy = opcion == "3"
        for round_num in range(1, num_rounds + 1):
            print(f"\n--- Ronda {round_num} (Privacidad {'Activada' if apply_privacy else 'Desactivada'}) ---")
            local_models, round_losses = [], []

            for paciente, patient_data, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido in pacientes:
                local_model = SimpleNN().to(device)
                local_model.load_state_dict(global_model.state_dict())

                local_params, loss = local_train(patient_data, local_model, epochs=epochs_per_local_train)
                local_models.append(local_params)
                round_losses.append(loss)

                if apply_privacy:
                    sophisticated_infer_attack(noisy_enfermedades)

            avg_loss = sum(round_losses) / len(round_losses)
            losses.append(avg_loss)
            privacy_levels.append(np.mean([doc_noise for _, _, _, doc_noise, _, _ in pacientes]))

            global_model_params = federated_averaging(local_models)
            global_model.load_state_dict(global_model_params)
            print(f"Ronda {round_num} completada.")
        export_results()

    elif opcion == "4":
        num_patients = int(input("Ingrese el número de pacientes para la prueba de estrés: "))
        stress_test(num_patients)

    elif opcion == "5":
        export_results()

    elif opcion == "6":
        print("Saliendo del programa.")
        break

    elif opcion == "7":
        if pacientes:
            print("\nDatos originales y con ruido de los pacientes:")
            for idx, (paciente, _, noisy_documento, doc_noise, noisy_enfermedades, enfermedades_ruido) in enumerate(pacientes, 1):
                print(f"{idx}. {paciente[0]} {paciente[1]}")
                print(f"  Documento original: {paciente[2]}")
                print(f"  Documento con ruido: {noisy_documento} (Ruido: {doc_noise})")
                print(f"  Enfermedades originales: {paciente[3]}")
                print(f"  Enfermedades con ruido: {noisy_enfermedades} (Ruido aplicado: {enfermedades_ruido})")
        else:
            print("\nNo hay pacientes ingresados.")

    else:
        print("Opción no válida. Por favor, elija una opción entre 1 y 7.")
