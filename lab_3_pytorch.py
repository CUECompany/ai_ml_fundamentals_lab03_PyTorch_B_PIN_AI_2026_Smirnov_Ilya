
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)
np.random.seed(42)

def accuracy(y_pred, y_true):
    return torch.sum(y_pred == y_true) / len(y_true)

def plot_loss_curve(losses, title="График потерь"):
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.show()

def train_model(model, X, y, epochs, optimizer, criterion, verbose=True):
    loss_history = []
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        z = model(X)
        loss = criterion(z, y)
        loss_history.append(loss.item())
        
        loss.backward()
        optimizer.step()
        
        model.eval()
        
        if verbose and (epoch + 1) % 100 == 0:
            with torch.no_grad():
                predictions = (z >= 0.5).float()
                acc = accuracy(predictions, y)
                print(f"  Эпоха {epoch+1}/{epochs}, Потери: {loss.item():.6f}, Точность: {acc:.2f}")
    
    model.eval()
    with torch.no_grad():
        final_output = model(X)
        final_predictions = (final_output >= 0.5).float()
        final_acc = accuracy(final_predictions, y)
    
    return loss_history, final_acc, final_predictions

def task_2_1():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2.1: Знакомство с PyTorch")
    print("=" * 60)
    
    print("\n1. Создание тензоров:")
    X_data = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y_and_data = torch.tensor([0, 0, 0, 1]).reshape(-1, 1).float()
    
    print(f"X_data:\n{X_data}")
    print(f"y_and_data:\n{y_and_data}")
    
    print("\n2. Создание модели через nn.Sequential:")
    model_seq = nn.Sequential(
        nn.Linear(in_features=2, out_features=1),
        nn.Sigmoid()
    )
    print(model_seq)
    
    print("\n3. Обучаемые параметры модели:")
    for name, param in model_seq.named_parameters():
        print(f"  {name}: {param.shape}, requires_grad={param.requires_grad}")
    
    print("\n4. Прямой проход (до обучения):")
    with torch.no_grad():
        output = model_seq(X_data)
        print(f"  Выход сети:\n{output}")
    
    print("\n5. Одна итерация обучения:")
    optimizer = optim.SGD(model_seq.parameters(), lr=1.5)
    criterion = nn.MSELoss()
    
    optimizer.zero_grad()
    z = model_seq(X_data)
    loss = criterion(z, y_and_data)
    print(f"  Потери до обновления: {loss.item():.6f}")
    
    loss.backward()
    optimizer.step()
    
    with torch.no_grad():
        z_new = model_seq(X_data)
        loss_new = criterion(z_new, y_and_data)
        print(f"  Потери после обновления: {loss_new.item():.6f}")
        print(f"  Потери уменьшились: {loss_new.item() < loss.item()}")

def task_2_2_and():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2.2: Логическое И на PyTorch")
    print("=" * 60)
    
    X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y = torch.tensor([0, 0, 0, 1]).reshape(-1, 1).float()
    
    print("\n1. Модель через nn.Sequential:")
    model_seq = nn.Sequential(
        nn.Linear(2, 1),
        nn.Sigmoid()
    )
    
    print("\n2. Модель через класс nn.Module:")
    
    class OneLayerNetwork(nn.Module):
        def __init__(self, n_inputs=2, n_outputs=1):
            super().__init__()
            self.linear = nn.Linear(n_inputs, n_outputs)
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
            return self.sigmoid(self.linear(x))
    
    model_class = OneLayerNetwork()
    
    epochs = 500
    learning_rate = 0.8
    momentum = 0.9
    
    model = model_seq
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    criterion = nn.MSELoss()
    
    print(f"\nГиперпараметры:")
    print(f"  Эпох = {epochs}")
    print(f"  Скорость обучения = {learning_rate}")
    print(f"  Импульс = {momentum}")
    print(f"  Функция потерь = MSELoss")
    
    losses, acc, predictions = train_model(model, X, y, epochs, optimizer, criterion)
    
    print(f"\nРезультат:")
    print(f"  Финальная точность: {acc:.2f}")
    print(f"  Предсказания: {predictions.flatten().tolist()}")
    print(f"  Истинные значения: {y.flatten().tolist()}")
    
    plot_loss_curve(losses, "И - график потерь (PyTorch)")
    
    print("\n3. Эксперимент с разными оптимизаторами:")
    
    plt.figure(figsize=(12, 4))
    
    model_sgd = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_sgd = optim.SGD(model_sgd.parameters(), lr=0.8, momentum=0.9)
    losses_sgd, acc_sgd, _ = train_model(model_sgd, X, y, 300, opt_sgd, nn.MSELoss(), verbose=False)
    
    plt.subplot(1, 3, 1)
    plt.plot(losses_sgd)
    plt.title(f"SGD\nТочность: {acc_sgd:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    model_adam = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_adam = optim.Adam(model_adam.parameters(), lr=0.8)
    losses_adam, acc_adam, _ = train_model(model_adam, X, y, 300, opt_adam, nn.MSELoss(), verbose=False)
    
    plt.subplot(1, 3, 2)
    plt.plot(losses_adam)
    plt.title(f"Adam\nТочность: {acc_adam:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    model_rmsprop = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_rmsprop = optim.RMSprop(model_rmsprop.parameters(), lr=0.8)
    losses_rmsprop, acc_rmsprop, _ = train_model(model_rmsprop, X, y, 300, opt_rmsprop, nn.MSELoss(), verbose=False)
    
    plt.subplot(1, 3, 3)
    plt.plot(losses_rmsprop)
    plt.title(f"RMSprop\nТочность: {acc_rmsprop:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("  Вывод: Adam и RMSprop обычно сходятся быстрее SGD")

def task_2_2_or():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2.2: Логическое ИЛИ на PyTorch")
    print("=" * 60)
    
    X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y = torch.tensor([0, 1, 1, 1]).reshape(-1, 1).float()
    
    model = nn.Sequential(
        nn.Linear(2, 1),
        nn.Sigmoid()
    )
    
    epochs = 300
    learning_rate = 0.5
    momentum = 0.9
    
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    criterion = nn.BCELoss()
    
    print(f"\nГиперпараметры:")
    print(f"  Эпох = {epochs}")
    print(f"  Скорость обучения = {learning_rate}")
    print(f"  Импульс = {momentum}")
    print(f"  Функция потерь = BCELoss")
    
    losses, acc, predictions = train_model(model, X, y, epochs, optimizer, criterion)
    
    print(f"\nРезультат:")
    print(f"  Финальная точность: {acc:.2f}")
    print(f"  Предсказания: {predictions.flatten().tolist()}")
    print(f"  Истинные значения: {y.flatten().tolist()}")
    
    plot_loss_curve(losses, "ИЛИ - график потерь (PyTorch)")
    
    print("\nСравнение оптимизаторов для задачи ИЛИ:")
    
    plt.figure(figsize=(12, 4))
    
    model_sgd = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_sgd = optim.SGD(model_sgd.parameters(), lr=0.5, momentum=0.9)
    losses_sgd, acc_sgd, _ = train_model(model_sgd, X, y, 200, opt_sgd, nn.BCELoss(), verbose=False)
    print(f"  SGD: Точность = {acc_sgd:.2f}, Финальные потери = {losses_sgd[-1]:.6f}")
    
    plt.subplot(1, 3, 1)
    plt.plot(losses_sgd)
    plt.title(f"SGD\nТочность: {acc_sgd:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    model_adam = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_adam = optim.Adam(model_adam.parameters(), lr=0.5)
    losses_adam, acc_adam, _ = train_model(model_adam, X, y, 200, opt_adam, nn.BCELoss(), verbose=False)
    print(f"  Adam: Точность = {acc_adam:.2f}, Финальные потери = {losses_adam[-1]:.6f}")
    
    plt.subplot(1, 3, 2)
    plt.plot(losses_adam)
    plt.title(f"Adam\nТочность: {acc_adam:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    model_rmsprop = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    opt_rmsprop = optim.RMSprop(model_rmsprop.parameters(), lr=0.5)
    losses_rmsprop, acc_rmsprop, _ = train_model(model_rmsprop, X, y, 200, opt_rmsprop, nn.BCELoss(), verbose=False)
    print(f"  RMSprop: Точность = {acc_rmsprop:.2f}, Финальные потери = {losses_rmsprop[-1]:.6f}")
    
    plt.subplot(1, 3, 3)
    plt.plot(losses_rmsprop)
    plt.title(f"RMSprop\nТочность: {acc_rmsprop:.2f}")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def task_2_2_xor():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2.2: Исключающее ИЛИ на PyTorch")
    print("=" * 60)
    
    X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y = torch.tensor([0, 1, 1, 0]).reshape(-1, 1).float()
    
    print("\nПочему один нейрон не решает XOR?")
    print("XOR - линейно неразделимая задача. Нельзя провести одну прямую,")
    print("чтобы отделить (0,0) и (1,1) от (0,1) и (1,0).")
    print("Необходим хотя бы один скрытый слой.\n")
    
    class TwoLayerNetwork(nn.Module):
        def __init__(self, n_inputs=2, n_hiddens=2, n_outputs=1):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(n_inputs, n_hiddens),
                nn.Sigmoid(),
                nn.Linear(n_hiddens, n_outputs),
                nn.Sigmoid()
            )
        
        def forward(self, x):
            return self.model(x)
    
    print("1. Эксперимент с разным количеством нейронов в скрытом слое:")
    
    hidden_sizes = [2, 3, 5]
    plt.figure(figsize=(12, 4))
    
    for i, h in enumerate(hidden_sizes):
        model = TwoLayerNetwork(n_hiddens=h)
        optimizer = optim.SGD(model.parameters(), lr=0.8, momentum=0.9)
        criterion = nn.MSELoss()
        
        losses, acc, _ = train_model(model, X, y, 1000, optimizer, criterion, verbose=False)
        
        plt.subplot(1, 3, i + 1)
        plt.plot(losses)
        plt.title(f"hidden={h}\nТочность: {acc:.2f}")
        plt.xlabel("Эпоха")
        plt.ylabel("Потери")
        plt.grid(True, alpha=0.3)
        print(f"  hidden={h}: точность={acc:.2f}, финальные потери={losses[-1]:.6f}")
    
    plt.tight_layout()
    plt.show()
    print("  Вывод: больше нейронов - быстрее обучение, но возможен риск переобучения")
    
    print("\n2. Эксперимент: Sigmoid против ReLU в скрытом слое:")
    
    class TwoLayerNetworkSigmoid(nn.Module):
        def __init__(self, n_inputs=2, n_hiddens=3, n_outputs=1):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(n_inputs, n_hiddens),
                nn.Sigmoid(),
                nn.Linear(n_hiddens, n_outputs),
                nn.Sigmoid()
            )
        def forward(self, x):
            return self.model(x)
    
    class TwoLayerNetworkReLU(nn.Module):
        def __init__(self, n_inputs=2, n_hiddens=3, n_outputs=1):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(n_inputs, n_hiddens),
                nn.ReLU(),
                nn.Linear(n_hiddens, n_outputs),
                nn.Sigmoid()
            )
        def forward(self, x):
            return self.model(x)
    
    model_sigmoid = TwoLayerNetworkSigmoid()
    model_relu = TwoLayerNetworkReLU()
    
    optimizer_sgd = optim.SGD(model_sigmoid.parameters(), lr=0.8, momentum=0.9)
    criterion_mse = nn.MSELoss()
    
    losses_sigmoid, acc_sigmoid, _ = train_model(model_sigmoid, X, y, 1500, optimizer_sgd, criterion_mse, verbose=False)
    
    optimizer_sgd_relu = optim.SGD(model_relu.parameters(), lr=0.8, momentum=0.9)
    losses_relu, acc_relu, _ = train_model(model_relu, X, y, 1500, optimizer_sgd_relu, criterion_mse, verbose=False)
    
    print(f"  Sigmoid: точность={acc_sigmoid:.2f}")
    print(f"  ReLU: точность={acc_relu:.2f}")
    print("  Вывод: ReLU обычно сходится быстрее, но могут быть мёртвые нейроны")
    
    plt.figure(figsize=(10, 5))
    plt.plot(losses_sigmoid, label='Sigmoid')
    plt.plot(losses_relu, label='ReLU')
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.title("Sigmoid против ReLU в скрытом слое (XOR)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("\n3. Финальное обучение для достижения 100% точности:")
    
    class TwoLayerNetworkOptimal(nn.Module):
        def __init__(self, n_inputs=2, n_hiddens=4, n_outputs=1):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(n_inputs, n_hiddens),
                nn.ReLU(),
                nn.Linear(n_hiddens, n_outputs),
                nn.Sigmoid()
            )
        def forward(self, x):
            return self.model(x)
    
    model_final = TwoLayerNetworkOptimal(n_hiddens=4)
    optimizer_final = optim.Adam(model_final.parameters(), lr=0.3)
    criterion_final = nn.MSELoss()
    
    losses_final, acc_final, predictions = train_model(model_final, X, y, 2000, optimizer_final, criterion_final)
    
    print(f"\nРезультат:")
    print(f"  Финальная точность: {acc_final:.2f}")
    print(f"  Предсказания: {predictions.flatten().tolist()}")
    print(f"  Истинные значения: {y.flatten().tolist()}")
    
    if acc_final == 1.0:
        print("\n  XOR решена с 100% точностью на PyTorch!")
    else:
        print(f"\n  Точность: {acc_final:.2f}, попробуйте увеличить количество эпох")
    
    plot_loss_curve(losses_final, "XOR - финальный график потерь (PyTorch)")

def main():
    print("\n" + "=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №3 - ЧАСТЬ 2 (PyTorch)")
    print("=" * 60)
    
    task_2_1()
    task_2_2_and()
    task_2_2_or()
    task_2_2_xor()
  

if __name__ == "__main__":
    main()