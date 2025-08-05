import torch

def test_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        pred = model(X_test).cpu().numpy()
        actual = y_test.cpu().numpy()
    return pred, actual
