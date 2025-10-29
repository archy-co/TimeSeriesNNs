import numpy as np
from sklearn.metrics import root_mean_squared_error

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def prediction_bias_metrics(y_true, y_pred):
    error = y_pred - y_true
    mean_error = np.mean(error)

    overestimates = (error > 0).sum()
    underestimates = (error < 0).sum()
    total = len(y_true)

    return {
        "mean_error": mean_error,
        "overestimate_count": overestimates,
        "underestimate_count": underestimates,
        "overestimate_ratio": overestimates / total * 100,
        "underestimate_ratio": underestimates / total * 100
    }

def directional_accuracy_all(y_true, y_pred, y_last_input, threshold=0.0):
    delta_true = y_true - y_last_input
    delta_pred = y_pred - y_last_input

    direction_true = np.sign(delta_true)
    direction_pred = np.sign(delta_pred)

    total_correct = (direction_true == direction_pred).sum()
    total_acc = total_correct / len(direction_true) * 100

    up_mask = direction_true > threshold
    down_mask = direction_true < -threshold
    flat_mask = (direction_true >= -threshold) & (direction_true <= threshold)

    up_correct = (direction_pred[up_mask] > 0).sum()
    down_correct = (direction_pred[down_mask] < 0).sum()
    flat_correct = (direction_pred[flat_mask] == 0).sum()

    up_acc = up_correct / up_mask.sum() * 100 if up_mask.sum() > 0 else np.nan
    down_acc = down_correct / down_mask.sum() * 100 if down_mask.sum() > 0 else np.nan
    flat_acc = flat_correct / flat_mask.sum() * 100 if flat_mask.sum() > 0 else np.nan

    return {
        "total_accuracy": total_acc,
        "up_accuracy": up_acc,
        "down_accuracy": down_acc,
        "flat_accuracy": flat_acc
    }

def compute_all_statistics(y_test, y_pred, y_last_input):
    rmse = root_mean_squared_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    dir_acc = directional_accuracy_all(y_test, y_pred, y_last_input, threshold=0.0)
    bias = prediction_bias_metrics(y_test, y_pred)

    return {
        "rmse": rmse,
        "mape": mape,
        "directional_accuracy_total": dir_acc['total_accuracy'],
        "directional_accuracy_up": dir_acc['up_accuracy'],
        "directional_accuracy_down": dir_acc['down_accuracy'],
        "directional_accuracy_flat": dir_acc['flat_accuracy'],
        "mean_error": bias['mean_error'],
        "overestimate_ratio": bias['overestimate_ratio'],
        "underestimate_ratio": bias['underestimate_ratio']
    }

def print_all_statistics(y_test, y_pred, y_last_input):
    results = compute_all_statistics(y_test, y_pred, y_last_input)
    print(  f" | RMSE: {results['rmse']:.2f}\n"     
            f" | MAPE: {results['mape']:.2f}%\n\n"

            f" | Dir Acc (total): {results['directional_accuracy_total']:.2f}%\n"
            f" | Dir Acc (up):    {results['directional_accuracy_up']:.2f}%\n"
            f" | Dir Acc (down):  {results['directional_accuracy_down']:.2f}%\n"
            f" | Dir Acc (flat):  {results['directional_accuracy_flat']:.2f}%\n\n"

            f" | Mean Error (bias): {results['mean_error']:.4f}\n"
            f" | Overestimation:    {results['overestimate_ratio']:.2f}%\n"
            f" | Underestimation:   {results['underestimate_ratio']:.2f}%\n"
    )

def print_all_statistics_only(results):
    print(  f" | RMSE: {results['rmse']:.2f}\n"     
            f" | MAPE: {results['mape']:.2f}%\n\n"

            f" | Dir Acc (total): {results['directional_accuracy_total']:.2f}%\n"
            f" | Dir Acc (up):    {results['directional_accuracy_up']:.2f}%\n"
            f" | Dir Acc (down):  {results['directional_accuracy_down']:.2f}%\n"
            f" | Dir Acc (flat):  {results['directional_accuracy_flat']:.2f}%\n\n"

            f" | Mean Error (bias): {results['mean_error']:.4f}\n"
            f" | Overestimation:    {results['overestimate_ratio']:.2f}%\n"
            f" | Underestimation:   {results['underestimate_ratio']:.2f}%\n"
    )