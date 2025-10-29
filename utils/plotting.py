
import os
import matplotlib.pyplot as plt
from datetime import timedelta


def plot_prediction_context(
    X_test,
    y_test,
    y_pred,
    df,
    window_size,
    predict_n_days,
    future_days,
    num_samples=3,
    price_col="Close",
    target_label="Close",
    feature_columns=None,
    show_context=True,
    to_file=False,
    output_dir=".",
):
    df = df.sort_index()
    date_index = df.index

    # Total offset to align X_test with df
    total_offset = len(df) - len(X_test) - window_size - predict_n_days + 1

    # Get index of target_label in feature_columns
    if feature_columns is None:
        feature_columns = ["Close", "High", "Low", "Open", "Volume"]
    try:
        target_idx = feature_columns.index(target_label)
    except ValueError:
        raise ValueError(f"{target_label} not found in feature_columns: {feature_columns}")

    if to_file:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for i in range(num_samples):
            fig, ax = plt.subplots(figsize=(12, 4))

            input_start = total_offset + i
            input_end = input_start + window_size
            pred_day = input_end
            future_end = pred_day + future_days

            context_dates = date_index[input_start:future_end]

            input_window = X_test[i].reshape(window_size, -1)
            input_prices = input_window[:, target_idx]

            pred_date = context_dates[window_size] + timedelta(days=predict_n_days)

            if show_context:
                ax.plot(
                    context_dates,
                    df.iloc[input_start:future_end][price_col],
                    color="lightgray",
                    label="Full Context",
                    linewidth=2,
                )

            # Input window
            ax.plot(
                context_dates[:window_size],
                input_prices,
                color="black",
                label="Input Window",
                linewidth=2,
            )

            # Predictions
            ax.scatter(pred_date, y_test[i], color="blue", label="True Next Price", zorder=5)
            ax.scatter(pred_date, y_pred[i], color="red", label="Predicted Price", zorder=5)

            ax.plot(
                [context_dates[window_size - 1], pred_date],
                [input_prices[-1], y_test[i]],
                linestyle="--", color="blue", alpha=0.6
            )
            ax.plot(
                [context_dates[window_size - 1], pred_date],
                [input_prices[-1], y_pred[i]],
                linestyle="--", color="red", alpha=0.6
            )

            ax.set_title(f"Prediction Sample {i+1} — Predicting {target_label} on {pred_date.date()}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Price")
            ax.legend(loc='upper left')
            ax.grid(True)

            fig_path = os.path.join(output_dir, f"prediction_sample_{i+1}.png")
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close(fig)
            print(f"Saved plot to {fig_path}")

    else:
        fig, axes = plt.subplots(num_samples, 1, figsize=(14, 4 * num_samples), sharey=True)
        if num_samples == 1:
            axes = [axes]

        for i in range(num_samples):
            ax = axes[i]

            input_start = total_offset + i - 1
            input_end = input_start + window_size
            pred_day = input_end
            future_end = pred_day + future_days

            context_dates = date_index[input_start:future_end]

            input_window = X_test[i].reshape(window_size, -1)
            input_prices = input_window[:, target_idx]

            pred_date = context_dates[window_size] + timedelta(days=predict_n_days)

            if show_context:
                ax.plot(
                    context_dates,
                    df.iloc[input_start:future_end][price_col],
                    color="lightgray",
                    label="Full Context",
                    linewidth=2,
                )

            ax.plot(
                context_dates[:window_size],
                input_prices,
                color="black",
                label="Input Window",
                linewidth=2,
            )
            ax.scatter(pred_date, y_test[i], color="blue", label="True Next Price", zorder=5)
            ax.scatter(pred_date, y_pred[i], color="red", label="Predicted Price", zorder=5)

            ax.plot(
                [context_dates[window_size - 1], pred_date],
                [input_prices[-1], y_test[i]],
                linestyle="--", color="blue", alpha=0.6
            )
            ax.plot(
                [context_dates[window_size - 1], pred_date],
                [input_prices[-1], y_pred[i]],
                linestyle="--", color="red", alpha=0.6
            )

            ax.set_title(f"Prediction Sample {i+1} — Predicting {target_label} on {pred_date.date()}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Price")
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        plt.show()
