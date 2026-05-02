"""Compatibility entrypoint for the direct physics-shaped Transformer backend."""

from train_direct_transformer import train_direct_transformer


def train_model(
    train_csv_dir="outputs/datasets",
    test_csv_dir=None,
    epochs=20,
    batch_size=32,
    learning_rate=1e-3,
    **kwargs,
):
    return train_direct_transformer(
        dataset_dir=train_csv_dir,
        checkpoint_path="checkpoints/direct_transformer.pt",
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )


if __name__ == "__main__":
    train_model()
