from src.data import make_loaders
from src.engine import run_model
from src.config import EPOCHS_FEATURE, EPOCHS_FINETUNE, SEED, set_seed


MODELS = ["MobileNetV2"]


def main():
    set_seed(SEED)

    train_loader, val_loader, test_loader = make_loaders()

    print("=" * 70)
    print("FRESH VS ROTTEN PRODUCE - MODEL TRAINING")
    print("Models:", len(MODELS))
    print("Feature Extraction Epochs:", EPOCHS_FEATURE)
    print("Fine-Tuning Epochs:", EPOCHS_FINETUNE)
    print("=" * 70)

    for index, name in enumerate(MODELS, start=1):
        print("\n" + "=" * 70)
        print(f"MODEL {index}/{len(MODELS)}: {name}")
        print("=" * 70)

        run_model(
            name,
            train_loader,
            val_loader,
            test_loader,
            EPOCHS_FEATURE,
            EPOCHS_FINETUNE,
        )

    print("\nALL SIX MODELS COMPLETED!")


if __name__ == "__main__":
    main()

