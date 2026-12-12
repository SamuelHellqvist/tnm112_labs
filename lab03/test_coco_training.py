
from data import get_loaders

train_loader, val_loader, test_loader = get_loaders(
    coco_n=20,
    loc_repeat=2,
)

images, targets = next(iter(train_loader))

print("\nTraining data test")
print("Input shape:", images.shape)
print("Target shape:", targets.shape)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))
