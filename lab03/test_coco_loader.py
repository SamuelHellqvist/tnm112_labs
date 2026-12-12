
from data import load_coco_subset

def main():
    images = load_coco_subset(n=20)

    print("\nCOCO integration test")
    print("Shape:", images.shape)
    print("Data type:", images.dtype)
    print("Minimum:", images.min())
    print("Maximum:", images.max())

if __name__ == "__main__":
    main()
