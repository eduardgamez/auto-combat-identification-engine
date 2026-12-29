import sys
import os

# Add the root directory to the path to import from dataset/
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
from dataset.train_data_generator import generate_tactical_dataset

if __name__ == "__main__":
    # Different seed from training, so the test cases are independent
    generate_tactical_dataset(1000, os.path.join(root_dir, 'test', 'test_cases.csv'), seed=43)
