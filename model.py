import pickle
import numpy as np

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

def predict(input_data):
    """
    input_data: 2D list
    Example: [[feature1, feature2, feature3]]
    """
    input_array = np.array(input_data)
    return model.predict(input_array)
