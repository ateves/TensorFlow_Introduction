import tensorflow as tf
import numpy as np

print(f"TensorFlow Version: {tf.__version__}")

# 1. Define the model (simple linear regression: y = 2x + 1)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, input_shape=[1])
])

# 2. Compile the model
# Using Adam optimizer and mean squared error loss for regression
model.compile(optimizer='adam', loss='mean_squared_error')

# 3. Prepare some training data
# Expected output is roughly 2*x + 1
xs = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
ys = np.array([-1.0, 1.0, 3.0, 5.0, 7.0, 9.0], dtype=float)

# 4. Train the model
# The model will learn the relationship between x and y
print("\nStarting TensorFlow training...")
model.fit(xs, ys, epochs=500, verbose=0)
print("TensorFlow training complete.")

# 5. Make a prediction
prediction_x = 10.0
prediction_y = model.predict([prediction_x])[0][0]
print(f"\nPrediction for x = {prediction_x}: {prediction_y:.2f} (Expected: ~21.0)")
