import zipfile
import os

# try:
#     # Use the absolute path to your zip file
#     zip_file_path = r"C:\Users\ADMIN\Downloads\animals.zip"

#     # Define the directory where you want to extract the files
#     # If not specified, it extracts to the current working directory of your script.
#     # Let's create a specific folder for clarity.
#     extraction_directory = "extracted_animals"

#     # Create the extraction directory if it doesn't exist
#     if not os.path.exists(extraction_directory):
#         os.makedirs(extraction_directory)
#         print(f"Created directory: {extraction_directory}")

#     # Open the zip file in read mode and extract all its contents
#     with zipfile.ZipFile(zip_file_path, 'r') as f:
#         print(f"Extracting '{zip_file_path}' to '{extraction_directory}'...")
#         f.extractall(extraction_directory)
#         print("Extraction complete!")

# except FileNotFoundError:
#     print(f"Error: The file '{zip_file_path}' was not found. Please check the path.")
# except zipfile.BadZipFile:
#     print(f"Error: '{zip_file_path}' is not a valid ZIP file or is corrupted.")
# except Exception as e:
#     print(f"An unexpected error occurred: {e}")
# import os

# base_path = "extracted_animals/animals"

# if os.path.exists(base_path):
#     subfolder_count = 0
#     subfolder_names = []
#     for entry_name in os.listdir(base_path):
#         full_entry_path = os.path.join(base_path, entry_name)
#         if os.path.isdir(full_entry_path):
#             subfolder_count += 1
#             subfolder_names.append(entry_name)

#     print(f"Found {subfolder_count} subfolders (animal classes) in '{base_path}'.")
#     # print("Subfolder names:", subfolder_names) # Uncomment to see the names
# else:
#     print(f"Error: Directory '{base_path}' does not exist. Please ensure extraction was successful and the path is correct.")

  
# import os

# # Define the base path where your animal class folders are located
# base_data_path = 'extracted_animals/animals'

# # List of common image file extensions to check for
# # You can expand this list if your dataset contains other image formats
# IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff')

# # Dictionary to store the count of images for each animal class
# image_counts_per_class = {}

# # Check if the base directory for animals exists
# if os.path.exists(base_data_path):
#     print(f"Inspecting directory: {base_data_path}")

#     # Iterate through each entry (file or folder) in the base_data_path
#     for class_name in os.listdir(base_data_path):
#         # Construct the full path to the potential animal class folder
#         class_folder_path = os.path.join(base_data_path, class_name)

#         # Check if the current entry is actually a directory (an animal class folder)
#         if os.path.isdir(class_folder_path):
#             image_count = 0
#             # Iterate through each file/entry inside the current animal class folder
#             for image_file_name in os.listdir(class_folder_path):
#                 # Construct the full path to the potential image file
#                 full_image_path = os.path.join(class_folder_path, image_file_name)

#                 # Check if it's a file and if its extension is in our list of image extensions
#                 if os.path.isfile(full_image_path) and image_file_name.lower().endswith(IMAGE_EXTENSIONS):
#                     image_count += 1

#             # Store the count for the current class
#             image_counts_per_class[class_name] = image_count
#             print(f"Class '{class_name}': {image_count} images")

#     # --- Analyze for dataset balance ---
#     if image_counts_per_class: # Ensure there are classes to analyze
#         print("\n--- Dataset Balance Summary ---")
#         min_images = min(image_counts_per_class.values())
#         max_images = max(image_counts_per_class.values())
#         avg_images = sum(image_counts_per_class.values()) / len(image_counts_per_class)

#         print(f"Total number of classes found: {len(image_counts_per_class)}")
#         print(f"Minimum images in any class: {min_images}")
#         print(f"Maximum images in any class: {max_images}")
#         print(f"Average images per class: {avg_images:.2f}")

#         if max_images / min_images > 2: # Simple heuristic for imbalance
#             print("The dataset appears to be imbalanced (some classes have significantly more images than others).")
#             print("Consider data augmentation or re-sampling techniques during training.")
#         else:
#             print("The dataset appears to be relatively balanced.")
#     else:
#         print("No animal class folders found or no images detected in them.")

# else:
#     print(f"Error: The directory '{base_data_path}' does not exist. Please ensure your extraction was successful and the path is correct.")


import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# Define constants
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
DATA_DIR = 'extracted_animals/animals'
SEED = 42

# --- 1. Load and Prepare the Dataset ---
print("Loading dataset...")
# Create a training dataset from the directory
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Create a validation dataset for model evaluation
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Get the class names from the dataset
class_names = train_ds.class_names
print("Class Names:", class_names)
print(f"Found {len(class_names)} classes.")
print("-" * 30)


# --- 2. Build the Model ---
print("Building the model...")
num_classes = len(class_names)

model = tf.keras.Sequential([
    # Rescale images to a [0, 1] range
    tf.keras.layers.Rescaling(1./255, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    
    # Convolutional layers
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    
    # Flatten and dense layers
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(num_classes) # Output layer with one neuron per class
])

# --- 3. Compile the Model ---
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

model.summary()
print("-" * 30)

# --- 4. Train the Model ---
print("Training the model...")
epochs = 10
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)
print("Training complete!")
print("-" * 30)

# --- 5. Make a Prediction on a new image ---
print("Making a prediction...")




# Create a path to a real image for prediction
# Make sure this path exists in your dataset!
prediction_image_path = f"extracted_animals\animals\antelope\0a37838e99.jpg"

# Use tf.keras.utils.load_img to load a single image file
img = tf.keras.utils.load_img(
    prediction_image_path,
    target_size=IMAGE_SIZE
)

# Convert the image to a NumPy array
img_array = tf.keras.utils.img_to_array(img)

# The model expects a batch of images, so we add a new dimension
# This converts a (128, 128, 3) image to a (1, 128, 128, 3) batch
img_array = tf.expand_dims(img_array, 0)

# Make the prediction
predictions = model.predict(img_array)

# Get the class with the highest probability
predicted_class_index = np.argmax(predictions[0])
predicted_class = class_names[predicted_class_index]
confidence = 100 * np.max(tf.nn.softmax(predictions[0]))

print(f"The image '{prediction_image_path}' most likely belongs to '{predicted_class}' with a {confidence:.2f}% confidence.")
print("-" * 30)