import xml.etree.ElementTree as ET 
import yaml
import os
import shutil
from sklearn.model_selection import train_test_split
# words_xml = "datasets/SceneTrialTrain/words.xml"
def extract_data_from_xml(path):
    tree = ET.parse(path)
    root = tree.getroot()
    image_paths = []
    image_sizes = []
    image_labels = []
    bounding_boxes = []

    for image in root:
        bbs_of_image = []
        labels_of_image = []

        for bbs in image.findall('taggedRectangles'):
            for bb in bbs:
                # Check non-alphabet and non-numeric characters
                if not bb[0].text.isalnum():
                    continue
                if "é" in bb[0].text:
                    continue
                bbs_of_image.append(
                    [
                        float(bb.attrib['x']),
                        float(bb.attrib['y']),
                        float(bb.attrib['width']),
                        float(bb.attrib['height'])
                    ] 
                )
                labels_of_image.append(bb[0].text.lower())
        image_paths.append(image[0].text)
        image_sizes.append((int(image[1].attrib["x"]), int(image[1].attrib["y"])))
        bounding_boxes.append(bbs_of_image)
        image_labels.append(labels_of_image)
    return image_paths, image_sizes,  image_labels, bounding_boxes



def convert_to_yolo_format(image_paths, image_sizes, bounding_boxes):
    yolo_data = []

    for image_path, image_size, bboxes in zip(image_paths, image_sizes, bounding_boxes):
        image_width, image_height = image_size

        yolo_labels = []

        for bbox in bboxes:
            x, y, w, h = bbox

            # Calculate normalized bounding box coordinates
            center_x = (x + w / 2) / image_width
            center_y = (y + h / 2) / image_height
            normalized_width = w / image_width
            normalized_height = h / image_height

            # Because we only have one class, we set class_id to 0
            class_id = 0

            # Convert to YOLO format
            yolo_label = f"{class_id} {center_x} {center_y} {normalized_width} {normalized_height}"
            yolo_labels.append(yolo_label)

        yolo_data.append((image_path, yolo_labels))

    return yolo_data

def save_data(data, src_img_dir, save_dir):
    # Create folder if not exists
    os.makedirs(save_dir, exist_ok=True)

    # Make images and labels folder
    os.makedirs(os.path.join(save_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "labels"), exist_ok=True)

    for image_path, yolo_labels in data:
        # Copy image to images folder
        shutil.copy(
            os.path.join(src_img_dir, image_path), os.path.join(save_dir, "images")
        )

        # Save labels to labels folder
        image_name = os.path.basename(image_path)
        image_name = os.path.splitext(image_name)[0]

        with open(os.path.join(save_dir, "labels", f"{image_name}.txt"), "w") as f:
            for label in yolo_labels:
                f.write(f"{label}\n")
if __name__ == "__main__":
    words_xml = "../datasets/SceneTrialTrain/words.xml"
    dataset_dir = "../datasets/SceneTrialTrain"
    image_paths, image_sizes, image_labels, bounding_boxes = extract_data_from_xml(words_xml)
    # print(f"Extracted {len(image_paths)} images' data from {words_xml}")
    # print(f"Number of images: {len(image_paths)}")
    # print(f"Example image path: {image_paths[0]}")   
    # print(f"Example image size: {image_sizes[0]}")
    # print(f"Example image labels: {image_labels[0]}")
    # print(f"Example bounding boxes: {bounding_boxes[0][0]}")
    class_labels = ["text"]
    yolo_data = convert_to_yolo_format(image_paths, image_sizes, bounding_boxes)
    seed = 0
    val_size = 0.2
    test_size = 0.125
    is_shuffle = True
    train_data, test_data = train_test_split(
        yolo_data,
        test_size=val_size,
        random_state=seed,
        shuffle=is_shuffle,
    )
    test_data, val_data = train_test_split(
        test_data,
        test_size=test_size,
        random_state=seed,
        shuffle=is_shuffle,
    )
    save_yolo_data_dir = "datasets/yolo_data"
    os.makedirs(save_yolo_data_dir, exist_ok=True)
    save_train_dir = os.path.join(save_yolo_data_dir, "train")
    save_val_dir = os.path.join(save_yolo_data_dir, "val")
    save_test_dir = os.path.join(save_yolo_data_dir, "test")

    save_data(train_data, dataset_dir, save_train_dir)
    save_data(test_data, dataset_dir, save_val_dir)
    save_data(val_data, dataset_dir, save_test_dir)
    data_yaml = {
        "path": "./datasets/yolo_data",
        "train": "train/images",
        "test": "test/images",
        "val": "val/images",
        "nc": 1,
        "names": class_labels,
    }

    yolo_yaml_path = os.path.join(save_yolo_data_dir, "data.yml")
    with open(yolo_yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)   
            
