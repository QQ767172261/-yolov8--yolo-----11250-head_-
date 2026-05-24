![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/89e60cdcb6c6408aaad3585cbae4f65a.png)
俯视视角人头数据集 yolo目标检测 人头目标检测
该数据集包含11250张图片，标签为head![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/076c24415c6742cbbb216d8ba0d0b131.png)
针对俯视视角人头检测任务，我们将从数据准备、标签转换、模型训练、评估和可视化等方面详细介绍整个流程。使用YOLOv8进行训练，并提供一些常用的脚本来帮助你更高效地处理数据和训练模型。

### 1. 环境准备

首先，确保你已经安装了必要的库和工具。你可以使用以下命令安装所需的库：

```bash
pip install ultralytics
pip install torch torchvision
pip install opencv-python
pip install pandas
pip install matplotlib
pip install xml.etree.ElementTree
```

### 2. 数据准备

假设你的数据集目录结构如下：

```
head_dataset/
├── images/
│   ├── image_0001.jpg
│   └── ...
├── labels_xml/
│   ├── image_0001.xml
│   └── ...
└── labels_txt/
    ├── image_0001.txt
    └── ...
```

### 3. XML标签转换为YOLO格式

我们将编写一个脚本来将XML标签文件转换为YOLO格式的TXT标签文件。

```python
import os
import xml.etree.ElementTree as ET
import cv2

def convert_xml_to_yolo(xml_file, image_size, output_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    image_width, image_height = image_size

    with open(output_dir + '/' + os.path.basename(xml_file).replace('.xml', '.txt'), 'w') as out_file:
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            class_id = class_names.index(class_name)

            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            x_center = (xmin + xmax) / 2.0 / image_width
            y_center = (ymin + ymax) / 2.0 / image_height
            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height

            out_file.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

def get_image_size(image_path):
    image = cv2.imread(image_path)
    return image.shape[1], image.shape[0]

# 类别名称
class_names = ['head']

# 数据集路径
image_dir = 'head_dataset/images'
xml_dir = 'head_dataset/labels_xml'
output_dir = 'head_dataset/labels_txt'

os.makedirs(output_dir, exist_ok=True)

# 获取所有XML文件
xml_files = [os.path.join(xml_dir, f) for f in os.listdir(xml_dir) if f.endswith('.xml')]

for xml_file in xml_files:
    image_file = os.path.join(image_dir, os.path.basename(xml_file).replace('.xml', '.jpg'))
    image_size = get_image_size(image_file)
    convert_xml_to_yolo(xml_file, image_size, output_dir)
```

### 4. 随机划分训练集与验证集

我们将编写一个脚本来随机划分训练集和验证集，并将相应的图像和标签文件移动到相应的文件夹中。

```python
import os
import random
import shutil

def split_dataset(image_dir, label_dir, train_ratio=0.8):
    images = os.listdir(image_dir)
    random.shuffle(images)

    train_size = int(len(images) * train_ratio)
    train_images = images[:train_size]
    val_images = images[train_size:]

    train_image_dir = os.path.join(image_dir, 'train')
    val_image_dir = os.path.join(image_dir, 'val')
    train_label_dir = os.path.join(label_dir, 'train')
    val_label_dir = os.path.join(label_dir, 'val')

    os.makedirs(train_image_dir, exist_ok=True)
    os.makedirs(val_image_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    for image in train_images:
        shutil.move(os.path.join(image_dir, image), os.path.join(train_image_dir, image))
        label = os.path.splitext(image)[0] + '.txt'
        shutil.move(os.path.join(label_dir, label), os.path.join(train_label_dir, label))

    for image in val_images:
        shutil.move(os.path.join(image_dir, image), os.path.join(val_image_dir, image))
        label = os.path.splitext(image)[0] + '.txt'
        shutil.move(os.path.join(label_dir, label), os.path.join(val_label_dir, label))

# 数据集路径
image_dir = 'head_dataset/images'
label_dir = 'head_dataset/labels_txt'

# 调用函数
split_dataset(image_dir, label_dir)
```

### 5. 创建数据配置文件

YOLOv8需要一个数据配置文件来指定数据集的路径和其他相关信息。创建一个名为`head_detection.yaml`的文件，内容如下：

```yaml
# Head Detection Dataset Configuration

# Path to the dataset directory
path: ./head_dataset

# Training and validation image directories
train: images/train
val: images/val

# Number of classes
nc: 1

# Class names
names:
  0: head
```

### 6. 训练模型

使用YOLOv8进行训练，可以使用以下命令：

```bash
yolo train data=head_detection.yaml model=yolov8n.pt epochs=100 imgsz=640
```

解释：
- `data=head_detection.yaml`: 指定数据配置文件。
- `model=yolov8n.pt`: 使用预训练的YOLOv8小模型（`yolov8n`）。你可以选择其他大小的模型，如`yolov8s`、`yolov8m`、`yolov8l`或`yolov8x`。
- `epochs=100`: 训练的轮数。
- `imgsz=640`: 图像的尺寸。

### 7. 评估模型

训练完成后，可以使用以下命令来评估模型在验证集上的性能：

```bash
yolo val data=head_detection.yaml model=runs/detect/train/weights/best.pt imgsz=640
```

解释：
- `data=head_detection.yaml`: 指定数据配置文件。
- `model=runs/detect/train/weights/best.pt`: 指定训练过程中保存的最佳模型权重文件。
- `imgsz=640`: 图像的尺寸。

### 8. 可视化预测结果

使用以下Python代码来可视化模型的预测结果：

```python
import cv2
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

# 读取图像
image_path = 'head_dataset/images/val/image_0051.jpg'
image = cv2.imread(image_path)

# 进行预测
results = model(image)

# 可视化预测结果
for result in results:
    boxes = result.boxes.xyxy
    confidences = result.boxes.conf
    class_ids = result.boxes.cls

    for box, conf, class_id in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = model.names[int(class_id)]
        confidence = float(conf)

        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f'{label}: {confidence:.2f}'
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# 显示图像
cv2.imshow('Prediction', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 9. 常用的五个脚本

1. **数据增强脚本**：用于生成更多的训练数据。
2. **数据检查脚本**：用于检查数据集的完整性和一致性。
3. **模型评估脚本**：用于评估模型在不同指标上的性能。
4. **预测结果保存脚本**：用于将预测结果保存为文件。
5. **模型推理脚本**：用于在新的图像上进行推理。

#### 1. 数据增强脚本

```python
import os
import cv2
import xml.etree.ElementTree as ET
from imgaug import augmenters as iaa

def augment_image_and_label(image_path, xml_path, output_dir, num_augmentations=5):
    image = cv2.imread(image_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    seq = iaa.Sequential([
        iaa.Fliplr(0.5),  # 水平翻转
        iaa.Affine(rotate=(-10, 10)),  # 旋转
        iaa.Multiply((0.8, 1.2))  # 改变亮度
    ])

    for i in range(num_augmentations):
        augmented_image = seq(image=image)
        augmented_xml = ET.ElementTree(root)

        new_image_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}_aug{i}.jpg")
        new_xml_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}_aug{i}.xml")

        cv2.imwrite(new_image_path, augmented_image)
        augmented_xml.write(new_xml_path)

# 数据集路径
image_dir = 'head_dataset/images'
xml_dir = 'head_dataset/labels_xml'
output_dir = 'head_dataset/augmented'

os.makedirs(output_dir, exist_ok=True)

# 获取所有图像文件
image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg')]

for image_file in image_files:
    xml_file = os.path.join(xml_dir, os.path.basename(image_file).replace('.jpg', '.xml'))
    augment_image_and_label(image_file, xml_file, output_dir)
```

#### 2. 数据检查脚本

```python
import os
import xml.etree.ElementTree as ET

def check_data_consistency(image_dir, label_dir):
    image_files = set(os.listdir(image_dir))
    label_files = set(os.listdir(label_dir))

    missing_labels = image_files - {f.replace('.xml', '.jpg') for f in label_files}
    missing_images = {f.replace('.xml', '.jpg') for f in label_files} - image_files

    if missing_labels:
        print("Missing labels for images:")
        for file in missing_labels:
            print(file)

    if missing_images:
        print("Missing images for labels:")
        for file in missing_images:
            print(file)

    if not missing_labels and not missing_images:
        print("Data consistency check passed.")

# 数据集路径
image_dir = 'head_dataset/images'
label_dir = 'head_dataset/labels_txt'

check_data_consistency(image_dir, label_dir)
```

#### 3. 模型评估脚本

```python
import torch
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_model(model_path, data_config, ann_file):
    model = YOLO(model_path)
    coco = COCO(ann_file)
    results = []

    for img_id in coco.getImgIds():
        img_info = coco.loadImgs(img_id)[0]
        image_path = os.path.join(data_config['path'], img_info['file_name'])
        image = cv2.imread(image_path)

        predictions = model(image)
        for pred in predictions:
            boxes = pred.boxes.xyxy
            confidences = pred.boxes.conf
            class_ids = pred.boxes.cls

            for box, conf, class_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                results.append({
                    "image_id": img_id,
                    "category_id": int(class_id) + 1,
                    "bbox": [x1, y1, w, h],
                    "score": float(conf)
                })

    with open('results.json', 'w') as f:
        json.dump(results, f)

    coco_dt = coco.loadRes('results.json')
    coco_eval = COCOeval(coco, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

# 模型路径和数据配置
model_path = 'runs/detect/train/weights/best.pt'
data_config = {
    'path': './head_dataset',
    'annotations': 'annotations/instances_val.json'
}
ann_file = os.path.join(data_config['path'], data_config['annotations'])

evaluate_model(model_path, data_config, ann_file)
```

#### 4. 预测结果保存脚本

```python
import cv2
import torch
from ultralytics import YOLO
import json

def save_predictions(model_path, image_dir, output_dir):
    model = YOLO(model_path)
    os.makedirs(output_dir, exist_ok=True)

    image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg')]

    results = []
    for image_file in image_files:
        image = cv2.imread(image_file)
        predictions = model(image)

        for pred in predictions:
            boxes = pred.boxes.xyxy
            confidences = pred.boxes.conf
            class_ids = pred.boxes.cls

            for box, conf, class_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                results.append({
                    "image_path": image_file,
                    "category_id": int(class_id),
                    "bbox": [x1, y1, w, h],
                    "score": float(conf)
                })

    with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
        json.dump(results, f)

# 模型路径和数据集路径
model_path = 'runs/detect/train/weights/best.pt'
image_dir = 'head_dataset/images/val'
output_dir = 'head_dataset/predictions'

save_predictions(model_path, image_dir, output_dir)
```

#### 5. 模型推理脚本

```python
import cv2
import torch
from ultralytics import YOLO

def infer_model(model_path, image_path):
    model = YOLO(model_path)
    image = cv2.imread(image_path)

    results = model(image)

    for result in results:
        boxes = result.boxes.xyxy
        confidences = result.boxes.conf
        class_ids = result.boxes.cls

        for box, conf, class_id in zip(boxes, confidences, class_ids):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(class_id)]
            confidence = float(conf)

            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f'{label}: {confidence:.2f}'
            cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 显示图像
    cv2.imshow('Inference', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 模型路径和图像路径
model_path = 'runs/detect/train/weights/best.pt'
image_path = 'head_dataset/images/val/image_0051.jpg'

infer_model(model_path, image_path)
```

### 10. 总结

以上步骤提供了一个完整的框架，用于使用YOLOv8训练俯视视角的人头检测数据集。代码包括数据准备、标签转换、模型训练、评估和结果可视化等多个步骤。
