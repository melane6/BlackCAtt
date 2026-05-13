# CausalAttackOnBbox
Explanations for disappearing bounding boxes and using them as attacks(maybe) or trying to show the robustness of the explanation.


## Usage
1. Clone the repository
2. Install the required packages
3. Run the pipeline with your dataset path, ReX output path, ReX script path, and dataset info path.

```bash
 python -m scripts.run_pipeline --dataset-path /mnt/data/Documents/coco/test2017/ --run-rex --rex-output fixed-results --rex-script /mnt/data/Documents/ReX/scripts/yolo.py --dataset-info /mnt/data/Documents/coco/test2017/predictions_info.csv 
```
4. The results will be saved in the specified ReX output path.

```bash
 python -m scripts.run_pipeline --dataset-path /mnt/data/Documents/testing/image_2/ --run-rex --rex-output fixed-kitti-results --rex-script /mnt/data/Documents/ReX/scripts/yolo.py --dataset-info /mnt/data/Documents/testing/image_2/predictions_info.csv --rex-config /mnt/data/Documents/ReX/rex.toml
```

### To run analysis for the rex information
coco:
```bash
 python -m scripts.run_pipeline  --dataset-path /mnt/data/Documents/coco/test2017/  --dataset-info /mnt/data/Documents/coco/test2017/predictions_info.csv  --analyse --rex-output fixed-results --visualise --output-dir attack --visualise
```

kitti:
```bash
 python -m scripts.run_pipeline  --dataset-path /mnt/data/Documents/testing/image_2/  --dataset-info /mnt/data/Documents/testing/image_2/predictions_info.csv  --analyse --rex-output fixed-kitti-results --visualise --output-dir attack_kitti --visualise
```

### To run only the attack generation with certain method: {NOISE}

coco:
```bash
python -m scripts.run_pipeline  --dataset-path /mnt/data/Documents/coco/test2017/  --dataset-info /mnt/data/Documents/coco/test2017/predictions_info.csv  --rex-output fixed-results --output-dir attack  --run-attacks --extract-method "noise" --num-images 50
```

### To run only the analysis for the attack generation with certain method: {GREEDY} - ReX maps

coco:
```bash
 python -m scripts.run_pipeline  --dataset-path /mnt/data/Documents/coco/test2017/  --dataset-info /mnt/data/Documents/coco/test2017/predictions_info.csv --rex-output fixed-results --rex-script /mnt/data/Documents/ReX/scripts/yolo.py --output-dir attack --run-attacks --extract-method "greedy" --num-images 50
```

# run bash script
To run the extraction using the bash script, use the following command:
Make sure to replace the paths and parameters as needed and give execute permission to the script using `chmod +x run_extraction.sh`.
```bash
  ./run_extraction.sh /mnt/data/Documents/coco/test2017/ yolo attack noise_targeted 6000 fixed-results /mnt/data/Documents/ReX/scripts/yolo.py 15
```

To run analysis bash script:
```bash
 ./run_analysis.sh /mnt/data/Documents/coco/test2017/ yolo fixed-results /mnt/data/Documents/ReX/scripts/yolo.py 6000 attack 1 
```

