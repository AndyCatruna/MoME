
<h1 align="center"><span style="font-weight:normal">MoME: Estimating Psychological Traits from Gait with Multi-Stage Mixture of Movement Experts</h1>
<h3 align="center"><span style="font-weight:normal">Accepted at: The 20th IEEE International Conference on Automatic Face and Gesture Recognition (FG 2026) </h3>

<p align="center"> <a href="https://arxiv.org/pdf/2510.04654"> 📘 Paper PDF </a> | <a href="https://docs.google.com/presentation/d/14-QmJ0YZ6sFaW24UYu5VAZHNFVCNW7QCWkEvzTfgl0U/edit?usp=sharing"> 📊 Slides </a> </p>

<div align="center">
<strong> Authors </strong>: <a href="https://scholar.google.com/citations?user=ct7ju7EAAAAJ&hl=en&oi=ao"> Andy Catruna </a>, <a href="https://scholar.google.com/citations?user=cdYk_RUAAAAJ&hl=en"> Adrian Cosma</a>, <a href="https://scholar.google.com/citations?user=yjtWIf8AAAAJ&hl=en">Emilian Radoi </a>
</div>

<div></div>

<p align="center"> <img height="340px" src="images/arch.png"> &nbsp;&nbsp;&nbsp; <img height="340px" src="images/stage.png"> </p>

## <a name="abstract"></a> 📘 Abstract
*Gait encodes rich biometric and behavioural information, yet leveraging the manner of walking to infer psychological traits remains a challenging and underexplored problem. We introduce a hierarchical Multi-Stage Mixture of Movement Experts (MoME) architecture for multi-task prediction of psychological attributes from gait sequences represented as 2D poses. MoME processes the walking cycle in four stages of movement complexity, employing lightweight expert models to extract spatio-temporal features and task-specific gating modules to adaptively weight experts across traits and stages. Evaluated on the PsyMo benchmark covering 17 psychological traits, our method outperforms state-of-the-art gait analysis models, achieving a 37.47% weighted F1 score at the run level and 44.6% at the subject level. Our experiments show that integrating auxiliary tasks such as identity recognition, gender prediction, and BMI estimation further improves psychological trait estimation. Our findings demonstrate the viability of multi-task gait-based learning for psychological trait estimation and provide a foundation for future research on movement-informed psychological inference.*

## <a name="getting-started"></a> 📖 Getting Started

### Prerequisites
Install all dependencies with the following command:
```pip install -r requirements.txt```

### Data
The PsyMo [1] dataset is available on request from its authors, see [here](https://github.com/cosmaadrian/psymo).

The code expects two CSV files in the ```data/``` directory: ```psymo_train.csv``` (subjects 0-250) and ```psymo_test.csv``` (subjects 251-311). Each row is one frame of a walking sequence. The files have 78 columns, in this order:

| Columns | Content |
|---|---|
| ```image_name``` | ```identity:viewpoint:direction:run_id:variation_frame```, for example ```251:90:0:0:cl_0``` |
| ```identity```, ```viewpoint```, ```variation```, ```direction``` | subject ID, camera viewpoint (0, 45, 90), walking variation (nm, bg, cl, wss, wsf, ph, txt), walking direction (0, 1) |
| ```ATTR_Weight(kg)```, ```ATTR_Height(cm)```, ```ATTR_Age```, ```ATTR_Gender```, ```ATTR_bmi``` | subject attributes (gender is ```F``` or ```M```) |
| ```BFI_Openness_Label```, ```BFI_Conscientiousness_Label```, ```BFI_Extraversion_Label```, ```BFI_Agreeableness_Label```, ```BFI_Neuroticism_Label```, ```RSE_Label```, ```BPAQ_Hostility_Label```, ```BPAQ_VerbalAggression_Label```, ```BPAQ_Anger_Label```, ```BPAQ_PhysicalAggression_Label```, ```DASS_Depression_Label```, ```DASS_Anxiety_Label```, ```DASS_Stress_Label```, ```GHQ_Label```, ```OFER_ChronicFatigue_Label```, ```OFER_AcuteFatigue_Label```, ```OFER_Recovery_Label``` | class index of each of the 17 traits |
| ```nose_x```, ```nose_y```, ```nose_conf```, ..., ```right_ankle_x```, ```right_ankle_y```, ```right_ankle_conf``` | 2D pose: the 17 COCO joints, each with x, y and confidence |

To build the files from PsyMo:
1. For each walking sequence, write one row per frame, with the frames in order, using the 2D poses (17 joints in COCO order).
2. Set ```image_name``` so that all frames of a sequence share the part before ```_```, and the part after ```_``` is the frame number.
3. Copy the subject attributes and the trait class labels from the PsyMo metadata to every row of that subject.
4. Put subjects 0-250 in ```psymo_train.csv``` and subjects 251-311 in ```psymo_test.csv```.

Sequences with 20 frames or fewer are skipped when loading.

[1] Adrian Cosma and Emilian Radoi, "PsyMo: A Dataset for Estimating Self-Reported Psychological Traits from Gait," Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2024, pp. 4603-4613.

### Training from scratch

To train on PsyMo run:
```scripts/train_psymo.sh```

Training uses all visible GPUs. With the default batch size it needs two 80 GB GPUs and takes about 35 hours.

### Evaluating pretrained models:
Download the pretrained weights from [here](https://drive.google.com/drive/folders/1SEN_VxV5taCA_Vs7BneH6YRkA0ioi1Yy) and place them in the ```checkpoints/mome/``` directory. There is one checkpoint for each trait (```<trait>.pth```).

To evaluate the pretrained models on PsyMo (run-level and subject-level results) run:
```scripts/evaluate_psymo.sh```

### How the results are computed
- PsyMo has a training split (subjects 0-250) and a validation split (subjects 251-311). All results are on the validation split.
- Run-level: weighted F1 over single walking sequences, computed for each walking variation and viewpoint, then averaged.
- Subject-level: the class scores of all sequences of a subject are summed and the highest class is the prediction. Weighted F1 is then computed over subjects.
- Each trait is reported at its best epoch, the one with the highest sum of its run-level and subject-level F1. Both levels of a trait come from that same epoch, and different traits can come from different epochs. Training saves a checkpoint for a trait each time this sum improves, and the evaluation script reads each trait from its checkpoint. The overall score is the mean over the 17 traits.
- The paper reports the mean over 3 training runs, with the best epoch chosen separately for each level. The released weights are from a single run.

## <a name="citation"></a> 📖 Citation
If you found our work useful, please cite our paper:

```
@inproceedings{cuatrunua2026mome,
  title={MoME: Estimating Psychological Traits from Gait with Multi-Stage Mixture of Movement Experts},
  author={C{\u{a}}trun{\u{a}}, Andy and Cosma, Adrian and R{\u{a}}doi, Emilian},
  booktitle={2026 IEEE 20th International Conference on Automatic Face and Gesture Recognition (FG)},
  pages={1--10},
  year={2026},
  organization={IEEE}
}
```

## <a name="license"></a> 📝 License

This work is protected by [CC BY-NC-ND 4.0 License (Non-Commercial & No Derivatives)](LICENSE).
