# FER2013 — Facial Expression Recognition

## პროექტის მიმოხილვა

დავალების მიზანია სახის ემოციების ამოცნობა (Facial Expression Recognition) FER2013 მონაცემთა ბაზაზე — 48x48 grayscale სურათები, 7 ემოციის კლასით (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral).

პროექტში გავტესტე 4 არქიტექტურა (MLP, Custom CNN-ები(Simple, Depp & Residual), ResNet18, EfficientNet-B0), თითოეულისთვის რამდენიმე ჰიპერპარამეტრის კონფიგურაცია, და ყველა ექსპერიმენტი დავალოგეთ WandB-ში.

## რეპოზიტორიის სტრუქტურა

P.S რახან არ იყო დაკონკრეტებული რა ფაილები უნდა ამეტვირთა მხოლოდ ამ ერთ ფაილში ვიმუშავე
```
├── model_experiment.ipynb #ყველა არქიტექტურის სტრუქტურა და run-ები
└── README.md
```
---

## Pipeline Overview

```
Load FER2013 (train.csv)
    ↓
Pixel string → 48x48 grayscale array
    ↓
Train / Validation split (stratified)
    ↓
Dataset + DataLoader (+ augmentation on train only)
    ↓
Model definition (MLP / CNN / ResNet18 / EfficientNet)
    ↓
Train + Log to W&B (metrics, gradients, artifacts)
    ↓
Compare architectures → Best model
```

---

# მონაცემები და Preprocessing

* პიქსელების სტრინგი გადავიყვანეთ 48x48 grayscale მასივში და დავანორმალიზეთ `[0, 1]` დიაპაზონში
* მონაცემები გაიყო train/validation (80/20, stratified split, `random_state=42`)
* **Data Augmentation**: `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, `RandomAffine` — გამოყენებული მხოლოდ train set-ზე, validation set უცვლელი რჩება

Augmentation-ის გავლენა აშკარად დადასტურდა — მის გარეშე ყველა "ძლიერ" მოდელს (ResNet18, EfficientNet) ჰქონდა overfitting gap 0.1-0.4-ის ფარგლებში, augmentation-ის დამატებით ეს გაპი 0.01-0.04-მდე დაეცა.

---

# არქიტექტურები და ექსპერიმენტები

## 1. Simple MLP (Baseline)

MLP გამოვიყენეთ როგორც baseline — სურათის სივრცული სტრუქტურის სრულად იგნორირებით (flatten + fully connected layers).

**არქიტექტურა:** `Flatten → Linear(2304,256) → ReLU → Dropout → Linear(256,128) → ReLU → Dropout → Linear(128,7)`

| Experiment | Optimizer | LR | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|
| simple_mlp_exp1 | Adam | 0.001 | 10 | 0.3899 | -0.004 | baseline, underfit — სივრცული ინფორმაცია დაკარგულია |
| simple_mlp_exp2_dropout | Adam | 0.001 | 10 | 0.3438 | -0.033 | dropout-მა შედეგი არ გააუმჯობესდა, მოდელი ისედაც underfit-ში იყო |
| simple_mlp_exp3 | Adam | 0.001 | 10 | 0.3131 | 0.001 | hidden ზომების ცვლილებამ შედეგი არ გააუმჯობესა |

**დასკვნა:** MLP-ის მაქსიმუმი ამ ამოცანაზე ~39%-ია. პრობლემა არქიტექტურულია — fully connected ფენები არ ითვალისწინებენ პიქსელებს შორის სივრცულ კავშირს, ამიტომ დამატებითი regularization ან hyperparameter tuning არ უმჯობესებს შედეგს.

---

## 2. Custom CNN (Simple → Deep)

### Simple CNN

**არქიტექტურა:** 3 conv ბლოკი (32→64→128 channels) + 2-ფენიანი classifier head.

| Experiment | Optimizer | LR | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|
| simple_cnn_exp1 | Adam | 0.001 | 10 | 0.5519 | 0.125 | underfit (cut off ნაადრევად) |
| simple_cnn_exp2 | Adam | 0.001 | 10 | 0.5763 | 0.059 | — |
| simple_cnn_exp3 | Adam | 0.001 | 20 | 0.5920 | 0.232 | overfitting მკაფიოდ ჩანს — train acc 82%, val acc 59% |
| simple_cnn_exp4 | Adam | 0.001 | 20 | 0.5239 | 0.072 | — |
| simple_cnn_exp5 | Adam + ReduceLROnPlateau | 0.001 | 20 | 0.5179 | 0.069 | scheduler-მა overfitting აღმოფხვრა, მაგრამ მოდელი underfit გახდა |

**დასკვნა:** SimpleCNN-ზე ნათლად დავაფიქსირეთ overfitting (exp3) და underfitting (exp5) ორივე — regularization-ის გაზრდა აქვეითებს overfitting-ს, თუმცა იმავდროულად ამცირებს მოდელის capacity-საც.

### Deep CNN

**არქიტექტურა:** 3 ბლოკი, თითო ბლოკში 2 conv ფენა (32→64→128), BatchNorm + Dropout2d ყოველ ბლოკის შემდეგ.

| Experiment | Optimizer | LR | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|
| deep_cnn_exp1 | Adam | 0.001 | 20 | 0.5460 | 0.002 | underfit — ძალიან ძლიერი regularization |
| deep_cnn_exp2 | Adam | 0.001 | 20 | 0.6134 | 0.021 | balanced |
| deep_cnn_exp3 | Adam | 0.001 | 30 | 0.6142 | 0.106 | overfitting იწყება მეტ epoch-ზე |
| deep_cnn_exp4/5 | Adam (low LR) | 0.0001 | 20/30 | 0.5998 / 0.6137 | 0.07 | დაბალი LR სტაბილურია, მაგრამ უფრო ნელა conv-ირდება |
| deep_cnn_exp6/7 | Adam (high LR) | 0.003 | 20/30 | 0.5758 / 0.5928 | 0.006 / 0.036 | high LR არასტაბილური, underfit |
| deep_cnn_exp8 | SGD + momentum | 0.01 | 20 | 0.6047 | 0.030 | SGD კონკურენტუნარიანია Adam-თან |
| **deep_cnn_exp9** | **SGD + momentum** | **0.01** | **30** | **0.6315** | **0.084** | **საუკეთესო DeepCNN შედეგი** |

**დასკვნა:** DeepCNN-ის ჭერი ~63%-ია (SGD + momentum). SGD თანმიმდევრულად აჩვენებდა Adam-ზე უკეთეს ან თანაბარ შედეგს ამ არქიტექტურაზე.

---

## 3. Custom Residual CNN

შევქმენით საკუთარი skip-connection-იანი არქიტექტურა (ResNet-ის სტილში, მაგრამ pretrained წონების გარეშე) — საინტერესო შუალედური წერტილი custom CNN-ებსა და pretrained ResNet18-ს შორის.

**არქიტექტურა:** Stem conv + 4 Residual Block (32→32→64→128→256 channels, stride-2 downsampling).

| Experiment | Optimizer | Scheduler | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|
| residual_cnn_exp1 | SGD + momentum (LR=0.01) | — | 30 | 0.6139 | -0.0005 | სტაბილური, მაგრამ early epochs noisy (val loss spikes) |
| **residual_cnn_exp2** | SGD + momentum (LR=0.005) | CosineAnnealingLR | 30 | **0.6329** | **-0.006** | **საუკეთესო ResidualCNN შედეგი**, cosine schedule-მა მოაგვარა early instability |
| residual_cnn_gap_exp1 | SGD + momentum (LR=0.005) | CosineAnnealingLR | 30 | 0.6256 | 0.008 | Global Average Pooling head — შედეგი არ გაუმჯობესდა flatten-head-თან შედარებით |

**დასკვნა:** Skip connections-მა საკუთარ თავში არ მოახდინა დრამატული გაუმჯობესება DeepCNN-თან შედარებით, მაგრამ overfitting gap მინიმალურია (-0.006). Global Average Pooling-ით classifier head-ის capacity-ის შემცირებამ შედეგი არ გააუმჯობესა — ეს მიგვითითებს, რომ ამ dataset-ის overfitting-ის წყარო classifier head-ი არ იყო, არამედ conv backbone თავისთავად საკმარისად regularized იყო BatchNorm-ით.

---

## 4. ResNet18 (Transfer Learning)

გამოვიყენეთ ImageNet-ზე pretrained ResNet18, grayscale 48x48 input-ისთვის ადაპტირებული (channel repeat 1→3, არა conv1-ის შეცვლა — პირველი მცდელობა conv1-ის შეცვლით სრულად ანგრევდა pretrained წონებს).

| Experiment | Optimizer | LR (backbone/head) | Augmentation | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|---|
| resnet18_exp1 | Adam | frozen backbone | არა | 20 | 0.3283 | -0.012 | frozen backbone უსარგებლო — conv1 replacement-მა დაარღვია pretrained features |
| resnet18_exp2-5 | Adam | 1e-5/1e-4 | არა | 20-30 | 0.42-0.53 | 0.12-0.43 | მძიმე overfitting, augmentation-ის გარეშე |
| resnet18_exp6-9 | Adam | 1e-5/1e-4 | **დიახ** | 15-30 | 0.56-0.60 | 0.006-0.02 | augmentation-მა overfitting საგრძნობლად შეამცირა |
| **resnet18_exp10** | **SGD + momentum** | **1e-3/1e-2** | **დიახ** | **30** | **0.6250** | **0.006** | **საუკეთესო ResNet18 შედეგი** |
| resnet18_exp11 | SGD + momentum | 1e-3/1e-2 | დიახ | 30 | 0.6250 | 0.006 | bigger classifier head — შედეგი იდენტურია, ზედმეტი capacity არ ეხმარება |

**დასკვნა:** ResNet18-ის წარმატებისთვის სამი ფაქტორი იყო კრიტიკული: (1) grayscale-ის conversion channel-repeat-ით, არა conv1-ის replacement-ით, (2) augmentation, (3) SGD + momentum optimizer Adam-ის ნაცვლად. Adam-ით ეს მოდელი თანმიმდევრულად ან overfit-დებოდა, ან underfit-დებოდა LR-ის მიხედვით.

---

## 5. EfficientNet-B0 (Transfer Learning)

ImageNet-ზე pretrained EfficientNet-B0, იგივე SGD + augmentation რეცეპტით, რაც ResNet18-ზე გაამართლა.

| Experiment | Dropout | Batch Size | Epochs | Val Accuracy | Overfit Gap | შენიშვნა |
|---|---|---|---|---|---|---|
| efficientnet_exp1 | 0.5 | 64 | 30 | 0.5759 | -0.018 | baseline SGD recipe — კონვერგენცია უფრო ნელია ResNet18-ზე |
| efficientnet_exp2 | 0.5 | 64 | 15 | 0.5825 | -0.028 | მაღალი LR + 128 batch — სწრაფი კონვერგენცია |
| efficientnet_exp3 | 0.5 | 64 | 30 | 0.6250 | 0.004 | მაღალი LR-ის გაგრძელება 30 epoch-მდე |
| **efficientnet_exp4** | **0.3** | **64** | **30** | **0.6404** | **0.026** | **საუკეთესო შედეგი მთელ პროექტში** |
| efficientnet_exp5 | 0.2 | 64 | 30 | 0.6290 | 0.039 | dropout 0.2 — overshoot, 0.3 უკეთესი sweet spot |

**დასკვნა:** Dropout=0.3 აღმოჩნდა optimal — საკმარისად დაბალი, რომ მოდელს მისცეს საკმარისი capacity, საკმარისად მაღალი, რომ overfitting-ი კონტროლის ქვეშ დაეჭიროს.

---

# შედეგების შედარება

| არქიტექტურა | საუკეთესო Val Accuracy | Overfit Gap | Pretrained |
|---|---|---|---|
| Simple MLP | 38.99% | -0.004 | არა |
| Simple CNN | 59.20% | 0.232 (overfit) | არა |
| Deep CNN | 63.15% | 0.084 | არა |
| Residual CNN | 63.29% | -0.006 | არა |
| ResNet18 | 62.50% | 0.006 | დიახ |
| **EfficientNet-B0** | **64.04%** | **0.026** | **დიახ** |

## საუკეთესო მოდელი

| Metric | Value |
|---|---|
| Architecture | EfficientNet-B0 |
| Run | efficientnet_exp4 |
| Optimizer | SGD + momentum (lr_backbone=0.005, lr_head=0.05) |
| Dropout | 0.3 |
| Epochs | 30 |
| Val Accuracy | **64.04%** |
| Overfit Gap | 0.026 |

**საინტერესო დასკვნა:** Pretrained მოდელებმა (ResNet18, EfficientNet) მხოლოდ მცირედ გადააჭარბეს custom CNN/ResidualCNN-ის შედეგებს (~63%) — სავარაუდოდ იმიტომ, რომ FER2013-ის 48x48 grayscale დომენი მნიშვნელოვნად განსხვავდება ImageNet-ის 224x224 RGB დომენისგან, ამიტომ transfer learning-ის უპირატესობა აქ ნაკლებად გამოხატულია, ვიდრე ტიპურ classification ამოცანებზე.

---

# Weights & Biases Tracking

ყველა ექსპერიმენტი (40+) დავალოგეთ W&B-ში პროექტის ფარგლებში, ჯგუფებად დაყოფილი არქიტექტურის მიხედვით (`group` ველი: MLP, CNN, DeepCNN, ResidualCNN, ResNet18, EfficientNet).

## დალოგილი მეტრიკები

* `train_loss`, `val_loss`
* `train_accuracy`, `val_accuracy`
* `generalization_gap` (train_acc - val_acc)
* `gradient_norm`
* `learning_rate`

## დალოგილი პარამეტრები

* `architecture`, `group`
* `optimizer`, `learning_rate`, `lr_backbone`, `lr_head`, `momentum`, `weight_decay`
* `dropout`, `dropout2d`
* `batch_size`, `epochs`
* `scheduler` (სადაც გამოყენებული იყო)
* `pretrained`, `freeze_backbone`

## Model Registry

თითოეული run-ისთვის საუკეთესო checkpoint (val accuracy-ით) ავტომატურად დარეგისტრირდა როგორც W&B Artifact, შესაბამისი run-ის სახელით.

🔗 [W&B Project: FER2013](https://wandb.ai/izere23-free-university-of-tbilisi-/FER2013)

---

# Forward/Backward Pass შემოწმება

თითოეული ახალი არქიტექტურის დანერგვისას გავუშვით smoke test (random input → output shape verification) ტრენინგის დაწყებამდე, რათა დაგვედასტურებინა, რომ:

* Output shape შეესაბამება კლასების რაოდენობას (7)
* Forward pass არ აგენერირებს NaN/Inf მნიშვნელობებს
* Gradient-ები გამოითვლება სრულად (`gradient_norm` მეტრიკის მონიტორინგი ყოველ epoch-ზე)

`gradient_norm`-ის მონიტორინგმა დაგვეხმარა აღმოგვეჩინა LR-თან დაკავშირებული პრობლემები — მაგალითად, ResNet18-ის ადრეულ ექსპერიმენტებში gradient_norm 100+-მდე ავიდა, რაც overfitting-ის/instability-ის ერთ-ერთი ნიშანი იყო.
